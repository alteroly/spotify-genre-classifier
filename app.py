"""GenreLab — веб-интерфейс классификатора жанров Spotify.

Запуск:  python app.py   →   http://127.0.0.1:8000
Модель:  model/genre_model.joblib (создаётся train_model.py или ячейкой ноутбука)
"""
import json
import os
import threading
import time
import webbrowser
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / 'model' / 'genre_model.joblib'

GENRES = ['classical', 'edm', 'hip-hop', 'jazz', 'metal']
GENRE_RU = {'classical': 'Классика', 'edm': 'Электронная', 'hip-hop': 'Хип-хоп',
            'jazz': 'Джаз', 'metal': 'Метал'}
AUDIO9 = ['danceability', 'energy', 'loudness', 'speechiness', 'acousticness',
          'instrumentalness', 'liveness', 'valence', 'tempo']
FEATURES = AUDIO9 + ['duration_ms', 'key', 'time_signature', 'mode', 'explicit']

# min, max, step, default (медианы датасета)
FMETA = {
    'danceability':     (0.0, 1.0, 0.001, 0.580),
    'energy':           (0.0, 1.0, 0.001, 0.685),
    'loudness':         (-60.0, 0.0, 0.1, -7.0),
    'speechiness':      (0.0, 0.66, 0.001, 0.049),
    'acousticness':     (0.0, 1.0, 0.001, 0.169),
    'instrumentalness': (0.0, 1.0, 0.001, 0.000042),
    'liveness':         (0.0, 1.0, 0.001, 0.132),
    'valence':          (0.0, 1.0, 0.001, 0.464),
    'tempo':            (30.0, 250.0, 0.1, 122.0),
    'duration_ms':      (5000, 600000, 1000, 212906),
    'key':              (0, 11, 1, 0),
    'time_signature':   (0, 5, 1, 4),
    'mode':             (0, 1, 1, 1),
    'explicit':         (0, 1, 1, 0),
}
DEFAULTS = {k: v[3] for k, v in FMETA.items()}
INT_KEYS = {'key', 'time_signature', 'mode', 'explicit', 'duration_ms'}

FALLBACK_PROFILES = {
    'classical': dict(danceability=.32, energy=.18, loudness=-20.0, speechiness=.04,
                      acousticness=.92, instrumentalness=.85, liveness=.12, valence=.25,
                      tempo=100.0, duration_ms=260000, key=1, time_signature=4, mode=1, explicit=0),
    'edm': dict(danceability=.6595, energy=.7635, loudness=-5.121, speechiness=.05085,
                acousticness=.06735, instrumentalness=.00000292, liveness=.137, valence=.454,
                tempo=122.127, duration_ms=190703, key=1, time_signature=4, mode=0, explicit=0),
    'hip-hop': dict(danceability=.732, energy=.698, loudness=-5.948, speechiness=.091,
                    acousticness=.164, instrumentalness=0.0, liveness=.134, valence=.543,
                    tempo=112.457, duration_ms=205015, key=1, time_signature=4, mode=1, explicit=1),
    'jazz': dict(danceability=.55, energy=.42, loudness=-11.0, speechiness=.05,
                 acousticness=.60, instrumentalness=.30, liveness=.15, valence=.45,
                 tempo=110.0, duration_ms=240000, key=2, time_signature=4, mode=1, explicit=0),
    'metal': dict(danceability=.45, energy=.95, loudness=-4.0, speechiness=.08,
                  acousticness=.002, instrumentalness=.05, liveness=.20, valence=.35,
                  tempo=130.0, duration_ms=240000, key=9, time_signature=4, mode=1, explicit=0),
}

bundle, model, load_error = None, None, None
try:
    bundle = joblib.load(MODEL_PATH)
    model = bundle['model']
except Exception as e:  # noqa: BLE001
    load_error = str(e)

app = Flask(__name__, static_folder=str(ROOT / 'static'), static_url_path='/static')


def jsafe(o):
    return json.loads(json.dumps(o, default=float))


def coerce(raw: dict) -> dict:
    out = {}
    for k in FEATURES:
        if k not in raw:
            raise ValueError(f'Отсутствует признак: {k}')
        v = float(raw[k])
        if not np.isfinite(v):
            raise ValueError(f'Некорректное значение: {k}')
        lo, hi, _, _ = FMETA[k]
        v = min(max(v, lo), hi)
        if k in INT_KEYS:
            v = int(round(v))
        if k == 'time_signature' and v not in (0, 1, 3, 4, 5):
            v = 4
        out[k] = v
    return out


@app.get('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')


@app.get('/api/meta')
def meta():
    info = None
    if bundle is not None:
        info = {'name': bundle.get('model_name', 'XGBoost'),
                'metrics': bundle.get('metrics', {}),
                'n_samples': bundle.get('n_samples'),
                'trained_at': bundle.get('trained_at'),
                'versions': bundle.get('versions', {})}
    return jsonify(
        ready=model is not None, error=load_error,
        genres=GENRES, genre_ru=GENRE_RU, features=FEATURES,
        feature_meta={k: dict(min=v[0], max=v[1], step=v[2], default=v[3])
                      for k, v in FMETA.items()},
        defaults=DEFAULTS,
        profiles=jsafe(bundle['genre_profiles'] if bundle else FALLBACK_PROFILES),
        model=jsafe(info) if info else None,
    )


@app.post('/api/predict')
def predict():
    if model is None:
        return jsonify(error='Модель не обучена. Выполните: python train_model.py'), 503
    try:
        data = request.get_json(force=True) or {}
        feats = coerce(data.get('features', {}))
    except (ValueError, KeyError, TypeError) as e:
        return jsonify(error=str(e)), 400
    try:
        t0 = time.perf_counter()
        X = pd.DataFrame([feats])[FEATURES]
        proba = model.predict_proba(X)[0]
        ms = (time.perf_counter() - t0) * 1000
        genres = bundle['genres']
        order = np.argsort(-proba)
        top = [genres[i] for i in order[:2]]
        return jsonify(
            genre=top[0], genre_ru=GENRE_RU[top[0]],
            confidence=float(proba[order[0]]),
            probs={g: float(p) for g, p in zip(genres, proba)},
            top2=top, latency_ms=round(ms, 1), features=feats,
        )
    except Exception as e:  # noqa: BLE001
        return jsonify(error=f'Ошибка инференса: {e}'), 500


@app.post('/api/predict_csv')
def predict_csv():
    if model is None:
        return jsonify(error='Модель не обучена. Выполните: python train_model.py'), 503
    f = request.files.get('file')
    if f is None:
        return jsonify(error='Файл не передан'), 400
    try:
        df = pd.read_csv(f)
    except Exception:  # noqa: BLE001
        return jsonify(error='Не удалось прочитать CSV'), 400
    if len(df) == 0:
        return jsonify(error='CSV пустой'), 400
    if len(df) > 5000:
        return jsonify(error='Максимум 5000 строк за раз'), 400
    required = AUDIO9 + ['duration_ms']
    missing = [c for c in required if c not in df.columns]
    if missing:
        return jsonify(error='Нет обязательных колонок: ' + ', '.join(missing)), 400
    for opt, default in [('key', 0), ('time_signature', 4), ('mode', 1), ('explicit', 0)]:
        if opt not in df.columns:
            df[opt] = default

    X = df[FEATURES].apply(pd.to_numeric, errors='coerce')
    valid = X.notna().all(axis=1)
    invalid = [int(i) + 2 for i in X.index[~valid]]
    X = X[valid].copy()
    if X.empty:
        return jsonify(error='Все строки содержат невалидные значения'), 400
    batch_bounds = dict(FMETA)
    batch_bounds['tempo'] = (1.0, 300.0, 0.1, 122.0)
    batch_bounds['duration_ms'] = (1, 5_300_000, 1, 212906)
    for k, (lo, hi, _, _) in batch_bounds.items():
        X[k] = X[k].clip(lo, hi)
        if k in INT_KEYS:
            X[k] = X[k].round().astype(int)
    X['time_signature'] = X['time_signature'].where(
        X['time_signature'].isin([0, 1, 3, 4, 5]), 4)

    try:
        proba = model.predict_proba(X[FEATURES])
    except Exception as e:  # noqa: BLE001
        return jsonify(error=f'Ошибка инференса: {e}'), 500

    genres = bundle['genres']
    passthrough = [c for c in ('track_name', 'artists') if c in df.columns]
    rows = []
    for j, idx in enumerate(X.index):
        r = {c: ('' if pd.isna(df.at[idx, c]) else str(df.at[idx, c])) for c in passthrough}
        best = int(np.argmax(proba[j]))
        r['predicted_genre'] = genres[best]
        r['confidence'] = round(float(proba[j][best]), 4)
        for g, p in zip(genres, proba[j]):
            r[f'p_{g}'] = round(float(p), 4)
        rows.append(r)
    counts = {}
    for r in rows:
        counts[r['predicted_genre']] = counts.get(r['predicted_genre'], 0) + 1
    return jsonify(
        n_total=int(len(df)), n_ok=len(rows), n_invalid=len(invalid),
        invalid_rows=invalid[:50], genre_counts=counts,
        columns=passthrough + ['predicted_genre', 'confidence'] + [f'p_{g}' for g in genres],
        rows=rows,
    )


if __name__ == '__main__':
    port = int(os.environ.get('PORT', '8000'))
    url = f'http://127.0.0.1:{port}'
    status = f'модель загружена ({bundle["model_name"]}, {bundle["n_samples"]} треков)' \
        if model is not None else '⚠ модель не найдена — выполните python train_model.py'
    print(f'\n  GenreLab · {status}\n  → {url}\n')
    if model is not None and os.environ.get('NO_BROWSER') != '1':
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host='127.0.0.1', port=port, debug=False)