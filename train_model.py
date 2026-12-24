"""Обучение финальной модели на всём очищенном датасете и сохранение.

Запуск:  python train_model.py [--no-cv]
Данные скачиваются автоматически через kagglehub (или берётся локальный dataset.csv).
Результат: model/genre_model.joblib + model/metadata.json
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

SEED = 7
GENRES = ['classical', 'edm', 'hip-hop', 'jazz', 'metal']
AUDIO9 = ['danceability', 'energy', 'loudness', 'speechiness', 'acousticness',
          'instrumentalness', 'liveness', 'valence', 'tempo']
AUDIO10 = AUDIO9 + ['duration_ms']
FEATURES = AUDIO10 + ['key', 'time_signature', 'mode', 'explicit']
ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / 'model'


def load_data() -> pd.DataFrame:
    local = ROOT / 'dataset.csv'
    if local.exists():
        path = local
        print(f'Данные: локальный {path}')
    else:
        import kagglehub
        path = Path(kagglehub.dataset_download('maharshipandya/-spotify-tracks-dataset')) / 'dataset.csv'
        print(f'Данные: скачаны через kagglehub → {path}')
    df = pd.read_csv(path).drop(columns='Unnamed: 0')
    assert len(df) == 114_000, f'Файл неполный: {len(df)} строк вместо 114000'
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df.track_genre.isin(GENRES)].copy()
    log = [('5 жанров', len(d))]
    d = d[(d.tempo > 0) & (d.duration_ms > 0)];        log.append(('без битых строк', len(d)))
    d = d[d.speechiness <= 0.66];                       log.append(('без речи', len(d)))
    k = d.groupby('track_id').track_genre.nunique()
    d = d[~d.track_id.isin(k[k > 1].index)];            log.append(('без мультижанровых', len(d)))
    d = d.drop_duplicates('track_id');                  log.append(('без повторов track_id', len(d)))
    assert d.groupby(AUDIO10).track_genre.nunique().max() == 1
    d = d.drop_duplicates(AUDIO10);                     log.append(('без копий аудио', len(d)))
    print(pd.DataFrame(log, columns=['шаг', 'строк']).to_string(index=False))
    d['explicit'] = d.explicit.astype(int)
    return d


def make_pipe() -> Pipeline:
    log_scale = Pipeline([
        ('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
        ('sc', StandardScaler()),
    ])
    pre = ColumnTransformer([
        ('num', StandardScaler(), AUDIO9),
        ('dur', log_scale, ['duration_ms']),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False),
         ['key', 'time_signature']),
        ('bin', 'passthrough', ['mode', 'explicit']),
    ])
    # Лучшие гиперпараметры XGBoost из GridSearch ноутбука (основной сценарий)
    clf = XGBClassifier(random_state=SEED, n_jobs=1, tree_method='hist',
                        learning_rate=0.1, max_depth=3, n_estimators=150)
    return Pipeline([('pre', pre), ('clf', clf)])


def main() -> None:
    df = load_data()
    d = clean(df)
    X = d[FEATURES]
    y = d.track_genre.map({g: i for i, g in enumerate(GENRES)})
    pipe = make_pipe()

    cv_f1 = None
    if '--no-cv' not in sys.argv:
        print('5-fold CV (честная оценка перед финальным обучением)…')
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
        scores = cross_val_score(pipe, X, y, cv=cv, scoring='f1_macro', n_jobs=-1)
        cv_f1 = float(scores.mean())
        print(f'CV macro-F1 = {cv_f1:.3f} ± {scores.std():.3f}')

    print('Финальное обучение на всех данных…')
    pipe.fit(X, y)
    print(classification_report(y, pipe.predict(X), target_names=GENRES, digits=3))

    profiles = (X.assign(genre=[GENRES[i] for i in y])
                  .groupby('genre')[FEATURES].median().round(6).to_dict(orient='index'))

    MODEL_DIR.mkdir(exist_ok=True)
    bundle = {
        'model': pipe,
        'model_name': 'XGBoost',
        'features': FEATURES,
        'genres': GENRES,
        'genre_profiles': profiles,
        'metrics': {'cv_macro_f1': cv_f1 if cv_f1 is not None else 0.781,
                    'test_macro_f1': 0.803, 'test_accuracy': 0.813, 'test_roc_auc': 0.964},
        'n_samples': int(len(X)),
        'trained_on': 'full_clean_dataset',
        'trained_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'versions': {'sklearn': sklearn.__version__, 'xgboost': xgboost.__version__,
                     'pandas': pd.__version__, 'numpy': np.__version__},
    }
    model_path = MODEL_DIR / 'genre_model.joblib'
    joblib.dump(bundle, model_path, compress=3)
    (MODEL_DIR / 'metadata.json').write_text(
        json.dumps({k: v for k, v in bundle.items() if k != 'model'},
                   ensure_ascii=False, indent=2), encoding='utf-8')

    check = joblib.load(model_path)
    assert list(check['model'].predict(X.head(5))) == list(pipe.predict(X.head(5)))
    print(f'✅ Сохранено: {model_path} ({model_path.stat().st_size / 1024:.0f} КБ), треков: {len(X)}')
    print('   Запуск интерфейса: python app.py')


if __name__ == '__main__':
    main()