# 🎧 GenreLab — классификация жанра трека Spotify по аудиопризнакам

![Python](https://img.shields.io/badge/python-3.10%2B-1DB954)
![XGBoost](https://img.shields.io/badge/model-XGBoost-00D1FF)
![scikit-learn](https://img.shields.io/badge/pipeline-scikit--learn-FF7A2F)
![Flask](https://img.shields.io/badge/UI-Flask%20%2B%20vanilla%20JS-FF4D9D)

По 14 характеристикам звучания (танцевальность, энергия, акустичность, громкость, темп…) модель определяет жанр трека: **classical · edm · hip-hop · jazz · metal**. Применение — автоматическая разметка каталога для плейлистов и рекомендаций.

В репозитории: исследовательский ноутбук, финальная модель, обученная на **всём очищенном датасете**, и веб-интерфейс с живым предсказанием, радаром аудиопрофиля и пакетной разметкой CSV.

## Результаты

Данные: [Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) — 114 000 строк, 114 жанров. После чистки (битые строки, речь, мультижанровые треки, дубликаты `track_id` и копий аудио) осталось **3 596 уникальных записей** пяти жанров.

Основной сценарий (10 аудио + key / time_signature / mode / explicit), 5-fold CV на train:

| Модель | CV macro-F1 | Test macro-F1 | Test accuracy | Test ROC-AUC |
|---|---|---|---|---|
| **XGBoost** ✅ | **0.781** | 0.803 | 0.813 | 0.964 |
| Random Forest | 0.777 | 0.812 | 0.822 | 0.964 |
| SVM RBF | 0.762 | 0.806 | 0.811 | 0.945 |
| Logistic Regression | 0.735 | 0.759 | 0.766 | 0.947 |
| Baseline (most_frequent) | — | 0.077 | 0.240 | — |

Финальная модель выбирается **по CV** (XGBoost) и переобучается на всех данных. Главные путаницы: `edm ↔ hip-hop` и `jazz ↔ classical` — жанры близки по звучанию. Важнейшие признаки: `acousticness`, `danceability`, `energy`, `duration_ms`.

## Структура

```
├── spotify_genre_project.ipynb   # EDA, чистка, 4 модели × сценарии, анализ ошибок
│                                 # + финальная ячейка: обучение на всех данных и сохранение
├── train_model.py                # то же обучение одним скриптом (без ноутбука)
├── app.py                        # Flask-сервер: UI + JSON API
├── static/index.html             # интерфейс (без сборки, один файл)
├── model/                        # genre_model.joblib + metadata.json (после обучения)
├── requirements.txt
└── .gitignore
```

## 🚀 Быстрый старт

```bash
# 1. окружение
git clone https://github.com/<username>/spotify-genre-classifier.git
cd spotify-genre-classifier
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. запустить интерфейс
python app.py                    # откроется http://127.0.0.1:8000
```

Порт меняется переменной `PORT`, автооткрытие браузера отключается `NO_BROWSER=1`.

### Ноутбук

```bash
jupyter notebook spotify_genre_project.ipynb
```

Выполните ячейки по порядку; **последняя ячейка (раздел 8)** обучает лучшую модель на всём очищенном датасете и сохраняет `model/genre_model.joblib` + `model/metadata.json` — тот же бандл, что использует интерфейс.

## 🖥 Интерфейс

- **Один трек** — 14 живых контролов (слайдеры + точные числовые поля, тональность, размер такта, лад, explicit). Предсказание обновляется сразу при изменении; вероятности всех 5 жанров, уверенность, «также похоже на…».
- **Пресеты** — типичные профили жанров (медианы обучающих данных), «🎲 Случайный», «↺ Сброс» к медианам датасета.
- **Радар аудиопрофиля** — ваш трек против медианного профиля предсказанного жанра.
- **История** — последние 10 предсказаний, клик восстанавливает профиль; экспорт/копирование JSON текущего состояния.
- **CSV-каталог** — загрузка до 5000 строк, шаблон CSV, таблица результатов и выгрузка размеченного файла (`predicted_genre`, `confidence`, вероятности по жанрам).
- Статус модели, метаданные и F1 по жанрам — по клику на чип в шапке.

## API

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"features":{"danceability":0.73,"energy":0.70,"loudness":-5.9,
       "speechiness":0.09,"acousticness":0.16,"instrumentalness":0.0,
       "liveness":0.13,"valence":0.54,"tempo":112.5,"duration_ms":205015,
       "key":1,"time_signature":4,"mode":1,"explicit":1}}'
```

| Метод | Путь | Назначение |
|---|---|---|
| GET | `/api/meta` | жанры, диапазоны признаков, профили, метрики модели |
| POST | `/api/predict` | предсказание по одному треку (JSON) |
| POST | `/api/predict_csv` | пакетная разметка (multipart, поле `file`) |


## Ограничения

5 жанров из 114; метки взяты из плейлистов Spotify (часть разметки спорная); один трек — один жанр. Направления развития: multi-label, больше жанров, top-2 выдача.

## Стек

pandas · scikit-learn (Pipeline + ColumnTransformer) · XGBoost · joblib · Flask · vanilla JS/Canvas