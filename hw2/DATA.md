# Данные

**Студент:** Шарипов Артем

**Датасет:** Zen (Яндекс Дзен), оценки пользователей статьям и тексты статей.

- архив: <https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0> (для `wget` замените `dl=0` на `dl=1`);
- размер 762 860 607 байт, SHA-256 `fccb1606c88648bfb991a92d15f94fa0fd789ccb0e1f74111f14915c28dcfeb3`.

Внутри архива папка `zen_dataset/`:

| файл | содержимое |
|---|---|
| `user_ratings.gz` | CSV `,userId,trainRatings,testRatings`; рейтинги — словари `{'<itemId>': 0/1, ...}` |
| `item_meta.gz` | CSV `,itemId,title,content` — заголовок и текст статьи (русский язык) |
| `item_counts.csv` | счётчики по статьям; **не используется**: посчитаны по train и test вместе |

**Объём:** 75 910 пользователей, 104 503 статьи (у каждой не меньше 50 оценок), 42 185 503 оценки в train
(13.7% лайков) и 9 324 073 в test (12.4% лайков). Оценка 1 — лайк, 0 — статья показана без лайка.

## Подготовка

Из папки `hw2/`:

```bash
mkdir -p data/raw
wget -O data/raw/zen_dataset.tar.gz "https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1"
sha256sum data/raw/zen_dataset.tar.gz   # fccb1606...dcfeb3
tar -xzf data/raw/zen_dataset.tar.gz -C data/raw
python -m scripts.prepare_data --raw data/raw/zen_dataset --out data/processed
python -m scripts.compute_text          # необязательно: TF-IDF и e5-эмбеддинги в data/cache (иначе их посчитает ноутбук)
```

`prepare_data` разбирает словари оценок и сохраняет `data/processed/items.parquet` (индекс статьи, исходный
`itemId`, заголовок, текст), `interactions.parquet` (пользователь, статья, оценка, признак test, позиция в
словаре) и `user_ids.npy`. Временных меток в данных нет; почему разбиение train сделано случайным
воспроизводимым хешем, а не по порядку словаря, показано в части 1 ноутбука.

Пути задаются в `utils/config.py` (`PathsConfig`). Чтобы держать данные в RAM-диске, достаточно сделать
`data` символьной ссылкой, например на `/dev/shm/...`.

**Ресурсы** (измерено на сохранённом прогоне, A100 40 GB, общий сервер):
* диск — около 4,5 ГБ: архив 0,76 ГБ, распакованные файлы 0,73 ГБ, parquet 0,55 ГБ, кэш 1,4 ГБ, модель
  `intfloat/multilingual-e5-base` в кэше Hugging Face 1,1 ГБ (скачивается при первом расчёте эмбеддингов);
* память — пик 19 ГБ RAM; на GPU до 5 ГБ под тензоры torch, XGBoost и кэш CUDA берут память сверх этого
  (прогоны шли на A100 40 ГБ);
* время — от получаса до часа на ноутбук (зависит от загрузки сервера) и ещё около 20–25 минут на первый расчёт
  текстовых признаков.

Данные, кэши и веса моделей в репозиторий не загружаются (см. `.gitignore`).
