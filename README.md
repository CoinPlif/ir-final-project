# Поиск и ранжирование VK MARCO

**Kaggle:** `coinlord`. Итоговое решение — **`solution.py`: two-tower multilingual-e5-small + LambdaRank@10**.

- **Two-tower — Kaggle Public: 0.66180.**
- **CatBoost — Kaggle Public: 0.59865.**
- **Прирост на Public: +0.06315 nDCG@10 (+10.55%).**
- **Оборудование: сервер с NVIDIA H100.** Нейросеть обучалась на GPU; CatBoost использовал CPU.
- Лучший локальный nDCG@10 нейросети: **0.670225, эпоха 2**.

## Эксперименты

Одинаковая локальная валидация: 2 909 запросов, train — 11 634, seed=42, nDCG@10 с gain `2^label−1`. Источник: [experiments.csv](experiments.csv). Публичные результаты Kaggle сообщены автором и сохранены отдельно в [public_results.json](reports/logs/public_results.json); private score не указан.

| Метод | Подготовка / признаки | Локальный nDCG@10 | Kaggle Public | Время |
|---|---|---:|---:|---|
| BM25 | Лемматизация, статистики корпуса, title+body | 0.588682 | — | >3 ч, нижняя граница |
| BM25F | То же, раздельные поля с весами 2:1 | 0.591129 | — | >3 ч, нижняя граница |
| CatBoost / YetiRank | 16 текстовых признаков, включая BM25/BM25F | 0.602612 | 0.59865 | 3 ч 17 мин, весь совместный CPU-запуск |
| Two-tower / LambdaRank | Исходный текст, E5, query 64 / document 256 токенов | **0.670225** | **0.66180** | 2 ч 22 мин на H100, с готовым кэшем |

Дополнительно: E5 до обучения дал **0.638316** (эпоха 0 в серверном логе). На эпохе 3 качество снизилось до 0.668267; выбран checkpoint эпохи 2. Прирост к CatBoost — **0.067613 локально** и **0.06315 на Kaggle Public** (около 10.55% относительно CatBoost). Публичный бейзлайн задания 0.592 превышен обоими методами. Времена CPU с подготовкой с нуля и GPU с готовым кэшем напрямую несопоставимы.

## Запуск итогового решения

Команды выполняются **из `final_project`**, Python 3.11. Пять файлов соревнования положите в `data/`: `vkmarco-docs.tsv`, `vkmarco-doctrain-queries.tsv`, `vkmarco-doctrain-qrels.tsv`, `vkmarco-doceval-queries.tsv`, `objects.csv`. Источник — [соревнование Kaggle](https://www.kaggle.com/t/cc1cd78712d742e6873be32536efa54e).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```


Генерация сабмита сохранённой моделью:

```bash
python solution.py data --device cuda --amp --output_dir RecSys-TwoTower/runs/two_tower_e5_small --cache_dir RecSys-TwoTower/data/two_tower_cache --submission_file submission_reproduced.csv
```

Используются 3 эпохи, lr=1e-5, все кандидаты одного запроса, накопление по 8 запросам, document batch=8, gradient checkpointing. `|ΔnDCG@10|` взвешивает попарный logistic loss. Лучший checkpoint выбирается по валидации; переобучения на полном train нет. Повторное обучение на другой GPU может дать немного другой результат..

## Ресурсы и отчёт

Замер сервера с **NVIDIA H100**: обучение + валидация + сохранение **8 482.75 с**, сабмит **56.52 с**, загрузка готового кэша **5.33 с**. Это не время первой токенизации. Нейросеть обучалась на GPU; CatBoost в `solution_old.py` использует `task_type=CPU`, поэтому наличие H100 на сервере не означает GPU-обучение CatBoost. Пиковые RAM/VRAM и точное минимальное требование не измерены. При нехватке VRAM уменьшите `--doc_batch_size` до 2. На диске: корпус 16.76 ГБ, token cache около 506 МиБ, checkpoint около 914 МиБ; дополнительно нужны место для загрузки исходных весов и временных файлов.

