# Квантование и предсказание следующего токена

Эксперимент сравнивает FP32, LLM.int8 и NF4 для SmolLM2-360M на validation WikiText-2 Raw. Точные редакции, параметры квантования и порядок строк сохраняются в каталоге прогона. Команды выполняются из корня проекта в Linux x86-64 с uv и Python 3.11.

## Установка после клонирования

Нужны uv, Python 3.11 и для GPU-профиля драйвер NVIDIA с поддержкой CUDA 12.8. Для первой подготовки и загрузки моделей нужен доступ к Hugging Face.

```sh
git clone https://github.com/thirtysixpw/next-token-quantization
cd next-token-quantization
uv sync --locked --extra gpu
```

Профиль gpu фиксирует PyTorch 2.8.0+cu128 и требует карту, поддерживающую LLM.int8. Для разработки и запуска тестов установите CPU-профиль:

```sh
uv sync --locked --extra cpu
CUDA_VISIBLE_DEVICES="" uv run --locked --extra cpu python -m pytest -q
```

Тесты используют короткие синтетические статьи, CPU-тензоры и временные файлы. Веса и корпус им не требуются.

## Запуск

Пробный запуск на четырёх статьях:

```sh
./run.sh prepare --run-dir runs/pilot --max-docs 4 --max-tokens 65
./run.sh infer --run-dir runs/pilot
./run.sh export --run-dir runs/pilot
./run.sh validate --run-dir runs/pilot
```

После успешной проверки выполните полный прогон в отдельном каталоге:

```sh
./run.sh prepare --run-dir runs/full
df -h .
./run.sh infer --run-dir runs/full
./run.sh export --run-dir runs/full
./run.sh validate --run-dir runs/full
```

Полный индекс использует первые 1025 токенов каждой пригодной статьи. После подготовки команда показывает объём трёх массивов fp32. Дополнительно нужно место для CSV, кеша модели и временных файлов экспорта. В run.json поля N, V и splits описывают фактическую выборку.

Модель и токенизатор поставляются из [HuggingFaceTB/SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/tree/3ce05f63c246c44616da500b47b01f082f4d3bcc) по лицензии Apache-2.0. Validation-файл корпуса [Salesforce/WikiText-2 Raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/00aa25585682d4957f9e86edc73f59be7419af99) содержит статьи англоязычной Википедии и распространяется на условиях [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).

## Восстановление и передача

При прерывании infer повторите ту же команду в том же каталоге. Готовые совместимые режимы читаются повторно, незавершённый режим пересчитывается целиком. При нехватке видеопамяти или диска подготовьте новый каталог с меньшим общим `--max-tokens` и заново выполните все три режима. При ошибке SHA-256 индекса восстановите исходные файлы или подготовьте новый каталог.

Для пересчёта таблиц повторите export и validate. На машине без GPU эти шаги доступны через CPU-профиль. По умолчанию обрабатываются 16 строк логитов одновременно, размер порции меняется флагом `export --batch`. Для воспроизведения сохраните каталог, версию кода и uv.lock.

Передайте run.json, documents.csv, token_ids.jsonl, positions.csv, metrics.csv, h1_margin.csv, h2_search.csv, h2_summary.csv и h3_summary.csv. Массивы logits_base.npy, logits_q8.npy, logits_q4.npy нужны для нового экспорта. Пустое числовое поле означает неопределённое значение или неприменимость расчёта к строке. Причина незавершённого подбора указана в h2_summary.csv и, при ошибке оптимизатора, в warnings внутри run.json.
