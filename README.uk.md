# ires-screen

[English version](README.md) · [Метод і результати](docs/method.uk.md) · [Warm-up](warmup/README.uk.md) · [Дані](data/README.uk.md)

**Donbas Solutions · KSE Winter Omics Hackathon 2026 · YP Biotech**

Для кожної пари `guid,sequence` модель прогнозує активність IRES відносно еталона PV
у міотрубках, CD8+ Т-клітинах і гепатоцитах. Три вихідні колонки містять додатні відношення.
Значення 1 означає активність на рівні еталона.

## Швидкий старт

Запускайте команди з кореня репозиторію через Conda. [environment.yml](environment.yml)
встановлює Python 3.13 і сам проєкт. Типове значення [seed](configs/default.yaml) дорівнює 42.

```shell
conda env create -f environment.yml
conda activate ires-screen
python -m pre_commit install
python -m pytest
```

За [інструкцією](data/README.uk.md) задайте `IRES_TRAIN_PATH` до тренувальної таблиці організаторів.
Збережіть заповнений вхідний файл організаторів як `benchmark.csv` або змініть шляхи в командах.
Після кожного кроку перевіряйте, чи він завершився успішно.

```shell
python scripts/check_submission.py --input-only benchmark.csv
python predict.py --input benchmark.csv --output submission_Donbas_Solutions.csv
python scripts/check_submission.py submission_Donbas_Solutions.csv --reference benchmark.csv
```

За першого запуску `predict.py` навчає модель автоматично. Наступні запуски використовують
`models/ires_screen.joblib`. Після зміни даних або параметрів додайте `--retrain`.
Дані, моделі й файли здачі зберігайте локально.

## Локальна перевірка

**36,33/75** за крос-валідацією на п’яти групах кластерів з офіційними порогами.
Результат закритого тесту невідомий. Для калібрування повторно використано мітки оцінювання.
За S3 отримали **0/15**. Різниця фону між експериментальними пулами може знизити якість на нових даних.

[Звіт CV](reports/cv_metrics.json) · [Аналіз даних](docs/eda_findings.uk.md) · [Перевірка CSV](docs/SUBMISSION.md) · [Чекліст здачі](docs/MANUAL.md) · [Слайди для локального перегляду](docs/presentation.uk.html)

Модель використовує лише таблицю організаторів. В окремому звіті Warm-up немає записів IRESite.
Команда очікує підтвердження, що організатори приймуть цей виняток. [MIT](LICENSE) охоплює лише код.
