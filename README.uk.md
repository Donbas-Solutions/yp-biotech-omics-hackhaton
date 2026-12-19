# ires-screen

[English version](README.md) · [Метод і результати](docs/method.uk.md) · [Warm-up](warmup/README.uk.md) · [Дані](data/README.uk.md)

**Donbas Solutions · KSE Winter Omics Hackathon 2026 · YP Biotech**

Для кожної пари `guid,sequence` модель прогнозує активність IRES відносно еталона PV
у міотрубках, CD8+ Т-клітинах і гепатоцитах. Три вихідні колонки містять додатні відношення.
Значення 1 означає активність на рівні еталона.

## Бонус для гепатоцитів

[Інструкція англійською](docs/bonus.md) описує окрему модель, порівняння з основними
моделями та експорт CSV. Після налаштування середовища й шляху до даних запустіть
`python -m ires_screen.bonus train`. Для навчання модель використовує лише мітки `rel_hepa`.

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

`predict.py` і `train.py` використовують **ансамбль**: ядро/пули, змішані 50/50 з деревами на ознаках
складу, мотивів і структури ViennaRNA ([докладніше](docs/ensemble.md)). За першого запуску `predict.py`
навчає його автоматично й зберігає `models/ires_ensemble.joblib`; наступні запуски користуються цим файлом.
Щоб підготувати модель заздалегідь, виконайте `python train.py` (або `make train`). Після зміни даних або
параметрів додайте `--retrain`. Дані, моделі й файли здачі зберігайте локально.

`--model-type base` вибирає лише ядро/пули (`models/ires_screen.joblib`, ViennaRNA не потрібна).
`python -m ires_screen.ensemble {train,predict}` — псевдонім типових команд.
Локальна перевірка нижче й `make cv` стосуються ядра/пулів; цифри ансамблю наведено в
[docs/ensemble.md](docs/ensemble.md).

## Локальна перевірка

Модель і калібратор навчаються без відкладених кластерів у кожній з п’яти груп.
**36,29/75** з офіційними порогами (seed 42; 36,61 для seed 7). Той самий протокол без описів
елементів і голови на активних дає 35,74 і 35,73. Розкид між групами близько 1,5 бала, результат
закритого тесту невідомий. Раніша оцінка **36,33/75** мала спільне калібрування й
інший поділ, тому порівнювати з нею не можна.

[Попередній звіт CV](reports/cv_metrics.json) · [Аналіз даних](docs/eda_findings.uk.md) · [Слайди для локального перегляду](docs/presentation.uk.html)

Модель використовує лише таблицю організаторів. IRESite для Warm-up необов’язковий.
Записів із нього не використовували. Його вплив на оцінку невідомий. [MIT](LICENSE) охоплює лише код.
