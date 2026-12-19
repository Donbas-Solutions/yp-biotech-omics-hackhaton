# Розробка

[English](development.md) · [Зміст документації](README.uk.md) · [Використання](usage.uk.md)

Як налаштувати проєкт, протестувати його, перевірити й змінити.

## Середовище

Проєкт розрахований на Python 3.13 і фіксує версію кожної бібліотеки в [`environment.yml`](../environment.yml).

```shell
conda env create -f environment.yml
conda activate ires-screen
```

Останній запис у файлі встановлює пакет у режимі редагування, тому виконуйте команду з кореня репозиторію. Те саме
працює з micromamba. Без Conda `make setup` створює `.venv` за допомогою uv і встановлює пакет з додатковими
групами залежностей `dev` і `plots`. `pyproject.toml` містить нижні межі залежностей, а `environment.yml` містить
точні версії.

| Бібліотека      | Закріплена версія |
| --------------- | ----------------- |
| numpy           | 2.5.5             |
| pandas          | 3.1.2             |
| scipy           | 1.18.1            |
| scikit-learn    | 1.10.0            |
| joblib          | 1.6.0             |
| ViennaRNA       | 2.8.0             |
| matplotlib      | 3.11.2            |

ViennaRNA є основною залежністю, бо ансамбль обчислює згортання кожної послідовності. Використовуйте те саме
середовище для навчання й для передбачення, бо збережена модель є pickle-файлом (див.
[ансамбль](ensemble.uk.md#операційні-нотатки)).

## Тести

```shell
python -m pytest
python -m pytest tests/test_scoring.py -q
python -m pytest --cov
```

* Набір містить 156 тестів і виконується приблизно чотири хвилини. Більшість часу забирають тести крос-валідації.
* Тести використовують синтетичну таблицю з `tests/conftest.py`, тому працюють без даних організаторів, а CI її
  ніколи не бачить.
* Тести, яким потрібна таблиця організаторів, мають маркер `data` і пропускаються, коли таблиці немає.
* `test_config.py` падає, коли `configs/default.yaml` і значення за замовчуванням у dataclass розходяться.
  Додавайте гіперпараметр в обидва місця.
* `test_repository.py` і `test_cli.py` покривають перевірку репозиторію та командний рядок, зокрема відмову
  перезаписувати вхідні файли.

## Лінтинг і форматування

```shell
make lint      # ruff check and ruff format --check
make format    # apply the fixes
```

Ruff налаштовано в `pyproject.toml`: довжина рядка 100, набори правил `E F W I B UP N SIM C4 RUF NPY`. Імена `X`,
`Y` і `K` дозволені для матриць і ядер. Виключено лише `warmup/archive/build_dataset.py`, збережений знімок з етапу
Warm-up.

## Pre-commit

```shell
python -m pre_commit install
```

Хуки: стандартні перевірки пробілів, YAML, TOML і конфліктів злиття, обмеження 1 MB на додані файли, ruff з `--fix`,
ruff format і перевірка репозиторію.

## Перевірка репозиторію

[`scripts/check_repository.py`](../scripts/check_repository.py) завершується з помилкою, коли відстежуваний шлях
збігається з правилом ігнорування в `.gitignore`, навіть якщо файл додано примусово. Правила охоплюють таблиці й
файли послідовностей організаторів (`*.tsv`, `*.csv`, `*.fasta`, архіви, `data/raw/`), натреновані моделі
(`/models/*`, `*.joblib`, `*.pkl`) і згенеровані результати (`reports/local/`).

```shell
python scripts/check_repository.py            # the index
python scripts/check_repository.py --history  # every commit reachable from HEAD
```

Причини: дані організаторів не можна поширювати без їхнього дозволу, а моделі містять у собі тренувальні
послідовності. CI запускає перевірку з `--history` на повному checkout. Дві таблиці є винятками й мають правила з
`!`: `warmup/composition.csv` і `warmup/feature_stats.csv`, які містять агрегати.

## Безперервна інтеграція

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) запускається при push у `main` і для pull request.

| Завдання     | Кроки                                                          |
| ------------ | -------------------------------------------------------------- |
| `repository` | Повний checkout, потім `scripts/check_repository.py --history` |
| `test`       | Середовище uv з Python 3.13, `make lint`, `pytest --cov`       |

## Домовленості

* Повідомлення коміту складається з одного рядка у формі `type(scope): subject`, наприклад
  `feat(cli): write held-out predictions with evaluate --save-oof`.
* Документація пишеться англійською. Кожна сторінка має українську версію із суфіксом `.uk.md`. Зміна однієї
  сторінки і зміна її версії іншою мовою потрапляють в один коміт.
* Кожне число в документації походить із `reports/cv_ensemble.json` або з команди, наведеної поруч.
* Рисунки малює `scripts/figures.py` у `docs/assets/` у світлому й темному варіантах. Перед малюванням скрипт
  заново обчислює оцінку відкладених передбачень і зупиняється, якщо вони не відтворюють закомічений звіт.
* Дані організаторів, натреновані моделі й файли подання ніколи не комітяться.

## Підготовка файлу подання

1. Навчіть модель у середовищі, у якому виконуватимуться передбачення: `python train.py`.
2. Перевірте вхідний файл: `python scripts/check_submission.py --input-only benchmark.csv`.
3. Зробіть передбачення: `python predict.py --input benchmark.csv --output submission_Donbas_Solutions.csv`.
4. Перевірте результат відносно вхідного файлу: `python scripts/check_submission.py submission_Donbas_Solutions.csv --reference benchmark.csv`.
5. Стовпець `rel_hepa` цього файлу використовується і для [бонусу](bonus.uk.md).

Скопіюйте `models/ires_ensemble.joblib` поруч із репозиторієм на машині, яка запускає бенчмарк. Без нього перший
запуск `predict.py` навчає модель, що займає близько дев'яти хвилин на ноутбуці.
