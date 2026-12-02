# Основы нейронных сетей — практическое задание

Работа состоит из трёх независимых частей, каждая со своей папкой, точкой входа и README.

| Часть | Папка | Что делает |
|-------|-------|------------|
| 1 | `part1_mlp/` | Полносвязная нейросеть на NumPy: forward/backward, обучение, сохранение весов, консольное меню |
| 2 | `part2_prepare/` | CLI-утилита подготовки данных: `prepare` собирает каталог в `.npy`, `doctor` проверяет окружение |
| 3 | `part3_parallel/` | Многопоточное чтение и многопроцессорная аугментация, сравнение с последовательной версией |

Автор: Гарифьянов Вадим Алексеевич, 09.03.03 Прикладная информатика.

## Требования

- Python 3.10 или новее
- Linux / macOS / Windows

## Установка

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

## Структура репозитория

```
neural_network_practice/
├── part1_mlp/
│   └── app/          main.py, models.py, manager.py, exceptions.py, utils.py
├── part2_prepare/
│   └── app/          cli.py, config.py, scanner.py, logging_config.py
├── part3_parallel/
│   └── app/          producer_consumer.py, augment.py, performance.py
├── data/
│   ├── input/        исходные данные (CSV, изображения)
│   └── output/       результаты обработки (в git не попадают)
├── logs/
├── requirements.txt
├── .env.example
└── .gitignore
```

## Запуск

Каждая часть запускается из своей папки:

```bash
cd part1_mlp && python -m app.main
cd part2_prepare && python -m app.cli doctor
cd part3_parallel && python -m app.producer_consumer
```

Подробности — в README соответствующей части.
