"""Замер времени и отчёт о сравнении последовательной и параллельной версий."""

import json
import time
from datetime import datetime
from pathlib import Path


class Timer:
    """Контекстный менеджер, который измеряет время выполнения блока кода.

    Пример:
        with Timer() as timer:
            do_work()
        print(timer.elapsed)
    """

    def __init__(self):
        """Создаёт таймер с нулевым значением."""
        self.elapsed = 0.0
        self._started = 0.0

    def __enter__(self):
        """Запоминает момент старта."""
        self._started = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Считает длительность и не подавляет исключения."""
        self.elapsed = time.perf_counter() - self._started
        return False


def build_report(sequential_seconds, parallel_seconds, tasks, workers):
    """Собирает словарь с результатами сравнения двух версий.

    :param sequential_seconds: время последовательной обработки
    :param parallel_seconds: время параллельной обработки
    :param tasks: число обработанных задач
    :param workers: число процессов в пуле
    :return: словарь для записи в JSON
    """
    if parallel_seconds > 0:
        speedup = sequential_seconds / parallel_seconds
    else:
        speedup = 0.0

    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "tasks": tasks,
        "workers": workers,
        "sequential_seconds": round(sequential_seconds, 4),
        "parallel_seconds": round(parallel_seconds, 4),
        "speedup": round(speedup, 2),
    }


def save_report(report, path):
    """Записывает отчёт о производительности в JSON-файл.

    :param report: словарь с результатами
    :param path: путь к файлу отчёта
    :return: путь к созданному файлу
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return target
