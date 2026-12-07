"""Конфигурация утилиты подготовки данных.

Значения берутся по приоритету: аргументы командной строки, затем
переменные окружения, затем значения по умолчанию из этого модуля.
"""

import os
from pathlib import Path

DEFAULT_DATA_DIR = "./data/input"
DEFAULT_OUTPUT_DIR = "./data/output"
DEFAULT_LOG_LEVEL = "INFO"
DEFAULT_IMAGE_SIZE = 64

LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


def load_dotenv_file(path=".env"):
    """Загружает переменные из .env, если файл есть и стоит python-dotenv.

    :param path: путь к файлу с переменными окружения
    :return: True, если файл был прочитан
    """
    try:
        from dotenv import load_dotenv
    except ImportError:
        return False

    target = Path(path)
    if not target.exists():
        return False

    load_dotenv(target)
    return True


def get_data_dir():
    """Возвращает каталог с исходными данными: DATA_DIR или умолчание."""
    return Path(os.getenv("DATA_DIR", DEFAULT_DATA_DIR))


def get_output_dir():
    """Возвращает каталог для результатов: OUTPUT_DIR или умолчание."""
    return Path(os.getenv("OUTPUT_DIR", DEFAULT_OUTPUT_DIR))


def get_log_level():
    """Возвращает уровень логирования из LOG_LEVEL, если он корректен."""
    value = os.getenv("LOG_LEVEL", DEFAULT_LOG_LEVEL).strip().upper()
    return value if value in LOG_LEVELS else DEFAULT_LOG_LEVEL
