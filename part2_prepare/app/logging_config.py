"""Настройка логирования для утилиты подготовки данных."""

import logging
import sys


def setup_logging(level="INFO"):
    """Включает логирование в поток ошибок с единым форматом сообщений.

    :param level: имя уровня, например INFO или DEBUG
    :return: корневой логгер
    """
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s  %(levelname)-7s  %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
        force=True,
    )
    return logging.getLogger()
