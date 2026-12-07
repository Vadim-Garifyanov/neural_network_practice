"""Исключения утилиты подготовки данных."""


class PrepareError(Exception):
    """Базовое исключение для всех ошибок подготовки данных."""


class EmptyDirectoryError(PrepareError):
    """В каталоге не нашлось файлов с нужными расширениями."""


class UnsupportedFormatError(PrepareError):
    """Файлы разных типов нельзя объединить в один набор."""
