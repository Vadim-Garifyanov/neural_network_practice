"""Исключения части 3."""


class ParallelError(Exception):
    """Ошибка при подготовке параллельной обработки."""


class EmptyDatasetError(ParallelError):
    """В каталоге не нашлось изображений для обработки."""
