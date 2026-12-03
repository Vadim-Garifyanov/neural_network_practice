"""Собственные исключения проекта.

Все они наследуются от NeuralNetworkError, поэтому в меню достаточно
перехватывать один базовый класс и печатать понятное сообщение.
"""


class NeuralNetworkError(Exception):
    """Базовое исключение для всех ошибок проекта."""


class InvalidLayerSizeError(NeuralNetworkError):
    """Размер слоя задан неверно: ноль, отрицательное число или не число."""


class MismatchedDataError(NeuralNetworkError):
    """Размерности данных не совпадают с размерами слоёв сети."""


class InvalidActivationError(NeuralNetworkError):
    """Запрошена неизвестная функция активации."""


class InvalidNormalizationError(NeuralNetworkError):
    """Запрошен неизвестный способ нормализации."""


class DatasetFileError(NeuralNetworkError):
    """Файл с данными не найден или имеет неверный формат."""


class WeightsFileError(NeuralNetworkError):
    """Файл с весами не найден или повреждён."""
