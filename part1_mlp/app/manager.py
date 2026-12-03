"""Загрузка и подготовка данных для обучения сети."""

import csv
from pathlib import Path

import numpy as np

from app.exceptions import (
    DatasetFileError,
    InvalidNormalizationError,
    NeuralNetworkError,
)


class DatasetManager:
    """Загружает CSV, нормализует признаки и делит выборку на train/test."""

    NORMALIZATIONS = ("minmax", "standard")

    def __init__(self, test_ratio=0.2, normalization="minmax", seed=None):
        """Настраивает менеджер данных.

        :param test_ratio: доля тестовой выборки, от 0 до 1
        :param normalization: способ нормализации — "minmax" или "standard"
        :param seed: зерно генератора для воспроизводимого перемешивания
        """
        if not 0.0 < test_ratio < 1.0:
            raise NeuralNetworkError(
                f"доля теста должна быть между 0 и 1, получено {test_ratio}"
            )
        if normalization not in self.NORMALIZATIONS:
            raise InvalidNormalizationError(
                f"неизвестная нормализация {normalization!r}, "
                f"доступны: {', '.join(self.NORMALIZATIONS)}"
            )

        self.test_ratio = test_ratio
        self.normalization = normalization
        self._rng = np.random.default_rng(seed)

        self.feature_names = []
        self.target_name = ""
        self.X = None
        self.y = None

        self._low = None
        self._span = None
        self._mean = None
        self._std = None

    def load(self, path):
        """Читает CSV: первая строка — заголовки, последний столбец — цель.

        :param path: путь к CSV-файлу
        :return: матрица признаков X и столбец цели y
        """
        rows = []
        try:
            handle = Path(path).open(newline="", encoding="utf-8")
        except OSError as error:
            message = f"не удалось открыть файл {path}: {error}"
            raise DatasetFileError(message) from error

        with handle:
            reader = csv.reader(handle)
            header = next(reader)
            for line_number, row in enumerate(reader, start=2):
                if not row:
                    continue
                try:
                    rows.append([float(value) for value in row])
                except ValueError as error:
                    raise DatasetFileError(
                        f"строка {line_number}: не число в столбце — {error}"
                    ) from error

        data = np.array(rows, dtype=float)
        self.feature_names = header[:-1]
        self.target_name = header[-1]
        self.X = data[:, :-1]
        self.y = data[:, -1:]
        return self.X, self.y

    def split(self):
        """Делит выборку на train/test и нормализует признаки по train.

        :return: X_train, X_test, y_train, y_test
        """
        if self.X is None or self.y is None:
            raise RuntimeError("сначала загрузите данные методом load()")

        indices = self._rng.permutation(len(self.X))
        test_size = int(round(len(self.X) * self.test_ratio))

        test_idx = indices[:test_size]
        train_idx = indices[test_size:]

        X_train, X_test = self.X[train_idx], self.X[test_idx]
        y_train, y_test = self.y[train_idx], self.y[test_idx]

        X_train, X_test = self._fit_transform(X_train, X_test)
        return X_train, X_test, y_train, y_test

    def _fit_transform(self, X_train, X_test):
        """Считает параметры нормализации по train и применяет к обеим."""
        if self.normalization == "minmax":
            self._low = X_train.min(axis=0)
            high = X_train.max(axis=0)
            self._span = np.where(high - self._low == 0, 1.0, high - self._low)
        else:
            self._mean = X_train.mean(axis=0)
            std = X_train.std(axis=0)
            self._std = np.where(std == 0, 1.0, std)

        return self.transform(X_train), self.transform(X_test)

    def transform(self, X):
        """Нормализует данные теми же параметрами, что посчитаны на train.

        Нужна для предсказаний: сеть обучена на нормализованных значениях,
        поэтому сырые числа перед подачей нужно привести к той же шкале.

        :param X: матрица признаков
        :return: нормализованная матрица той же формы
        """
        if self._low is None and self._mean is None:
            raise NeuralNetworkError("сначала вызовите split()")

        X = np.asarray(X, dtype=float)
        if self.normalization == "minmax":
            return (X - self._low) / self._span
        return (X - self._mean) / self._std


if __name__ == "__main__":
    import tempfile

    csv_path = Path(tempfile.gettempdir()) / "iris_sample.csv"
    csv_path.write_text(
        "sepal_len,sepal_wid,petal_len,petal_wid,species\n"
        "5.1,3.5,1.4,0.2,0\n5.0,3.6,1.4,0.2,0\n5.4,3.9,1.7,0.4,0\n"
        "6.4,3.2,4.5,1.5,1\n6.9,3.1,4.9,1.5,1\n5.9,3.0,4.2,1.5,1\n"
        "6.3,3.3,6.0,2.5,2\n5.8,2.7,5.1,1.9,2\n7.1,3.0,5.9,2.1,2\n"
        "4.9,3.1,1.5,0.1,0\n6.0,2.9,4.5,1.5,1\n6.7,3.1,5.6,2.4,2\n",
        encoding="utf-8",
    )

    manager = DatasetManager(test_ratio=0.25, normalization="minmax", seed=1)
    features, target = manager.load(csv_path)
    print("признаки:", manager.feature_names)
    print("цель:    ", manager.target_name)
    print("форма X: ", features.shape)

    X_train, X_test, y_train, y_test = manager.split()
    print("train:", X_train.shape, " test:", X_test.shape)
    print("диапазон после нормализации: "
          f"{X_train.min():.2f} .. {X_train.max():.2f}")
