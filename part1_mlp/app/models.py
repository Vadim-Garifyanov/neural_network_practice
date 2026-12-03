"""Полносвязная нейронная сеть с одним скрытым слоем."""

import numpy as np

from app.exceptions import (
    InvalidActivationError,
    InvalidLayerSizeError,
    MismatchedDataError,
)


def _sigmoid(z):
    """Сигмоида: сжимает любое число в диапазон (0, 1)."""
    return 1.0 / (1.0 + np.exp(-z))


def _sigmoid_derivative(output):
    """Производная сигмоиды, выраженная через её же выход."""
    return output * (1.0 - output)


def _relu(z):
    """ReLU: отрицательные значения обнуляются, положительные не меняются."""
    return np.maximum(0.0, z)


def _relu_derivative(output):
    """Производная ReLU: 1 там, где выход положителен, иначе 0."""
    return (output > 0).astype(float)


class NeuralNetwork:
    """Многослойный перцептрон с одним скрытым слоем."""

    ACTIVATIONS = {
        "sigmoid": (_sigmoid, _sigmoid_derivative),
        "relu": (_relu, _relu_derivative),
    }

    def __init__(self, input_size, hidden_size, output_size,
                 learning_rate=0.5, activation="sigmoid", seed=None):
        """Создаёт сеть и инициализирует веса случайными числами.

        :param input_size: число входов
        :param hidden_size: число нейронов скрытого слоя
        :param output_size: число выходов
        :param learning_rate: скорость обучения
        :param activation: имя функции активации, ключ из ACTIVATIONS
        :param seed: зерно генератора случайных чисел
        """
        if activation not in self.ACTIVATIONS:
            raise InvalidActivationError(
                f"неизвестная активация {activation!r}, "
                f"доступны: {', '.join(self.ACTIVATIONS)}"
            )

        for name, value in (
            ("input_size", input_size),
            ("hidden_size", hidden_size),
            ("output_size", output_size),
        ):
            if not isinstance(value, int) or value <= 0:
                raise InvalidLayerSizeError(
                    f"{name} должен быть > 0 и целым, получено {value!r}"
                )

        self.learning_rate = learning_rate
        self.activation_name = activation
        self._activate, self._derivative = self.ACTIVATIONS[activation]

        self._rng = np.random.default_rng(seed)
        self.W1 = self._rng.normal(0.0, 1.0, (input_size, hidden_size))
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = self._rng.normal(0.0, 1.0, (hidden_size, output_size))
        self.b2 = np.zeros((1, output_size))

    def forward(self, X):
        """Прямой проход: считает выход сети для матрицы входов X."""
        self.hidden = self._activate(X @ self.W1 + self.b1)
        self.output = self._activate(self.hidden @ self.W2 + self.b2)
        return self.output

    def _backward(self, X, y):
        """Обратный проход: считает градиенты и сдвигает веса."""
        error = self.output - y
        delta_output = error * self._derivative(self.output)
        delta_hidden = (
            (delta_output @ self.W2.T) * self._derivative(self.hidden)
        )

        self.W2 -= self.learning_rate * (self.hidden.T @ delta_output)
        self.b2 -= self.learning_rate * np.sum(
            delta_output, axis=0, keepdims=True
        )
        self.W1 -= self.learning_rate * (X.T @ delta_hidden)
        self.b1 -= self.learning_rate * np.sum(
            delta_hidden, axis=0, keepdims=True
        )

    def train(self, X, y, epochs=10000, batch_size=None):
        """Обучает сеть и возвращает историю средней ошибки по эпохам.

        :param X: матрица входов, форма (число примеров, число признаков)
        :param y: правильные ответы, форма (число примеров, число выходов)
        :param epochs: число эпох
        :param batch_size: размер батча; None — весь набор за один шаг
        :return: список средних ошибок, по одному числу на эпоху
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim != 2 or X.shape[1] != self.W1.shape[0]:
            raise MismatchedDataError(
                f"на входе ожидалось {self.W1.shape[0]} признаков, "
                f"получена матрица формы {X.shape}"
            )
        if len(X) != len(y):
            raise MismatchedDataError(
                f"число примеров в X ({len(X)}) и y ({len(y)}) не совпадает"
            )
        if y.ndim != 2 or y.shape[1] != self.W2.shape[1]:
            raise MismatchedDataError(
                f"на выходе ожидалось {self.W2.shape[1]} значений, "
                f"получена матрица формы {y.shape}"
            )

        if not batch_size or batch_size <= 0:
            batch_size = len(X)

        history = []
        for _ in range(epochs):
            order = self._rng.permutation(len(X))
            epoch_losses = []
            for start in range(0, len(X), batch_size):
                indices = order[start:start + batch_size]
                output = self.forward(X[indices])
                epoch_losses.append(float(np.mean((output - y[indices]) ** 2)))
                self._backward(X[indices], y[indices])
            history.append(sum(epoch_losses) / len(epoch_losses))
        return history

    def predict(self, X):
        """Возвращает предсказания сети для матрицы входов X."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.W1.shape[0]:
            raise MismatchedDataError(
                f"на входе ожидалось {self.W1.shape[0]} признаков, "
                f"получена матрица формы {X.shape}"
            )
        return self.forward(X)


if __name__ == "__main__":
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])

    for name, lr in (("sigmoid", 0.5), ("relu", 0.05)):
        net = NeuralNetwork(2, 2, 1, learning_rate=lr, activation=name, seed=1)
        history = net.train(X, y, epochs=10000)
        print(f"{name:8s} ошибка: {history[0]:.6f} -> {history[-1]:.6f}")
        print(f"         выход: {np.round(net.predict(X), 4).ravel()}")
