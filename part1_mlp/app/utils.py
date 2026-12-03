"""Сохранение и загрузка весов обученной сети."""

import json
import tempfile
from pathlib import Path

import numpy as np

from app.exceptions import MismatchedDataError, WeightsFileError


def save_weights(network, path):
    """Сохраняет веса и смещения сети в JSON-файл.

    :param network: обученная сеть NeuralNetwork
    :param path: путь к файлу, куда записать веса
    :return: путь к созданному файлу
    """
    payload = {
        "activation": network.activation_name,
        "learning_rate": network.learning_rate,
        "W1": network.W1.tolist(),
        "b1": network.b1.tolist(),
        "W2": network.W2.tolist(),
        "b2": network.b2.tolist(),
    }

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return target


def load_weights(network, path):
    """Загружает веса из JSON-файла в сеть с подходящими размерами слоёв.

    :param network: сеть, в которую записать веса
    :param path: путь к файлу с весами
    :return: та же сеть с обновлёнными весами
    """
    target = Path(path)
    if not target.exists():
        raise WeightsFileError(f"файл с весами не найден: {target}")

    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
        W1 = np.array(payload["W1"], dtype=float)
        b1 = np.array(payload["b1"], dtype=float)
        W2 = np.array(payload["W2"], dtype=float)
        b2 = np.array(payload["b2"], dtype=float)
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise WeightsFileError(f"файл с весами повреждён: {error}") from error

    if W1.shape != network.W1.shape or W2.shape != network.W2.shape:
        raise MismatchedDataError(
            f"размеры весов в файле {W1.shape}, {W2.shape} не совпадают "
            f"с размерами сети {network.W1.shape}, {network.W2.shape}"
        )

    network.W1, network.b1 = W1, b1
    network.W2, network.b2 = W2, b2
    return network


if __name__ == "__main__":
    from app.models import NeuralNetwork

    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])

    net = NeuralNetwork(2, 2, 1, learning_rate=0.5, seed=1)
    net.train(X, y, epochs=10000)
    before = net.predict(X)

    path = Path(tempfile.gettempdir()) / "xor_weights.json"
    save_weights(net, path)

    restored = NeuralNetwork(2, 2, 1)
    load_weights(restored, path)
    after = restored.predict(X)

    print("до сохранения:  ", np.round(before, 4).ravel())
    print("после загрузки: ", np.round(after, 4).ravel())
    print("совпадает:      ", np.allclose(before, after))
    print("файл с весами:  ", path)
