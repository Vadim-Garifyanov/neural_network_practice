"""Консольное меню для работы с нейронной сетью."""

import numpy as np

from app import utils
from app.exceptions import NeuralNetworkError
from app.manager import DatasetManager
from app.models import NeuralNetwork

MENU = """
1. Создать сеть
2. Загрузить данные из CSV
3. Обучить сеть
4. Сделать предсказание
5. Сохранить веса
6. Загрузить веса
7. Показать график ошибки
0. Выход
"""


def _ask(prompt):
    """Читает строку; при конце ввода поднимает исключение для выхода."""
    return input(prompt).strip()


def _ask_int(prompt, default=None):
    """Читает целое число, повторяя запрос при ошибке."""
    while True:
        raw = _ask(prompt)
        if not raw and default is not None:
            return default
        try:
            return int(raw)
        except ValueError:
            print("  Нужно целое число, попробуйте ещё раз.")


def _ask_float(prompt, default=None):
    """Читает дробное число, повторяя запрос при ошибке."""
    while True:
        raw = _ask(prompt).replace(",", ".")
        if not raw and default is not None:
            return default
        try:
            return float(raw)
        except ValueError:
            print("  Нужно число, попробуйте ещё раз.")


def _need_network(network):
    """Проверяет, что сеть уже создана."""
    if network is None:
        raise NeuralNetworkError("сначала создайте сеть — пункт 1")


def _need_dataset(dataset):
    """Проверяет, что данные уже загружены."""
    if dataset is None:
        raise NeuralNetworkError("сначала загрузите данные — пункт 2")


def cmd_create_network():
    """Пункт 1: создаёт сеть по размерам, введённым пользователем."""
    print("  Размеры слоёв:")
    input_size = _ask_int("    входов: ")
    hidden_size = _ask_int("    нейронов скрытого слоя: ")
    output_size = _ask_int("    выходов: ")
    learning_rate = _ask_float("    скорость обучения [0.5]: ", default=0.5)
    activation = _ask("    активация sigmoid/relu [sigmoid]: ") or "sigmoid"

    network = NeuralNetwork(
        input_size=input_size,
        hidden_size=hidden_size,
        output_size=output_size,
        learning_rate=learning_rate,
        activation=activation,
    )
    print(f"  Сеть создана: {input_size}-{hidden_size}-{output_size}, "
          f"активация {activation}")
    return network


def cmd_load_data():
    """Пункт 2: загружает CSV и готовит менеджер данных."""
    path = _ask("  Путь к CSV: ")
    test_ratio = _ask_float("  Доля теста [0.2]: ", default=0.2)
    prompt = "  Нормализация minmax/standard [minmax]: "
    normalization = _ask(prompt) or "minmax"

    manager = DatasetManager(
        test_ratio=test_ratio,
        normalization=normalization,
        seed=1,
    )
    features, target = manager.load(path)
    print(f"  Загружено строк: {len(features)}")
    print(f"  Признаки: {', '.join(manager.feature_names)}")
    print(f"  Цель: {manager.target_name}")
    return manager


def cmd_train(network, dataset):
    """Пункт 3: обучает сеть и печатает динамику ошибки."""
    _need_network(network)
    _need_dataset(dataset)

    learning_rate = _ask_float("  Скорость обучения [0.5]: ", default=0.5)
    epochs = _ask_int("  Число эпох [1000]: ", default=1000)
    batch_size = _ask_int("  Размер батча [0 — весь набор]: ", default=0)

    network.learning_rate = learning_rate
    X_train, X_test, y_train, y_test = dataset.split()

    history = network.train(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size or None,
    )

    step = max(1, epochs // 10)
    for epoch in range(0, epochs, step):
        print(f"  эпоха {epoch:5d}   ошибка {history[epoch]:.6f}")
    print(f"  итоговая ошибка: {history[-1]:.6f}")

    predictions = network.predict(X_test)
    print("  проверка на тестовой выборке:")
    for expected, actual in zip(y_test, predictions):
        expected_text = np.round(expected, 3)
        actual_text = np.round(actual, 3)
        print(f"    ожидалось {expected_text}  получено {actual_text}")

    return history


def cmd_predict(network, dataset):
    """Пункт 4: предсказание для примера, введённого вручную или из файла."""
    _need_network(network)

    mode = _ask("  Ввести вручную (1) или взять из файла (2)? ")
    if mode == "2":
        path = _ask("    путь к CSV: ")
        data = np.loadtxt(path, delimiter=",", skiprows=1)
        raw_features = np.atleast_2d(data)
    else:
        count = network.W1.shape[0]
        prompt = f"    введите значения признаков ({count} шт.): "
        raw = _ask(prompt)
        try:
            values = [float(item.replace(",", ".")) for item in raw.split()]
        except ValueError as error:
            message = f"не удалось разобрать числа: {error}"
            raise NeuralNetworkError(message) from error
        raw_features = np.array([values], dtype=float)

    if raw_features.shape[1] != network.W1.shape[0]:
        expected = network.W1.shape[0]
        actual = raw_features.shape[1]
        raise NeuralNetworkError(
            f"нужно {expected} признаков, введено {actual}"
        )

    if dataset is not None:
        features = dataset.transform(raw_features)
    else:
        features = raw_features
        print("  Внимание: данные не загружены,")
        print("  признаки подаются без нормализации.")

    results = network.predict(features)
    for row, result in zip(raw_features, results):
        print(f"    вход {np.round(row, 3)} -> выход {np.round(result, 4)}")


def cmd_save_weights(network):
    """Пункт 5: сохраняет веса в файл."""
    _need_network(network)
    path = _ask("  Файл [weights.json]: ") or "weights.json"
    saved = utils.save_weights(network, path)
    print(f"  Веса сохранены: {saved}")


def cmd_load_weights(network):
    """Пункт 6: загружает веса из файла."""
    _need_network(network)
    path = _ask("  Файл с весами: ")
    utils.load_weights(network, path)
    print("  Веса загружены")


def cmd_plot(history):
    """Пункт 7: строит график ошибки, если установлен matplotlib."""
    if not history:
        raise NeuralNetworkError("история пуста — сначала обучите сеть")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib не установлен.")
        print("  Установите зависимости: pip install -r requirements.txt")
        return

    path = _ask("  Файл для графика [error_plot.png]: ") or "error_plot.png"
    plt.figure(figsize=(8, 4))
    plt.plot(history)
    plt.xlabel("эпоха")
    plt.ylabel("ошибка")
    plt.title("История ошибки сети")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"  График сохранён: {path}")


def main():
    """Запускает цикл меню."""
    network = None
    dataset = None
    history = []

    while True:
        print(MENU)
        try:
            choice = _ask("Выберите пункт: ")
        except (EOFError, KeyboardInterrupt):
            print("\nВыход.")
            return

        try:
            if choice == "0":
                print("Выход.")
                return
            if choice == "1":
                network = cmd_create_network()
            elif choice == "2":
                dataset = cmd_load_data()
            elif choice == "3":
                history = cmd_train(network, dataset)
            elif choice == "4":
                cmd_predict(network, dataset)
            elif choice == "5":
                cmd_save_weights(network)
            elif choice == "6":
                cmd_load_weights(network)
            elif choice == "7":
                cmd_plot(history)
            else:
                print("  Такого пункта нет, введите число от 0 до 7.")
        except NeuralNetworkError as error:
            print(f"  Ошибка: {error}")
        except (EOFError, KeyboardInterrupt):
            print("\nВыход.")
            return


if __name__ == "__main__":
    main()
