"""Обход каталога и чтение файлов данных."""

import logging
import time
from pathlib import Path

import numpy as np
from PIL import Image

from app.exceptions import EmptyDirectoryError, UnsupportedFormatError

log = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff"}
TABLE_EXTENSIONS = {".csv", ".txt"}


def normalize_extensions(extensions):
    """Приводит расширения к виду ".png" и нижнему регистру.

    :param extensions: список расширений из командной строки
    :return: множество расширений с точкой в нижнем регистре
    """
    result = set()
    for item in extensions:
        ext = item.strip().lower()
        if not ext.startswith("."):
            ext = "." + ext
        result.add(ext)
    return result


def find_files(directory, extensions):
    """Рекурсивно находит файлы с указанными расширениями.

    :param directory: каталог, с которого начинается обход
    :param extensions: список расширений, например [".png", ".jpg"]
    :return: отсортированный список путей к файлам
    """
    root = Path(directory)
    if not root.exists():
        raise EmptyDirectoryError(f"каталог не найден: {root}")
    if not root.is_dir():
        raise EmptyDirectoryError(f"это не каталог: {root}")

    wanted = normalize_extensions(extensions)
    files = [
        path
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix.lower() in wanted
    ]
    if not files:
        raise EmptyDirectoryError(
            f"в каталоге {root} нет файлов с расширениями "
            f"{', '.join(sorted(wanted))}"
        )

    log.debug("найдено файлов: %d", len(files))
    return files


def read_image(path, size=64, mode="gray"):
    """Читает изображение и приводит его к массиву float32 в диапазоне 0..1.

    :param path: путь к изображению
    :param size: сторона квадрата, к которому приводится картинка
    :param mode: "gray" — оттенки серого, "rgb" — три канала
    :return: массив формы (size, size) или (size, size, 3)
    """
    target_mode = "L" if mode == "gray" else "RGB"
    try:
        with Image.open(path) as image:
            prepared = image.convert(target_mode).resize((size, size))
            array = np.asarray(prepared, dtype=np.float32) / 255.0
    except OSError as error:
        message = f"не удалось открыть {path}: {error}"
        raise UnsupportedFormatError(message) from error

    log.debug("прочитано изображение %s -> %s", path.name, array.shape)
    return array


def _looks_numeric(row):
    """Проверяет, состоит ли строка только из чисел."""
    for item in row.split(","):
        try:
            float(item)
        except ValueError:
            return False
    return True


def read_table(path):
    """Читает числовую таблицу из CSV, определяя наличие заголовка.

    :param path: путь к CSV-файлу
    :return: двумерный массив float32
    """
    target = Path(path)
    try:
        with target.open(encoding="utf-8") as handle:
            first_line = handle.readline().strip()
        has_header = not _looks_numeric(first_line)

        data = np.genfromtxt(
            target,
            delimiter=",",
            skip_header=1 if has_header else 0,
            dtype=np.float32,
            encoding="utf-8",
        )
    except (OSError, ValueError) as error:
        message = f"не удалось прочитать {path}: {error}"
        raise UnsupportedFormatError(message) from error

    if data.ndim == 1:
        data = data.reshape(1, -1)

    log.debug("прочитана таблица %s -> %s", target.name, data.shape)
    return data


def build_dataset(files, image_size=64, mode="gray"):
    """Читает все файлы и объединяет их в один массив.

    :param files: список путей к файлам
    :param image_size: сторона изображения после приведения
    :param mode: режим изображений, "gray" или "rgb"
    :return: кортеж (массив, время чтения в секундах)
    """
    suffixes = {path.suffix.lower() for path in files}
    is_images = suffixes <= IMAGE_EXTENSIONS
    is_tables = suffixes <= TABLE_EXTENSIONS

    if not is_images and not is_tables:
        raise UnsupportedFormatError(
            "нельзя объединить файлы разных типов в один набор: найдены "
            f"{', '.join(sorted(suffixes))}"
        )

    started = time.perf_counter()

    if is_images:
        arrays = [read_image(path, image_size, mode) for path in files]
        dataset = np.stack(arrays)
    else:
        arrays = [read_table(path) for path in files]
        widths = {array.shape[1] for array in arrays}
        if len(widths) != 1:
            raise UnsupportedFormatError(
                f"таблицы разной ширины: {sorted(widths)}"
            )
        dataset = np.vstack(arrays)

    elapsed = time.perf_counter() - started
    return dataset, elapsed
