"""Преобразования изображений для аугментации набора данных.

Все функции работают с массивами float32 в диапазоне 0..1 и возвращают
новый массив, не изменяя исходный.
"""

import numpy as np

DEFAULT_NOISE_SCALE = 0.05


def random_rotate(image, rng):
    """Поворачивает изображение на случайный угол, кратный 90 градусам.

    :param image: массив изображения
    :param rng: генератор случайных чисел NumPy
    :return: повёрнутый массив
    """
    turns = int(rng.integers(1, 4))
    return np.ascontiguousarray(np.rot90(image, k=turns))


def random_flip(image, rng):
    """Отражает изображение по горизонтали или по вертикали.

    :param image: массив изображения
    :param rng: генератор случайных чисел NumPy
    :return: отражённый массив
    """
    if rng.random() < 0.5:
        return np.ascontiguousarray(np.fliplr(image))
    return np.ascontiguousarray(np.flipud(image))


def add_noise(image, rng, scale=DEFAULT_NOISE_SCALE):
    """Добавляет гауссов шум и обрезает значения по границам 0..1.

    :param image: массив изображения
    :param rng: генератор случайных чисел NumPy
    :param scale: разброс шума
    :return: зашумлённый массив
    """
    noise = rng.normal(0.0, scale, image.shape)
    return np.clip(image + noise, 0.0, 1.0).astype(np.float32)


def augment_image(image, seed=None, noise_scale=DEFAULT_NOISE_SCALE):
    """Применяет случайные поворот, отражение и шум к одному изображению.

    Каждое преобразование применяется с вероятностью 0.5, поэтому часть
    изображений остаётся почти без изменений. Зерно задаётся явно, чтобы
    результат одного и того же файла был воспроизводим.

    :param image: массив изображения
    :param seed: зерно генератора случайных чисел
    :param noise_scale: разброс шума
    :return: новый массив с тем же типом и формой
    """
    rng = np.random.default_rng(seed)
    result = np.array(image, dtype=np.float32, copy=True)

    if rng.random() < 0.5:
        result = random_rotate(result, rng)
    if rng.random() < 0.5:
        result = random_flip(result, rng)
    if rng.random() < 0.5:
        result = add_noise(result, rng, noise_scale)

    return result.astype(np.float32)
