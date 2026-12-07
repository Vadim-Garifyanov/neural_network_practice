"""Многопоточное чтение и многопроцессорная аугментация изображений.

Схема работы:
    поток-производитель кладёт пути в queue.Queue;
    несколько потоков-читателей забирают пути и читают файлы;
    пул процессов применяет аугментацию (CPU-bound) и возвращает массивы.

Счётчики защищены threading.Lock, завершение потоков — через sentinel None.
"""

import argparse
import logging
import multiprocessing as mp
import queue
import sys
import threading
from pathlib import Path

import numpy as np
from PIL import Image

from app.augment import augment_image
from app.exceptions import EmptyDatasetError
from app.logging_config import setup_logging
from app.performance import Timer, build_report, save_report

log = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}
SENTINEL = None


def read_image(path, size=64, mode="gray"):
    """Читает изображение и приводит его к массиву float32 в диапазоне 0..1.

    Часть 3 самодостаточна, поэтому функция повторяет логику части 2
    и не зависит от её модулей.

    :param path: путь к изображению
    :param size: сторона квадрата, к которому приводится картинка
    :param mode: "gray" — оттенки серого, "rgb" — три канала
    :return: массив float32
    """
    target_mode = "L" if mode == "gray" else "RGB"
    with Image.open(path) as image:
        prepared = image.convert(target_mode).resize((size, size))
        return np.asarray(prepared, dtype=np.float32) / 255.0


def find_images(directory):
    """Возвращает отсортированный список изображений в каталоге.

    :param directory: каталог для рекурсивного обхода
    :return: список путей
    """
    root = Path(directory)
    if not root.exists():
        raise EmptyDatasetError(f"каталог не найден: {root}")

    files = [
        path
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not files:
        raise EmptyDatasetError(f"в каталоге {root} нет изображений")
    return files


def _augment_many(image, seed, passes, noise_scale):
    """Применяет аугментацию несколько раз подряд (усиленная аугментация).

    Несколько проходов делают работу процесса заметной на фоне передачи
    массива между процессами.

    :param image: массив изображения
    :param seed: базовое зерно
    :param passes: число проходов
    :param noise_scale: разброс шума
    :return: аугментированный массив
    """
    result = image
    for index in range(passes):
        result = augment_image(result, seed + index, noise_scale)
    return result


def _producer(tasks, task_queue):
    """Поток-производитель: складывает задачи в очередь.

    :param tasks: список пар (путь, зерно)
    :param task_queue: очередь, из которой читают потоки-потребители
    """
    for task in tasks:
        task_queue.put(task)
    log.info("производитель: поставлено задач %d", len(tasks))


def _store_result(order, result, results, lock, counter):
    """Callback пула процессов: складывает результат под блокировкой.

    :param order: номер задачи, по нему результаты сортируются в конце
    :param result: аугментированный массив
    :param results: общий список результатов
    :param lock: блокировка для доступа к общим данным
    :param counter: словарь счётчиков
    """
    with lock:
        results.append((order, result))
        counter["done"] += 1


def _reader(task_queue, pool, results, lock, counter, options):
    """Поток-читатель: берёт задачу, читает файл и отдаёт массив в пул.

    :param task_queue: очередь задач
    :param pool: пул процессов для аугментации
    :param results: общий список результатов
    :param lock: блокировка для общих данных
    :param counter: словарь счётчиков
    :param options: разобранные аргументы командной строки
    """
    name = threading.current_thread().name

    while True:
        task = task_queue.get()
        if task is SENTINEL:
            break

        path, seed = task
        try:
            image = read_image(path, options.size, options.mode)
        except OSError as error:
            log.error(
                "%s: не удалось прочитать %s: %s", name, path.name, error
            )
            continue

        with lock:
            counter["read"] += 1

        pool.apply_async(
            _augment_many,
            args=(image, seed, options.passes, options.noise),
            callback=lambda result, order=seed: _store_result(
                order, result, results, lock, counter
            ),
        )

    log.debug("%s завершён", name)


def run_parallel(tasks, options):
    """Обрабатывает задачи потоками чтения и пулом процессов.

    :param tasks: список пар (путь, зерно)
    :param options: разобранные аргументы командной строки
    :return: список аугментированных массивов
    """
    task_queue = queue.Queue(maxsize=options.workers * 4)
    results = []
    lock = threading.Lock()
    counter = {"read": 0, "done": 0}

    pool = mp.Pool(processes=options.workers)
    try:
        readers = [
            threading.Thread(
                target=_reader,
                args=(task_queue, pool, results, lock, counter, options),
                name=f"reader-{index + 1}",
            )
            for index in range(options.workers)
        ]
        for thread in readers:
            thread.start()

        producer = threading.Thread(
            target=_producer,
            args=(tasks, task_queue),
            name="producer",
        )
        producer.start()
        producer.join()

        for _ in readers:
            task_queue.put(SENTINEL)
        for thread in readers:
            thread.join()
    finally:
        # close() дожидается уже поставленных задач, terminate() их выбрасывает
        pool.close()
        pool.join()

    log.info(
        "прочитано файлов: %d, аугментировано: %d",
        counter["read"],
        counter["done"],
    )

    # пул завершает задачи в произвольном порядке — восстанавливаем исходный
    results.sort(key=lambda item: item[0])
    return [array for _, array in results]


def run_sequential(tasks, options):
    """Последовательная версия: читает и аугментирует задачи по одной.

    :param tasks: список пар (путь, зерно)
    :param options: разобранные аргументы командной строки
    :return: список аугментированных массивов
    """
    results = []
    for path, seed in tasks:
        try:
            image = read_image(path, options.size, options.mode)
        except OSError as error:
            log.error("не удалось прочитать %s: %s", path.name, error)
            continue
        results.append(
            _augment_many(image, seed, options.passes, options.noise)
        )
    return results


def build_parser():
    """Собирает парсер аргументов командной строки."""
    parser = argparse.ArgumentParser(
        prog="producer-consumer",
        description="Многопоточное чтение и аугментация в пуле процессов",
    )
    parser.add_argument(
        "--path", required=True, help="каталог с изображениями"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="число потоков-читателей и процессов",
    )
    parser.add_argument(
        "--copies",
        type=int,
        default=1,
        help="сколько раз аугментировать каждый файл",
    )
    parser.add_argument(
        "--size", type=int, default=64, help="сторона изображения"
    )
    parser.add_argument(
        "--passes",
        type=int,
        default=1,
        help="сколько проходов аугментации выполнять подряд",
    )
    parser.add_argument(
        "--mode",
        choices=("gray", "rgb"),
        default="gray",
        help="цветовой режим",
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=0.05,
        help="разброс гауссова шума",
    )
    parser.add_argument(
        "--output",
        default="augmented.npy",
        help="файл с результатом",
    )
    parser.add_argument(
        "--report",
        default="performance_report.json",
        help="файл с отчётом о производительности",
    )
    parser.add_argument(
        "--log-level", default="INFO", help="уровень логирования"
    )
    return parser


def main(argv=None):
    """Запускает обе версии, сравнивает время и сохраняет отчёт.

    :param argv: аргументы командной строки; None — взять из sys.argv
    :return: код возврата программы
    """
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)

    try:
        files = find_images(args.path)
    except EmptyDatasetError as error:
        log.error("%s", error)
        return 1

    tasks = [
        (path, copy_index * len(files) + index)
        for copy_index in range(args.copies)
        for index, path in enumerate(files)
    ]

    log.info(
        "файлов: %d, копий: %d, задач: %d",
        len(files),
        args.copies,
        len(tasks),
    )

    try:
        with Timer() as sequential_timer:
            run_sequential(tasks, args)
        log.info("последовательно: %.3f с", sequential_timer.elapsed)

        with Timer() as parallel_timer:
            parallel = run_parallel(tasks, args)
        log.info("параллельно: %.3f с", parallel_timer.elapsed)
    except KeyboardInterrupt:
        log.error("прервано пользователем")
        return 1

    report = build_report(
        sequential_timer.elapsed,
        parallel_timer.elapsed,
        len(tasks),
        args.workers,
    )
    save_report(report, args.report)

    dataset = np.stack(parallel)
    np.save(args.output, dataset)

    print()
    print("Сравнение версий:")
    print(f"  задач           : {len(tasks)}")
    print(f"  последовательно : {sequential_timer.elapsed:.3f} с")
    print(f"  параллельно     : {parallel_timer.elapsed:.3f} с")
    print(f"  ускорение       : {report['speedup']:.2f}x")
    print(f"  массив          : {dataset.shape} -> {args.output}")
    print(f"  отчёт           : {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
