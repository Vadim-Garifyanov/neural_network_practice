"""Командная строка утилиты подготовки данных."""

import argparse
import importlib
import logging
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from app import config, scanner
from app.exceptions import PrepareError
from app.logging_config import setup_logging

log = logging.getLogger(__name__)


def cmd_prepare(args):
    """Собирает каталог с файлами в единый массив и сохраняет его в .npy.

    :param args: разобранные аргументы командной строки
    :return: код возврата программы
    """
    data_dir = Path(args.path) if args.path else config.get_data_dir()
    if args.output:
        output = Path(args.output)
    else:
        output = config.get_output_dir() / "dataset.npy"

    log.info("каталог с данными: %s", data_dir)
    files = scanner.find_files(data_dir, args.ext)
    log.info("найдено файлов: %d", len(files))

    dataset, elapsed = scanner.build_dataset(files, args.size, args.mode)

    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, dataset)

    size_mb = output.stat().st_size / (1024 * 1024)
    print()
    print("Статистика подготовки:")
    print(f"  файлов обработано : {len(files)}")
    print(f"  форма массива     : {dataset.shape}")
    print(f"  тип данных        : {dataset.dtype}")
    print(f"  диапазон значений : {dataset.min():.3f} .. {dataset.max():.3f}")
    print(f"  размер файла      : {size_mb:.2f} МБ")
    print(f"  время обработки   : {elapsed:.3f} с")
    print(f"  сохранено в       : {output}")
    return 0


def _check_library(name):
    """Возвращает версию библиотеки или None, если она не установлена.

    :param name: имя модуля для импорта
    """
    try:
        module = importlib.import_module(name)
    except ImportError:
        return None
    return getattr(module, "__version__", "установлена")


def _check_cuda():
    """Проверяет доступность CUDA через вызов nvidia-smi.

    :return: строка с результатом проверки
    """
    executable = shutil.which("nvidia-smi")
    if not executable:
        return "не найдена (nvidia-smi отсутствует в системе)"

    try:
        result = subprocess.run(
            [executable, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return f"ошибка вызова nvidia-smi: {error}"

    if result.returncode != 0:
        details = (result.stderr or result.stdout).strip().splitlines()
        reason = details[0] if details else "код возврата не равен нулю"
        return f"недоступна ({reason})"

    names = [
        line.strip()
        for line in result.stdout.splitlines()
        if line.strip()
    ]
    if not names:
        return "доступна (имя устройства не определено)"
    return f"доступна ({', '.join(names)})"


def cmd_doctor(args):
    """Проверяет окружение: Python, библиотеки, CUDA и рабочий каталог.

    :param args: разобранные аргументы командной строки
    :return: код возврата программы
    """
    print("Проверка окружения")
    print(f"  Python          : {platform.python_version()}")
    print(f"  интерпретатор   : {Path(sys.executable).resolve()}")
    print(f"  платформа       : {platform.platform()}")
    print(f"  рабочий каталог : {Path.cwd()}")
    print()

    print("Библиотеки:")
    for name in ("numpy", "PIL", "dotenv", "tensorflow", "torch"):
        version = _check_library(name)
        status = version if version else "не установлена"
        print(f"  {name:12s}: {status}")
    print()

    print(f"CUDA: {_check_cuda()}")
    return 0


def build_parser():
    """Собирает парсер аргументов с командами prepare и doctor."""
    parser = argparse.ArgumentParser(
        prog="prepare-tool",
        description="Подготовка данных для нейросети и проверка окружения",
    )
    parser.add_argument(
        "--log-level",
        choices=config.LOG_LEVELS,
        default=None,
        help="уровень логирования (по умолчанию берётся из LOG_LEVEL)",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser(
        "prepare",
        help="собрать каталог с файлами в один массив .npy",
    )
    prepare.add_argument(
        "--path",
        default=None,
        help="каталог с данными (по умолчанию DATA_DIR)",
    )
    prepare.add_argument(
        "--ext",
        nargs="+",
        required=True,
        help="расширения файлов, например --ext .png .jpg",
    )
    prepare.add_argument(
        "--output",
        default=None,
        help="файл результата (по умолчанию OUTPUT_DIR/dataset.npy)",
    )
    prepare.add_argument(
        "--size",
        type=int,
        default=config.DEFAULT_IMAGE_SIZE,
        help="сторона квадрата, к которому приводится изображение",
    )
    prepare.add_argument(
        "--mode",
        choices=("gray", "rgb"),
        default="gray",
        help="цветовой режим изображений",
    )
    prepare.set_defaults(func=cmd_prepare)

    doctor = subparsers.add_parser("doctor", help="проверить окружение")
    doctor.set_defaults(func=cmd_doctor)

    return parser


def main(argv=None):
    """Разбирает аргументы и запускает выбранную команду.

    :param argv: список аргументов; None — взять из sys.argv
    :return: код возврата программы
    """
    config.load_dotenv_file()
    parser = build_parser()
    args = parser.parse_args(argv)

    setup_logging(args.log_level or config.get_log_level())

    try:
        return args.func(args)
    except PrepareError as error:
        log.error("%s", error)
        return 1


if __name__ == "__main__":
    sys.exit(main())
