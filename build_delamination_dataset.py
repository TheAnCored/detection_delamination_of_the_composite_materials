"""
build_delamination_dataset.py

Сборка датасета для задачи локализации горизонтального расслоения.

На входе ожидается структура:

DATASET_PATH/
    exp_001/
        script.jou / script.txt / script.py / script.fidesys
        sgy/
            result_Ux.sgy
            result_Uy.sgy
            result_Vx.sgy
            result_Vy.sgy
            result_Ax.sgy
            result_Ay.sgy

На выходе:

PREPARED_DATASET_PATH/
    X.npy                 # [N, 6, num_sensors, min_len]
    y.npy                 # [N, 3] = [left_rel, right_rel, width]
    exp_names.npy         # имена экспериментов
    exp_001/
        tensor.npy        # [6, num_sensors, min_len]
        target.npy        # [left_rel, right_rel, width]

Важно:
    Нужно, чтобы в окружении была доступна функция _read_segy.
    Например:
        from fidesys_reader import _read_segy
    или замени импорт ниже на свой.
"""

from obspy.io.segy.segy import _read_segy
import re
import logging
import os
import re
import argparse
import logging
from pathlib import Path

import numpy as np


# ============================================================
# Настройки логгера
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# ============================================================
# Парсинг скрипта Fidesys
# ============================================================

def parse_geometry_from_script(script_path: str) -> dict[str, float]:
    """
    Парсит геометрию тела и расслоения из Fidesys-скрипта.

    Возвращает:
        {
            "body_width": ширина тела,
            "x_min": левый край тела,
            "x_max": правый край тела,
            "x_left": левый край расслоения,
            "x_right": правый край расслоения,
        }
    """

    with open(script_path, "r", encoding="utf-8") as f:
        text = f.read()

    width_match = re.search(
        r"create\s+surface\s+rectangle\s+width\s+([+-]?\d+(?:\.\d+)?)",
        text,
        flags=re.IGNORECASE,
    )

    if width_match is None:
        raise ValueError(f"Cannot parse body width from script: {script_path}")

    body_width = float(width_match.group(1))

    move_match = re.search(
        r"move\s+Surface\s+1\s+x\s+([+-]?\d+(?:\.\d+)?)",
        text,
        flags=re.IGNORECASE,
    )

    if move_match is None:
        raise ValueError(f"Cannot parse x-shift from script: {script_path}")

    x_shift = float(move_match.group(1))

    x_min = x_shift - body_width / 2.0
    x_max = x_shift + body_width / 2.0

    xplane_matches = re.findall(
        r"webcut\s+body\s+2\s+with\s+plane\s+xplane\s+offset\s+([+-]?\d+(?:\.\d+)?)",
        text,
        flags=re.IGNORECASE,
    )

    if len(xplane_matches) < 2:
        raise ValueError(
            f"Cannot parse delamination borders from script: {script_path}. "
            f"Found body 2 xplane cuts: {xplane_matches}"
        )

    x_left, x_right = map(float, xplane_matches[-2:])
    x_left, x_right = sorted([x_left, x_right])

    return {
        "body_width": float(body_width),
        "x_min": float(x_min),
        "x_max": float(x_max),
        "x_left": float(x_left),
        "x_right": float(x_right),
    }


# ============================================================
# Нормировка и обратная нормировка
# ============================================================

def normalize_center_width(
    x_min: float,
    x_max: float,
    x_left: float,
    x_right: float,
) -> tuple[float, float]:
    """
    Считает относительную середину и относительную ширину расслоения.
    """

    body_width = x_max - x_min

    x_left, x_right = sorted([x_left, x_right])

    center_abs = (x_left + x_right) / 2.0
    delamination_width_abs = x_right - x_left

    center_rel = (center_abs - x_min) / body_width
    width_rel = delamination_width_abs / body_width

    return float(center_rel), float(width_rel)

def denormalize_delamination_edges(
    width: float,
    left_rel: float,
    right_rel: float,
) -> tuple[float, float]:
    """
    Обратный переход из [0, 1] в реальные координаты.
    """

    x_left = left_rel * width - width / 2.0
    x_right = right_rel * width - width / 2.0

    x_left, x_right = sorted([x_left, x_right])

    return float(x_left), float(x_right)


# ============================================================
# Поиск скрипта в папке эксперимента
# ============================================================


def find_script_for_experiment(exp_dir: str) -> str:
    exp_dir_path = Path(exp_dir)

    candidates: list[Path] = []
    for pattern in ["*.jou", "*.txt", "*.py", "*.fidesys"]:
        candidates.extend(exp_dir_path.glob(pattern))

    candidates = sorted(candidates)

    if len(candidates) > 1:
        logger.warning(
            "Several scripts found in %s. Using: %s",
            exp_dir,
            candidates[0],
        )

    return str(candidates[0])

# ============================================================
# Чтение SGY
# ============================================================

def read_segy(
    path_to_exp: str,
    exp: str,
    inner_path: str = "output",
) -> dict[str, np.ndarray]:

    paths = {
        "Ux": os.path.join(path_to_exp, exp, inner_path, "result_Ux.sgy"),
        "Uy": os.path.join(path_to_exp, exp, inner_path, "result_Uy.sgy"),
        "Vx": os.path.join(path_to_exp, exp, inner_path, "result_Vx.sgy"),
        "Vy": os.path.join(path_to_exp, exp, inner_path, "result_Vy.sgy"),
        "Ax": os.path.join(path_to_exp, exp, inner_path, "result_Ax.sgy"),
        "Ay": os.path.join(path_to_exp, exp, inner_path, "result_Ay.sgy"),
    }

    tensors = {}

    for name, path in paths.items():
        seg = _read_segy(path).traces
        seg = np.array([trace.data for trace in seg])

        # Сохраняю твою логику переворота датчиков
        tensors[name] = seg[::-1]

    return tensors



def get_seysmic_tensor(
    path_to_exp: str,
    exp: str,
    inner_path: str = "output",
) -> dict[str, np.ndarray]:

    logger.info("Reading %s", exp)

    tensor = read_segy(
        path_to_exp=path_to_exp,
        exp=exp,
        inner_path=inner_path,
    )

    first_key = next(iter(tensor.keys()))
    logger.info("Raw tensor shape for %s: %s", exp, tensor[first_key].shape)

    return tensor


# ============================================================
# Сборка одного эксперимента
# ============================================================

def build_single_experiment(
    dataset_path: str,
    exp: str,
    inner_path: str,
    channels: list[str],
    num_sensors: int,
    min_len: int,
) -> tuple[np.ndarray, np.ndarray]:

    exp_root = os.path.join(dataset_path, exp)

    script_path = find_script_for_experiment(exp_root)
    geom = parse_geometry_from_script(script_path)

    body_width = geom["body_width"]
    x_min = geom["x_min"]
    x_max = geom["x_max"]
    x_left = geom["x_left"]
    x_right = geom["x_right"]

    center_rel, width_rel = normalize_center_width(
        x_min=x_min,
        x_max=x_max,
        x_left=x_left,
        x_right=x_right,
    )

    # TARGET
    y_exp = np.array(
        [center_rel, width_rel, body_width],
        dtype=np.float32,
    )

    tensor = get_seysmic_tensor(
        path_to_exp=dataset_path,
        exp=exp,
        inner_path=inner_path,
    )

    missing_channels = [channel for channel in channels if channel not in tensor]
    
    exp_tensor = np.stack([
        tensor[channel][:num_sensors, :min_len]
        for channel in channels
    ], axis=0).astype(np.float32)

    return exp_tensor, y_exp

# ============================================================
# Сборка полного датасета
# ============================================================


def build_dataset(
    dataset_path: str,
    prepared_dataset_path: str = "datasets_prepared",
    inner_path: str = "sgy",
    channels: list[str] | None = None,
    num_sensors: int = 40,
    min_len: int = 30446,
    skip_bad_experiments: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    if channels is None:
        channels = ["Ux", "Uy", "Vx", "Vy", "Ax", "Ay"]

    os.makedirs(prepared_dataset_path, exist_ok=True)

    all_X = []
    all_y = []
    all_exp_names = []

    experiments = sorted(os.listdir(dataset_path))

    for exp in experiments:
        exp_root = os.path.join(dataset_path, exp)
        exp_sgy_path = os.path.join(exp_root, inner_path)

        if not os.path.isdir(exp_root):
            continue

        if not os.path.isdir(exp_sgy_path):
            logger.warning("Skipping %s: no SGY directory %s", exp, exp_sgy_path)
            continue

        exp_tensor, y_exp = build_single_experiment(
            dataset_path=dataset_path,
            exp=exp,
            inner_path=inner_path,
            channels=channels,
            num_sensors=num_sensors,
            min_len=min_len,
        )

        out_path = os.path.join(prepared_dataset_path, exp)
        os.makedirs(out_path, exist_ok=True)

        np.save(os.path.join(out_path, "tensor.npy"), exp_tensor)
        np.save(os.path.join(out_path, "target.npy"), y_exp)

        all_X.append(exp_tensor)
        all_y.append(y_exp)
        all_exp_names.append(exp)

        logger.info(
            "Added %s | X: %s | y: %s",
            exp,
            exp_tensor.shape,
            y_exp,
        )

    X = np.stack(all_X, axis=0).astype(np.float32)
    y = np.stack(all_y, axis=0).astype(np.float32)
    exp_names = np.array(all_exp_names)

    np.save(os.path.join(prepared_dataset_path, "X.npy"), X)
    np.save(os.path.join(prepared_dataset_path, "y.npy"), y)
    np.save(os.path.join(prepared_dataset_path, "exp_names.npy"), exp_names)

    logger.info("Saved dataset to: %s", prepared_dataset_path)
    logger.info("X shape: %s", X.shape)
    logger.info("y shape: %s", y.shape)
    logger.info("exp_names shape: %s", exp_names.shape)

    return X, y, exp_names

# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build X/y dataset for delamination localization from Fidesys SGY outputs."
    )

    parser.add_argument(
        "--dataset-path",
        type=str,
        required=True,
        help="Path to raw dataset directory."
    )

    parser.add_argument(
        "--prepared-path",
        type=str,
        default="datasets_prepared",
        help="Path where prepared dataset will be saved."
    )

    parser.add_argument(
        "--inner-path",
        type=str,
        default="sgy",
        help="Inner directory with SGY files inside each experiment."
    )

    parser.add_argument(
        "--num-sensors",
        type=int,
        default=40,
        help="Number of sensors to use."
    )

    parser.add_argument(
        "--min-len",
        type=int,
        default=30446,
        help="Number of time steps to keep."
    )

    parser.add_argument(
        "--strict",
        action="store_true",
        help="If set, stop on first bad experiment instead of skipping it."
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    build_dataset(
        dataset_path=args.dataset_path,
        prepared_dataset_path=args.prepared_path,
        inner_path=args.inner_path,
        num_sensors=args.num_sensors,
        min_len=args.min_len,
        skip_bad_experiments=not args.strict,
    )
