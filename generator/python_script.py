#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import math
import os
import shutil
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

DEFAULT_FIDESYS_PATH = r"C:\Program Files\Fidesys\CAE-Fidesys-8.1"

X_MIN = -240.1
X_MAX = 240.1
EDGE_MARGIN = 0.0

DELAM_COMMANDS: List[str] = [
    "unmerge curve 39",
]


@dataclass(frozen=True)
class RunCase:
    gap_center: float
    gap_width: float

    @property
    def x_left(self) -> float:
        return self.gap_center - self.gap_width / 2.0

    @property
    def x_right(self) -> float:
        return self.gap_center + self.gap_width / 2.0


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def is_valid_case(
    case: RunCase,
    x_min: float = X_MIN,
    x_max: float = X_MAX,
    edge_margin: float = EDGE_MARGIN,
) -> bool:
    if case.gap_width <= 0:
        return False
    return (x_min + edge_margin) < case.x_left < case.x_right < (x_max - edge_margin)


def uniform_values(vmin: float, vmax: float, count: int) -> List[float]:
    if count <= 0:
        raise ValueError("count must be positive")
    if count == 1:
        return [float(vmin)]
    step = (vmax - vmin) / (count - 1)
    return [round(vmin + i * step, 10) for i in range(count)]


def choose_grid_dims(total_cases: int) -> Tuple[int, int]:
    if total_cases <= 0:
        raise ValueError("total_cases must be positive")
    nx = max(1, int(math.sqrt(total_cases)))
    ny = math.ceil(total_cases / nx)
    while nx * ny < total_cases:
        nx += 1
    return nx, ny


def generate_cases(
    center_min: float,
    center_max: float,
    width_min: float,
    width_max: float,
    total_cases: int,
) -> List[RunCase]:
    nx, ny = choose_grid_dims(total_cases)
    center_values = uniform_values(center_min, center_max, nx)
    width_values = uniform_values(width_min, width_max, ny)

    cases: List[RunCase] = []
    for c in center_values:
        for w in width_values:
            case = RunCase(gap_center=c, gap_width=w)
            if is_valid_case(case):
                cases.append(case)
            if len(cases) >= total_cases:
                return cases
    return cases[:total_cases]


def setup_fidesys_environment(fidesys_path: str):
    prep_path = os.path.join(fidesys_path, "preprocessor", "bin")
    if not os.path.isdir(prep_path):
        raise FileNotFoundError(
            f"Cannot find preprocessor/bin at: {prep_path}\n"
            f"Check --fidesys-path."
        )

    extra_paths = [
        prep_path,
        os.path.join(prep_path, "plugins"),
        os.path.join(prep_path, "acis", "code", "bin"),
        os.path.join(fidesys_path, "preprocessor", "structure"),
    ]

    for p in extra_paths:
        if os.path.isdir(p):
            os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + p
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(p)
                except OSError:
                    pass
            if p not in sys.path:
                sys.path.append(p)

    import cubit  # type: ignore
    import fidesys  # type: ignore

    cubit.init([""])
    fc = fidesys.FidesysComponent()
    fc.init_application(prep_path)
    fc.start_up_no_args()

    return fidesys, fc


def build_command_list(case: RunCase) -> List[str]:
    cmds: List[str] = [
        "reset",
        "set default element hex",
        "create surface rectangle width 960 height 360 zplane",
        "move Surface 1 x 0 y -180 z 0 include_merged",
        "webcut body 1 with plane yplane offset -240",
        "webcut body 2 with plane yplane offset -120",
        "webcut body 3 with plane yplane offset -30",
        "webcut body 4 with plane xplane offset 0",
        f"webcut body 2 with plane xplane offset {case.x_left}",
        f"webcut body 2 with plane xplane offset {case.x_right}",
        "surface all size 25",
        "imprint all",
        "merge all",
        "mesh surface all",
        "create material 1",
        "modify material 1 name 'rubber_bot'",
        "modify material 1 set property 'DENSITY' value 1200",
        "modify material 1 set property 'MODULUS' value 2.99e9",
        "modify material 1 set property 'POISSON' value 0.3503",
        "create material 2",
        "modify material 2 name 'steel_mid'",
        "modify material 2 set property 'DENSITY' value 7850",
        "modify material 2 set property 'MODULUS' value 2.09e11",
        "modify material 2 set property 'POISSON' value 0.3012",
        "block 1 add surface 2",
        "block 1 name 'rubber_bot'",
        "block 1 material 1",
        "block 1 element plane order 7",
        "block 2 add surface 11 12 13",
        "block 2 name 'steel_mid'",
        "block 2 material 2",
        "block 2 element plane order 7",
        "block 3 add surface 6 8 9",
        "block 3 name 'rubber_top'",
        "block 3 material 1",
        "block 3 element plane order 7",
        "# DELAMINATION",
    ]

    cmds.extend(DELAM_COMMANDS)

    cmds.extend([
        "create absorption on curve 22 18 12 6 3 7 13 19 21",
        "create formula 1 'ricker(1e9, 10, 0.0, time)'",
        "create force on vertex 17",
        "modify force 1 dof 2 formula 1",
        "create receiver on curve 25 27 displacement 1 1 0",
        "create receiver on curve 25 27 velocity 1 1 0",
        "create receiver on curve 25 27 acceleration 1 1 0",
        "analysis type dynamic elasticity dim2 planestrain preload off",
        "dynamic method full_solution scheme explicit maxtime 0.8 maxsteps 150000",
        "output nodalforce off energy off record3d on log on vtu on material off results everystep 2000",
    ])
    return cmds


def commands_to_text(cmds: List[str]) -> str:
    return "\n".join(cmds) + "\n"


def case_name(index: int) -> str:
    return f"run_{index:04d}"


def write_manifest_header(csv_path: Path) -> None:
    if csv_path.exists():
        return
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "index",
            "run_name",
            "gap_center",
            "gap_width",
            "x_left",
            "x_right",
            "status",
            "elapsed_sec",
            "output_pvd",
            "sgy_count",
            "message",
        ])


def append_manifest_row(
    csv_path: Path,
    index: int,
    run_name: str,
    case: RunCase,
    status: str,
    elapsed_sec: float,
    output_pvd: str,
    sgy_count: int,
    message: str,
) -> None:
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            index,
            run_name,
            case.gap_center,
            case.gap_width,
            case.x_left,
            case.x_right,
            status,
            f"{elapsed_sec:.3f}",
            output_pvd,
            sgy_count,
            message,
        ])


def collect_sgy_files(outputs_dir: Path, sgy_dir: Path) -> int:
    ensure_dir(sgy_dir)
    found = list(outputs_dir.rglob("*.sgy"))

    for src in found:
        dst = sgy_dir / src.name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)

    return len(found)


def run_case(index: int, case: RunCase, results_root: Path, fidesys):
    run_name = case_name(index)
    case_dir = results_root / run_name
    outputs_dir = case_dir / "outputs"
    sgy_dir = case_dir / "sgy"

    ensure_dir(case_dir)
    ensure_dir(outputs_dir)
    ensure_dir(sgy_dir)

    cmds = build_command_list(case)
    (case_dir / "script.jou.txt").write_text(commands_to_text(cmds), encoding="utf-8")

    old_cwd = Path.cwd()
    output_pvd = outputs_dir / "result.pvd"
    t0 = time.time()

    try:
        os.chdir(outputs_dir)

        for cmd in cmds:
            fidesys.cmd(cmd)

        fidesys.cmd("calculation start path 'result.pvd'")

        elapsed = time.time() - t0
        sgy_count = collect_sgy_files(outputs_dir, sgy_dir)
        return "ok", elapsed, str(output_pvd), sgy_count, "completed"

    except Exception as e:
        elapsed = time.time() - t0
        (case_dir / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        sgy_count = collect_sgy_files(outputs_dir, sgy_dir)
        return "failed", elapsed, str(output_pvd), sgy_count, str(e)

    finally:
        os.chdir(old_cwd)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and run Fidesys cases into ./results/run_XXXX/..."
    )
    parser.add_argument("--fidesys-path", default=DEFAULT_FIDESYS_PATH)
    parser.add_argument("--center-min", type=float, required=True)
    parser.add_argument("--center-max", type=float, required=True)
    parser.add_argument("--width-min", type=float, required=True)
    parser.add_argument("--width-max", type=float, required=True)
    parser.add_argument("--num-cases", type=int, required=True)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--stop-on-error", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    cases = generate_cases(
        center_min=args.center_min,
        center_max=args.center_max,
        width_min=args.width_min,
        width_max=args.width_max,
        total_cases=args.num_cases,
    )
    if not cases:
        print("No valid cases generated. Check your ranges.")
        return 2

    script_dir = Path(__file__).resolve().parent
    output_arg = Path(args.output_dir)
    results_root = output_arg if output_arg.is_absolute() else (script_dir / output_arg)
    ensure_dir(results_root)

    manifest_path = results_root / "manifest.csv"
    write_manifest_header(manifest_path)

    print(f"Requested cases: {args.num_cases}")
    print(f"Actual cases   : {len(cases)}")
    print(f"Results root   : {results_root}")

    fc = None
    try:
        fidesys, fc = setup_fidesys_environment(args.fidesys_path)

        for index, case in enumerate(cases):
            run_name = case_name(index)
            print("=" * 80)
            print(f"[{index + 1}/{len(cases)}] {run_name}")
            print(f"  center={case.gap_center}, width={case.gap_width}")
            print(f"  x_left={case.x_left}, x_right={case.x_right}")

            status, elapsed_sec, output_pvd, sgy_count, message = run_case(
                index=index,
                case=case,
                results_root=results_root,
                fidesys=fidesys,
            )

            append_manifest_row(
                csv_path=manifest_path,
                index=index,
                run_name=run_name,
                case=case,
                status=status,
                elapsed_sec=elapsed_sec,
                output_pvd=output_pvd,
                sgy_count=sgy_count,
                message=message,
            )

            print(f"  status={status}, elapsed={elapsed_sec:.2f}s, sgy_count={sgy_count}")
            print(f"  output={output_pvd}")

            if status != "ok":
                print(f"  message={message}")
                if args.stop_on_error:
                    print("Stopping after failure.")
                    return 1

        print("=" * 80)
        print("All runs processed.")
        return 0

    finally:
        if fc is not None:
            try:
                fc.delete_application()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())