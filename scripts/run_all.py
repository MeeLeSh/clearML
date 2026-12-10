"""Последовательно выполняет ноутбуки курсовой работы.

Запуск::

    python scripts/run_all.py

Каждый ноутбук исполняется в текущем виртуальном окружении и сохраняет
outputs внутрь .ipynb. Перед запуском убедитесь, что заполнен ``.env``.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = [
    "00_register_raw_dataset.ipynb",
    "01_data_preparation.ipynb",
    "02_experiment_baseline.ipynb",
    "03_experiment_logreg_woe.ipynb",
    "04_experiment_xgboost.ipynb",
    "05_experiment_comparison.ipynb",
]


def main() -> int:
    env = os.environ.copy()
    env["JUPYTER_PATH"] = str(ROOT / ".venv" / "share" / "jupyter")

    for name in NOTEBOOKS:
        path = ROOT / "notebooks" / name
        if not path.exists():
            print(f"Нет ноутбука {path}; сначала выполните tools/build_notebooks.py")
            return 1
        print(f"\n=== {name} ===")
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "nbconvert",
                "--to",
                "notebook",
                "--execute",
                "--inplace",
                "--ExecutePreprocessor.timeout=3600",
                "--ExecutePreprocessor.kernel_name=python3",
                str(path),
            ],
            cwd=path.parent,
            env=env,
            check=False,
        )
        if result.returncode != 0:
            print(f"Ноутбук {name} завершился с ошибкой (код {result.returncode})")
            return result.returncode
    print("\nВсе ноутбуки выполнены.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
