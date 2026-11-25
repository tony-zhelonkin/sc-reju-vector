import csv
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from screju import Axis, Bands, fieller_interval, project


ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "src" / "screju" / "golden" / "cases.csv"


def test_golden_values():
    kinds = Counter()
    with GOLDEN.open(newline="", encoding="ascii") as file:
        for row in csv.DictReader(file):
            kind, _ = row["case_id"].split("_")
            kinds[kind] += 1
            if kind == "projection":
                check_projection(row)
            elif kind == "band":
                check_band(row)
            elif kind == "fieller":
                check_fieller(row)
            else:
                raise AssertionError(f"Unexpected case {row['case_id']}")
    assert kinds == {"projection": 12, "band": 2, "fieller": 3}


def check_projection(row):
    d = int(row["d"])

    def vector(name):
        return np.array([[float(row[f"{name}_{i}"]) for i in range(1, d + 1)]])

    axis = Axis.between(vector("origin"), vector("target"))
    magnitude = [float(row["magnitude"])] if row["magnitude"] else None
    floor = float(row["floor"]) if row["floor"] else None
    result = project(vector("point"), axis, floor=floor, magnitude=magnitude,
                     valid=[bool(int(row["valid"]))])
    for name in ("r", "residual_norm", "norm", "axis_norm", "cosine"):
        np.testing.assert_allclose(getattr(result, name), [float(row[name])], rtol=0, atol=1e-12,
                                   err_msg=f"{row['case_id']} {name}")
    for name in ("residual", "foot"):
        np.testing.assert_allclose(getattr(result, name), vector(name), rtol=0, atol=1e-12,
                                   err_msg=f"{row['case_id']} {name}")
    assert result.reason.tolist() == [row["reason"] or None]
    for name, mask in result.flags.items():
        assert mask.tolist() == [bool(int(row[name]))]
    if row["case_id"] == "projection_01":
        assert result.r.tobytes() == np.array([float(row["r"])]).tobytes()


def check_band(row):
    closed = ("left", "right")[int(row["side"])]
    bands = Bands([float(row["edge"])], [int(row["lower_label"]), int(row["upper_label"])], closed=closed)
    r = [float(row["r"])]
    assert bands.index(r).tolist() == [int(row["band_index"])]
    assert bands.assign(r).tolist() == [int(row["band_label"])]


def check_fieller(row):
    inputs = [float(row[name]) for name in ("num", "den", "var_num", "var_den", "cov", "crit")]
    lo, hi, shape = fieller_interval(*inputs)
    np.testing.assert_allclose([lo, hi], [float(row["lo"]), float(row["hi"])], rtol=0, atol=1e-12)
    assert shape.item() == row["shape"]


def test_golden_generation_is_byte_identical():
    command = [sys.executable, ROOT / "tools" / "build_golden.py", "--stdout"]
    first = subprocess.check_output(command, cwd=ROOT)
    second = subprocess.check_output(command, cwd=ROOT)
    assert first == second == GOLDEN.read_bytes()
