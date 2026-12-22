import re
from pathlib import Path

import numpy as np
import pytest

from screju import band_share, percentile_interval


ROOT = Path(__file__).resolve().parents[1]
PYTHON_BLOCK = re.compile(r"^```python[ \t]*\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)


def run_python_blocks(path):
    namespace = {}
    blocks = PYTHON_BLOCK.findall(path.read_text(encoding="utf-8"))
    assert blocks, f"No Python examples in {path}"
    for number, block in enumerate(blocks, 1):
        exec(compile(block, f"{path} (Python block {number})", "exec"), namespace)
    return namespace


def test_readme_example():
    example = run_python_blocks(ROOT / "README.md")
    result = example["result"]
    np.testing.assert_allclose(result.r, [0.5])
    np.testing.assert_allclose(result.residual_norm, [0.0])
    assert example["bands"].assign(result.r).tolist() == ["Between Young and Old"]


@pytest.mark.parametrize("guide", ["bands.md", "positions.md"])
def test_guide_examples(guide):
    run_python_blocks(ROOT / "docs" / guide)


@pytest.fixture(scope="module")
def uncertainty():
    return run_python_blocks(ROOT / "docs" / "uncertainty.md")


@pytest.mark.parametrize(("recipe", "point"), [
    ("by_unit", "unit_r"), ("by_member", "unit_r"), ("by_observation", "obs_r"),
])
def test_uncertainty_recipe(uncertainty, recipe, point):
    draw = uncertainty[recipe]
    stats = draw(seed=42)
    assert stats.shape == (100, 2)
    np.testing.assert_array_equal(stats, draw(seed=42))
    assert not np.array_equal(stats, draw(seed=43))
    lo, hi, n_finite = percentile_interval(stats)
    share, n_band_finite = band_share(stats, uncertainty[point], uncertainty["bands"])
    assert lo.shape == hi.shape == share.shape == (2,)
    assert np.all(np.isfinite(lo) & np.isfinite(hi) & (lo <= hi))
    assert np.all((share >= 0) & (share <= 1))
    np.testing.assert_array_equal(n_finite, [100, 100])
    np.testing.assert_array_equal(n_band_finite, n_finite)


def test_consumer_example():
    example = run_python_blocks(ROOT / "docs" / "gene_sets.md")
    positions = example["positions"]
    assert [(p["unit"], p["population"], p["contrast"]) for p in positions] == [
        ("u1", "p1", "c1"), ("u2", "p1", "c1"),
    ]
    for position in positions:
        assert set(position) == {
            "unit", "population", "contrast", "r", "r_lo", "r_hi", "band", "band_share",
            "cosine", "residual", "reason", "members_used", "n_finite", "resampler",
        }
        assert position["r_lo"] <= position["r"] <= position["r_hi"]
        assert position["members_used"] == 2
        assert position["n_finite"] == position["resampler"]["n_resamples"] == 100
