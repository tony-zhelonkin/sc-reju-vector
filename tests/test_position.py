import ast
import runpy
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import screju as sr


HERE = Path(__file__).resolve().parent
META = HERE.parents[2]
LUNG = META / "14782-DM" / "02_analysis" / "helpers"
MULTIOME = META / "14761-DM" / "02_analysis" / "helpers"
GOLDEN = HERE / "position_fieller.tsv"
AXIS = dict(origin="Y", target="O", arms=["T"])
LEGACY_BAND_LABELS = {
    "b0": "past_young",
    "b1": "back_to_young",
    "b2": "about_half",
    "b3": "left_at_old",
    "b4": "further_from_young",
}
LEGACY_REASONS = {
    None: None,
    "evaluable": None,
    "unmeasured": "unmeasured",
    "below_mouse_floor": "unmeasured",
    "no_aging_effect": "no_axis_effect",
    "below_floor": "below_floor",
    "aging_interval_includes_zero": "axis_interval_includes_zero",
    "not_estimable_zero_reads": "not_estimable_zero_reads",
}

# From the package root, regenerate with
# /opt/venvs/base/bin/python -B -c 'import runpy; print(runpy.run_path("tests/test_position.py")["R_GOLDEN_SCRIPT"])' |
# Rscript --vanilla -
R_GOLDEN_SCRIPT = r"""
source("../../14782-DM/02_analysis/helpers/te_pseudobulk/model.R")
options(digits = 17)
cases <- list(
  bounded = list(c(1, 1.25, 0.75), c(5, 5.25, 4.75, 5), c(3, 3.25, 2.75)),
  negative = list(c(3, 3.25, 2.75, 3.5), c(-1, -1.25, -0.75), c(0.5, 1, 1.25)),
  exclusive = list(c(0, 0, 0), c(-1, 1, 3), c(3, 3, 3)),
  whole_line = list(c(-2, 0, 2), c(-1, 1, 3), c(-2, 0, 2)),
  constant = list(c(2, 2, 2), c(4, 4, 4), c(1, 1, 1)),
  zero_den = list(c(2, 2, 2), c(2, 2, 2), c(1, 1, 1))
)
rows <- lapply(names(cases), function(name) {
  arms <- cases[[name]]
  means <- vapply(arms, mean, numeric(1))
  ns <- lengths(arms)
  vs <- vapply(arms, var, numeric(1)) / ns
  crit <- qt(0.975, sum(ns) - 3)
  fit <- fieller_interval(means[3]-means[1], means[2]-means[1],
                          vs[3]+vs[1], vs[2]+vs[1], vs[1], crit)
  data.frame(case=name, a=paste(arms[[1]], collapse=";"),
             b=paste(arms[[2]], collapse=";"), t=paste(arms[[3]], collapse=";"),
             r=fit$r, lo=fit$r_lower, hi=fit$r_upper,
             shape=fit$r_interval_shape, status=fit$r_interval_status)
})
boundary <- tryCatch(fieller_interval(2, 1, 1, 1, 0, 1), error=conditionMessage)
stopifnot(grepl("half-line", boundary, fixed=TRUE))
write.table(do.call(rbind, rows), "tests/position_fieller.tsv",
            sep="\t", row.names=FALSE, quote=FALSE)
"""


def _oracle(path, *functions):
    if not path.is_file():
        pytest.skip(f"Consumer source is absent from this checkout: {path.name}")
    if not functions:
        return runpy.run_path(str(path))
    tree = ast.parse(path.read_text())
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in functions]
    assert {node.name for node in selected} == set(functions)
    namespace = {"np": np, "screju": sr}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def _long(fixtures):
    rows = [
        (key, "g", arm, i, value)
        for key, arms in fixtures.items()
        for arm, values in zip(("Y", "O", "T"), arms)
        for i, value in enumerate(values)
    ]
    return pd.DataFrame(rows, columns=["feature", "group", "arm", "unit", "value"])


def _labels(values):
    return values.map(LEGACY_BAND_LABELS).astype("string")


def test_pooled_position_matches_te_grid():
    legacy = _oracle(LUNG / "te_pseudobulk" / "position.py")["treatment_position"]
    aging, removal = zip(*[
        (d, d * (1 - r))
        for d, r in product([-4, -1, -0.5, 0.5, 1, 4], [-2, *sr.POSITION_EDGES, 2])
    ], (0, 2), (0, np.nan), (np.nan, 2), (1, np.nan), (np.inf, 2), (1, -np.inf))
    aging, removal = np.array(aging), np.array(removal)
    frame = _long({i: ([0], [d], [d - x]) for i, (d, x) in enumerate(zip(aging, removal))})
    actual = sr.pooled_position(frame, **AXIS, floor=1)
    expected = legacy(aging, removal, 1, sr.POSITION_EDGES, list(LEGACY_BAND_LABELS.values()))
    np.testing.assert_allclose(actual.r, expected.position_r, rtol=1e-12, atol=0)
    pd.testing.assert_series_equal(_labels(actual.band), expected.position_band, check_names=False)
    expected_reason = expected.position_reason.map(LEGACY_REASONS.__getitem__, na_action="ignore").astype("string")
    pd.testing.assert_series_equal(actual.reason.astype("string"), expected_reason, check_names=False)
    assert list(actual) == ["feature", "group", "arm", "r", "band", "reason"]


def test_pooled_position_matches_stage67_quantity_floors():
    legacy = _oracle(MULTIOME / "footprint_physics" / "position.py",
                     "_project_position", "compute_treatment_position")["compute_treatment_position"]
    aging = np.array([0.125, 0.5, -0.25, 0, np.nan, 0])
    removal = np.array([0.0625, 0.375, -0.0625, 0, 0.5, np.nan])
    floors = np.array([0.25, 0.5, 0.25, 1, 1, 1])
    frame = _long({i: ([0], [d], [d - x]) for i, (d, x) in enumerate(zip(aging, removal))})
    frame["quantity_floor"] = floors[frame.feature]
    actual = sr.pooled_position(frame, **AXIS, floor="quantity_floor")
    r, band, reason = legacy(aging, removal, floors)
    np.testing.assert_allclose(actual.r, r, rtol=1e-12, atol=0)
    pd.testing.assert_series_equal(_labels(actual.band), pd.Series(band, dtype="string"), check_names=False)
    assert actual.reason.to_list()[:-1] == [LEGACY_REASONS[value] for value in reason[:-1]]
    assert (actual.reason.iloc[-1], reason[-1]) == ("unmeasured", "no_aging_effect")


def test_pooled_nonfinite_ratio_matches_project():
    legacy = _oracle(LUNG / "te_pseudobulk" / "position.py")["treatment_position"]
    with np.errstate(over="ignore"):
        expected = legacy([1e-300], [-1e300], 1, sr.POSITION_EDGES, list(LEGACY_BAND_LABELS.values()))
    assert expected.loc[0, "position_r"] == np.inf
    assert expected.loc[0, "position_band"] == "further_from_young"
    frame = _long({"overflow": ([0], [1e-300], [1e300])})
    actual = sr.pooled_position(frame, **AXIS, floor=1)
    assert np.isnan(actual.loc[0, "r"])
    assert actual.loc[0, "reason"] == "unmeasured"


def test_bands_and_toward_origin():
    points = [-1, -0.25, 0.25, np.nextafter(0.75, 0), 0.75, 1.25, 2, np.nan]
    assert sr.POSITION_BANDS.assign(points).tolist() == [
        "b0", "b1", "b2", "b2", "b3", "b4", "b4", None,
    ]
    assert sr.toward_origin(points).tolist() == [True] * 4 + [False] * 4


def test_position_reasons():
    assert sr.POSITION_REASONS == (
        "unmeasured", "no_axis_effect", "below_floor", "axis_interval_includes_zero", "not_estimable_zero_reads",
    )


def test_per_unit_fieller_matches_r_goldens():
    expected = pd.read_csv(GOLDEN, sep="\t").set_index("case")
    fixtures = {
        key: [list(map(float, row[col].split(";"))) for col in ("a", "b", "t")]
        for key, row in expected.iterrows()
    }
    actual = sr.per_unit_position(_long(fixtures), **AXIS, gate="floor", unit="unit").set_index("feature")
    np.testing.assert_allclose(actual[["r", "lo", "hi"]], expected[["r", "lo", "hi"]], rtol=1e-9, atol=0)
    shapes = expected["shape"].replace({"interval": "bounded", "whole_line": "unbounded"})
    assert actual["shape"].fillna("").to_list() == shapes.fillna("").to_list()
    assert actual.loc["zero_den", "reason"] == "no_axis_effect"


def test_shared_fieller_exact_boundary_and_roundoff():
    for moments in [(2, 1, 1, 1, 0, 1), (0.1, 0.3, 0, 0, 0, 1)]:
        lo, hi, shape = sr.fieller_interval(*moments)
        assert shape == "unbounded"
        assert np.isnan([lo, hi]).all()


def test_per_unit_position_matches_stage66_median_gate():
    legacy = _oracle(LUNG / "senescence_aging_line.py")
    fixtures = {
        "regular": ([0, 1, 2], [5, 7, 8, 6], [2, 4, 3]),
        "negative": ([5, 4, 6], [1, 0, 2], [1, 2, 4]),
        "tied_medians": ([1, 1, 2], [1, 1, 7], [0, 3, 2]),
        "few_units": ([0, 1, 2], [5, 7, 8], [2, 4, 3]),
        "exclusive": ([0, 0, 0], [-1, 1, 3], [3, 3, 3]),
        "near_equal_means": (
            [0.267515923566879, 0.2774193548387096, 0.3008130081300813, 0.2525252525252525],
            [0.2, 0.380281690140845, 0.3442622950819672, 0.1739130434782608],
            [0.2718446601941747, 0.2287234042553191, 0.2281368821292775],
        ),
    }
    frame = _long(fixtures).assign(evaluable=True)
    frame.loc[frame.feature.eq("few_units") & frame.arm.eq("T") & frame.unit.eq(2), "evaluable"] = False
    old_input = frame.assign(analysis="test", call="", tier="", readout=frame.feature, condition_key=frame.arm)
    expected = legacy["aging_line"](old_input, ["T"], "Y", "O", 3, 0.95)
    actual = sr.per_unit_position(frame, **AXIS, gate="floor", zero_effect="median", evaluable="evaluable")
    for column, source in zip(("r", "lo", "hi"), ("r", "fieller_low", "fieller_high")):
        np.testing.assert_allclose(actual[column], expected[source], rtol=1e-12, atol=0)
    assert actual["shape"].fillna("").to_list() == expected.fieller_shape.fillna("").to_list()
    assert actual.reason.to_list() == expected.status.map(LEGACY_REASONS.__getitem__).to_list()
    mean_gate = sr.per_unit_position(frame, **AXIS, gate="floor", evaluable="evaluable").set_index("feature")
    assert mean_gate.loc["tied_medians", "r"] == pytest.approx(1 / 5)


def test_senescence_te_fieller_reports_only_bounded_roots():
    legacy = _oracle(LUNG / "senescence_te" / "stats.py", "fieller")["fieller"]
    bounded = (2, 1, 1, 0, 0, 1)
    exclusive = (2, 1, 1, 2, 0, 1)
    lo, hi, shape = sr.fieller_interval(*bounded)
    assert shape == "bounded"
    np.testing.assert_allclose([lo, hi], legacy(*bounded), rtol=1e-12, atol=0)
    assert np.isnan(legacy(*exclusive)).all()
    lo, hi, shape = sr.fieller_interval(*exclusive)
    assert shape == "exclusive" and np.isfinite([lo, hi]).all()


def test_unit_interval_gate_computed_and_supplied():
    fixtures = {
        "overlap": ([0, 0, 0], [-1, 1, 3], [3, 3, 3]),
        "clear": ([0, 0, 0], [2, 2, 2], [1, 1, 1]),
        "negative": ([2, 2, 2], [0, 0, 0], [1, 1, 1]),
    }
    frame = _long(fixtures)
    actual = sr.per_unit_position(frame, **AXIS)
    assert actual.reason.to_list() == ["axis_interval_includes_zero", None, None]
    np.testing.assert_array_equal(actual.r, [3, 0.5, 0.5])
    sides = sr.interval_side_from_draws([[-2, 1, np.nan], [2, 2, np.nan]])
    assert sides.tolist() == ["includes zero", "positive", "unavailable"]
    anchor_side = actual[["feature", "group"]].assign(side=sides)
    supplied = sr.per_unit_position(frame, **AXIS, anchor_side=anchor_side)
    assert supplied.reason.to_list() == ["axis_interval_includes_zero", None, "unmeasured"]
    assert np.isnan(supplied.r.iloc[-1])


def test_unit_reads_and_floor_gate():
    frame = _long({
        "two_zero": ([0, 0, 0], [1, 1, 1], [1.5, 1.5, 1.5]),
        "one_zero": ([0, 0, 0], [1, 1, 1], [0.5, 0.5, 0.5]),
        "few_finite": ([0, 0, 0], [1, 1, 1], [0.5, 0.5, np.nan]),
        "equal_mean": ([0, 0, 3], [1, 1, 1], [0.5, 0.5, 0.5]),
    }).assign(reads=5)
    frame.loc[frame.feature.isin(["two_zero", "one_zero"]) & frame.arm.eq("T"), "reads"] = 0
    frame.loc[frame.feature.eq("two_zero") & frame.arm.eq("O"), "reads"] = 0
    actual = sr.per_unit_position(frame, **AXIS, gate="floor", floor=2, reads="reads", zero_effect="median")
    assert actual.reason.to_list() == ["not_estimable_zero_reads", "below_floor", "unmeasured", "no_axis_effect"]
    assert actual.one_arm_zero.to_list() == [False, True, False, False]
    np.testing.assert_array_equal(actual.r, [np.nan, 0.5, np.nan, np.nan])
    assert actual.band.to_list() == [None, "b2", None, None]


def test_position_keeps_requested_arms_and_missing_slices():
    frame = _long({"first": ([0], [2], [1]), "second": ([0], [], [1])})
    frame.loc[frame.feature.eq("second"), "group"] = None
    actual = sr.pooled_position(frame, origin="Y", target="O", arms=["other", "T"], floor=0)
    assert actual.arm.to_list() == ["other", "T", "other", "T"]
    assert actual.reason.to_list() == ["unmeasured", None, "unmeasured", "unmeasured"]
    assert actual.loc[actual.feature.eq("second"), "group"].isna().all()
    for recipe in [sr.pooled_position, sr.per_unit_position]:
        assert recipe(frame.iloc[:0], **AXIS, floor=0).empty


def test_unit_minimum_is_configurable():
    frame = _long({"two_units": ([0, 0.2, np.nan], [1, 1.2, np.nan], [0.4, 0.6, np.nan])})
    default = sr.per_unit_position(frame, **AXIS, gate="floor", floor=0.25)
    assert default.reason.to_list() == ["unmeasured"]
    two = sr.per_unit_position(frame, **AXIS, gate="floor", floor=0.25, min_units=2)
    assert two.reason.to_list() == [None]
    np.testing.assert_allclose(two.r, [0.4])
    assert two.band.to_list() == ["b2"]
    with pytest.raises(ValueError):
        sr.per_unit_position(frame, **AXIS, gate="floor", min_units=1)
