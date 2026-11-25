import numpy as np
import pytest

from screju import Resampler


def test_unstratified_bootstrap_records_multisets():
    units = ["u1", "u2", "u3", "u4"]
    resampler = Resampler(units, n=1000, seed=13)
    expected = np.random.Generator(np.random.PCG64(13)).choice(4, size=(1000, 4))
    np.testing.assert_array_equal(resampler.draws, expected)
    distinct = {tuple(sorted(draw)) for draw in expected}
    assert len(distinct) < len({tuple(draw) for draw in expected})
    assert resampler.record() == {
        "scheme": "bootstrap", "seed": 13, "n_resamples": 1000,
        "n_distinct_resamples": len(distinct), "n_possible_resamples": 35,
        "strata": {None: 4},
    }


def test_strata_draw_independently_in_first_appearance_order():
    units = range(8)
    strata = ["b", "a"] * 4
    resampler = Resampler(units, strata, n=100, seed=42)
    repeat = Resampler(units, strata, n=100, seed=42)
    assert resampler.draws.tobytes() == repeat.draws.tobytes()
    rng = np.random.Generator(np.random.PCG64(42))
    a = rng.choice([0, 2, 4, 6], size=(100, 4))
    b = rng.choice([1, 3, 5, 7], size=(100, 4))
    np.testing.assert_array_equal(resampler.draws, np.column_stack((a, b)))
    record = resampler.record()
    assert record["n_possible_resamples"] == 35 * 35
    assert record["n_distinct_resamples"] == len({
        (tuple(sorted(first)), tuple(sorted(second))) for first, second in zip(a, b)
    })
    assert list(record["strata"].items()) == [("b", 4), ("a", 4)]


def test_apply_with_unequal_strata():
    resampler = Resampler(["a", "b", "c"], ["x", "y", "x"], n=5, seed=31)
    assert resampler.record()["n_possible_resamples"] == 3
    np.testing.assert_array_equal(resampler.draws[:, 2], np.ones(5))
    seen = []

    def fn(indices):
        seen.append(indices.copy())
        return [indices.sum(), indices.max()]

    np.testing.assert_array_equal(resampler.apply(fn), [[row.sum(), row.max()] for row in resampler.draws])
    np.testing.assert_array_equal(seen, resampler.draws)
    assert resampler.apply(np.sum).shape == (5, 1)


def test_jackknife():
    resampler = Resampler([11, 12, 13], n=1, seed=23, scheme="jackknife")
    np.testing.assert_array_equal(resampler.draws, [[1, 2], [0, 2], [0, 1]])
    assert resampler.record() == {
        "scheme": "jackknife", "seed": 23, "n_resamples": 3,
        "n_distinct_resamples": 3, "n_possible_resamples": 3, "strata": {None: 3},
    }
    one_unit = Resampler([11], seed=23, scheme="jackknife")
    assert one_unit.draws.shape == (1, 0)
    assert one_unit.apply(len).tolist() == [[0]]


@pytest.mark.parametrize("units, kwargs", [
    ([], {}), ([1], {"n": 0}), ([1], {"n": -1}), ([1], {"strata": []}),
    ([1], {"strata": ["a"], "scheme": "jackknife"}), ([1], {"scheme": "other"}),
])
def test_invalid_resampling_requests(units, kwargs):
    with pytest.raises(ValueError):
        Resampler(units, seed=0, **kwargs)


def test_seed_is_required():
    with pytest.raises(TypeError, match="seed"):
        Resampler([1])
    with pytest.raises(ValueError, match="seed"):
        Resampler([1], seed=None)
