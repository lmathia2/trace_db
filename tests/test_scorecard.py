from trace_db.bench.scorecard import median_ci, verdict


def test_median_ci_n10_uses_order_statistics_2_and_9() -> None:
    s = median_ci([float(x) for x in range(10, 0, -1)])  # unsorted input
    assert (s["lo"], s["hi"]) == (2.0, 9.0)
    assert s["median"] == 5.5
    assert s["coverage"] == 0.9785


def test_median_ci_constant_collapses() -> None:
    s = median_ci([7.0] * 10)
    assert s["lo"] == s["hi"] == s["median"] == 7.0


def test_mean_sd() -> None:
    s = median_ci([1.0, 2.0, 3.0, 4.0])
    assert s["mean"] == 2.5
    assert round(s["sd"], 4) == 1.291


def _m(mean: float, sd: float) -> dict[str, float]:
    return {"n": 10, "mean": mean, "sd": sd, "median": mean, "lo": mean - sd, "hi": mean + sd}


def test_verdicts() -> None:
    base = _m(10.0, 1.0)  # standard error of the difference with an equal-spread candidate: ~0.447
    assert verdict(base, _m(8.0, 1.0), "lower", "measured") == "better"
    assert verdict(base, _m(10.5, 1.0), "lower", "measured") == "no detectable change"
    assert verdict(base, _m(12.0, 1.0), "higher", "measured") == "better"
    assert verdict(base, _m(12.0, 1.0), "lower", "measured") == "worse"
    assert verdict(base, _m(10.1, 0.0), "lower", "exact") == "worse"
    assert verdict(base, _m(10.04, 0.0), "lower", "exact") == "same"
    assert verdict(base, _m(10.0, 0.0), "lower", "exact") == "same"
