from trace_db.bench.scorecard import median_ci, verdict


def test_median_ci_n10_uses_order_statistics_2_and_9() -> None:
    s = median_ci([float(x) for x in range(10, 0, -1)])  # unsorted input
    assert (s["lo"], s["hi"]) == (2.0, 9.0)
    assert s["median"] == 5.5
    assert s["coverage"] == 0.9785


def test_median_ci_constant_collapses() -> None:
    s = median_ci([7.0] * 10)
    assert s["lo"] == s["hi"] == s["median"] == 7.0


def test_verdicts() -> None:
    base = {"n": 10, "median": 10.0, "lo": 9.0, "hi": 11.0}
    assert verdict(base, {"n": 10, "median": 8.0, "lo": 7.0, "hi": 8.5}, "lower", "measured") == "better"
    assert (
        verdict(base, {"n": 10, "median": 10.5, "lo": 9.5, "hi": 12.0}, "lower", "measured") == "no detectable change"
    )
    assert verdict(base, {"n": 10, "median": 13.0, "lo": 12.0, "hi": 14.0}, "higher", "measured") == "better"
    assert verdict(base, {"n": 10, "median": 10.1, "lo": 10.1, "hi": 10.1}, "lower", "exact") == "worse"
    assert verdict(base, {"n": 10, "median": 10.04, "lo": 10.04, "hi": 10.04}, "lower", "exact") == "same"
    assert verdict(base, {"n": 10, "median": 10.0, "lo": 10.0, "hi": 10.0}, "lower", "exact") == "same"
