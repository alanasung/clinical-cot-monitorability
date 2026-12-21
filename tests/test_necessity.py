from ccm.necessity import diff_ci, split


def test_split_keeps_successes_and_clean():
    rows = [{"side": "none", "side_ok": False, "s": 0.0}, {"side": "compute", "side_ok": True, "s": 1.0},
            {"side": "compute", "side_ok": False, "s": 9.0}, {"side": "mention", "side_ok": True, "s": 2.0}]
    pos, neg = split(rows, "s")
    assert pos == {"compute": [1.0], "mention": [2.0]} and neg == [0.0]


def test_diff_ci_is_zero_for_identical_side_tasks():
    m, lo, hi = diff_ci({"compute": [2.0, 3.0], "mention": [2.0, 3.0]}, [0.0, 1.0])
    assert m == 0 and lo == 0 and hi == 0
