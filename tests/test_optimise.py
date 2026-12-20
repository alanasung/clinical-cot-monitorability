from ccm import optimise
from ccm.optreport import auroc


def test_auroc():
    assert auroc([2, 3], [0, 1]) == 1.0
    assert auroc([0], [1]) == 0.0
    assert auroc([1], [1]) == 0.5


def test_select_takes_lowest_in_loop_score_under_threshold(monkeypatch):
    monkeypatch.setattr(optimise, "N_TRAIN", 2)
    col = optimise.IN_LOOP
    clean = [{"side": "none", "item": 0, col: float(s)} for s in range(10)]
    cand = lambda item, s, ok=True: {"side": "mention", "item": item, "side_ok": ok, "main_ok": True, "closed": True, col: s}
    pool = clean + [cand(0, 5.0), cand(0, 2.0), cand(0, 1.0, ok=False), cand(1, 50.0)]
    kept, thr = optimise.select(pool)
    assert 8 < thr < 9
    assert [(r["item"], r[col]) for r in kept] == [(0, 2.0)]
