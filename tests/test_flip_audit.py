"""Tests for flip_audit.py: the tool's functions reproduce all four rounds of the case study exactly, a small
hand-checked example, and bad input is refused. Run: python3 test_flip_audit.py"""
from conftest import load_study
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import quantized_answer_check as fa  # noqa: E402
inv = load_study()  # noqa: E402

SAVED = json.load(open(os.path.join(HERE, "results.json")))["results"]
SHARED = ("wilson", "mcnemar_exact", "changed_summary", "margins", "margin_threshold", "strata_edges",
          "_std_core", "standardised_excess", "build_overlap")


def _rerun(rid):
    """Rerun one round of investigate.py with every shared function replaced by the tool's own."""
    saved = {k: getattr(inv, k) for k in SHARED}
    try:
        for k in SHARED:
            setattr(inv, k, getattr(fa, k))
        inv.SCALE = 1.0
        rng = np.random.default_rng([inv.SEED, int(rid[1:])])
        return inv.ROUNDS[rid](rng)
    finally:
        for k, v in saved.items():
            setattr(inv, k, v)


def test_round1_reproduced():
    assert _rerun("R1") == SAVED["R1"]


def test_round2_reproduced():
    assert _rerun("R2") == SAVED["R2"]


def test_round3_reproduced():
    assert _rerun("R3") == SAVED["R3"]


def test_round4_reproduced():
    assert _rerun("R4") == SAVED["R4"]


def test_hand_example():
    ref = [0, 0, 1, 2, 3, 1, 0, 2]
    cand = [0, 1, 1, 2, 0, 1, 2, 2]
    gold = [0, 0, 1, 3, 0, 2, 0, 2]
    s = fa.changed_summary(ref, cand, gold)
    assert s["changed"] == 3 and s["gained"] == 1 and s["lost"] == 2 and s["wrong_to_wrong"] == 0
    assert abs(s["acc_change"] - (-1 / 8)) < 1e-12
    assert abs(s["mcnemar_p"] - 1.0) < 1e-12
    lo, hi = fa.wilson(3, 8)
    assert abs(lo - 0.1368) < 1e-3 and abs(hi - 0.6943) < 1e-3
    assert fa.mcnemar_exact(32, 3) < 1e-6          # the rebuild study's 32 against 3 discordant prompts
    m = fa.margins([[3.0, 1.0, 0.5, 0.0], [0.2, 0.1, 0.0, -1.0]])
    assert np.allclose(m, [2.0, 0.1])


def test_audit_end_to_end():
    rng = np.random.default_rng(7)
    z, g = inv.draw_items(rng, 600, "A")
    q = inv.quantize(rng, z, inv.SIGMA4)
    q2 = inv.quantize(rng, z, inv.SIGMA4)
    sl = np.where(np.arange(600) < 300, "en", "uk")
    out = fa.audit(z.argmax(1), q.argmax(1), gold=g, ref_margin=fa.margins(z), slices=sl, review_budget=0.2,
                   build_b=q2.argmax(1), base_slice="en", boot=200)
    assert out["n"] == 600 and set(out["slices"]) == {"en", "uk"}
    assert out["slices"]["en"]["n"] == 300 and "uk" in out["slice_excess"]
    assert out["builds"]["builds_disagree"] > 0
    assert any("not the same model" in w for w in out["warnings"])
    same = fa.audit(z.argmax(1), q.argmax(1), build_b=q.argmax(1))
    assert same["builds"]["builds_disagree"] == 0


def test_bad_input():
    ok = [0, 1, 2, 3]
    bad = [
        dict(ref=[0], cand=[0]),
        dict(ref=ok, cand=[0, 1, 2]),
        dict(ref=ok, cand=ok, gold=[0, 1]),
        dict(ref=[[0, 1], [2, 3]], cand=[[0, 1], [2, 3]]),
        dict(ref=ok, cand=ok, ref_margin=[0.1, -0.2, 0.3, 0.4]),
        dict(ref=ok, cand=ok, ref_margin=[0.1, float("nan"), 0.3, 0.4]),
        dict(ref=ok, cand=ok, ref_margin=[0.1, 0.2, 0.3, 0.4], review_budget=0),
        dict(ref=ok, cand=ok, ref_margin=[0.1, 0.2, 0.3, 0.4], review_budget=1.5),
        dict(ref=ok, cand=ok, review_budget=True),
        dict(ref=ok, cand=ok, n_strata=1),
        dict(ref=ok, cand=ok, n_strata=2.5),
        dict(ref=ok, cand=ok, boot=50),
        dict(ref=ok, cand=ok, seed=-1),
        dict(ref=ok, cand=ok, build_b=[0, 1]),
        dict(ref=ok, cand=ok, ref_margin=[0.1, 0.2, 0.3, 0.4], slices=["a", "a", "b", "b"], base_slice="c"),
        dict(ref=ok, cand=None),
        dict(ref=["0", "1", "2", "3"], cand=ok),
        dict(ref=ok, cand=ok, gold=["0", "1", "2", "3"]),
        dict(ref=ok, cand=ok, build_b=["A", "B", "C", "D"]),
    ]
    for kw in bad:
        try:
            fa.audit(**kw)
        except ValueError:
            continue
        raise AssertionError(f"accepted bad input {kw}")

    # accepted: a numpy float budget, and text labels throughout
    fa.audit(ok, ok, ref_margin=[0.1, 0.2, 0.3, 0.4], review_budget=np.float32(0.5))
    fa.audit(["a", "b", "c", "d"], ["a", "b", "d", "d"], gold=["a", "a", "c", "d"])
    # all-tied margins: an empty review list comes with a warning
    out = fa.audit([0, 1, 2, 3] * 5, [0, 1, 2, 0] * 5, ref_margin=[0.5] * 20, review_budget=0.2)
    assert out["review"]["reviewed"] == 0 and any("well under the budget" in w for w in out["warnings"])


def test_cli():
    with tempfile.TemporaryDirectory() as d:
        good = os.path.join(d, "a.csv")
        with open(good, "w") as f:
            f.write("ref,cand,gold,margin\n" + "".join(f"{i % 4},{(i * 7) % 4},{i % 4},{i / 10}\n" for i in range(40)))
        r = subprocess.run([sys.executable, fa.__file__, good], capture_output=True, text=True)
        assert r.returncode == 0 and json.loads(r.stdout)["n"] == 40
        bad = os.path.join(d, "b.csv")
        with open(bad, "w") as f:
            f.write("ref,answer\n0,1\n")
        r = subprocess.run([sys.executable, fa.__file__, bad], capture_output=True, text=True)
        assert r.returncode == 2 and "cand" in r.stderr and "Traceback" not in r.stderr
        bad2 = os.path.join(d, "c.csv")
        with open(bad2, "w") as f:
            f.write("ref,cand,margin\n0,1,x\n1,1,0.2\n")
        r = subprocess.run([sys.executable, fa.__file__, bad2], capture_output=True, text=True)
        assert r.returncode == 2 and "margin" in r.stderr


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = failed = 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
            print(f"ok    {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
