"""flip_audit 0.1.0: answer-by-answer audit of a quantized (or otherwise changed) model against its reference.

Prototype from the Science of Insight case study "quantized-answer-flips" (SLM Fine-Tuning, 2026-12-17).
Tested only in that study's simulations; not tested on real models.

What it does
  Takes, for the same items, the reference model's answer and the candidate's answer (for example the
  full-precision model and its 4-bit file), and optionally the correct answer, the reference model's margin
  between its top two options, a slice label per item (for example the language) and the answers of a second
  build of the same quantized recipe. Returns:
    * the share of changed answers with a Wilson 95% interval, and with gold answers the counts that turned
      right, turned wrong and moved between wrong options, the accuracy change with a paired interval and the
      exact McNemar p-value;
    * the same, computed within each slice (never pooled across slices);
    * a review list: the items whose reference margin falls below the threshold that sends a chosen share of
      items to review (per slice when slices are given);
    * for each slice against a base slice, the raw difference in changed share and the difference standardised
      over strata of the reference margin, each with a 95% bootstrap interval;
    * with a second build, how many items the two builds answer differently and the share of the second
      build's changed answers that the first build also changed;
    * plain-language warnings.

When to trust it (in the study's simulations)
  * The changed share's interval covered the true rate in about 95% of audits of 1,800 items, while the
    accuracy change missed most of what changed.
  * Reviewing the lowest-margin items caught most changed answers when changes were driven by the margin. With
    items that are fragile for reasons the margin does not see, the margin list fell short of a ranking that
    sees each item's fragility (at a 30% budget, 89% of changes against 100% in the study's slice A), and no
    team can see that ranking. The margin list cannot rank such items higher.

When not to trust it
  * It audits the exact file and hardware you ran. In the study, when two builds of one recipe differed, the
    first build's interval covered the second build's true changed share in only about a third of audits once
    the builds' noise scales also differed. Rerun it on the file you serve; give a second build to see the spread.
  * A positive margin-standardised slice difference is not proof that quantization treats that slice worse:
    in the study it stayed slightly above zero when the noise was identical, because answer stability depends
    on more than the top-two margin. Read it as a flag, not a verdict.
  * It assumes items are independent; with paired translations, intervals from separate resampling of each
    slice are conservative for the difference. The bootstrap intervals are percentile intervals, and an
    interval lying above zero is a one-sided reading.
  * Multiple-choice answers only. It does not judge free text.

Python:
    import flip_audit as fa
    out = fa.audit(ref, cand, gold=gold, ref_margin=margin, slices=lang, review_budget=0.2, build_b=other)
    print(out["overall"]["changed_share"], out["warnings"])

Command line (CSV with columns ref, cand and optionally gold, margin, slice, build_b):
    python flip_audit.py answers.csv --budget 0.2 --base-slice en
"""
import csv
import json
import sys
from math import comb

import numpy as np

__version__ = "0.1.0"


# ---------- core functions (identical to those in investigate.py) ----------
def wilson(k, n, z=1.959964):
    """Wilson 95% interval for k successes out of n."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2.0 ** n
    return float(min(1.0, 2 * tail))


def changed_summary(ref, cand, gold=None):
    """Answer-by-answer comparison of a candidate (for example quantized) model with its reference.
    ref, cand: chosen option per item; gold: correct option per item (optional).
    Returns the changed share with a Wilson interval and, with gold, the counts of answers that turned right
    (gained), turned wrong (lost) and moved between wrong options, the accuracy change with a paired normal
    interval, and the exact McNemar p-value on gained against lost."""
    ref = np.asarray(ref)
    cand = np.asarray(cand)
    n = len(ref)
    ch = ref != cand
    k = int(ch.sum())
    lo, hi = wilson(k, n)
    out = {"n": n, "changed": k, "changed_share": k / n, "changed_lo": lo, "changed_hi": hi}
    if gold is not None:
        gold = np.asarray(gold)
        r_ok, c_ok = ref == gold, cand == gold
        g = int((~r_ok & c_ok).sum())
        l = int((r_ok & ~c_ok).sum())
        w = int((~r_ok & ~c_ok & ch).sum())
        d = c_ok.astype(float) - r_ok.astype(float)
        se = d.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
        out.update({"gained": g, "lost": l, "wrong_to_wrong": w, "acc_ref": float(r_ok.mean()),
                    "acc_change": float(d.mean()), "acc_change_lo": float(d.mean() - 1.959964 * se),
                    "acc_change_hi": float(d.mean() + 1.959964 * se), "mcnemar_p": mcnemar_exact(g, l),
                    "lost_of_ref_correct": l / max(1, int(r_ok.sum()))})
    return out


def margins(scores):
    """Gap between the top two option scores of each item (the reference model's margin)."""
    s = np.sort(np.asarray(scores, dtype=float), axis=1)
    return s[:, -1] - s[:, -2]


def margin_threshold(ref_margin, budget):
    """The margin below which a share `budget` of the audit items falls: items under it go to review."""
    return float(np.quantile(np.asarray(ref_margin, dtype=float), budget))


def strata_edges(m_pooled, n_strata):
    """Inner cut points at the quantiles of the pooled margins (as in the paired-language study)."""
    return np.quantile(m_pooled, np.linspace(0, 1, n_strata + 1)[1:-1])


def _std_core(fa, sa, fb, sb, w, n_strata):
    ca = np.bincount(sa, minlength=n_strata)
    cb = np.bincount(sb, minlength=n_strata)
    ra = np.bincount(sa, weights=fa, minlength=n_strata) / np.maximum(ca, 1)
    rb = np.bincount(sb, weights=fb, minlength=n_strata) / np.maximum(cb, 1)
    ok = (ca > 0) & (cb > 0)
    ww = w * ok
    if ww.sum() == 0:  # no stratum holds items from both slices
        return float("nan")
    return float(((rb - ra) * ww).sum() / ww.sum())


def standardised_excess(flip_a, m_a, flip_b, m_b, n_strata=5, boot=400, seed=0):
    """Slice B minus slice A share of changed answers, raw and standardised over strata of the reference
    margin (strata at the quantiles of both slices' margins, weighted by the pooled share of items in each
    stratum, cut points held fixed). Rates are computed within each slice; only the weights are pooled.
    95% percentile intervals from a bootstrap that resamples each slice's items separately."""
    fa = np.asarray(flip_a, dtype=float)
    fb = np.asarray(flip_b, dtype=float)
    m_a = np.asarray(m_a, dtype=float)
    m_b = np.asarray(m_b, dtype=float)
    edges = strata_edges(np.concatenate([m_a, m_b]), n_strata)
    sa = np.searchsorted(edges, m_a, side="right")
    sb = np.searchsorted(edges, m_b, side="right")
    w = np.bincount(np.concatenate([sa, sb]), minlength=n_strata) / (len(sa) + len(sb))
    raw = float(fb.mean() - fa.mean())
    std = _std_core(fa, sa, fb, sb, w, n_strata)
    rng = np.random.default_rng(seed)
    na, nb = len(fa), len(fb)
    raws, stds = np.empty(boot), np.empty(boot)
    for t in range(boot):
        ia = rng.integers(0, na, na)
        ib = rng.integers(0, nb, nb)
        wa, wb = sa[ia], sb[ib]
        wt = (np.bincount(wa, minlength=n_strata) + np.bincount(wb, minlength=n_strata)) / (na + nb)
        raws[t] = fb[ib].mean() - fa[ia].mean()
        stds[t] = _std_core(fa[ia], wa, fb[ib], wb, wt, n_strata)
    return {"raw": raw, "raw_lo": float(np.quantile(raws, 0.025)), "raw_hi": float(np.quantile(raws, 0.975)),
            "std": std, "std_lo": float(np.quantile(stds, 0.025)), "std_hi": float(np.quantile(stds, 0.975)),
            "n_strata": n_strata}


def build_overlap(ref, build_a, build_b):
    """Two builds of the same quantized recipe against one reference: how many items the builds answer
    differently from each other, and the share of build B's changed answers that build A also changed."""
    ref, a, b = np.asarray(ref), np.asarray(build_a), np.asarray(build_b)
    ca, cb = a != ref, b != ref
    nb = int(cb.sum())
    return {"builds_disagree": int((a != b).sum()), "builds_disagree_share": float((a != b).mean()),
            "b_changed": nb, "b_changed_also_in_a": float((ca & cb).sum() / nb) if nb else float("nan")}


# ---------- the audit ----------
def _vec(x, name, n=None):
    if x is None:
        return None
    a = np.asarray(x)
    if a.ndim != 1:
        raise ValueError(f"{name} must be one value per item (a 1-D sequence)")
    if n is not None and len(a) != n:
        raise ValueError(f"{name} has {len(a)} items; ref has {n}")
    return a


def audit(ref, cand, gold=None, ref_margin=None, slices=None, review_budget=0.2, build_b=None,
          base_slice=None, n_strata=5, boot=400, seed=0):
    """Audit a candidate model's answers against its reference, item by item. See the module docstring."""
    ref = _vec(ref, "ref")
    if ref is None or len(ref) < 2:
        raise ValueError("need at least two items")
    if cand is None:
        raise ValueError("cand is required: the candidate model's answer for every item")
    n = len(ref)
    cand = _vec(cand, "cand", n)
    gold = _vec(gold, "gold", n)
    build_b = _vec(build_b, "build_b", n)
    slices = _vec(slices, "slices", n)
    kinds = {name: ("text" if a.dtype.kind in "USO" else "number")
             for name, a in (("ref", ref), ("cand", cand), ("gold", gold), ("build_b", build_b)) if a is not None}
    if len(set(kinds.values())) > 1:
        raise ValueError("answer labels must all be the same kind (all text or all numbers); got "
                         + ", ".join(f"{k} as {v}" for k, v in kinds.items())
                         + ". Mixed kinds would make every item count as changed.")
    if ref_margin is not None:
        ref_margin = _vec(ref_margin, "ref_margin", n).astype(float)
        if not np.all(np.isfinite(ref_margin)) or np.any(ref_margin < 0):
            raise ValueError("ref_margin must be finite and not negative (the gap between the top two scores)")
    if isinstance(review_budget, (bool, np.bool_)) or not isinstance(review_budget, (int, float, np.integer, np.floating)) \
            or not 0 < review_budget < 1:
        raise ValueError("review_budget must be a share between 0 and 1")
    if isinstance(n_strata, bool) or not isinstance(n_strata, (int, np.integer)) or n_strata < 2:
        raise ValueError("n_strata must be a whole number of at least 2")
    if isinstance(boot, bool) or not isinstance(boot, (int, np.integer)) or boot < 100:
        raise ValueError("boot must be a whole number of at least 100")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a whole number of 0 or more")

    out = {"version": __version__, "n": n, "overall": changed_summary(ref, cand, gold), "warnings": []}
    W = out["warnings"]
    ov = out["overall"]
    if gold is not None and ov["changed_share"] > 0 and abs(ov["acc_change"]) < ov["changed_share"] / 3:
        W.append(f"{ov['changed']} of {n} answers changed while accuracy moved by {100 * ov['acc_change']:.1f} "
                 "points: the accuracy change hides most of what changed.")
    groups = {}
    if slices is not None:
        labels = [str(s) for s in slices]
        names = sorted(set(labels))
        lab = np.array(labels)
        for s in names:
            groups[s] = np.flatnonzero(lab == s)
        out["slices"] = {s: changed_summary(ref[ix], cand[ix], None if gold is None else gold[ix])
                         for s, ix in groups.items()}
    if ref_margin is not None:
        review = np.zeros(n, dtype=bool)
        thr = {}
        for s, ix in (groups.items() if groups else [("all", np.arange(n))]):
            t = margin_threshold(ref_margin[ix], review_budget)
            thr[s] = t
            review[ix] = ref_margin[ix] < t
        ch = ref != cand
        out["review"] = {"budget": review_budget, "threshold": thr, "items": np.flatnonzero(review).tolist(),
                         "reviewed": int(review.sum()),
                         "changed_caught_here": float(ch[review].sum() / ch.sum()) if ch.sum() else float("nan")}
        if review.sum() < 0.5 * review_budget * n:
            W.append(f"The review list holds {int(review.sum())} items, well under the budget of about "
                     f"{round(review_budget * n)}: many items share the same margin (ties at the threshold are "
                     "not reviewed). Check the margins.")
        W.append("The review list ranks by the reference margin; items that change for other reasons are not "
                 "ranked higher. 'changed_caught_here' is measured on this audit's own items, not on new traffic.")
        if groups and len(groups) > 1:
            base = base_slice if base_slice is not None else sorted(groups)[0]
            base = str(base)
            if base not in groups:
                raise ValueError(f"base_slice {base!r} is not one of the slices {sorted(groups)}")
            flips = (ref != cand).astype(float)
            out["slice_excess"] = {}
            for s, ix in groups.items():
                if s == base:
                    continue
                ia = groups[base]
                if min(len(ia), len(ix)) < 2 * n_strata:
                    W.append(f"slice {s!r} or the base slice has fewer than {2 * n_strata} items; no standardised "
                             "comparison.")
                    continue
                e = standardised_excess(flips[ia], ref_margin[ia], flips[ix], ref_margin[ix],
                                        n_strata=int(n_strata), boot=int(boot), seed=int(seed))
                out["slice_excess"][s] = e
                if e["std"] != e["std"]:
                    W.append(f"slice {s!r}: no margin stratum holds items from both {s!r} and {base!r}; no "
                             "standardised comparison.")
                elif e["std_lo"] > 0:
                    W.append(f"slice {s!r}: more answers changed than in {base!r} even after standardising for the "
                             "reference margin. A flag, not proof that quantization treats it worse: answer "
                             "stability depends on more than the top-two margin.")
    if build_b is not None:
        o = build_overlap(ref, cand, build_b)
        out["builds"] = o
        if o["builds_disagree"] > 0:
            W.append(f"The two builds answer {o['builds_disagree']} items differently: they are not the same model. "
                     "Audit the exact file and hardware you serve.")
    return out


# ---------- command line ----------
def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("the CSV has no rows")
    cols = rows[0].keys()
    for need in ("ref", "cand"):
        if need not in cols:
            raise ValueError(f"the CSV needs a column named {need!r}")
    get = lambda c: [r[c] for r in rows] if c in cols else None
    margin = get("margin")
    if margin is not None:
        try:
            margin = [float(x) for x in margin]
        except ValueError:
            raise ValueError("margin must be a number in every row")
    return dict(ref=get("ref"), cand=get("cand"), gold=get("gold"), ref_margin=margin, slices=get("slice"),
                build_b=get("build_b"))


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    if isinstance(x, float) and x != x:
        return None
    return x


def main(argv):
    import argparse
    p = argparse.ArgumentParser(description="Answer-by-answer audit of a quantized model against its reference.")
    p.add_argument("csv")
    p.add_argument("--budget", type=float, default=0.2)
    p.add_argument("--base-slice", default=None)
    p.add_argument("--strata", type=int, default=5)
    p.add_argument("--boot", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    try:
        data = _read_csv(a.csv)
        out = audit(**data, review_budget=a.budget, base_slice=a.base_slice, n_strata=a.strata, boot=a.boot,
                    seed=a.seed)
    except (ValueError, OSError) as e:
        print(f"flip_audit: {e}", file=sys.stderr)
        return 2
    if "review" in out:
        out["review"]["items"] = out["review"]["items"][:50]
    print(json.dumps(_clean(out), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
