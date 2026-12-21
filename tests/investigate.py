"""Active synthesis: our own investigation of one candidate, bounded at four rounds.

SLM Fine-Tuning, issue 29 (2026-12-17), theme "quantized-answer-flips" (builds, GPUs and bit widths each change
individual answers while average scores barely move; changes cluster at 4 bits, in less-resourced languages and
on low-margin answers). Our own simulations, not peer reviewed, not evidence for the theme's grade.

Opening question: when a team compares a quantized small model with the full-precision model it tested, answer
by answer, can a paired audit (the share of changed answers with an interval, a review list ranked by the
reference model's margin, a margin-standardised comparison of slices, and a check of a second build) tell how
many answers changed and where, and when does it mislead? We set no expected answer. Each round's question was
chosen after reading the previous round's result, and every round is reported.

Run everything:   python investigate.py
Run one round:    python investigate.py R2
Faster, rougher:  python investigate.py --scale 0.25      (numpy only; also runs in the browser)

Setting: multiple-choice items with four options. The reference (full-precision) model has a score for each
option; its answer is the top option and its margin is the gap between its top two scores. A quantized copy adds
noise to every score (a small scale stands in for 8 bits, a larger one for 4 bits); its answer can change when
the noise beats the margin. Slice A stands in for a well-resourced language (wider margins, higher accuracy),
slice B for a less-resourced one. changed_summary(), wilson(), mcnemar_exact(), margin_threshold(),
standardised_excess() and build_overlap() are the functions the tool flip_audit.py packages; the tests check
that the tool reproduces them exactly.
"""
import json, sys, time, hashlib
from math import comb
import numpy as np

SEED, SCALE = 20261217, 1.0
K = 4                       # options per item
SLICES = {"A": (2.0, 3.0), "B": (1.5, 1.6)}   # (option score sd, mean advantage of the gold option)
SIGMA8, SIGMA4 = 0.08, 0.5  # quantization noise on every option score: "8-bit-like" and "4-bit-like"
N_ITEMS = 1800              # items per slice in an audit, as in the paired Ukrainian and English study


def reps(n):
    return max(20, int(n * SCALE))


def pop(n):
    return max(20000, int(n * SCALE))


# ---------- the shared audit functions (packaged by the tool) ----------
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


# ---------- simulation ----------
def draw_items(rng, n, sl):
    sd, adv = SLICES[sl]
    z = rng.normal(0.0, sd, (n, K))
    gold = rng.integers(0, K, n)
    z[np.arange(n), gold] += rng.normal(adv, 1.0, n)
    return z, gold


def quantize(rng, z, sigma, gold=None, gold_shift=0.0, frag=None):
    """Add quantization noise to every option score. frag: per-item multiplier of the noise scale."""
    e = rng.normal(0.0, 1.0, z.shape) * sigma
    if frag is not None:
        e = e * frag[:, None]
    q = z + e
    if gold_shift and gold is not None:
        q[np.arange(len(z)), gold] += gold_shift
    return q


def fragility(rng, n, p, mult):
    """A share p of items is fragile (noise scale times mult); the rest is rescaled so the mean noise
    variance is unchanged."""
    f = np.where(rng.random(n) < p, mult, 1.0)
    base = np.sqrt(1.0 / ((1 - p) + p * mult ** 2))
    return f * base


def wilson_ci(k, n):
    lo, hi = wilson(k, n)
    return {"lo": round(lo, 6), "hi": round(hi, 6)}


# ---------- rounds ----------
def R1(rng):
    """Does the accuracy change notice what the changed share sees, and does the changed share's interval cover
    the truth?"""
    R = reps(400)
    scen = {"q8": (SIGMA8, 0.0), "q4": (SIGMA4, 0.0), "q4_loss": (SIGMA4, -0.15)}
    out = {"reps": R, "n_items": N_ITEMS, "truth": {}, "acc_sig": {}, "acc_sig_ci95": {}, "cover": {},
           "cover_ci95": {}, "mean_changed": {}, "mean_abs_acc_change": {},
           "changed_exceeds_5x_acc": {}}
    for sl in ("A", "B"):
        for name, (sig, shift) in scen.items():
            key = f"{sl}_{name}"
            zt, gt = draw_items(rng, pop(400000), sl)
            qt = quantize(rng, zt, sig, gt, shift)
            ra, qa = zt.argmax(1), qt.argmax(1)
            true_ch = float((ra != qa).mean())
            true_dacc = float((qa == gt).mean() - (ra == gt).mean())
            out["truth"][key] = {"changed": round(true_ch, 6), "acc_change": round(true_dacc, 6)}
            sig_n = cov = 0
            chs, dacc, big = [], [], 0
            for _ in range(R):
                z, g = draw_items(rng, N_ITEMS, sl)
                q = quantize(rng, z, sig, g, shift)
                s = changed_summary(z.argmax(1), q.argmax(1), g)
                sig_n += s["mcnemar_p"] < 0.05
                cov += s["changed_lo"] <= true_ch <= s["changed_hi"]
                chs.append(s["changed_share"])
                dacc.append(abs(s["acc_change"]))
                big += s["changed_share"] > 5 * abs(s["acc_change"])
            out["acc_sig"][key] = round(sig_n / R, 6)
            out["acc_sig_ci95"][key] = wilson_ci(sig_n, R)
            out["cover"][key] = round(cov / R, 6)
            out["cover_ci95"][key] = wilson_ci(cov, R)
            out["mean_changed"][key] = round(float(np.mean(chs)), 6)
            out["mean_abs_acc_change"][key] = round(float(np.mean(dacc)), 6)
            out["changed_exceeds_5x_acc"][key] = round(big / R, 6)
    return out


def R2(rng):
    """Does a review list ranked by the reference model's margin catch the answers a 4-bit copy changes, when
    changes are driven by margin and when some items are fragile regardless of margin?"""
    R = reps(100)
    budgets = (0.1, 0.2, 0.3)
    models = {"margin": None, "fragile": (0.1, 4.0), "fragile_strong": (0.03, 10.0)}
    out = {"reps": R, "n_items": N_ITEMS, "pop": pop(200000), "changed": {}, "recall": {}, "recall_p05": {},
           "recall_p95": {}, "reviewed_share": {}, "precision": {}, "oracle_recall": {}}
    for sl in ("A", "B"):
        for mname, fr in models.items():
            key = f"{sl}_{mname}"
            P = pop(200000)
            zt, gt = draw_items(rng, P, sl)
            ft = fragility(rng, P, *fr) if fr else np.ones(P)
            qt = quantize(rng, zt, SIGMA4, frag=ft)
            mt = margins(zt)
            flip = zt.argmax(1) != qt.argmax(1)
            out["changed"][key] = round(float(flip.mean()), 6)
            proxy = mt / ft
            for b in budgets:
                bk = f"{key}_b{int(b * 100)}"
                rec, rev, prec = [], [], []
                for _ in range(R):
                    z, _g = draw_items(rng, N_ITEMS, sl)
                    t = margin_threshold(margins(z), b)
                    sel = mt < t
                    rec.append(flip[sel].sum() / flip.sum())
                    rev.append(sel.mean())
                    prec.append(flip[sel].mean())
                rec = np.array(rec)
                out["recall"][bk] = round(float(rec.mean()), 6)
                out["recall_p05"][bk] = round(float(np.quantile(rec, 0.05)), 6)
                out["recall_p95"][bk] = round(float(np.quantile(rec, 0.95)), 6)
                out["reviewed_share"][bk] = round(float(np.mean(rev)), 6)
                out["precision"][bk] = round(float(np.mean(prec)), 6)
                osel = proxy < np.quantile(proxy, b)
                out["oracle_recall"][bk] = round(float(flip[osel].sum() / flip.sum()), 6)
    return out


def _pop_std(fa, ma, fb, mb, n_strata):
    edges = strata_edges(np.concatenate([ma, mb]), n_strata)
    sa = np.searchsorted(edges, ma, side="right")
    sb = np.searchsorted(edges, mb, side="right")
    w = np.bincount(np.concatenate([sa, sb]), minlength=n_strata) / (len(sa) + len(sb))
    return _std_core(fa.astype(float), sa, fb.astype(float), sb, w, n_strata)


def R3(rng):
    """Does standardising for the reference margin separate a slice that is merely less certain from a slice
    that the quantized copy treats worse?"""
    R = reps(150)
    BOOT = 300
    strata = (5, 10, 20)
    scen = {"same": 1.0, "extra": 1.25}
    out = {"reps": R, "boot": BOOT, "n_items": N_ITEMS, "truth": {}, "raw_mean": {}, "raw_above": {},
           "std_mean": {}, "std_above": {}, "std_above_ci95": {}, "std_below": {}}
    for name, mult in scen.items():
        P = pop(400000)
        za, _ = draw_items(rng, P, "A")
        zb, _ = draw_items(rng, P, "B")
        fa = za.argmax(1) != quantize(rng, za, SIGMA4).argmax(1)
        fb = zb.argmax(1) != quantize(rng, zb, SIGMA4 * mult).argmax(1)
        ma, mb = margins(za), margins(zb)
        tr = {"raw": round(float(fb.mean() - fa.mean()), 6), "fine50": round(_pop_std(fa, ma, fb, mb, 50), 6),
              "median_margin_A": round(float(np.median(ma)), 4), "median_margin_B": round(float(np.median(mb)), 4)}
        # mechanism check: at equal top-two margin (0.2 to 0.4), how far the third option sits below the top
        for sl, z, m in (("A", za, ma), ("B", zb, mb)):
            srt = np.sort(z, axis=1)
            band = (m >= 0.2) & (m < 0.4)
            tr[f"gap13_band_{sl}"] = round(float(np.median(srt[band, -1] - srt[band, -3])), 4)
        for ns in strata:
            tr[f"s{ns}"] = round(_pop_std(fa, ma, fb, mb, ns), 6)
        out["truth"][name] = tr
        acc = {ns: [] for ns in strata}
        raws = []
        for r in range(R):
            za_, _ = draw_items(rng, N_ITEMS, "A")
            zb_, _ = draw_items(rng, N_ITEMS, "B")
            fa_ = za_.argmax(1) != quantize(rng, za_, SIGMA4).argmax(1)
            fb_ = zb_.argmax(1) != quantize(rng, zb_, SIGMA4 * mult).argmax(1)
            ma_, mb_ = margins(za_), margins(zb_)
            bseed = int(rng.integers(0, 2 ** 31))
            for ns in strata:
                e = standardised_excess(fa_, ma_, fb_, mb_, n_strata=ns, boot=BOOT, seed=bseed)
                acc[ns].append((e["std"], e["std_lo"] > 0, e["std_hi"] < 0))
                if ns == strata[0]:
                    raws.append((e["raw"], e["raw_lo"] > 0))
        out["raw_mean"][name] = round(float(np.mean([x[0] for x in raws])), 6)
        out["raw_above"][name] = round(float(np.mean([x[1] for x in raws])), 6)
        for ns in strata:
            k = f"{name}_s{ns}"
            a = np.array(acc[ns], dtype=float)
            out["std_mean"][k] = round(float(a[:, 0].mean()), 6)
            out["std_above"][k] = round(float(a[:, 1].mean()), 6)
            out["std_above_ci95"][k] = wilson_ci(int(a[:, 1].sum()), R)
            out["std_below"][k] = round(float(a[:, 2].mean()), 6)
    return out


def R4(rng):
    """Does an audit of one quantized file speak for another build of the same recipe?"""
    R = reps(200)
    scen = {"rho1_tau0": (1.0, 0.0), "rho05_tau0": (0.5, 0.0), "rho0_tau0": (0.0, 0.0),
            "rho05_tau03": (0.5, 0.3)}
    P = pop(200000)
    zt, _ = draw_items(rng, P, "A")
    et = rng.normal(0.0, 1.0, zt.shape)
    grid = np.exp(np.linspace(np.log(0.1), np.log(2.0), 61))
    curve = np.array([(zt.argmax(1) != (zt + g * et).argmax(1)).mean() for g in grid])
    out = {"reps": R, "n_items": N_ITEMS, "pop": P, "true_changed_sigma4": round(float(np.interp(SIGMA4, grid, curve)), 6),
           "cover_b": {}, "cover_b_ci95": {}, "disagree_share": {}, "b_in_a": {}, "margin_same_budget": {},
           "b_rate_p05": {}, "b_rate_p95": {}}
    for name, (rho, tau) in scen.items():
        cov, dis, bina, msb, rates = 0, [], [], [], []
        for _ in range(R):
            z, _g = draw_items(rng, N_ITEMS, "A")
            ref = z.argmax(1)
            shared = rng.normal(0.0, 1.0, z.shape)
            sa = SIGMA4 * np.exp(tau * rng.normal())
            sb = SIGMA4 * np.exp(tau * rng.normal())
            ea = np.sqrt(rho) * shared + np.sqrt(1 - rho) * rng.normal(0.0, 1.0, z.shape)
            eb = np.sqrt(rho) * shared + np.sqrt(1 - rho) * rng.normal(0.0, 1.0, z.shape)
            a = (z + sa * ea).argmax(1)
            b = (z + sb * eb).argmax(1)
            s = changed_summary(ref, a)
            tb = float(np.interp(sb, grid, curve))
            rates.append(tb)
            cov += s["changed_lo"] <= tb <= s["changed_hi"]
            o = build_overlap(ref, a, b)
            dis.append(o["builds_disagree_share"])
            bina.append(o["b_changed_also_in_a"])
            m = margins(z)
            k = int((a != ref).sum())
            sel = np.argsort(m, kind="stable")[:k]
            cb = b != ref
            msb.append(cb[sel].sum() / max(1, cb.sum()))
        out["cover_b"][name] = round(cov / R, 6)
        out["cover_b_ci95"][name] = wilson_ci(cov, R)
        out["disagree_share"][name] = round(float(np.mean(dis)), 6)
        out["b_in_a"][name] = round(float(np.nanmean(bina)), 6)
        out["margin_same_budget"][name] = round(float(np.mean(msb)), 6)
        out["b_rate_p05"][name] = round(float(np.quantile(rates, 0.05)), 6)
        out["b_rate_p95"][name] = round(float(np.quantile(rates, 0.95)), 6)
    return out


ROUNDS = {"R1": R1, "R2": R2, "R3": R3, "R4": R4}


def main(args):
    global SCALE
    if "--scale" in args:
        i = args.index("--scale")
        SCALE = float(args[i + 1])
        args = args[:i] + args[i + 2:]
    which = args or list(ROUNDS)
    code = open(__file__, encoding="utf-8").read()
    res = {}
    t0 = time.time()
    for r in which:
        rng = np.random.default_rng([SEED, int(r[1:])])
        res[r] = ROUNDS[r](rng)
    out = {"seed": SEED, "scale": SCALE, "code_sha256": hashlib.sha256(code.encode()).hexdigest(),
           "runtime_seconds": round(time.time() - t0, 1), "results": res}
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
