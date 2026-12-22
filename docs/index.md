# quantized-answer-check

[![CI](https://github.com/The-Science-of-Insight/quantized-answer-check/actions/workflows/ci.yml/badge.svg)](https://github.com/The-Science-of-Insight/quantized-answer-check/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/soi-quantized-answer-check.svg)](https://pypi.org/project/soi-quantized-answer-check/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/The-Science-of-Insight/quantized-answer-check/blob/main/LICENSE)
![Status](https://img.shields.io/badge/status-prototype%2C%20simulation--tested-orange)

**In simulation, counting changed answers after quantization showed what accuracy hid.**

flip_audit is a Python tool: given the full-precision and quantized models' answers on the same items, and optionally correct answers, margins, slice labels and a second build, it returns the changed share with an interval, accuracy changes, a margin-ranked review list, slice comparisons and warnings. Use it before serving a quantized or rebuilt model. Tested only in simulation.

In its case study, and in the docstring below, this tool is called `flip_audit`. Import it as `quantized_answer_check`.

A product of [The Science of Insight](https://github.com/The-Science-of-Insight). It came out of a published
Small-model fine-tuning case study (2026-12-17): [overview](https://insight.agenticstandardmodel.ai/slm/2026-12-17/case/) · [paper](https://insight.agenticstandardmodel.ai/slm/2026-12-17/case/paper/) ·
[software](https://insight.agenticstandardmodel.ai/slm/2026-12-17/case/software/) · [knowledge graph](https://insight.agenticstandardmodel.ai/slm/2026-12-17/case/graph/).

## Install

```bash
pip install soi-quantized-answer-check
```

numpy is the only dependency (pandas optional). Python 3.10 or newer.

## Use

```python
import quantized_answer_check
```

```bash
quantized-answer-check --help          # or: python -m quantized_answer_check --help
```

| Function |
|---|
| `wilson(k, n, z=1.959964)` |
| `mcnemar_exact(b, c)` |
| `changed_summary(ref, cand, gold=None)` |
| `margins(scores)` |
| `margin_threshold(ref_margin, budget)` |
| `strata_edges(m_pooled, n_strata)` |
| `standardised_excess(flip_a, m_a, flip_b, m_b, n_strata=5, boot=400, seed=0)` |
| `build_overlap(ref, build_a, build_b)` |
| `audit(ref, cand, gold=None, ref_margin=None, slices=None, review_budget=0.2, build_b=None, base_slice=None, n_strata=5, boot=400, seed=0)` |

## Worked example

[docs/examples/walkthrough.ipynb](examples/walkthrough.ipynb) applies the tool to data outside its case study, step by step, with outputs.

## When to trust it

Every result from this tool is scoped to the case study's simulation. The docstring below, copied verbatim from the reviewed code, says when to trust it and when not to.

```text
flip_audit 0.1.0: answer-by-answer audit of a quantized (or otherwise changed) model against its reference.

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
```

## Tests

The tests re-run the case study's simulation and check every number matches the published results exactly
(same seed, same code hash), check the tool's functions agree with the investigation's, and check bad input is
refused. CI builds the wheel, installs it and tests the installed package on Python 3.10 to 3.13.

```bash
pip install -e ".[test]"
pytest                 # everything
pytest -m "not slow"   # skip the full simulation re-run
```

## Benchmarks

```bash
python benchmarks/bench.py
```

## Documentation

[https://the-science-of-insight.github.io/quantized-answer-check/](https://the-science-of-insight.github.io/quantized-answer-check/) (built from `docs/` with `mkdocs serve`).

## Releases

Tag `vX.Y.Z` matching the version in `pyproject.toml`; the release workflow tests the wheel and publishes it
to PyPI with trusted publishing.

## License

Apache 2.0. Copyright The Science of Insight.
