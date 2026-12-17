"""Statistics for an ablation screen: per-arm means over seeds, paired differences, bootstrap winner odds.

Pure Python on purpose (the driver doesn't install numpy for this). Every number the report shows comes from here.

The design is paired: seed s fixes the prompt order and the LoRA initialization, so arm (agg A, seed s) and
arm (agg B, seed s) saw the same prompts. Differences are taken within a seed, then averaged over seeds.
"""

from __future__ import annotations

import math
import random
import statistics
from itertools import combinations

# Student t quantiles for df = 1..30 (two-sided 95% and one-sided 80%), then the normal limit.
_T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
         2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]
_T80 = [1.376, 1.061, 0.978, 0.941, 0.920, 0.906, 0.896, 0.889, 0.883, 0.879, 0.876, 0.873, 0.870, 0.868, 0.866,
        0.865, 0.863, 0.862, 0.861, 0.860, 0.859, 0.858, 0.858, 0.857, 0.856, 0.856, 0.855, 0.855, 0.854, 0.854]


def t975(df: int) -> float:
    return _T975[df - 1] if 1 <= df <= 30 else 1.960


def t80(df: int) -> float:
    return _T80[df - 1] if 1 <= df <= 30 else 0.842


def kendall_tau(a: list[str], b: list[str]) -> float:
    """Kendall's τ between two rankings of the same items (best first)."""
    pos = {x: i for i, x in enumerate(b)}
    pairs = list(combinations(a, 2))
    return sum(1 if pos[x] < pos[y] else -1 for x, y in pairs) / len(pairs) if pairs else 1.0


def mean_ci(xs: list[float]) -> tuple[float, float, float]:
    """(mean, sample SD, 95% CI half-width) of a small sample."""
    m = statistics.fmean(xs)
    if len(xs) < 2:
        return m, float("nan"), float("nan")
    sd = statistics.stdev(xs)
    return m, sd, t975(len(xs) - 1) * sd / math.sqrt(len(xs))


def analyze(acc: dict[str, dict[str, dict[int, float]]], reference: str = "full", n_boot: int = 4000,
            seed: int = 0) -> dict:
    """acc[family][agg][seed] = held-out accuracy (0..1). Returns everything the report needs, in points.

    family is "full" or "lora-r<rank>". The reference family is the one a screen is trying to reproduce.
    """
    fams = list(acc)
    aggs = sorted({a for f in fams for a in acc[f]})
    out: dict = {"families": fams, "aggs": aggs, "reference": reference, "per_family": {}}

    for f in fams:
        cells = {}
        for a in aggs:
            xs = [100 * v for _, v in sorted(acc[f].get(a, {}).items())]
            if xs:
                m, sd, hw = mean_ci(xs)
                cells[a] = {"mean": m, "sd": sd, "ci": hw, "n": len(xs), "seeds": xs}
        ranking = sorted(cells, key=lambda a: -cells[a]["mean"])
        pairs = []
        for a, b in combinations(aggs, 2):
            common = sorted(set(acc[f].get(a, {})) & set(acc[f].get(b, {})))
            d = [100 * (acc[f][a][s] - acc[f][b][s]) for s in common]
            if len(d) >= 2:
                m, sd, hw = mean_ci(d)
                pairs.append({"a": a, "b": b, "mean": m, "sd": sd, "ci": hw, "n": len(d),
                              "resolved": abs(m) > hw})
        # Seed noise: SD of one arm's accuracy across seeds, pooled over the aggregations.
        variances = [c["sd"] ** 2 for c in cells.values() if c["n"] >= 2]
        seed_sd = math.sqrt(statistics.fmean(variances)) if variances else float("nan")
        # Noise of a paired difference, pooled over pairs; and what that resolves with this many seeds.
        dvars = [p["sd"] ** 2 for p in pairs]
        diff_sd = math.sqrt(statistics.fmean(dvars)) if dvars else float("nan")
        n = min((c["n"] for c in cells.values()), default=0)
        mde = (t975(n - 1) + t80(n - 1)) * diff_sd / math.sqrt(n) if n >= 2 else float("nan")
        out["per_family"][f] = {"cells": cells, "ranking": ranking, "pairs": pairs, "seed_sd": seed_sd,
                                "diff_sd": diff_sd, "n_seeds": n, "mde": mde}

    # Bootstrap over seeds, resampling the same seeds for every family and aggregation (keeps the pairing).
    seeds = sorted(set.intersection(*[set(acc[f].get(a, {})) for f in fams for a in aggs])) if fams else []
    rng = random.Random(seed)
    wins = {f: {a: 0 for a in aggs} for f in fams}
    agree = {f: 0 for f in fams}
    taus = {f: [] for f in fams}
    if len(seeds) >= 2 and reference in fams:
        for _ in range(n_boot):
            draw = [rng.choice(seeds) for _ in seeds]
            rank = {f: sorted(aggs, key=lambda a: -statistics.fmean(acc[f][a][s] for s in draw)) for f in fams}
            for f in fams:
                wins[f][rank[f][0]] += 1
                agree[f] += rank[f][0] == rank[reference][0]
                taus[f].append(kendall_tau(rank[f], rank[reference]))
        for f in fams:
            pf = out["per_family"][f]
            pf["p_win"] = {a: wins[f][a] / n_boot for a in aggs}
            pf["p_same_winner"] = agree[f] / n_boot
            pf["mean_tau"] = statistics.fmean(taus[f])
    out["paired_seeds"] = seeds

    ref = out["per_family"].get(reference)
    if ref:
        for f in fams:
            pf = out["per_family"][f]
            pf["tau_observed"] = kendall_tau(pf["ranking"], ref["ranking"]) \
                if len(pf["ranking"]) == len(ref["ranking"]) == len(aggs) else float("nan")
            pf["same_winner_observed"] = bool(pf["ranking"]) and pf["ranking"][0] == ref["ranking"][0]
            # Pairwise sign agreement with the reference, and how many of the reference's pairs are resolved.
            ref_pairs = {(p["a"], p["b"]): p for p in ref["pairs"]}
            pf["sign_agree"] = sum(1 for p in pf["pairs"] if (p["a"], p["b"]) in ref_pairs
                                   and (p["mean"] > 0) == (ref_pairs[(p["a"], p["b"])]["mean"] > 0))
    return out


def seeds_needed(effect: float, diff_sd: float) -> int:
    """Seeds per arm for a paired comparison to resolve `effect` points at 95%/80% power (normal approx)."""
    if not (effect > 0 and diff_sd > 0):
        return 0
    return max(2, math.ceil(((1.960 + 0.842) * diff_sd / effect) ** 2))
