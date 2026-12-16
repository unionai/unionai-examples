"""HTML for the screen's Flyte report: live progress while arms run, then the results in four tabs.

Self-contained HTML and inline SVG (no scripts, no external assets), so it renders the same in the Union console
and when the report is downloaded.
"""

from __future__ import annotations

import html
import math
import statistics
import time

import flyte.report
import screen_stats

FAMILY_COLORS = {"full": "#0f172a", "lora-r16": "#d97706", "lora-r64": "#059669", "lora-r256": "#4f46e5"}
FALLBACK = ["#db2777", "#0891b2", "#65a30d", "#9333ea"]

CSS = """
<style>
.rs{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif;color:#0f172a;max-width:1180px;
    margin:0 auto;padding:8px 4px 32px;font-size:14px;line-height:1.5}
.rs h1{font-size:22px;margin:4px 0 2px;letter-spacing:-.01em}.rs h2{font-size:16px;margin:28px 0 10px}
.rs .sub{color:#475569;margin:0 0 14px}.rs .chips{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0 18px}
.rs .chip{background:#f1f5f9;border:1px solid #e2e8f0;border-radius:999px;padding:2px 10px;font-size:12px;color:#334155}
.rs .cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px}
.rs .card{border:1px solid #e2e8f0;border-radius:10px;padding:12px 14px;background:#fff;border-top:4px solid var(--c)}
.rs .card .k{font-size:12px;color:#64748b;text-transform:uppercase;letter-spacing:.04em}
.rs .card .v{font-size:20px;font-weight:650;margin:2px 0}.rs .card .d{font-size:12.5px;color:#475569}
.rs table{border-collapse:collapse;width:100%;font-size:13px;margin:6px 0 4px}
.rs th{text-align:left;font-weight:600;color:#475569;border-bottom:2px solid #e2e8f0;padding:6px 8px;white-space:nowrap}
.rs td{border-bottom:1px solid #f1f5f9;padding:5px 8px;vertical-align:middle;font-variant-numeric:tabular-nums}
.rs tr:hover td{background:#f8fafc}.rs .num{text-align:right}.rs .dim{color:#94a3b8}
.rs .badge{display:inline-block;border-radius:6px;padding:1px 7px;font-size:11.5px;font-weight:600}
.rs .ok{background:#dcfce7;color:#166534}.rs .no{background:#fee2e2;color:#991b1b}.rs .mid{background:#fef3c7;color:#92400e}
.rs .run{background:#dbeafe;color:#1e40af}.rs .sw{display:inline-block;width:10px;height:10px;border-radius:3px;
    margin-right:6px;vertical-align:-1px;background:var(--c)}
.rs .note{color:#475569;font-size:12.5px;max-width:900px}.rs svg text{font-family:inherit}
.rs .best{font-weight:700}.rs .pbar{display:inline-block;height:8px;border-radius:4px;background:var(--c);vertical-align:0}
</style>
"""


def color(fam: str, i: int = 0) -> str:
    return FAMILY_COLORS.get(fam, FALLBACK[i % len(FALLBACK)])


def esc(x) -> str:
    return html.escape(str(x))


def pct(x: float | None, d: int = 1) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{d}f}%"


def pts(x: float | None, d: int = 1, sign: bool = False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def short_model(m: str) -> str:
    return m.split("/")[-1]


def fam_label(f: str) -> str:
    return "full weight" if f == "full" else f"LoRA r={f.split('-r')[-1]}"


# --- progress -----------------------------------------------------------------------------------------


def _last_line(err: str | None) -> str:
    lines = (err or "").strip().splitlines()
    return lines[-1][:160] if lines else ""


class Progress:
    """Live table while the screen runs: one row per family, arms done / running / failed."""

    def __init__(self, model: str):
        self.model, self.t0 = model, time.time()
        self.arms: dict[str, dict] = {}

    def started(self, name: str, family: str) -> None:
        self.arms[name] = {"family": family, "state": "running", "acc": None, "err": None, "t": time.time()}

    def finished(self, name: str, acc: float | None, err: str | None) -> None:
        self.arms[name].update(state="done" if err is None else "failed", acc=acc, err=err, t=time.time())

    def failed_names(self) -> list[str]:
        return [n for n, a in self.arms.items() if a["state"] == "failed"]

    async def flush(self) -> None:
        fams: dict[str, dict[str, int]] = {}
        for a in self.arms.values():
            fams.setdefault(a["family"], {"running": 0, "done": 0, "failed": 0})[a["state"]] += 1
        rows = "".join(
            f"<tr><td><span class='sw' style='--c:{color(f, i)}'></span>{esc(fam_label(f))}</td>"
            f"<td class='num'>{c['done']}</td><td class='num'>{c['running']}</td><td class='num'>{c['failed']}</td></tr>"
            for i, (f, c) in enumerate(fams.items()))
        recent = sorted(((n, a) for n, a in self.arms.items() if a["state"] != "running"), key=lambda x: -x[1]["t"])[:12]
        ok, bad = "<span class='badge ok'>done</span>", "<span class='badge no'>failed</span>"
        rec = "".join(
            f"<tr><td>{esc(n)}</td><td>{ok if a['state'] == 'done' else bad}</td><td class='num'>{pct(a['acc'])}</td>"
            f"<td class='dim'>{esc(_last_line(a['err']))}</td></tr>"
            for n, a in recent)
        mins = (time.time() - self.t0) / 60
        body = (f"{CSS}<div class='rs'><h1>LoRA screen · {esc(short_model(self.model))}</h1>"
                f"<p class='sub'><span class='badge run'>running</span> {mins:.0f} min elapsed. "
                "Each family first sweeps its learning rate on the validation set, then trains every "
                "aggregation × seed at the chosen rate.</p>"
                "<table><tr><th>family</th><th class='num'>done</th><th class='num'>running</th>"
                f"<th class='num'>failed</th></tr>{rows}</table>"
                f"<h2>Latest arms</h2><table><tr><th>arm</th><th>state</th><th class='num'>test acc</th><th></th></tr>"
                f"{rec}</table></div>")
        flyte.report.get_tab("Summary").replace(body)
        await flyte.report.flush.aio()


# --- charts -------------------------------------------------------------------------------------------


def dot_plot(stats: dict, base_test: float) -> str:
    """One panel per family: a row per aggregation, a dot per seed, the mean and its 95% CI."""
    fams, aggs = stats["families"], stats["aggs"]
    vals = [x for f in fams for c in stats["per_family"][f]["cells"].values() for x in c["seeds"]]
    if not vals:
        return ""
    lo = math.floor(min(vals + [100 * base_test]) - 1)
    hi = math.ceil(max(vals + [100 * base_test]) + 1)
    pw, ph, left, top, rowh = 250, 0, 108, 34, 34
    ph = top + rowh * len(aggs) + 34
    W = left + len(fams) * (pw + 18)
    x = lambda v, k: left + k * (pw + 18) + (min(max(v, lo), hi) - lo) / (hi - lo) * pw  # noqa: E731 (clamped)
    parts = [f"<svg viewBox='0 0 {W} {ph}' width='100%' style='max-width:{W}px' role='img'>"]
    for j, a in enumerate(aggs):
        y = top + rowh * j + rowh / 2
        parts.append(f"<text x='{left - 10}' y='{y + 4}' text-anchor='end' font-size='12' fill='#334155'>{esc(a)}</text>")
    step = 5 if hi - lo > 12 else 2
    for k, f in enumerate(fams):
        c = color(f, k)
        x0 = x(lo, k)
        parts.append(f"<text x='{x0}' y='16' font-size='12.5' font-weight='600' fill='{c}'>{esc(fam_label(f))}</text>")
        parts.append(f"<rect x='{x0}' y='{top - 6}' width='{pw}' height='{rowh * len(aggs) + 6}' fill='#f8fafc' rx='6'/>")
        for t in range(math.ceil(lo / step) * step, hi + 1, step):
            parts.append(f"<line x1='{x(t, k)}' x2='{x(t, k)}' y1='{top - 6}' y2='{top + rowh * len(aggs)}' "
                         f"stroke='#e2e8f0'/><text x='{x(t, k)}' y='{top + rowh * len(aggs) + 16}' font-size='10.5' "
                         f"text-anchor='middle' fill='#94a3b8'>{t}</text>")
        bx = x(100 * base_test, k)
        parts.append(f"<line x1='{bx}' x2='{bx}' y1='{top - 6}' y2='{top + rowh * len(aggs)}' stroke='#94a3b8' "
                     "stroke-dasharray='3 3'/>")
        cells = stats["per_family"][f]["cells"]
        best = stats["per_family"][f]["ranking"][0] if stats["per_family"][f]["ranking"] else None
        for j, a in enumerate(aggs):
            if a not in cells:
                continue
            cell, y = cells[a], top + rowh * j + rowh / 2
            if cell["ci"] is not None and not math.isnan(cell["ci"]):
                parts.append(f"<line x1='{x(cell['mean'] - cell['ci'], k)}' x2='{x(cell['mean'] + cell['ci'], k)}' "
                             f"y1='{y}' y2='{y}' stroke='{c}' stroke-width='2' opacity='.45'/>")
            for i, v in enumerate(cell["seeds"]):
                jit = (i - (len(cell["seeds"]) - 1) / 2) * 2.2
                parts.append(f"<circle cx='{x(v, k)}' cy='{y + jit}' r='3.4' fill='white' stroke='{c}' stroke-width='1.4'/>")
            parts.append(f"<rect x='{x(cell['mean'], k) - 1.5}' y='{y - 9}' width='3' height='18' fill='{c}' rx='1'/>")
            if a == best:
                parts.append(f"<text x='{x(cell['mean'], k) + 6}' y='{y - 7}' font-size='10' fill='{c}'>★</text>")
    parts.append(f"<text x='{left}' y='{ph - 2}' font-size='10.5' fill='#94a3b8'>held-out accuracy (%) · dots = seeds · "
                 "bar = mean · line = 95% CI · dashed = base model · ★ = best mean</text></svg>")
    return "".join(parts)


def forest(mean: float, ci: float, scale: float, c: str) -> str:
    """A paired difference and its CI on a symmetric axis."""
    w, h, mid = 180, 18, 90
    sx = lambda v: mid + max(-1, min(1, v / scale)) * (w / 2 - 6)  # noqa: E731
    lo, hi = (mean - ci, mean + ci) if ci is not None and not math.isnan(ci) else (mean, mean)
    return (f"<svg width='{w}' height='{h}'><line x1='{mid}' x2='{mid}' y1='1' y2='{h - 1}' stroke='#cbd5e1'/>"
            f"<line x1='{sx(lo)}' x2='{sx(hi)}' y1='{h / 2}' y2='{h / 2}' stroke='{c}' stroke-width='2'/>"
            f"<circle cx='{sx(mean)}' cy='{h / 2}' r='3.5' fill='{c}'/></svg>")


def sparkline(ys: list[float], c: str, w: int = 120, h: int = 26) -> str:
    if len(ys) < 2:
        return ""
    lo, hi = min(ys), max(ys)
    span = (hi - lo) or 1
    path = " ".join(f"{'M' if i == 0 else 'L'}{i / (len(ys) - 1) * (w - 4) + 2:.1f},{h - 3 - (y - lo) / span * (h - 6):.1f}"
                    for i, y in enumerate(ys))
    return f"<svg width='{w}' height='{h}'><path d='{path}' fill='none' stroke='{c}' stroke-width='1.5'/></svg>"


def bar(p: float | None, c: str, w: int = 90) -> str:
    if p is None:
        return "—"
    return f"<span class='pbar' style='--c:{c};width:{max(2, p * w):.0f}px'></span> {100 * p:.0f}%"


# --- the final report ---------------------------------------------------------------------------------


def _verdict_cards(s, st) -> str:
    ref = st["per_family"].get("full")
    cards = []
    for k, f in enumerate(st["families"]):
        pf, c = st["per_family"][f], color(f, k)
        win = pf["ranking"][0] if pf["ranking"] else "—"
        pwin = (pf.get("p_win") or {}).get(win)
        if f == "full":
            d = f"wins {pct(pwin, 0)} of seed bootstraps" if pwin is not None else ""
        else:
            same = pf.get("p_same_winner")
            d = (f"same winner as full weight in {pct(same, 0)} of bootstraps · "
                 f"{pf.get('sign_agree', 0)}/{len(pf['pairs'])} pairwise signs agree") if ref else ""
        cards.append(f"<div class='card' style='--c:{c}'><div class='k'>{esc(fam_label(f))} · <span style='text-transform:none'>lr {s.chosen_lr.get(f, 0):g}</span></div>"
                     f"<div class='v'>{esc(win)}</div><div class='d'>{d}<br>seed SD {pts(pf['seed_sd'])} pts · "
                     f"{pf['n_seeds']} seeds</div></div>")
    return f"<div class='cards'>{''.join(cards)}</div>"


def _pairs_table(st) -> str:
    rows = []
    scale = max([abs(p["mean"]) + (p["ci"] or 0) for f in st["families"] for p in st["per_family"][f]["pairs"]] + [1])
    for k, f in enumerate(st["families"]):
        c = color(f, k)
        for p in st["per_family"][f]["pairs"]:
            badge = "<span class='badge ok'>resolved</span>" if p["resolved"] else "<span class='badge mid'>within noise</span>"
            rows.append(f"<tr><td><span class='sw' style='--c:{c}'></span>{esc(fam_label(f))}</td>"
                        f"<td>{esc(p['a'])} − {esc(p['b'])}</td><td class='num'>{pts(p['mean'], sign=True)}</td>"
                        f"<td class='num dim'>± {pts(p['ci'])}</td><td>{forest(p['mean'], p['ci'], scale, c)}</td>"
                        f"<td>{badge}</td></tr>")
    return ("<table><tr><th>family</th><th>difference</th><th class='num'>mean (pts)</th><th class='num'>95% CI</th>"
            f"<th></th><th></th></tr>{''.join(rows)}</table>")


def _noise_table(st) -> str:
    ref = st["per_family"].get("full")
    gap = max((abs(p["mean"]) for p in ref["pairs"]), default=0) if ref else 0
    rows = []
    for k, f in enumerate(st["families"]):
        pf, c = st["per_family"][f], color(f, k)
        need = screen_stats.seeds_needed(gap, pf["diff_sd"] or 0) if gap else 0
        pw = pf.get("p_win") or {}
        rows.append(f"<tr><td><span class='sw' style='--c:{c}'></span>{esc(fam_label(f))}</td>"
                    f"<td class='num'>{pts(pf['seed_sd'])}</td><td class='num'>{pts(pf['diff_sd'])}</td>"
                    f"<td class='num'>{pts(pf['mde'])}</td><td class='num'>{need or '—'}</td>"
                    f"<td>{' '.join(f'{esc(a)} {pct(v, 0)}' for a, v in pw.items())}</td>"
                    f"<td>{bar(pf.get('p_same_winner'), c) if f != 'full' else ''}</td>"
                    f"<td class='num'>{pts(pf.get('mean_tau'), 2, sign=True) if f != 'full' else ''}</td></tr>")
    return ("<table><tr><th>family</th><th class='num'>seed SD</th><th class='num'>paired-diff SD</th>"
            "<th class='num'>detectable gap*</th>"
            f"<th class='num'>seeds to resolve {gap:.1f} pts</th><th>P(winner)</th><th>P(same winner as full)</th>"
            f"<th class='num'>E[τ] vs full</th></tr>{''.join(rows)}</table>"
            "<p class='note'>Points of test accuracy. Seed SD: spread of one arm across seeds. Paired-diff SD: spread "
            "of a within-seed difference between two aggregations. *Smallest paired difference this many seeds "
            "detects at 95% confidence and 80% power. Seeds to resolve: seeds per arm for this family to resolve the "
            "largest full-weight gap. P(winner), P(same winner) and E[τ] come from resampling seeds (paired, 4,000 "
            "draws).</p>")


def _arms_table(results, sweep: bool = False) -> str:
    rows = []
    fams = sorted({r.arm.family for r in results}, key=lambda f: (f != "full", len(f), f))
    for r in sorted(results, key=lambda r: (fams.index(r.arm.family), r.arm.loss_agg, r.arm.lr, r.arm.seed)):
        h = r.history
        c = color(r.arm.family, fams.index(r.arm.family))
        rows.append(f"<tr><td><span class='sw' style='--c:{c}'></span>{esc(r.arm.name)}</td>"
                    f"<td class='num'>{pct(r.val_acc)}</td><td class='num'>{pct(r.test_acc)}</td>"
                    f"<td>{sparkline([x.mean_reward for x in h], c)}</td>"
                    f"<td class='num'>{h[0].mean_reward:.2f} → {h[-1].mean_reward:.2f}</td>"
                    f"<td class='num'>{statistics.fmean(x.mean_len for x in h):.0f}</td>"
                    f"<td class='num'>{statistics.fmean(x.len_cv for x in h):.2f}</td>"
                    f"<td class='num'>{pct(statistics.fmean(x.truncated for x in h), 0)}</td>"
                    f"<td class='num'>{pct(statistics.fmean(x.no_signal for x in h), 0)}</td>"
                    f"<td class='num'>{statistics.fmean(x.agg_tv for x in h):.2f}</td>"
                    f"<td class='num'>{r.seconds_total / 60:.0f}</td></tr>")
    return ("<table><tr><th>arm</th><th class='num'>val</th><th class='num'>test</th><th>train reward</th>"
            "<th class='num'>first → last</th><th class='num'>mean len</th><th class='num'>len CV</th>"
            "<th class='num'>truncated</th><th class='num'>no-signal groups</th>"
            "<th class='num'>lever (TV)</th><th class='num'>min</th></tr>"
            f"{''.join(rows)}</table><p class='note'>No-signal groups: sampled groups where every sample scored the "
            "same; with refill on, they are dropped and replaced. Lever: total-variation distance between how "
            "token_mean and prompt_mean would split each step's gradient over its sequences (0 = identical).</p>")


def _lr_table(s) -> str:
    if not s.sweep:
        return ("<p class='note'>No sweep in this screen: learning rates were fixed in the plan "
                f"({esc(', '.join(f'{k} {v:g}' for k, v in s.plan.fixed_lr.items()))}).</p>")
    by: dict[str, dict[float, float]] = {}
    for r in s.sweep:
        by.setdefault(r.arm.family, {})[r.arm.lr] = r.val_acc
    blocks = []
    for k, (f, d) in enumerate(sorted(by.items(), key=lambda x: (x[0] != "full", len(x[0]), x[0]))):
        c = color(f, k)
        cells = "".join(f"<td class='num {'best' if lr == s.chosen_lr.get(f) else ''}'>{lr:g}<br>{pct(v)}</td>"
                        for lr, v in sorted(d.items()))
        edge = ""
        lrs = sorted(d)
        if s.chosen_lr.get(f) in (lrs[0], lrs[-1]) and len(lrs) > 1:
            edge = "<span class='badge mid'>at grid edge</span>"
        blocks.append(f"<tr><td><span class='sw' style='--c:{c}'></span>{esc(fam_label(f))}</td>{cells}<td>{edge}</td></tr>")
    return (f"<table><tr><th>family</th><th colspan='3'>learning rate → validation accuracy "
            f"({s.n_val} problems, {esc(s.plan.tune_agg)}, seed {s.plan.tune_seed})</th><th></th></tr>{''.join(blocks)}</table>"
            f"<p class='note'>Base model validation accuracy {pct(s.base_val)}. The chosen rate (bold) is used for every "
            "aggregation and seed in that family. The test set is never used to pick a rate.</p>")


def _cost_table(s) -> str:
    rows = []
    fams = sorted({r.arm.family for r in s.results + s.sweep}, key=lambda f: (f != "full", len(f), f))
    for k, f in enumerate(fams):
        rs = [r for r in s.results + s.sweep if r.arm.family == f]
        m = lambda attr: statistics.fmean(getattr(x, attr) for r in rs for x in r.history)  # noqa: E731
        rows.append(f"<tr><td><span class='sw' style='--c:{color(f, k)}'></span>{esc(fam_label(f))}</td>"
                    f"<td>{esc(rs[0].gpu)}</td><td class='num'>{rs[0].trainable_params / 1e6:,.0f}M</td>"
                    f"<td class='num'>{m('export_s'):.0f}</td><td class='num'>{m('engine_init_s'):.0f}</td>"
                    f"<td class='num'>{m('generate_s'):.0f}</td><td class='num'>{m('train_s'):.0f}</td>"
                    f"<td class='num'>{statistics.fmean(r.policy_bytes for r in rs) / 1e6:,.0f} MB</td>"
                    f"<td class='num'>{statistics.fmean(r.seconds_total for r in rs) / 60:.0f}</td>"
                    f"<td class='num'>{sum(r.seconds_total for r in rs) / 3600:.1f}</td></tr>")
    return ("<table><tr><th>family</th><th>GPU</th><th class='num'>trainable</th><th class='num'>export s</th>"
            "<th class='num'>vLLM init s</th><th class='num'>generate s</th><th class='num'>train s</th>"
            "<th class='num'>policy per step</th><th class='num'>min per arm</th><th class='num'>GPU-hours</th></tr>"
            f"{''.join(rows)}</table><p class='note'>Seconds are means per GRPO step. Minutes per arm are running time "
            "inside the task and exclude time queued for a GPU.</p>")


async def write(s) -> None:
    st = s.stats
    cfg = s.cfg
    chips = [f"MATH levels {'–'.join(str(x) for x in (cfg.levels[0], cfg.levels[-1]))}, integer answers",
             f"{cfg.steps} GRPO steps × {cfg.prompts_per_step} prompts × {cfg.group_size} samples",
             f"max {cfg.max_tokens} tokens" + (", thinking" if cfg.thinking else ""),
             ("advantages std-normalized" if cfg.std_norm else "advantages not std-normalized")
             + (" · zero-variance groups refilled" if cfg.refill else ""), f"{s.n_train:,} train · {s.n_val:,} val · {s.n_test:,} test problems",
             f"{len(s.plan.seeds)} seeds per arm", f"base model: {pct(s.base_test)} test"]
    failed = (f"<p class='note'><span class='badge no'>{len(s.failed)} failed</span> {esc(', '.join(s.failed))}</p>"
              if s.failed else "")
    summary = (f"{CSS}<div class='rs'><h1>LoRA screen vs full weight · {esc(short_model(cfg.base_model))}</h1>"
               "<p class='sub'>Does a LoRA screen rank the GRPO loss aggregations the way full-weight training does?</p>"
               f"<div class='chips'>{''.join(f'<span class=chip>{esc(c)}</span>' for c in chips)}</div>{failed}"
               f"{_verdict_cards(s, st)}<h2>Held-out accuracy per arm</h2>{dot_plot(st, s.base_test)}"
               f"<h2>Paired differences (same seed, same prompts)</h2>{_pairs_table(st)}"
               f"<h2>Noise and agreement</h2>{_noise_table(st)}</div>")
    flyte.report.get_tab("Summary").replace(summary)
    flyte.report.get_tab("Arms").replace(f"{CSS}<div class='rs'><h2>Screen arms</h2>{_arms_table(s.results)}</div>")
    flyte.report.get_tab("Learning rates").replace(
        f"{CSS}<div class='rs'><h2>Learning-rate sweep</h2>{_lr_table(s)}<h2>Sweep arms</h2>{_arms_table(s.sweep)}</div>")
    flyte.report.get_tab("Cost").replace(f"{CSS}<div class='rs'><h2>Cost per family</h2>{_cost_table(s)}</div>")
    await flyte.report.flush.aio()


async def write_scale(summaries, errors: list[str]) -> None:
    rows = []
    for s in summaries:
        st = s.stats
        for k, f in enumerate(st["families"]):
            pf = st["per_family"][f]
            c = color(f, k)
            rows.append(f"<tr><td>{esc(short_model(s.cfg.base_model))}</td>"
                        f"<td><span class='sw' style='--c:{c}'></span>{esc(fam_label(f))}</td>"
                        f"<td class='num'>{pct(s.base_test)}</td>"
                        f"<td class='num'>{pts(statistics.fmean(c_['mean'] for c_ in pf['cells'].values()))}</td>"
                        f"<td>{esc(pf['ranking'][0] if pf['ranking'] else '—')}</td>"
                        f"<td class='num'>{pts(pf['seed_sd'])}</td><td class='num'>{pts(pf['mde'])}</td>"
                        f"<td>{bar(pf.get('p_same_winner'), c) if f != 'full' else bar((pf.get('p_win') or {}).get(pf['ranking'][0]) if pf['ranking'] else None, c)}</td>"
                        f"<td class='num'>{pts(pf.get('mean_tau'), 2, sign=True) if f != 'full' else ''}</td></tr>")
    err = "".join(f"<p class='note'><span class='badge no'>failed</span> {esc(e[:300])}</p>" for e in errors)
    body = (f"{CSS}<div class='rs'><h1>LoRA screen across model sizes</h1>"
            "<p class='sub'>Each size is its own screen with its own report; this table lines them up.</p>"
            "<table><tr><th>model</th><th>family</th><th class='num'>base test</th><th class='num'>mean test acc</th>"
            "<th>winner</th><th class='num'>seed SD</th><th class='num'>detectable gap</th>"
            "<th>P(same winner as full) · full: P(its winner)</th><th class='num'>E[τ] vs full</th></tr>"
            f"{''.join(rows)}</table>{err}</div>")
    flyte.report.get_tab("Summary").replace(body)
    await flyte.report.flush.aio()
