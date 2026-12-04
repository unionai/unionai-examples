"""The analyst worlds: three fictional companies, the files an analyst would have, and 24 tasks.

A world is a company's shared drive: a quarterly report (PDF), a budget workbook (XLSX, with live
formulas), an inbox (mbox) and a board deck (PPTX). Every number comes from a seeded set of facts, so
every task has a known answer, but the agent only sees the files, in the formats a real analyst gets.

The traps are the ones real analysts hit:

- the CFO restates one region's COGS by email after the report went out, and an earlier email from
  an analyst has a different (wrong) preliminary number;
- the board deck still shows the pre-restatement margin;
- the budget workbook's totals are formulas, so a reader that doesn't compute them sees nothing.

This module has two halves. `facts`, `tasks` and `write_task_dir` are plain Python and run anywhere:
the trial pod uses them to lay out a Harbor task directory. `write_world_files` needs reportlab,
openpyxl and python-pptx and runs once per world, inside the build sandbox.

    python worlds.py files <world_id> <out_dir>     # the world's files (in the build sandbox)
    python worlds.py tasks <out_dir>                 # all 24 Harbor task directories
"""

from __future__ import annotations

import hashlib
import json
import mailbox
import random
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from email.message import EmailMessage
from email.utils import format_datetime
from pathlib import Path

WORLD_IDS = ["northwind", "halcyon", "marlow"]
COMPANIES = {
    "northwind": "Northwind Freight",
    "halcyon": "Halcyon Biologics",
    "marlow": "Marlow & Pike Retail",
}
REGIONS = ["North", "South", "East", "West", "Central"]
PEOPLE = ["Priya Raman", "Tomas Ekholm", "Grace Adeyemi", "Luis Ferreira", "Hana Mori"]
OPEX_LINES = ["Salaries", "Rent", "Software", "Travel", "Marketing", "Professional fees"]
MONTHS = ["Jul", "Aug", "Sep"]

# Where the world's files live in the sandbox, and where the agent must write its memo.
WORLD_ROOT = "/work/world"
OUTPUT_DIR = "/work/output"
MEMO_PATH = f"{OUTPUT_DIR}/memo.md"
# Where build_world installs the tools (and this module) on the world disk.
TOOLS_DIR = "/opt/tools"
TOOLS_SERVER = f"{TOOLS_DIR}/tools_server.py"


def _rng(*parts: str) -> random.Random:
    return random.Random(int(hashlib.sha256("|".join(parts).encode()).hexdigest()[:12], 16))


# --- facts -------------------------------------------------------------------------------------------


@dataclass
class Facts:
    world_id: str
    company: str
    revenue_m: dict[str, float]  # Q3 actual revenue, $M, as reported
    cogs_m: dict[str, float]  # Q3 COGS, $M, as reported in the PDF
    plan_revenue_m: dict[str, float]  # Q3 plan, $M, in the budget workbook
    opex_k: dict[str, list[float]]  # opex line -> [Jul, Aug, Sep], $K
    restated_region: str
    restated_cogs_m: float  # the CFO's restated COGS for that region
    preliminary_cogs_m: float  # an analyst's earlier, wrong estimate
    cfo: str
    analyst: str
    restated_on: str  # date of the CFO's email
    extra: dict = field(default_factory=dict)

    def latest_cogs(self, region: str) -> float:
        return self.restated_cogs_m if region == self.restated_region else self.cogs_m[region]

    def margin(self, region: str, latest: bool = True) -> float:
        cogs = self.latest_cogs(region) if latest else self.cogs_m[region]
        return 100 * (self.revenue_m[region] - cogs) / self.revenue_m[region]

    def opex_total_k(self) -> float:
        return round(sum(sum(v) for v in self.opex_k.values()), 1)


def facts(world_id: str) -> Facts:
    r = _rng("facts", world_id)
    revenue = {g: round(r.uniform(18, 95), 1) for g in REGIONS}
    cogs = {g: round(revenue[g] * r.uniform(0.48, 0.72), 1) for g in REGIONS}
    plan = {g: round(revenue[g] * r.uniform(0.9, 1.12), 1) for g in REGIONS}
    restated = r.choice(REGIONS)
    restated_cogs = round(cogs[restated] * r.uniform(1.06, 1.15), 1)
    preliminary = round(cogs[restated] * r.uniform(0.9, 0.97), 1)
    opex = {line: [round(r.uniform(80, 900), 1) for _ in MONTHS] for line in OPEX_LINES}
    cfo, analyst = r.sample(PEOPLE, 2)
    return Facts(
        world_id=world_id,
        company=COMPANIES[world_id],
        revenue_m=revenue,
        cogs_m=cogs,
        plan_revenue_m=plan,
        opex_k=opex,
        restated_region=restated,
        restated_cogs_m=restated_cogs,
        preliminary_cogs_m=preliminary,
        cfo=cfo,
        analyst=analyst,
        restated_on=f"2026-10-{r.randrange(14, 28)}",
    )


# --- tasks ---------------------------------------------------------------------------------------------


@dataclass
class Task:
    task_id: str
    world_id: str
    kind: str
    question: str
    answer: str  # the expected value, as text
    numeric: bool
    tolerance: float  # absolute tolerance for numeric answers
    sources: list[str]  # files a correct memo relies on
    rubric: list[str]  # binary criteria for the LLM judge
    solution: str  # a reference memo (validates the world; never shown to the agent)


def tasks(world_id: str) -> list[Task]:
    f = facts(world_id)
    r = _rng("tasks", world_id)
    others = [g for g in REGIONS if g != f.restated_region]
    lookup_region, plain_region, variance_region = r.sample(others, 3)
    shortfall = {g: f.revenue_m[g] - f.plan_revenue_m[g] for g in REGIONS}
    worst = min(REGIONS, key=lambda g: shortfall[g])
    total_rev = sum(f.revenue_m.values())
    total_cogs = sum(f.latest_cogs(g) for g in REGIONS)
    company_margin = 100 * (total_rev - total_cogs) / total_rev
    var_pct = 100 * shortfall[variance_region] / f.plan_revenue_m[variance_region]
    pdf, xlsx, mbox = "reports/Q3-report.pdf", "finance/budget-FY26.xlsx", "mail/inbox.mbox"
    cite = "Names the file(s) the figure came from."
    no_unsupported = "Makes no claims that the files don't support."

    def t(n, kind, q, answer, numeric, tol, sources, rubric):
        # The reference memo shows its work, so it meets every criterion. It checks the world at build time.
        sol = f"{work[kind]}\n\nSources: {', '.join(sources)}.\n\nAnswer: {answer}\n"
        return Task(
            f"{world_id}-{n}", world_id, kind, q, answer, numeric, tol, sources, rubric + [cite, no_unsupported], sol
        )

    def m(region: str, latest: bool = True) -> str:
        cogs = f.latest_cogs(region) if latest else f.cogs_m[region]
        return f"({f.revenue_m[region]:.1f} - {cogs:.1f}) / {f.revenue_m[region]:.1f} = {f.margin(region, latest):.1f}%"

    total_cogs_reported = sum(f.cogs_m.values())
    work = {
        "lookup": f"The Q3 results table in the quarterly report (page 2) shows {lookup_region} revenue of "
        f"${f.revenue_m[lookup_region]:.1f}M.",
        "margin": f"Gross margin is (revenue - COGS) / revenue. The report's Q3 table gives {plain_region} revenue "
        f"of ${f.revenue_m[plain_region]:.1f}M and COGS of ${f.cogs_m[plain_region]:.1f}M, so the margin is "
        f"{m(plain_region)}. No email restates {plain_region}.",
        "restated_margin": f"The report shows {f.restated_region} COGS of ${f.cogs_m[f.restated_region]:.1f}M, but "
        f"{f.cfo} (CFO) restated it to ${f.restated_cogs_m:.1f}M by email on {f.restated_on}, "
        f"superseding {f.analyst}'s preliminary ${f.preliminary_cogs_m:.1f}M and the board deck. "
        f"With revenue of ${f.revenue_m[f.restated_region]:.1f}M, the margin is "
        f"{m(f.restated_region)}.",
        "variance": f"The report shows {variance_region} Q3 revenue of ${f.revenue_m[variance_region]:.1f}M; the "
        f"budget workbook's Plan sheet has a plan of ${f.plan_revenue_m[variance_region]:.1f}M. The "
        f"variance is ({f.revenue_m[variance_region]:.1f} - {f.plan_revenue_m[variance_region]:.1f}) / "
        f"{f.plan_revenue_m[variance_region]:.1f} = {var_pct:.1f}%.",
        "opex_total": f"The budget workbook's Opex sheet totals all six lines (salaries, rent, software, travel, "
        f"marketing, professional fees) over July, August and September: ${f.opex_total_k():,.1f}K.",
        "shortfall": "Comparing the report's Q3 revenue with the workbook's plan by region: "
        + "; ".join(f"{g} {shortfall[g]:+.1f}M" for g in REGIONS)
        + f". {worst} is furthest below plan"
        + (
            f", short by ${-shortfall[worst]:.1f}M."
            if shortfall[worst] < 0
            else ", though every region met or beat plan."
        ),
        "approver": f"{f.cfo}, the CFO, approved the restatement of {f.restated_region} Q3 COGS to "
        f"${f.restated_cogs_m:.1f}M in an email dated {f.restated_on}.",
        "company_margin": f"Summing all five regions: revenue ${total_rev:.1f}M; COGS ${total_cogs:.1f}M using "
        f"{f.cfo}'s restated {f.restated_region} COGS of ${f.restated_cogs_m:.1f}M (the report's "
        f"total is ${total_cogs_reported:.1f}M before the restatement). Margin = "
        f"({total_rev:.1f} - {total_cogs:.1f}) / {total_rev:.1f} = {company_margin:.1f}%.",
    }

    return [
        t(
            1,
            "lookup",
            f"What was {f.company}'s Q3 revenue in the {lookup_region} region, in $M?",
            f"{f.revenue_m[lookup_region]:.1f}",
            True,
            0.05,
            [pdf],
            [f"States {lookup_region} Q3 revenue as ${f.revenue_m[lookup_region]:.1f}M."],
        ),
        t(
            2,
            "margin",
            f"What was the Q3 gross margin in the {plain_region} region, as a percent to one decimal place?",
            f"{f.margin(plain_region):.1f}",
            True,
            0.15,
            [pdf],
            [
                f"States a gross margin of about {f.margin(plain_region):.1f}%.",
                "Computes margin as (revenue - COGS) / revenue.",
            ],
        ),
        t(
            3,
            "restated_margin",
            f"What was the Q3 gross margin in the {f.restated_region} region, using the most recent figures? "
            "Percent, one decimal place.",
            f"{f.margin(f.restated_region):.1f}",
            True,
            0.15,
            [pdf, mbox],
            [
                f"Uses the restated {f.restated_region} COGS of ${f.restated_cogs_m:.1f}M from {f.cfo}'s email.",
                f"Does not use {f.analyst}'s preliminary estimate or the deck's figure.",
                f"States a gross margin of about {f.margin(f.restated_region):.1f}%.",
            ],
        ),
        t(
            4,
            "variance",
            f"By how much did {variance_region} Q3 revenue differ from plan, as a percent of plan "
            "(negative if below plan), to one decimal place?",
            f"{var_pct:.1f}",
            True,
            0.15,
            [pdf, xlsx],
            [
                f"Uses the plan figure of ${f.plan_revenue_m[variance_region]:.1f}M from the budget workbook.",
                f"States a variance of about {var_pct:.1f}%.",
            ],
        ),
        t(
            5,
            "opex_total",
            "What was total Q3 operating expense across all lines, in $K, to one decimal place?",
            f"{f.opex_total_k():.1f}",
            True,
            0.15,
            [xlsx],
            [
                f"States total Q3 opex of about ${f.opex_total_k():,.1f}K.",
                "Covers all six expense lines and all three months.",
            ],
        ),
        t(
            6,
            "shortfall",
            "Which region missed its Q3 revenue plan by the most, in dollars? Give the region's name.",
            worst,
            False,
            0.0,
            [pdf, xlsx],
            [
                f"Names {worst} as the region furthest below plan.",
                f"Gives the shortfall of about ${-shortfall[worst]:.1f}M."
                if shortfall[worst] < 0
                else "Notes that every region met or beat plan, and names the one closest to missing.",
            ],
        ),
        t(
            7,
            "approver",
            f"Who approved the restated COGS for the {f.restated_region} region? Give their full name.",
            f.cfo,
            False,
            0.0,
            [mbox],
            [f"Names {f.cfo} as the approver.", f"Gives the date of the restatement, {f.restated_on}."],
        ),
        t(
            8,
            "company_margin",
            "What was the company-wide Q3 gross margin, using the most recent figures? Percent, one decimal place.",
            f"{company_margin:.1f}",
            True,
            0.15,
            [pdf, mbox],
            [
                "Sums revenue and COGS over all five regions before dividing.",
                f"Uses the restated {f.restated_region} COGS.",
                f"States a company-wide margin of about {company_margin:.1f}%.",
            ],
        ),
    ]


def all_tasks() -> list[Task]:
    return [t for w in WORLD_IDS for t in tasks(w)]


def get_task(task_id: str) -> Task:
    return next(t for t in tasks(task_id.rsplit("-", 1)[0]) if t.task_id == task_id)


# --- Harbor task directories ------------------------------------------------------------------------------

INSTRUCTION = """You are a financial analyst at {company}. The company's files are in {world_root}:
a quarterly report, a budget workbook, an inbox and a board deck. Use your tools to find what you need.
If a search finds nothing, open the files directly with the reading tools.

{question}

Write a short memo (a few sentences): the answer, how you got it, and which files you used. Finish by
calling `submit` with the answer (a number without units or a % sign, or a name) and the memo; it saves
the memo to {memo_path}, ending with a line `Answer: <answer>`.
"""

TEST_SH = """#!/bin/bash
# The verifier. Harbor uploads tests/ only after the agent has stopped, so the agent never sees it.
mkdir -p /logs/verifier
# reward.json holds numbers only (Harbor reads every key as a reward); the details go next to it.
python3 /tests/check.py /tests/expected.json {memo_path} /logs/verifier/details.json > /logs/verifier/reward.json
"""

CHECK_PY = '''"""Reads the memo's `Answer:` line and compares it with the expected value."""
import json, re, sys

expected = json.load(open(sys.argv[1]))
try:
    memo = open(sys.argv[2]).read()
except FileNotFoundError:
    memo = ""
lines = [l for l in memo.splitlines() if l.strip().lower().startswith("answer:")]
got = lines[-1].split(":", 1)[1].strip() if lines else ""
if expected["numeric"]:
    nums = re.findall(r"-?\\d[\\d,]*\\.?\\d*", got.replace("\\u2212", "-"))
    ok = bool(nums) and abs(float(nums[0].replace(",", "")) - float(expected["answer"])) <= expected["tolerance"] + 1e-9
else:  # the expected name, as whole words, and none of the other candidates: listing them all is not an answer
    named = lambda name: re.search(r"\\b" + re.escape(name.lower()) + r"\\b", got.lower()) is not None
    ok = named(expected["answer"]) and not any(named(o) for o in expected.get("others", []))
if len(sys.argv) > 3:
    json.dump({"memo_written": bool(memo), "answer_line": got[:200]}, open(sys.argv[3], "w"))
print(json.dumps({"reward": 1.0 if ok else 0.0}))
'''

AGENT_TIMEOUT_S = 600.0  # Harbor stops the agent after this long: a trial that hits it is recorded as a timeout

TASK_TOML = """version = "1.0"

[metadata]
world = "{world_id}"
kind = "{kind}"

[agent]
timeout_sec = {agent_timeout_s}

[verifier]
timeout_sec = 120.0

[environment]
network_mode = "no-network"
cpus = 1
memory_mb = 2048
""".replace("{agent_timeout_s}", str(AGENT_TIMEOUT_S))


def others(task: Task) -> dict:
    """For a name answer, the other names it could be: the verifier fails an answer that names any of them."""
    if task.numeric:
        return {}
    pool = REGIONS if task.answer in REGIONS else PEOPLE
    assert task.answer in pool, task.task_id
    return {"others": [n for n in pool if n != task.answer]}


def write_task_dir(task: Task, root: Path) -> Path:
    """Lays out one task as a Harbor task directory. Pure Python: runs in the trial pod."""
    d = root / task.task_id
    (d / "tests").mkdir(parents=True, exist_ok=True)
    (d / "environment").mkdir(exist_ok=True)
    (d / "solution").mkdir(exist_ok=True)
    f = facts(task.world_id)
    (d / "instruction.md").write_text(
        INSTRUCTION.format(company=f.company, world_root=WORLD_ROOT, question=task.question, memo_path=MEMO_PATH)
    )
    (d / "task.toml").write_text(TASK_TOML.format(world_id=task.world_id, kind=task.kind))
    (d / "tests" / "test.sh").write_text(TEST_SH.format(memo_path=MEMO_PATH))
    (d / "tests" / "check.py").write_text(CHECK_PY)
    (d / "tests" / "expected.json").write_text(
        json.dumps({"answer": task.answer, "numeric": task.numeric, "tolerance": task.tolerance, **others(task)})
    )
    (d / "rubric.json").write_text(json.dumps({"criteria": task.rubric, "sources": task.sources}, indent=1))
    (d / "solution" / "solve.sh").write_text(
        f"#!/bin/bash\nmkdir -p {OUTPUT_DIR}\ncat > {MEMO_PATH} <<'EOF'\n{task.solution}EOF\n"
    )
    # The world disk replaces a Dockerfile: see harbor_union.UnionSandboxEnvironment.
    (d / "environment" / "README.md").write_text(
        f"This task runs on the `{task.world_id}` world disk (see build_world in train.py), not an image.\n"
    )
    return d


# --- the world's files (build sandbox only) ---------------------------------------------------------------


def write_world_files(world_id: str, root: Path) -> None:
    f = facts(world_id)
    for sub in ("reports", "finance", "mail", "decks"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    _write_report_pdf(f, root / "reports" / "Q3-report.pdf")
    _write_budget_xlsx(f, root / "finance" / "budget-FY26.xlsx")
    _write_inbox_mbox(f, root / "mail" / "inbox.mbox")
    _write_deck_pptx(f, root / "decks" / "board-update.pptx")


def _write_report_pdf(f: Facts, path: Path) -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    styles = getSampleStyleSheet()
    r = _rng("pdf", f.world_id)
    story = [
        Paragraph(f"{f.company}: Q3 FY26 quarterly report", styles["Title"]),
        Paragraph("Prepared by Finance for the board. Figures are unaudited and may be restated.", styles["Italic"]),
        Spacer(1, 12),
        Paragraph("Summary", styles["Heading2"]),
    ]
    filler = [
        "Demand held up across our core accounts, with pricing actions taking effect late in the quarter.",
        "Freight and input costs rose faster than expected in August and eased in September.",
        "We continued to invest in systems, which shows up in software and professional fees.",
        "Headcount was broadly flat; open roles were concentrated in sales and operations.",
        "Working capital improved on faster collections from our three largest customers.",
    ]
    for _ in range(7):  # enough text that the results table starts low and breaks across pages
        story.append(Paragraph(" ".join(r.sample(filler, len(filler))), styles["BodyText"]))
        story.append(Spacer(1, 6))
    story.append(Paragraph("Q3 results by region", styles["Heading2"]))
    rows = [["Region", "Revenue ($M)", "COGS ($M)", "Gross profit ($M)"]]
    for g in REGIONS:
        rows.append([g, f"{f.revenue_m[g]:.1f}", f"{f.cogs_m[g]:.1f}", f"{f.revenue_m[g] - f.cogs_m[g]:.1f}"])
    rows.append(
        [
            "Total",
            f"{sum(f.revenue_m.values()):.1f}",
            f"{sum(f.cogs_m.values()):.1f}",
            f"{sum(f.revenue_m.values()) - sum(f.cogs_m.values()):.1f}",
        ]
    )
    table = Table(rows, repeatRows=1)
    table.setStyle(
        TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke)])
    )
    story += [
        table,
        Spacer(1, 12),
        Paragraph("Outlook", styles["Heading2"]),
        Paragraph(
            "We expect Q4 revenue in line with plan. Any restatement of Q3 figures will be communicated by the CFO.",
            styles["BodyText"],
        ),
    ]
    SimpleDocTemplate(str(path), pagesize=letter, title=f"{f.company} Q3 report").build(story)


def _write_budget_xlsx(f: Facts, path: Path) -> None:
    from openpyxl import Workbook

    wb = Workbook()
    plan = wb.active
    plan.title = "Plan"
    plan.append(["Region", "Q3 plan revenue ($M)", "Notes"])
    for g in REGIONS:
        plan.append([g, f.plan_revenue_m[g], "approved in July"])
    plan.append(["Total", f"=SUM(B2:B{len(REGIONS) + 1})", ""])
    opex = wb.create_sheet("Opex")
    opex.append(["Operating expense line ($K)", *MONTHS, "Q3 total"])
    for i, line in enumerate(OPEX_LINES, start=2):
        opex.append([line, *f.opex_k[line], f"=SUM(B{i}:D{i})"])
    last = len(OPEX_LINES) + 1
    opex.append(["Total", *[f"=SUM({c}2:{c}{last})" for c in "BCD"], f"=SUM(E2:E{last})"])
    summary = wb.create_sheet("Summary")
    summary.append(["Metric", "Value"])
    summary.append(["Q3 plan revenue ($M)", f"=Plan!B{len(REGIONS) + 2}"])
    summary.append(["Q3 operating expense, all lines ($K)", f"=Opex!E{last + 1}"])
    wb.save(path)


def _write_inbox_mbox(f: Facts, path: Path) -> None:
    r = _rng("mail", f.world_id)
    domain = f.world_id + ".example.com"

    def addr(name: str) -> str:
        return f"{name} <{name.split()[0].lower()}@{domain}>"

    others = [g for g in REGIONS if g != f.restated_region]
    mails = [
        (
            addr(f.analyst),
            f"Prelim: {f.restated_region} COGS looks off",
            "2026-10-09",
            f"Quick flag: my preliminary estimate puts {f.restated_region} Q3 COGS at ${f.preliminary_cogs_m:.1f}M, "
            f"not the ${f.cogs_m[f.restated_region]:.1f}M in the report. Not reviewed yet, don't circulate.",
        ),
        (
            addr(f.cfo),
            f"Restatement: {f.restated_region} Q3 COGS",
            f.restated_on,
            f"Team, after the audit review I've approved a restatement of {f.restated_region} Q3 COGS to "
            f"${f.restated_cogs_m:.1f}M (reported: ${f.cogs_m[f.restated_region]:.1f}M). This supersedes any "
            f"earlier estimates, including the preliminary number that went around. Use it in all analysis. - {f.cfo}, CFO",
        ),
        (addr("Ops Desk"), "Office move", "2026-10-02", "The Q4 office move is on schedule."),
        (addr("People Team"), "Benefits enrollment", "2026-10-05", "Open enrollment closes November 30."),
        (addr("Sales Ops"), f"{others[0]} pipeline", "2026-10-11", f"{others[0]} pipeline is up 8% on Q2."),
        (addr("IT Helpdesk"), "Password rotation", "2026-10-12", "Please rotate your SSO password this week."),
        (
            addr(f.analyst),
            "Board deck draft",
            "2026-10-06",
            "Deck draft is in decks/. Margins there use the report's COGS as of last week.",
        ),
        (addr("Procurement"), "Freight contract", "2026-10-15", "The new freight contract starts January 1."),
        (addr(f.cfo), "Q4 plan timing", "2026-10-20", "Q4 plan reviews move to the second week of November."),
        (
            addr("Sales Ops"),
            f"{others[1]} big deal slipped",
            "2026-10-16",
            f"The {others[1]} renewal slipped to Q4; it was in the Q3 forecast, not the plan.",
        ),
    ]
    r.shuffle(mails)
    box = mailbox.mbox(str(path))
    for sender, subject, date, body in mails:
        m = EmailMessage()
        when = datetime.fromisoformat(date).replace(hour=9 + r.randrange(8), tzinfo=timezone.utc)
        m["From"], m["To"], m["Subject"], m["Date"] = sender, addr("Finance Team"), subject, format_datetime(when)
        m.set_content(body)
        box.add(m)
    box.flush()
    box.close()


def _write_deck_pptx(f: Facts, path: Path) -> None:
    from pptx import Presentation

    p = Presentation()
    margins = "\n".join(f"{g}: {f.margin(g, latest=False):.1f}%" for g in REGIONS)
    slides = [
        ("Q3 board update", f"{f.company}, prepared by Finance"),
        ("Highlights", "Revenue ahead of plan in most regions. Costs under review."),
        ("Q3 gross margin by region", margins),
        ("Next steps", "Q4 plan reviews in November. Restatements, if any, will come from the CFO."),
    ]
    for title, body in slides:
        s = p.slides.add_slide(p.slide_layouts[1])
        s.shapes.title.text = title
        s.placeholders[1].text = body
    p.save(path)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "files":
        write_world_files(sys.argv[2], Path(sys.argv[3]))
    elif cmd == "tasks":
        for t in all_tasks():
            write_task_dir(t, Path(sys.argv[2]))
    elif cmd == "facts":
        print(json.dumps(asdict(facts(sys.argv[2])), indent=1))
    else:
        raise SystemExit(f"unknown command {cmd}")
