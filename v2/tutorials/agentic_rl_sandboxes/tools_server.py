"""The analyst's tools, served from inside the world's sandbox.

The same functions run two ways:

    python3 tools_server.py serve --port 8000        # an MCP server (streamable HTTP)
    python3 tools_server.py call read_pdf '{"path": "reports/Q3-report.pdf"}'   # one call, JSON out

The agent never runs in the sandbox: it runs in the trial's pod and reaches this server through the
sandbox's port URL. The sandbox has no network, so whatever the model asks these tools to do stays in it.

Needs pypdf, openpyxl and python-pptx (and mcp for `serve`), installed on the world disk at build time.
"""

from __future__ import annotations

import json
import mailbox
import os
import re
import sys
from pathlib import Path
from typing import Any

# The same paths as worlds.WORLD_ROOT and worlds.OUTPUT_DIR. This file runs on its own in the sandbox, so it
# repeats them; a test points them at a local directory.
WORLD = Path(os.environ.get("WORLD_ROOT", "/work/world"))
OUTPUT = Path(os.environ.get("OUTPUT_DIR", "/work/output"))
# The file-format libraries (pypdf, openpyxl, python-pptx, mcp) are imported inside the tools that use
# them: they are installed on the world disk, and the trial pods import this module only for its tool list.
MAX_CHARS = 12_000  # what one tool result may return; the agent's context is small


def _path(rel: str) -> Path:
    p = (WORLD / rel).resolve()
    if WORLD.resolve() not in p.parents and p != WORLD.resolve():
        raise ValueError(f"{rel}: not a file in the world")
    if not p.exists():
        raise FileNotFoundError(f"{rel}: no such file. Call list_files to see what exists.")
    return p


def _clip(text: str) -> str:
    return text if len(text) <= MAX_CHARS else text[:MAX_CHARS] + f"\n... [{len(text) - MAX_CHARS} more characters]"


# --- the tools ------------------------------------------------------------------------------------------


def list_files() -> str:
    """Lists every file in the world with its size in bytes."""
    rows = [f"{p.relative_to(WORLD)}  ({p.stat().st_size} bytes)" for p in sorted(WORLD.rglob("*")) if p.is_file()]
    return "\n".join(rows) or "(empty)"


def read_pdf(path: str, pages: str = "") -> str:
    """Returns the text of a PDF, page by page. `pages` is like "1-2" or "3"; empty means all."""
    from pypdf import PdfReader

    reader = PdfReader(str(_path(path)))
    n = len(reader.pages)
    wanted = range(1, n + 1)
    if pages:
        a, _, b = pages.partition("-")
        wanted = range(int(a), int(b or a) + 1)
    out = [f"--- page {i} of {n} ---\n{reader.pages[i - 1].extract_text()}" for i in wanted if 1 <= i <= n]
    return _clip("\n".join(out))


def read_sheet(path: str, sheet: str = "", cell_range: str = "") -> str:
    """Returns a worksheet as rows of computed values (formulas evaluated). Lists sheets when `sheet` is empty."""
    from openpyxl import load_workbook

    wb = load_workbook(str(_path(path)))
    if not sheet:
        return "sheets: " + ", ".join(wb.sheetnames)
    if sheet not in wb.sheetnames:
        raise ValueError(f"no sheet {sheet!r}; sheets: {', '.join(wb.sheetnames)}")
    values = _evaluate(wb)
    ws = wb[sheet]
    if cell_range:
        from openpyxl.utils import range_boundaries

        c1, r1, c2, r2 = range_boundaries(cell_range if ":" in cell_range else f"{cell_range}:{cell_range}")
        cells = ws.iter_rows(min_row=r1, max_row=r2, min_col=c1, max_col=c2)
    else:
        cells = ws.iter_rows()
    rows = []
    for row in cells:
        rows.append(" | ".join(f"{c.coordinate}={_fmt(values.get((sheet, c.coordinate)))}" for c in row))
    return _clip("\n".join(rows))


def search_mail(query: str = "") -> str:
    """Lists emails (id, date, from, subject) whose sender, subject or body contains every word of `query`."""
    words = query.lower().split()
    out = []
    for key, m in _mails():
        text = f"{m['From']} {m['Subject']} {_body(m)}".lower()
        if all(w in text for w in words):
            out.append(f"id={key}  {m['Date']}  from: {m['From']}  subject: {m['Subject']}")
    return "\n".join(out) or "no matching email"


def read_mail(id: str) -> str:
    """Returns one email, headers and body, by the id from search_mail."""
    for key, m in _mails():
        if str(key) == str(id):
            return f"From: {m['From']}\nTo: {m['To']}\nDate: {m['Date']}\nSubject: {m['Subject']}\n\n{_body(m)}"
    raise ValueError(f"no email with id {id}")


def read_slides(path: str) -> str:
    """Returns the text of each slide in a deck."""
    from pptx import Presentation

    out = []
    for i, s in enumerate(Presentation(str(_path(path))).slides, start=1):
        text = [sh.text_frame.text for sh in s.shapes if sh.has_text_frame and sh.text_frame.text]
        out.append(f"--- slide {i} ---\n" + "\n".join(text))
    return _clip("\n".join(out))


def search(query: str) -> str:
    """Finds the places (a page, a sheet, a slide deck, an email) that contain every word of `query`, in any order,
    ignoring case; returns file, location and a snippet per hit."""
    words = query.lower().split()
    hits = []
    for p in sorted(WORLD.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(WORLD))
        try:
            for where, text in _texts(rel):
                low = text.lower()
                if words and all(w in low for w in words):
                    i = min(low.find(w) for w in words)
                    hits.append(f"{rel} [{where}]: ...{text[max(0, i - 120) : i + 160]}...")
        except Exception as e:  # an unreadable file is reported, not fatal
            hits.append(f"{rel}: could not read ({type(e).__name__})")
    return _clip("\n".join(hits) or no_match(query))


# The tool that opens each kind of file, for a search that finds nothing.
OPENED_BY = {".pdf": "read_pdf", ".xlsx": "read_sheet", ".pptx": "read_slides", ".mbox": "search_mail, then read_mail"}


def no_match(query: str) -> str:
    files = [p.relative_to(WORLD) for p in sorted(WORLD.rglob("*")) if p.is_file()]
    listing = "\n".join(f"  {f}  ({OPENED_BY.get(f.suffix, 'search')})" for f in files)
    return f"no place contains every word of {query!r}. The files, and the tool that opens each:\n{listing}"


def write_file(path: str, text: str) -> str:
    """Writes a text file under /work/output (for the memo)."""
    p = (OUTPUT / Path(path).name) if not path.startswith(str(OUTPUT)) else Path(path)
    if OUTPUT.resolve() not in p.resolve().parents:
        raise ValueError(f"can only write under {OUTPUT}")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return f"wrote {len(text)} characters to {p}"


def submit(answer: str, memo: str = "") -> str:
    """Ends the task. Saves the memo to /work/output/memo.md, ending with the line `Answer: <answer>`. Leave `memo`
    empty to keep the memo already written with write_file."""
    path = OUTPUT / "memo.md"
    text = memo.strip() or (path.read_text() if path.exists() else "")
    if answer.strip():  # the answer given here replaces any `Answer:` line in the memo
        body = "\n".join(l for l in text.splitlines() if not l.strip().lower().startswith("answer:")).rstrip()
        text = (body + "\n\n" if body else "") + f"Answer: {answer.strip()}\n"
    if text:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return f"submitted: {len(text)} characters saved to {path}"


def add_note(text: str) -> str:
    """Appends a line to your working notes (kept in the sandbox for the rest of the task)."""
    notes = OUTPUT / "notes.md"
    notes.parent.mkdir(parents=True, exist_ok=True)
    with notes.open("a") as f:
        f.write(text.strip() + "\n")
    return f"noted ({sum(1 for _ in notes.open())} notes)"


def read_notes() -> str:
    """Returns your working notes so far."""
    notes = OUTPUT / "notes.md"
    return notes.read_text() if notes.exists() else "(no notes yet)"


TOOLS = [
    list_files,
    search,
    read_pdf,
    read_sheet,
    search_mail,
    read_mail,
    read_slides,
    add_note,
    read_notes,
    write_file,
    submit,
]


def call(name: str, args: dict[str, Any]) -> str:
    """Runs one tool. Errors come back as text: they are feedback for the model, not crashes."""
    fn = {t.__name__: t for t in TOOLS}.get(name)
    if fn is None:
        return f"error: no tool named {name!r}"
    try:
        return fn(**args)
    except Exception as e:
        return f"error: {type(e).__name__}: {e}"


# --- helpers ---------------------------------------------------------------------------------------------


def _mails():
    box = mailbox.mbox(str(_path("mail/inbox.mbox")))
    try:
        yield from box.items()
    finally:
        box.close()


def _body(m) -> str:
    payload = m.get_payload(decode=True)
    return payload.decode(errors="replace").strip() if payload else str(m.get_payload()).strip()


def _texts(rel: str):
    if rel.endswith(".pdf"):
        from pypdf import PdfReader

        for i, page in enumerate(PdfReader(str(_path(rel))).pages, start=1):
            yield f"page {i}", page.extract_text() or ""
    elif rel.endswith(".xlsx"):
        from openpyxl import load_workbook

        wb = load_workbook(str(_path(rel)))
        values = _evaluate(wb)
        for ws in wb.worksheets:  # the sheet's name is part of its text: "Opex", "Plan"
            cells = " ; ".join(f"{c}={_fmt(v)}" for (s, c), v in values.items() if s == ws.title)
            yield f"sheet {ws.title}", f"sheet {ws.title}: {cells}"
    elif rel.endswith(".pptx"):
        yield "slides", read_slides(rel)
    elif rel.endswith(".mbox"):
        for key, m in _mails():
            yield f"email id={key}", f"{m['From']} | {m['Subject']} | {_body(m)}"
    else:
        yield "text", _path(rel).read_text(errors="replace")


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.1f}" if abs(v - round(v, 1)) < 1e-9 else f"{v:.2f}"
    return "" if v is None else str(v)


def _evaluate(wb) -> dict[tuple[str, str], Any]:
    """Computes the workbook's formulas (cell refs, SUM over ranges, + - * /). openpyxl stores formulas,
    not their values, and an analyst needs the values."""
    from openpyxl.utils import range_boundaries
    from openpyxl.utils.cell import get_column_letter

    raw = {(ws.title, c.coordinate): c.value for ws in wb.worksheets for row in ws.iter_rows() for c in row}
    memo: dict[tuple[str, str], Any] = {}

    def num(v: Any) -> float:
        return float(v) if isinstance(v, (int, float)) else 0.0

    def ev(sheet: str, coord: str) -> Any:
        key = (sheet, coord)
        if key in memo:
            return memo[key]
        v = raw.get(key)
        if isinstance(v, str) and v.startswith("="):
            expr = v[1:]

            def sum_range(m: re.Match) -> str:
                sh = m.group(1) or sheet
                c1, r1, c2, r2 = range_boundaries(m.group(2))
                total = sum(
                    num(ev(sh, f"{get_column_letter(c)}{r}")) for c in range(c1, c2 + 1) for r in range(r1, r2 + 1)
                )
                return repr(total)

            expr = re.sub(r"SUM\((?:(\w+)!)?([A-Z]+\d+:[A-Z]+\d+)\)", sum_range, expr)
            expr = re.sub(r"(?:(\w+)!)?\b([A-Z]+\d+)\b", lambda m: repr(num(ev(m.group(1) or sheet, m.group(2)))), expr)
            # Only formulas this world's builder wrote reach here; the agent cannot write a workbook.
            v = eval(expr, {"__builtins__": {}})
        memo[key] = v
        return v

    return {k: ev(*k) for k in raw}


# --- MCP server --------------------------------------------------------------------------------------------


def serve(port: int) -> None:
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("analyst-tools", host="0.0.0.0", port=port, stateless_http=True, json_response=True)
    for t in TOOLS:
        server.add_tool(t)
    server.run(transport="streamable-http")


if __name__ == "__main__":
    if sys.argv[1] == "serve":
        serve(int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8000)
    elif sys.argv[1] == "call":
        print(call(sys.argv[2], json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}))
    else:
        raise SystemExit("usage: tools_server.py serve [--port N] | call <tool> '<json args>'")
