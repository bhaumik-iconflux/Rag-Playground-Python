"""
Reranker evaluation — does Qwen3-Reranker-4B improve retrieval?

Asks every test question through the playground API with reranking ON, marks the chunk(s) that
contain the known answer phrase ✓ Relevant, then compares for each search:
    before = plain vector ranking (top 10)   vs   after = reranked ranking (top 10)
Both come from the SAME search, so the comparison is exact.

Runs (configurable below):
    Qwen3-4B @1024 + bge-base  with 30 candidates
    Qwen3-4B @1024             with 20 and 50 candidates

Searches show up in History and in Analytics → Embedding Models → Reranker Impact.
Questions already asked with the same settings are reused, not asked again.

Run from the rag_playground folder while the server is running:
    python3 eval/run_reranker_eval.py
    python3 eval/run_reranker_eval.py eval/eval_questions_v4.json      # only some questions
"""

import os
import sys
import json

import httpx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from backend import database as db
from eval.run_playground_eval import gold_chunk_keys, STRATEGY, TOP_K

API = "http://localhost:8000"
HERE = os.path.dirname(__file__)
DEFAULT_FILES = [os.path.join(HERE, f) for f in
                 ("eval_questions_v2.json", "eval_questions_v3.json", "eval_questions_v4.json")]
REPORT_FILE = os.path.join(HERE, "Reranker_Impact.xlsx")

QWEN_4B, BGE = 13, 1
RUNS = [                                  # (model ids, candidates)
    ([QWEN_4B, BGE], 30),
    ([QWEN_4B], 20),
    ([QWEN_4B], 50),
]


def call(path, body=None):
    if body is None:
        return httpx.get(API + path, timeout=300).json()
    r = httpx.post(API + path, json=body, timeout=300)
    r.raise_for_status()
    return r.json()


def previous_search(question: str, model_ids: list, candidates: int):
    """A rated reranked search for this question with the same candidates covering all models."""
    rows = db._fetch("""SELECT h.id FROM search_history h
                        WHERE h.mode = 'models' AND h.query = %s
                          AND h.results->'rerank'->>'candidates' = %s
                          AND EXISTS (SELECT 1 FROM relevance_marks r WHERE r.search_id = h.id AND r.relevant)
                        ORDER BY h.id DESC LIMIT 1""", (question, str(candidates)))
    if not rows:
        return None
    detail = db.get_search_detail(rows[0][0])
    covered = {e["model_id"] for e in detail["results"]["models"] if not e.get("error")}
    return detail if set(model_ids) <= covered else None


def rank_of(ranking, gold):
    return next((i + 1 for i, r in enumerate(ranking) if r["key"] in gold), None)


def run(question_files):
    questions = [q for f in question_files for q in json.load(open(f))]
    doc_ids = {d["filename"]: d["id"] for d in db.get_documents()}
    names = {m["id"]: m["display_name"] for m in call("/api/models")}
    print(f"{len(questions)} questions, runs: {[(ids, c) for ids, c in RUNS]}")

    rows = []                              # one per question × model × candidates
    for qi, q in enumerate(questions, 1):
        gold = set(gold_chunk_keys(q, doc_ids))
        if not gold:
            print(f"  ⚠ Q{q['id']}: answer phrase not found — skipped")
            continue
        line = []
        for model_ids, cand in RUNS:
            res = previous_search(q["question"], model_ids, cand)
            reused = res is not None
            if not reused:
                res = call("/api/search/models", {"query": q["question"], "top_k": TOP_K, "strategy": STRATEGY,
                                                  "model_ids": model_ids, "rerank": True, "candidates": cand})
                for key in gold:
                    call(f"/api/searches/{res['search_id']}/mark", {"chunk_key": key, "relevant": True})
            for e in res["results"]["models"]:
                if e.get("error"):
                    print(f"  ⚠ Q{q['id']} {names.get(e['model_id'])}: {e['error'][:100]}")
                    continue
                before, after = rank_of(e["ranking"], gold), rank_of(e.get("ranking_reranked", []), gold)
                rows.append({**q, "model_id": e["model_id"], "model": names.get(e["model_id"]),
                             "candidates": cand, "search_id": res.get("search_id") or res.get("id"),
                             "before": before, "after": after,
                             "rerank_ms": e.get("rerank_ms"), "query_ms": e.get("query_ms")})
                line.append(f"{names.get(e['model_id'], '')[:8]}@{cand}: {before or '–'}→{after or '–'}")
        print(f"  [{qi:>3}/{len(questions)}] Q{q['id']:>3}  " + "  ".join(line))
    return rows


def metrics(ranks):
    n = len(ranks)
    return {"top1": sum(1 for r in ranks if r == 1) / n, "top3": sum(1 for r in ranks if r and r <= 3) / n,
            "top5": sum(1 for r in ranks if r and r <= 5) / n, "mrr": sum(1 / r for r in ranks if r) / n}


def better(a, b):
    """Is rank a better than rank b? None = not found."""
    return (a or 99) < (b or 99)


def summarize(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["model"], r["candidates"]), []).append(r)
    out = []
    for (model, cand), rs in groups.items():
        b, a = metrics([r["before"] for r in rs]), metrics([r["after"] for r in rs])
        ms = [r["rerank_ms"] for r in rs if r["rerank_ms"]]
        out.append({"model": model, "candidates": cand, "n": len(rs), "before": b, "after": a,
                    "improved": sum(better(r["after"], r["before"]) for r in rs),
                    "worse": sum(better(r["before"], r["after"]) for r in rs),
                    "rerank_ms": sum(ms) / len(ms) if ms else None})
    out.sort(key=lambda s: (s["model"] != "Qwen3-Embedding-4B @1024", s["model"], s["candidates"]))
    return out


def write_report(rows, summary):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter

    H, HF = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="1F4E78")
    green, yellow, red = (PatternFill("solid", fgColor=c) for c in ("C6EFCE", "FFEB9C", "FFC7CE"))

    def header(ws, cols):
        ws.append(cols)
        for c in ws[ws.max_row]:
            c.font, c.fill = H, HF
            c.alignment = Alignment(wrap_text=True, vertical="center")

    def widths(ws, ws_widths):
        for i, w in enumerate(ws_widths, 1):
            ws.column_dimensions[get_column_letter(i)].width = w

    def color_delta(c):
        if isinstance(c.value, (int, float)):
            c.fill = green if c.value > 0.005 else red if c.value < -0.005 else yellow

    wb = Workbook()

    # ── Summary
    ws = wb.active
    ws.title = "Summary"
    header(ws, ["Model", "Candidates", "Questions",
                "Top-1 before", "Top-1 after", "Δ Top-1", "Top-3 before", "Top-3 after", "Δ Top-3",
                "Top-5 before", "Top-5 after", "Δ Top-5", "MRR before", "MRR after", "Δ MRR",
                "Improved", "Worse", "Same", "Added rerank ms"])
    for s in summary:
        b, a = s["before"], s["after"]
        ws.append([s["model"], s["candidates"], s["n"],
                   b["top1"], a["top1"], a["top1"] - b["top1"], b["top3"], a["top3"], a["top3"] - b["top3"],
                   b["top5"], a["top5"], a["top5"] - b["top5"],
                   round(b["mrr"], 3), round(a["mrr"], 3), round(a["mrr"] - b["mrr"], 3),
                   s["improved"], s["worse"], s["n"] - s["improved"] - s["worse"],
                   round(s["rerank_ms"]) if s["rerank_ms"] else None])
    for row in ws.iter_rows(min_row=2, min_col=4, max_col=12):
        for c in row:
            c.number_format = "+0%;-0%;0%" if c.column in (6, 9, 12) else "0%"
            if c.column in (6, 9, 12):
                color_delta(c)
    for row in ws.iter_rows(min_row=2, min_col=15, max_col=15):
        for c in row:
            c.number_format = "+0.000;-0.000;0.000"
            color_delta(c)
    ws.append([])
    n_q = len({r["id"] for r in rows})
    for note in [
        f"Test: {n_q} questions over {len({r['doc'] for r in rows})} documents, {STRATEGY} chunks. "
        "Reranker: Qwen/Qwen3-Reranker-4B (DeepInfra).",
        "Before = plain vector-search ranking. After = the same search's candidates re-ordered by the reranker. "
        "Both come from the same search and are scored against the same ✓ answer chunks.",
        "Candidates = how many vector results the reranker re-orders. A correct chunk below the vector top 10 "
        "counts as a miss before, but can still be pulled into the top 10 after.",
        "Improved / Worse = correct chunk ranked higher / lower after reranking.",
        f"With {n_q} questions, 1 question = {100 / n_q:.1f} percentage points.",
        "Decision rule agreed: reranker is worth it if Top-1 gains ≥ +5 pts, MRR ≥ +0.04, clearly fewer "
        "worse than improved, and added latency < ~1.5 s.",
    ]:
        ws.append([note])
    widths(ws, [26, 11, 10] + [10] * 15 + [12])
    ws.freeze_panes = "B2"

    # ── Per question
    ws = wb.create_sheet("Per Question")
    configs = [(s["model"], s["candidates"]) for s in summary]
    cols = []
    for m, c in configs:
        cols += [f"{m} @{c} before", f"{m} @{c} after"]
    header(ws, ["ID", "Document", "Question", "Answer phrase"] + cols)
    by_q = {}
    for r in rows:
        by_q.setdefault(r["id"], {"q": r, "ranks": {}})["ranks"][(r["model"], r["candidates"])] = (r["before"], r["after"])
    for qid, d in by_q.items():
        q = d["q"]
        vals = []
        for cfg in configs:
            b, a = d["ranks"].get(cfg, (None, None))
            vals += [b or "miss", a or "miss"]
        ws.append([qid, q["doc"], q["question"], q["evidence"]] + vals)
    for row in ws.iter_rows(min_row=2, min_col=5, max_col=4 + len(cols)):
        for i in range(0, len(row), 2):
            b, a = row[i], row[i + 1]
            for c in (b, a):
                c.alignment = Alignment(horizontal="center")
            bv, av = (None if b.value == "miss" else b.value), (None if a.value == "miss" else a.value)
            a.fill = green if better(av, bv) else red if better(bv, av) else yellow
    widths(ws, [5, 28, 50, 36] + [13] * len(cols))
    ws.freeze_panes = "E2"

    # ── Per document
    ws = wb.create_sheet("Per Document")
    header(ws, ["Document", "Model", "Candidates", "Questions", "Top-1 before", "Top-1 after", "Δ Top-1",
                "MRR before", "MRR after"])
    for doc in sorted({r["doc"] for r in rows}):
        for m, c in configs:
            rs = [r for r in rows if r["doc"] == doc and r["model"] == m and r["candidates"] == c]
            if not rs:
                continue
            b, a = metrics([r["before"] for r in rs]), metrics([r["after"] for r in rs])
            ws.append([doc, m, c, len(rs), b["top1"], a["top1"], a["top1"] - b["top1"],
                       round(b["mrr"], 3), round(a["mrr"], 3)])
    for row in ws.iter_rows(min_row=2, min_col=5, max_col=7):
        for c in row:
            c.number_format = "+0%;-0%;0%" if c.column == 7 else "0%"
            if c.column == 7:
                color_delta(c)
    widths(ws, [45, 26, 11, 10, 12, 12, 10, 11, 11])

    # ── Regressions: reranker made it worse
    ws = wb.create_sheet("Regressions")
    header(ws, ["ID", "Model", "Candidates", "Document", "Question", "Answer phrase",
                "Rank before", "Rank after", "Search #"])
    for r in rows:
        if better(r["before"], r["after"]):
            ws.append([r["id"], r["model"], r["candidates"], r["doc"], r["question"], r["evidence"],
                       r["before"] or "miss", r["after"] or "miss", r["search_id"]])
    widths(ws, [5, 26, 11, 28, 50, 36, 11, 11, 9])

    wb.save(REPORT_FILE)


if __name__ == "__main__":
    rows = run(sys.argv[1:] or DEFAULT_FILES)
    summary = summarize(rows)
    write_report(rows, summary)
    print(f"\n{'Model':<26}{'Cand':>5}  {'Top-1':>13}  {'Top-3':>13}  {'Top-5':>13}  {'MRR':>15}  ▲/▼   ms")
    for s in summary:
        b, a = s["before"], s["after"]
        print(f"{s['model']:<26}{s['candidates']:>5}  {b['top1']:>5.0%} → {a['top1']:<5.0%}  "
              f"{b['top3']:>5.0%} → {a['top3']:<5.0%}  {b['top5']:>5.0%} → {a['top5']:<5.0%}  "
              f"{b['mrr']:.3f} → {a['mrr']:.3f}  {s['improved']}/{s['worse']}  {round(s['rerank_ms'] or 0)}")
    print(f"\nReport: {REPORT_FILE}")
