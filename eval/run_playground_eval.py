"""
Playground evaluation — runs the 50 test questions through the playground's own API,
exactly like a user would:

  1. Ask each question in Embedding Model Comparison (all active models, SentenceSplitter, Top 5)
  2. Mark the chunk(s) containing the known answer phrase as ✓ Relevant

The searches and marks then show up in History and Analytics → Embedding Models.
Finally an Excel report is written to eval/Embedding_Dimension_Comparison.xlsx.

Run from the rag_playground folder while the server is running:
    python3 eval/run_playground_eval.py
    python3 eval/run_playground_eval.py eval/eval_questions_v2.json eval/eval_questions_v3.json

Questions already asked (same text, rated, all models present) are reused, not asked again.
"""

import os
import re
import sys
import json
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from backend import database as db

API = "http://localhost:8000"
STRATEGY = "sentence_splitter"
TOP_K = 5
QUESTIONS_FILE = os.path.join(os.path.dirname(__file__), "eval_questions_v2.json")  # default if no files given
REPORT_FILE = os.path.join(os.path.dirname(__file__), "Embedding_Dimension_Comparison.xlsx")


def call(path, body=None):
    req = urllib.request.Request(
        API + path, data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"},
    )
    return json.load(urllib.request.urlopen(req, timeout=300))


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def gold_chunk_keys(question: dict, doc_ids: dict) -> list:
    """Chunks of the expected document that contain the answer phrase."""
    rows = db._fetch(f"SELECT id, content FROM {STRATEGY} WHERE doc_id = %s", (doc_ids[question["doc"]],))
    evidence = normalize(question["evidence"])
    return [f"{STRATEGY}:{cid}" for cid, content in rows if evidence in normalize(content)]


def previous_search(question: str, model_ids: list):
    """A rated search for this exact question that already covers every model —
    reused so re-running the test doesn't duplicate History/Analytics."""
    rows = db._fetch("""SELECT h.id FROM search_history h
                        WHERE h.mode = 'models' AND h.query = %s
                          AND EXISTS (SELECT 1 FROM relevance_marks r WHERE r.search_id = h.id AND r.relevant)
                        ORDER BY h.id DESC LIMIT 1""", (question,))
    if not rows:
        return None
    detail = db.get_search_detail(rows[0][0])
    covered = {e["model_id"] for e in detail["results"]["models"] if not e.get("error")}
    if not set(model_ids) <= covered:
        return None
    return {"search_id": detail["id"], "results": detail["results"]}


def run(question_files: list):
    questions = [q for f in question_files for q in json.load(open(f))]
    doc_ids = {d["filename"]: d["id"] for d in db.get_documents()}
    models = [m for m in call("/api/models") if m["active"]]
    model_ids = [m["id"] for m in models]
    print(f"{len(questions)} questions × {len(models)} models, {STRATEGY}, top {TOP_K}")

    rows = []
    for q in questions:
        gold = gold_chunk_keys(q, doc_ids)
        if not gold:
            print(f"  ⚠ Q{q['id']}: answer phrase not found — skipped")
            continue
        res = previous_search(q["question"], model_ids)
        reused = res is not None
        if not reused:
            res = call("/api/search/models", {"query": q["question"], "top_k": TOP_K,
                                              "strategy": STRATEGY, "model_ids": model_ids})
            for key in gold:
                call(f"/api/searches/{res['search_id']}/mark", {"chunk_key": key, "relevant": True})

        ranks = {}
        for entry in res["results"]["models"]:
            ranking = [r["key"] for r in entry.get("ranking", [])]
            ranks[entry["model_id"]] = next((i + 1 for i, k in enumerate(ranking) if k in gold), None)
        rows.append({**q, "search_id": res["search_id"], "ranks": ranks,
                     "query_ms": {e["model_id"]: e.get("query_ms") for e in res["results"]["models"]}})
        top1 = sum(1 for r in ranks.values() if r == 1)
        print(f"  Q{q['id']:>3} #{res['search_id']}{' (reused)' if reused else ''}: "
              f"{top1}/{len(ranks)} models rank it #1")
    return models, rows


def write_report(models, rows):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.formatting.rule import ColorScaleRule
    from openpyxl.utils import get_column_letter

    analytics = call("/api/analytics/models")
    lb = {m["model_id"]: m for m in analytics["leaderboard"]}
    n = len(rows)

    def metrics(mid, subset=None):
        rs = [r["ranks"].get(mid) for r in (subset or rows)]
        k = len(rs)
        return {
            "top1": sum(1 for r in rs if r == 1) / k, "top3": sum(1 for r in rs if r and r <= 3) / k,
            "top5": sum(1 for r in rs if r and r <= 5) / k, "mrr": sum(1 / r for r in rs if r) / k,
        }

    def base_name(m):
        return m["display_name"].split(" @")[0]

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

    wb = Workbook()

    # ── Summary
    ws = wb.active
    ws.title = "Summary"
    header(ws, ["Rank", "Model", "Base model", "Dimensions", "Accuracy Top-1", "Top-3", "Top-5", "MRR",
                "Right Doc", "Correct Top-1 (of %d)" % n, "s / chunk (embed)", "Query ms",
                "GB per 1M chunks (vector)", "GB per 1M chunks (halfvec)", "Runs"])
    ordered = sorted(models, key=lambda m: (-metrics(m["id"])["top1"], -metrics(m["id"])["mrr"]))
    for i, m in enumerate(ordered, 1):
        mt, a = metrics(m["id"]), lb.get(m["id"], {})
        dims = m["dimensions"]
        qms = [r["query_ms"].get(m["id"]) for r in rows if r["query_ms"].get(m["id"]) is not None]
        ws.append([i, m["display_name"], base_name(m), dims, mt["top1"], mt["top3"], mt["top5"],
                   round(mt["mrr"], 3), a.get("doc1"), sum(1 for r in rows if r["ranks"].get(m["id"]) == 1),
                   round(a["sec_per_chunk"], 4) if a.get("sec_per_chunk") else None,
                   round(sum(qms) / len(qms)) if qms else None,
                   round(dims * 4 * 1e6 / 1e9, 2), round(dims * 2 * 1e6 / 1e9, 2),
                   "Local" if m["provider"] == "local" else "API"])
    last = ws.max_row
    for row in ws.iter_rows(min_row=2, min_col=5, max_col=9):
        for c in row:
            if c.column != 8:
                c.number_format = "0%"
    for col in "EFGHI":
        ws.conditional_formatting.add(f"{col}2:{col}{last}", ColorScaleRule(
            start_type="min", start_color="F8696B", mid_type="percentile", mid_value=50,
            mid_color="FFEB84", end_type="max", end_color="63BE7B"))
    ws.append([])
    for note in [
        f"Test: {n} questions over {len({r['doc'] for r in rows})} documents, {STRATEGY} chunks, Top {TOP_K}. Run through the playground API; "
        "correct chunks marked ✓ Relevant (searches visible in History / Analytics).",
        "Accuracy Top-1 = correct chunk ranked first. Top-3/Top-5 = correct chunk in the first 3/5. "
        "MRR = average of 1/rank. Right Doc = top result from the correct document.",
        "Shortened sizes (@512, @256, @768) keep the first N numbers of the full vector and re-normalize (Matryoshka).",
        "Storage = raw vectors only; an HNSW index adds roughly 1–2× on top. halfvec = 16-bit pgvector type.",
        f"With {n} questions, 1 question = {100 / n:.0f} percentage points — treat differences of 2–4 points as noise.",
    ]:
        ws.append([note])
    widths(ws, [6, 28, 20, 11, 10, 8, 8, 8, 9, 12, 11, 9, 13, 13, 7])
    ws.freeze_panes = "C2"

    # ── Dimension comparison (each base model: full size vs shortened)
    ws = wb.create_sheet("Dimension Comparison")
    header(ws, ["Base model", "Dimensions", "Top-1", "Top-3", "Top-5", "MRR",
                "Δ Top-1 vs full", "Δ Top-5 vs full", "Storage vs full"])
    groups = {}
    for m in models:
        groups.setdefault(base_name(m), []).append(m)
    for name, ms in groups.items():
        ms.sort(key=lambda m: -m["dimensions"])
        full = metrics(ms[0]["id"])
        for m in ms:
            mt = metrics(m["id"])
            ws.append([name, m["dimensions"], mt["top1"], mt["top3"], mt["top5"], round(mt["mrr"], 3),
                       mt["top1"] - full["top1"], mt["top5"] - full["top5"],
                       m["dimensions"] / ms[0]["dimensions"]])
        ws.append([])
    for row in ws.iter_rows(min_row=2, min_col=3, max_col=9):
        for c in row:
            if c.value is not None and c.column != 6:
                c.number_format = "+0%;-0%;0%" if c.column in (7, 8) else "0%"
    widths(ws, [22, 11, 9, 9, 9, 9, 14, 14, 14])

    # ── Per question
    ws = wb.create_sheet("Per Question")
    header(ws, ["ID", "Document", "Question", "Answer phrase", "Search #"] + [m["display_name"] for m in ordered])
    for r in rows:
        ws.append([r["id"], r["doc"], r["question"], r["evidence"], r["search_id"]] +
                  [r["ranks"].get(m["id"]) or "miss" for m in ordered])
    for row in ws.iter_rows(min_row=2, min_col=6, max_col=5 + len(ordered)):
        for c in row:
            c.alignment = Alignment(horizontal="center")
            c.fill = green if c.value == 1 else red if c.value == "miss" else yellow
    widths(ws, [5, 30, 50, 40, 9] + [14] * len(ordered))
    ws.freeze_panes = "F2"

    # ── Per document
    ws = wb.create_sheet("Per Document")
    header(ws, ["Document", "Questions"] + [f"{m['display_name']} Top-1" for m in ordered])
    for doc in sorted({r["doc"] for r in rows}):
        subset = [r for r in rows if r["doc"] == doc]
        ws.append([doc, len(subset)] + [metrics(m["id"], subset)["top1"] for m in ordered])
    for row in ws.iter_rows(min_row=2, min_col=3, max_col=2 + len(ordered)):
        for c in row:
            c.number_format = "0%"
    widths(ws, [45, 10] + [14] * len(ordered))

    wb.save(REPORT_FILE)
    return ordered, metrics


if __name__ == "__main__":
    models, rows = run(sys.argv[1:] or [QUESTIONS_FILE])
    ordered, metrics = write_report(models, rows)
    print("\nModel                          Dim   Top-1  Top-3  Top-5   MRR")
    for m in ordered:
        mt = metrics(m["id"])
        print(f"{m['display_name']:<30}{m['dimensions']:>5}  {mt['top1']:>5.0%}  {mt['top3']:>5.0%}"
              f"  {mt['top5']:>5.0%}  {mt['mrr']:.3f}")
    print(f"\nReport: {REPORT_FILE}")
