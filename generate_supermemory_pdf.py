"""
Generate comprehensive Supermemory API & Architecture PDF for RAG Playground.
"""

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch, mm
from reportlab.lib.colors import HexColor, white, black
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, KeepTogether, HRFlowable,
)
from reportlab.graphics.shapes import Drawing, Rect, String, Line, Polygon, Group, Circle
from reportlab.graphics import renderPDF

# ── Colors ──
PRIMARY = HexColor("#6366f1")
PRIMARY_LIGHT = HexColor("#e0e1ff")
GREEN = HexColor("#059669")
GREEN_LIGHT = HexColor("#d1fae5")
ORANGE = HexColor("#d97706")
ORANGE_LIGHT = HexColor("#fef3c7")
RED = HexColor("#ef4444")
PINK = HexColor("#ec4899")
PINK_LIGHT = HexColor("#fce7f3")
BLUE = HexColor("#3b82f6")
BLUE_LIGHT = HexColor("#dbeafe")
PURPLE = HexColor("#a855f7")
DARK = HexColor("#1a1a2e")
GRAY = HexColor("#6b7280")
LIGHT_GRAY = HexColor("#f3f4f6")
BORDER = HexColor("#e5e7eb")


def build_pdf():
    output_path = "/Users/iconflux/Documents/python_learning/rag_playground/Supermemory_Guide.pdf"
    doc = SimpleDocTemplate(
        output_path, pagesize=A4,
        leftMargin=50, rightMargin=50, topMargin=50, bottomMargin=50,
    )
    W = A4[0] - 100  # usable width

    styles = getSampleStyleSheet()

    # Custom styles
    styles.add(ParagraphStyle(
        "CoverTitle", parent=styles["Title"], fontSize=32, leading=38,
        textColor=PRIMARY, alignment=TA_CENTER, spaceAfter=8,
    ))
    styles.add(ParagraphStyle(
        "CoverSub", parent=styles["Normal"], fontSize=14, leading=18,
        textColor=GRAY, alignment=TA_CENTER, spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        "H1", parent=styles["Heading1"], fontSize=22, leading=26,
        textColor=PRIMARY, spaceBefore=20, spaceAfter=10,
    ))
    styles.add(ParagraphStyle(
        "H2", parent=styles["Heading2"], fontSize=16, leading=20,
        textColor=DARK, spaceBefore=14, spaceAfter=8,
    ))
    styles.add(ParagraphStyle(
        "H3", parent=styles["Heading3"], fontSize=13, leading=16,
        textColor=GRAY, spaceBefore=10, spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        "Body", parent=styles["Normal"], fontSize=10, leading=14,
        textColor=DARK, alignment=TA_JUSTIFY, spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        "CodeBlock", parent=styles["Normal"], fontSize=9, leading=12,
        fontName="Courier", textColor=DARK, backColor=LIGHT_GRAY,
        leftIndent=12, rightIndent=12, spaceBefore=4, spaceAfter=8,
        borderPadding=(6, 6, 6, 6),
    ))
    styles.add(ParagraphStyle(
        "Note", parent=styles["Normal"], fontSize=9, leading=13,
        textColor=GRAY, leftIndent=14, borderPadding=(6, 8, 6, 8),
        spaceAfter=8,
    ))
    styles.add(ParagraphStyle(
        "TableCell", parent=styles["Normal"], fontSize=9, leading=12,
        textColor=DARK,
    ))
    styles.add(ParagraphStyle(
        "TableHeader", parent=styles["Normal"], fontSize=9, leading=12,
        textColor=white, fontName="Helvetica-Bold",
    ))

    story = []

    # ═══════════════════════════════════════════
    # COVER PAGE
    # ═══════════════════════════════════════════
    story.append(Spacer(1, 100))
    story.append(Paragraph("Supermemory", styles["CoverTitle"]))
    story.append(Paragraph("API Reference & Architecture Guide", styles["CoverSub"]))
    story.append(Spacer(1, 16))
    story.append(Paragraph("RAG Chunking Playground Integration", styles["CoverSub"]))
    story.append(Spacer(1, 40))

    # Cover info box
    cover_data = [
        ["Instance", "https://supermemory.iconflux.dev"],
        ["Container Tag", "rag-playground"],
        ["Embedding Model", "bge-base-en-v1.5 (768 dimensions)"],
        ["Search Mode", "v4 Hybrid (memories + chunks)"],
        ["Date", "August 2026"],
    ]
    cover_table = Table(cover_data, colWidths=[120, W - 120])
    cover_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), PRIMARY_LIGHT),
        ("TEXTCOLOR", (0, 0), (0, -1), PRIMARY),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(cover_table)
    story.append(PageBreak())

    # ═══════════════════════════════════════════
    # TABLE OF CONTENTS
    # ═══════════════════════════════════════════
    story.append(Paragraph("Table of Contents", styles["H1"]))
    toc_items = [
        "1. Overview - What is Supermemory?",
        "2. API Reference - All Endpoints Used",
        "3. Processing Pipeline - How Files Are Processed",
        "4. Chunking Strategy - Type-Aware Splitting",
        "5. Dreaming & Memory Graph - What Makes It Unique",
        "6. Integration Flow - How It Works in the Playground",
        "7. Code Walkthrough - supermemory_strategy.py",
        "8. Gotchas & Troubleshooting",
    ]
    for item in toc_items:
        story.append(Paragraph(item, styles["Body"]))
    story.append(PageBreak())

    # ═══════════════════════════════════════════
    # 1. OVERVIEW
    # ═══════════════════════════════════════════
    story.append(Paragraph("1. Overview - What is Supermemory?", styles["H1"]))
    story.append(Paragraph(
        "Supermemory is a Memory API with a temporal vector-graph engine and a custom learning model. "
        "Unlike traditional RAG systems that only store and search chunks, Supermemory adds a "
        "<b>dreaming phase</b> that extracts atomic facts (memories) from your documents and connects "
        "them in a living knowledge graph.",
        styles["Body"]
    ))
    story.append(Spacer(1, 8))

    story.append(Paragraph("Key Differentiators", styles["H2"]))
    diff_data = [
        [Paragraph("<b>Feature</b>", styles["TableHeader"]),
         Paragraph("<b>Traditional RAG</b>", styles["TableHeader"]),
         Paragraph("<b>Supermemory</b>", styles["TableHeader"])],
        ["Chunking", "Fixed-size or semantic", "Type-aware (sentence, AST, topic)"],
        ["Search", "Vector similarity only", "Hybrid (vector + graph memories)"],
        ["Knowledge", "Static chunks", "Living graph with update/extend/derive"],
        ["Deduplication", "Manual", "Automatic via dreaming"],
        ["Temporal", "No awareness", "isLatest flags, version history"],
        ["Output", "Chunks only", "Chunks + Memories + Profile"],
    ]
    diff_table = Table(diff_data, colWidths=[W * 0.2, W * 0.35, W * 0.45])
    diff_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("BACKGROUND", (0, 1), (-1, -1), white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, LIGHT_GRAY]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(diff_table)
    story.append(PageBreak())

    # ═══════════════════════════════════════════
    # 2. API REFERENCE
    # ═══════════════════════════════════════════
    story.append(Paragraph("2. API Reference - All Endpoints Used", styles["H1"]))
    story.append(Paragraph(
        "The RAG Playground uses 5 Supermemory API endpoints. All requests require "
        "the <font face='Courier' size='9'>Authorization: Bearer {API_KEY}</font> header.",
        styles["Body"]
    ))

    # --- API 1: Health Check ---
    story.append(Spacer(1, 10))
    story.append(Paragraph("2.1 Health Check", styles["H2"]))

    api1_data = [
        [Paragraph("<b>Property</b>", styles["TableHeader"]),
         Paragraph("<b>Value</b>", styles["TableHeader"])],
        ["Method", "GET"],
        ["Endpoint", "/"],
        ["Used In", "supermemory_strategy.py -> health_check()"],
        ["Called When", "Server startup"],
        ["Success", "200 OK"],
    ]
    api1_table = Table(api1_data, colWidths=[120, W - 120])
    api1_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), GREEN),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("BACKGROUND", (0, 1), (0, -1), GREEN_LIGHT),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
    ]))
    story.append(api1_table)
    story.append(Paragraph(
        "<b>Purpose:</b> Verifies the Supermemory instance is reachable. If unreachable, server "
        "still starts but Supermemory strategy is skipped for uploads/searches.",
        styles["Note"]
    ))

    # --- API 2: Add Document ---
    story.append(Spacer(1, 10))
    story.append(Paragraph("2.2 Add Text Document", styles["H2"]))

    api2_data = [
        [Paragraph("<b>Property</b>", styles["TableHeader"]),
         Paragraph("<b>Value</b>", styles["TableHeader"])],
        ["Method", "POST"],
        ["Endpoint", "/v3/documents"],
        ["Content-Type", "application/json"],
        ["Used In", "supermemory_strategy.py -> add_document()"],
        ["Called When", "File upload (after text extraction)"],
        ["Response", '{"id": "KtGcz...", "status": "queued"}'],
    ]
    api2_table = Table(api2_data, colWidths=[120, W - 120])
    api2_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("BACKGROUND", (0, 1), (0, -1), PRIMARY_LIGHT),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
    ]))
    story.append(api2_table)

    story.append(Paragraph("Request Body:", styles["H3"]))
    story.append(Paragraph(
        '{\n'
        '    "content": "Full extracted text...",\n'
        '    "containerTag": "rag-playground",\n'
        '    "customId": "doc_id_from_playground",\n'
        '    "metadata": {\n'
        '        "filename": "handbook.pdf",\n'
        '        "source": "rag-playground"\n'
        '    }\n'
        '}',
        styles["CodeBlock"]
    ))
    story.append(Paragraph(
        "<b>Note:</b> We send pre-extracted text instead of the raw file because the self-hosted "
        "instance has an internal URL mismatch (files stored at localhost:6767 but instance runs "
        "behind reverse proxy). Dreaming mode is 'dynamic' (default) - 'instant' causes a race condition.",
        styles["Note"]
    ))

    # --- API 3: Upload File ---
    story.append(Spacer(1, 10))
    story.append(Paragraph("2.3 Upload File (Binary)", styles["H2"]))

    api3_data = [
        [Paragraph("<b>Property</b>", styles["TableHeader"]),
         Paragraph("<b>Value</b>", styles["TableHeader"])],
        ["Method", "POST"],
        ["Endpoint", "/v3/documents/file"],
        ["Content-Type", "multipart/form-data"],
        ["Used In", "Not currently used (text fallback instead)"],
        ["Fields", "file (binary), containerTag, customId"],
        ["Response", '{"id": "...", "status": "queued"}'],
    ]
    api3_table = Table(api3_data, colWidths=[120, W - 120])
    api3_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ORANGE),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("BACKGROUND", (0, 1), (0, -1), ORANGE_LIGHT),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
    ]))
    story.append(api3_table)
    story.append(Paragraph(
        "<b>Status:</b> Not used due to server config issues. To enable: set PUBLIC_URL=https://supermemory.iconflux.dev "
        "in Supermemory config + client_max_body_size 50M in nginx.",
        styles["Note"]
    ))

    # --- API 4: Poll Status ---
    story.append(Spacer(1, 10))
    story.append(Paragraph("2.4 Poll Document Status", styles["H2"]))

    api4_data = [
        [Paragraph("<b>Property</b>", styles["TableHeader"]),
         Paragraph("<b>Value</b>", styles["TableHeader"])],
        ["Method", "GET"],
        ["Endpoint", "/v3/documents/{id}"],
        ["Used In", "supermemory_strategy.py -> _wait_for_processing()"],
        ["Called When", "After add_document(), every 2s until done"],
        ["Key Fields", "status, dreamingStatus"],
    ]
    api4_table = Table(api4_data, colWidths=[120, W - 120])
    api4_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), BLUE),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("BACKGROUND", (0, 1), (0, -1), BLUE_LIGHT),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
    ]))
    story.append(api4_table)

    story.append(Paragraph("Status Progression:", styles["H3"]))
    status_data = [
        [Paragraph("<b>Status</b>", styles["TableHeader"]),
         Paragraph("<b>Meaning</b>", styles["TableHeader"]),
         Paragraph("<b>Action</b>", styles["TableHeader"])],
        ["queued", "Waiting to be processed", "Keep polling"],
        ["extracting", "Text being extracted from content", "Keep polling"],
        ["chunking", "Content being split into chunks", "Keep polling"],
        ["embedding", "Chunks being vectorized (bge-base, 768d)", "Keep polling"],
        ["indexing", "Vectors being stored in search index", "Keep polling"],
        ["done", "Ready for search", "Check dreamingStatus too"],
        ["failed", "Processing error", "Stop polling, log error"],
    ]
    status_table = Table(status_data, colWidths=[W * 0.18, W * 0.47, W * 0.35])
    status_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), DARK),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("PADDING", (0, 0), (-1, -1), 5),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, LIGHT_GRAY]),
    ]))
    story.append(status_table)
    story.append(Paragraph(
        "<b>Important:</b> Both status='done' AND dreamingStatus='done' must be true before search "
        "will return complete results. A 3-second pause after both are done ensures index consistency.",
        styles["Note"]
    ))

    story.append(PageBreak())

    # --- API 5: Search ---
    story.append(Paragraph("2.5 Search (v4 Hybrid)", styles["H2"]))

    api5_data = [
        [Paragraph("<b>Property</b>", styles["TableHeader"]),
         Paragraph("<b>Value</b>", styles["TableHeader"])],
        ["Method", "POST"],
        ["Endpoint", "/v4/search"],
        ["Content-Type", "application/json"],
        ["Used In", "supermemory_strategy.py -> search()"],
        ["Called When", "User searches in playground"],
    ]
    api5_table = Table(api5_data, colWidths=[120, W - 120])
    api5_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("BACKGROUND", (0, 1), (0, -1), PRIMARY_LIGHT),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
    ]))
    story.append(api5_table)

    story.append(Paragraph("Request Body:", styles["H3"]))
    story.append(Paragraph(
        '{\n'
        '    "q": "What is the leave policy?",\n'
        '    "containerTag": "rag-playground",\n'
        '    "searchMode": "hybrid",\n'
        '    "limit": 3\n'
        '}',
        styles["CodeBlock"]
    ))
    story.append(Paragraph(
        '<b>WARNING:</b> Do NOT pass the "include" field - it causes 0 results on this self-hosted '
        'instance. The response already contains chunk, documents, and metadata fields by default.',
        styles["Note"]
    ))

    story.append(Paragraph("Response Structure:", styles["H3"]))
    story.append(Paragraph(
        '{\n'
        '    "results": [\n'
        '        {\n'
        '            "chunk": "matched text...",\n'
        '            "memory": null,              // or extracted memory text\n'
        '            "similarity": 0.7743,\n'
        '            "metadata": {"filename": "handbook.pdf"},\n'
        '            "documents": [{"id": "...", "title": "..."}]\n'
        '        }\n'
        '    ],\n'
        '    "total": 3,\n'
        '    "timing": 56\n'
        '}',
        styles["CodeBlock"]
    ))

    story.append(Paragraph("Result Normalization (to playground format):", styles["H3"]))
    norm_data = [
        [Paragraph("<b>SM Field</b>", styles["TableHeader"]),
         Paragraph("<b>Playground Field</b>", styles["TableHeader"]),
         Paragraph("<b>Logic</b>", styles["TableHeader"])],
        ["chunk or memory", "text", "First non-empty wins"],
        ["similarity", "similarity", "Normalized to 0-1"],
        ["documents[0].metadata.filename", "filename", "Fallback to result metadata"],
        ["documents[0].id", "doc_id", "Fallback to customId"],
        ["(computed)", "source_type", '"memory" if has memory field, else "chunk"'],
    ]
    norm_table = Table(norm_data, colWidths=[W * 0.3, W * 0.25, W * 0.45])
    norm_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), DARK),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("PADDING", (0, 0), (-1, -1), 5),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, LIGHT_GRAY]),
    ]))
    story.append(norm_table)

    # Retry mechanism
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "<b>Retry Mechanism:</b> If first search returns 0 results, retries up to 3 times with 5-second "
        "gaps. This handles index lag where status is 'done' but chunks aren't queryable yet.",
        styles["Note"]
    ))

    # --- API 6: Delete ---
    story.append(Spacer(1, 10))
    story.append(Paragraph("2.6 Delete Document", styles["H2"]))

    api6_data = [
        [Paragraph("<b>Property</b>", styles["TableHeader"]),
         Paragraph("<b>Value</b>", styles["TableHeader"])],
        ["Method", "DELETE"],
        ["Endpoint", "/v3/documents/{id}"],
        ["Used In", "supermemory_strategy.py -> delete_document()"],
        ["Called When", "User deletes a document from playground"],
        ["Success", "204 No Content (404 = already gone, treated as OK)"],
        ["ID Priority", "supermemory_id (internal) > doc_id (customId fallback)"],
    ]
    api6_table = Table(api6_data, colWidths=[120, W - 120])
    api6_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), RED),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("BACKGROUND", (0, 1), (0, -1), HexColor("#fee2e2")),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
    ]))
    story.append(api6_table)
    story.append(Paragraph(
        "<b>Enhancement:</b> The Supermemory internal ID (returned at upload) is now stored in the "
        "documents.supermemory_id column. On delete, this ID is used instead of the playground's "
        "customId for reliable cleanup of all chunks and memories.",
        styles["Note"]
    ))

    story.append(PageBreak())

    # ═══════════════════════════════════════════
    # 3. PROCESSING PIPELINE
    # ═══════════════════════════════════════════
    story.append(Paragraph("3. Processing Pipeline", styles["H1"]))
    story.append(Paragraph(
        "When a file is uploaded, Supermemory processes it through 6 stages. "
        "Each stage transforms the content further until it's searchable.",
        styles["Body"]
    ))

    # Pipeline diagram
    d = Drawing(W, 70)
    stages = [
        ("queued", GRAY), ("extracting", ORANGE), ("chunking", ORANGE),
        ("embedding", PRIMARY), ("indexing", BLUE), ("done", GREEN),
    ]
    box_w = 72
    gap = (W - len(stages) * box_w) / (len(stages) - 1)
    for i, (label, color) in enumerate(stages):
        x = i * (box_w + gap)
        d.add(Rect(x, 20, box_w, 30, fillColor=color, strokeColor=None, rx=6, ry=6))
        d.add(String(x + box_w / 2, 32, label, fontSize=9, fillColor=white,
                      textAnchor="middle", fontName="Helvetica-Bold"))
        if i < len(stages) - 1:
            ax = x + box_w + 2
            d.add(Line(ax, 35, ax + gap - 4, 35, strokeColor=GRAY, strokeWidth=1.5))
            d.add(Polygon(
                points=[ax + gap - 4, 31, ax + gap - 4, 39, ax + gap + 2, 35],
                fillColor=GRAY, strokeColor=None,
            ))
    story.append(d)
    story.append(Spacer(1, 8))

    # Dreaming phase (separate)
    d2 = Drawing(W, 50)
    d2.add(Rect(W / 2 - 80, 10, 160, 30, fillColor=PINK, strokeColor=None, rx=6, ry=6))
    d2.add(String(W / 2, 22, "dreaming (after done)", fontSize=9, fillColor=white,
                   textAnchor="middle", fontName="Helvetica-Bold"))
    d2.add(Line(W / 2, 40, W / 2, 48, strokeColor=PINK, strokeWidth=1.5))
    story.append(d2)

    story.append(Paragraph("Extraction Methods by File Type:", styles["H2"]))
    extract_data = [
        [Paragraph("<b>File Type</b>", styles["TableHeader"]),
         Paragraph("<b>Formats</b>", styles["TableHeader"]),
         Paragraph("<b>Extraction Method</b>", styles["TableHeader"])],
        ["Documents", "PDF, DOCX, XLSX, PPTX", "Text extraction + OCR for scanned documents"],
        ["Text/Structured", "TXT, JSON, CSV, MD", "Direct text processing"],
        ["Code", "Any language", "Plaintext with AST-aware processing"],
        ["Web URLs", "Any URL", "Markdowner - strips nav/ads, extracts clean content"],
        ["Images", "PNG, JPG, WebP, GIF", "OCR + visual interpretation"],
        ["Audio", "MP3, WAV, M4A", "Transcription + speaker detection + topic segmentation"],
        ["Video", "MP4, WebM", "Transcription + speaker detection + topic segmentation"],
    ]
    extract_table = Table(extract_data, colWidths=[W * 0.18, W * 0.28, W * 0.54])
    extract_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), DARK),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("PADDING", (0, 0), (-1, -1), 5),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, LIGHT_GRAY]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(extract_table)
    story.append(Paragraph(
        "<b>Max file size:</b> 50MB. URLs fetch up to 10MB. Processing: near-instant for text, 10+ seconds for video.",
        styles["Note"]
    ))

    story.append(PageBreak())

    # ═══════════════════════════════════════════
    # 4. CHUNKING STRATEGY
    # ═══════════════════════════════════════════
    story.append(Paragraph("4. Chunking Strategy - Type-Aware Splitting", styles["H1"]))
    story.append(Paragraph(
        "Supermemory doesn't use a single chunking strategy. It applies type-aware chunking "
        "based on the content type, choosing the optimal splitting method automatically.",
        styles["Body"]
    ))

    story.append(Paragraph("4.1 Text / Documents - Sentence-Level Chunking", styles["H2"]))
    story.append(Paragraph(
        "For regular text and documents, Supermemory uses <b>sentence-level chunking</b> with "
        "<b>2-sentence overlap</b> between chunks. This means chunks split at natural sentence "
        "boundaries rather than at fixed token counts.",
        styles["Body"]
    ))
    story.append(Paragraph(
        'Chunk 1: "Sentence A. Sentence B. Sentence C."\n'
        'Chunk 2: "Sentence B. Sentence C. Sentence D."\n'
        '          ^ overlap ensures no context lost at boundaries',
        styles["CodeBlock"]
    ))

    story.append(Paragraph("4.2 Code - AST-Aware Chunking", styles["H2"]))
    story.append(Paragraph(
        "For code files, Supermemory uses <b>code-chunk</b> which understands AST (Abstract Syntax Tree) "
        "boundaries. This keeps logical units intact:",
        styles["Body"]
    ))
    story.append(Paragraph(
        "- Complete functions (never split mid-function)\n"
        "- Full classes with their methods\n"
        "- Logical blocks (if/for/while)\n"
        "- Import groups kept together",
        styles["CodeBlock"]
    ))

    story.append(Paragraph("4.3 Audio/Video - Topic Segmentation", styles["H2"]))
    story.append(Paragraph(
        "For audio and video files, Supermemory splits by <b>detected topic shifts</b>, not fixed "
        "duration. Each segment represents one coherent topic from the conversation.",
        styles["Body"]
    ))

    story.append(Paragraph("4.4 Comparison with Playground's Local Strategies", styles["H2"]))
    comp_data = [
        [Paragraph("<b>Strategy</b>", styles["TableHeader"]),
         Paragraph("<b>Chunking Method</b>", styles["TableHeader"]),
         Paragraph("<b>Overlap</b>", styles["TableHeader"]),
         Paragraph("<b>Best For</b>", styles["TableHeader"])],
        ["SentenceSplitter", "Fixed: 256 tokens per chunk", "30 tokens", "Predictable chunk sizes"],
        ["SemanticSplitter", "AI-detected topic shifts", "None (topic boundaries)", "Topic-coherent chunks"],
        ["HierarchicalNodeParser", "3-level tree (parent/child/leaf)", "Parent context", "Context-rich retrieval"],
        ["Supermemory", "Sentence-level + type-aware", "2 sentences", "Natural boundaries + memories"],
    ]
    comp_table = Table(comp_data, colWidths=[W * 0.22, W * 0.30, W * 0.2, W * 0.28])
    comp_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), DARK),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("PADDING", (0, 0), (-1, -1), 5),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, LIGHT_GRAY]),
        ("BACKGROUND", (0, 4), (-1, 4), PRIMARY_LIGHT),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(comp_table)

    story.append(PageBreak())

    # ═══════════════════════════════════════════
    # 5. DREAMING & MEMORY GRAPH
    # ═══════════════════════════════════════════
    story.append(Paragraph("5. Dreaming & Memory Graph", styles["H1"]))
    story.append(Paragraph(
        "After indexing, Supermemory runs a secondary 'dreaming' phase. A custom learning model "
        "reads the chunks and extracts atomic facts (memories), then connects them in a temporal "
        "vector-graph. This is what makes Supermemory fundamentally different from traditional RAG.",
        styles["Body"]
    ))

    story.append(Paragraph("5.1 Memory Extraction Example", styles["H2"]))
    story.append(Paragraph("Input chunk:", styles["H3"]))
    story.append(Paragraph(
        '"We consider the employees of IConflux Technologies Pvt. Ltd. to be one of its\n'
        'most valuable resources. Each employee is entitled to 18 paid leaves per year.\n'
        'Sick leave is 12 days per year. Casual leave is 6 days per year."',
        styles["CodeBlock"]
    ))
    story.append(Paragraph("Extracted memories (atomic facts):", styles["H3"]))
    story.append(Paragraph(
        '-> "IConflux employees get 18 paid leaves per year"\n'
        '-> "Sick leave at IConflux is 12 days per year"\n'
        '-> "Casual leave at IConflux is 6 days per year"',
        styles["CodeBlock"]
    ))

    story.append(Paragraph("5.2 Graph Relationship Types", styles["H2"]))
    rel_data = [
        [Paragraph("<b>Relationship</b>", styles["TableHeader"]),
         Paragraph("<b>What Happens</b>", styles["TableHeader"]),
         Paragraph("<b>Example</b>", styles["TableHeader"])],
        ["Updates", "New fact REPLACES old one\n(history kept for audit)",
         '"Leave is now 20 days" supersedes\n"Leave is 18 days"'],
        ["Extends", "New fact ENRICHES\nwithout invalidating",
         '"Sick leave requires medical certificate"\nextends "Sick leave is 12 days"'],
        ["Derives", "System INFERS unstated\nconclusions from patterns",
         "From frequent leave policy mentions\n-> derives 'HR-focused document'"],
    ]
    rel_table = Table(rel_data, colWidths=[W * 0.18, W * 0.35, W * 0.47])
    rel_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PURPLE),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, PINK_LIGHT]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(rel_table)

    story.append(Paragraph("5.3 Temporal Awareness", styles["H2"]))
    story.append(Paragraph(
        "Unlike plain vector search that treats all embeddings equally, Supermemory adds "
        "<b>isLatest</b> flags. When facts are updated, the old version is kept for audit but "
        "the new version is prioritized in search. You always get the <b>current truth</b>.",
        styles["Body"]
    ))

    story.append(Paragraph("5.4 Three Outputs from Every Document", styles["H2"]))
    output_data = [
        [Paragraph("<b>Output</b>", styles["TableHeader"]),
         Paragraph("<b>Description</b>", styles["TableHeader"]),
         Paragraph("<b>Used in Playground</b>", styles["TableHeader"])],
        ["Chunks", "Raw source material for grounding - text segments with\nembeddings for vector similarity search",
         "Yes - shown as '📄 Chunk'"],
        ["Memories", "Extracted atomic facts in a living graph - they update,\nlink, and deduplicate automatically",
         "Yes - shown as '🧠 Memory'"],
        ["Profile", "Summarized snapshot of all content under a container\ntag for persistent context",
         "Not currently used"],
    ]
    output_table = Table(output_data, colWidths=[W * 0.15, W * 0.55, W * 0.30])
    output_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), DARK),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, LIGHT_GRAY]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(output_table)

    story.append(Paragraph("5.5 Dreaming Modes", styles["H2"]))
    dream_data = [
        [Paragraph("<b>Mode</b>", styles["TableHeader"]),
         Paragraph("<b>Behavior</b>", styles["TableHeader"]),
         Paragraph("<b>Status</b>", styles["TableHeader"])],
        ["dynamic (default)", "Groups related docs, extracts after indexing.\nBest quality, no race conditions.",
         "Used in playground"],
        ["instant", "Processes immediately for real-time availability.\nCauses race condition on self-hosted.",
         "AVOIDED - breaks search"],
    ]
    dream_table = Table(dream_data, colWidths=[W * 0.22, W * 0.53, W * 0.25])
    dream_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PINK),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, PINK_LIGHT]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(dream_table)

    story.append(PageBreak())

    # ═══════════════════════════════════════════
    # 6. INTEGRATION FLOW
    # ═══════════════════════════════════════════
    story.append(Paragraph("6. Integration Flow - How It Works in the Playground", styles["H1"]))

    story.append(Paragraph("6.1 Upload Flow", styles["H2"]))
    upload_steps = [
        ["Step", "Action", "File", "API"],
        ["1", "User uploads file (PDF/TXT/DOCX)", "index.html", "-"],
        ["2", "FastAPI receives file, saves to disk", "main.py", "POST /api/upload"],
        ["3", "Extract text from file", "file_parser.py", "-"],
        ["4", "Run 3 local strategies (chunk + embed + store)", "chunking.py + database.py", "-"],
        ["5", "Send extracted text to Supermemory", "supermemory_strategy.py", "POST /v3/documents"],
        ["6", "Poll until status=done AND dreamingStatus=done", "supermemory_strategy.py", "GET /v3/documents/{id}"],
        ["7", "Store Supermemory ID in documents table", "database.py", "-"],
        ["8", "Return results to frontend", "main.py", "-"],
    ]
    upload_table = Table(upload_steps, colWidths=[W * 0.07, W * 0.40, W * 0.28, W * 0.25])
    upload_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("PADDING", (0, 0), (-1, -1), 5),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, LIGHT_GRAY]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(upload_table)

    story.append(Spacer(1, 12))
    story.append(Paragraph("6.2 Search Flow", styles["H2"]))
    search_steps = [
        ["Step", "Action", "File", "API"],
        ["1", "User enters search query", "index.html", "-"],
        ["2", "Embed query with bge-base-en-v1.5", "main.py", "-"],
        ["3", "Search 3 local pgvector tables (cosine similarity)", "database.py", "-"],
        ["4", "Search Supermemory (hybrid: memories + chunks)", "supermemory_strategy.py", "POST /v4/search"],
        ["5", "If 0 results, retry up to 3x with 5s gaps", "supermemory_strategy.py", "POST /v4/search"],
        ["6", "Normalize SM results + tag source_type", "supermemory_strategy.py", "-"],
        ["7", "Return all 4 strategies' results to frontend", "main.py", "-"],
        ["8", "Render 4-column comparison grid", "index.html", "-"],
    ]
    search_table = Table(search_steps, colWidths=[W * 0.07, W * 0.40, W * 0.28, W * 0.25])
    search_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), GREEN),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("PADDING", (0, 0), (-1, -1), 5),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, LIGHT_GRAY]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(search_table)

    story.append(Spacer(1, 12))
    story.append(Paragraph("6.3 Delete Flow", styles["H2"]))
    delete_steps = [
        ["Step", "Action", "File", "API"],
        ["1", "User clicks delete on a document", "index.html", "-"],
        ["2", "Get doc info including supermemory_id", "database.py", "-"],
        ["3", "Delete from PostgreSQL (CASCADE removes chunks)", "database.py", "-"],
        ["4", "Delete from Supermemory using stored SM ID", "supermemory_strategy.py", "DELETE /v3/documents/{id}"],
        ["5", "Remove file from disk", "main.py", "-"],
    ]
    delete_table = Table(delete_steps, colWidths=[W * 0.07, W * 0.40, W * 0.28, W * 0.25])
    delete_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), RED),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("PADDING", (0, 0), (-1, -1), 5),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, LIGHT_GRAY]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(delete_table)

    story.append(PageBreak())

    # ═══════════════════════════════════════════
    # 7. CODE WALKTHROUGH
    # ═══════════════════════════════════════════
    story.append(Paragraph("7. Code Walkthrough - supermemory_strategy.py", styles["H1"]))
    story.append(Paragraph(
        "The entire Supermemory integration lives in one file: "
        "<font face='Courier' size='9'>backend/supermemory_strategy.py</font>. "
        "Here's what each function does:",
        styles["Body"]
    ))

    func_data = [
        [Paragraph("<b>Function</b>", styles["TableHeader"]),
         Paragraph("<b>Lines</b>", styles["TableHeader"]),
         Paragraph("<b>API Call</b>", styles["TableHeader"]),
         Paragraph("<b>Purpose</b>", styles["TableHeader"])],
        ["add_document()", "29-69", "POST /v3/documents",
         "Send extracted text to SM, poll until processing complete, return SM doc ID"],
        ["_wait_for_processing()", "72-110", "GET /v3/documents/{id}",
         "Poll every 2s until status=done AND dreamingStatus=done, then 3s pause"],
        ["search()", "113-218", "POST /v4/search",
         "Hybrid search, retry 3x if 0 results, normalize results, tag source_type"],
        ["delete_document()", "221-244", "DELETE /v3/documents/{id}",
         "Delete using SM internal ID (preferred) or customId (fallback)"],
        ["health_check()", "247-253", "GET /",
         "Simple reachability check on server startup"],
    ]
    func_table = Table(func_data, colWidths=[W * 0.22, W * 0.08, W * 0.22, W * 0.48])
    func_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), DARK),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("PADDING", (0, 0), (-1, -1), 5),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, LIGHT_GRAY]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(func_table)

    story.append(Paragraph("Files Modified for Supermemory Integration:", styles["H2"]))
    files_data = [
        [Paragraph("<b>File</b>", styles["TableHeader"]),
         Paragraph("<b>Changes</b>", styles["TableHeader"])],
        ["backend/supermemory_strategy.py", "NEW - All SM API integration (5 functions, ~250 lines)"],
        ["backend/main.py", "Import SM module, health check on startup, SM calls in upload/search/delete"],
        ["backend/database.py", "Added supermemory_id column, SM in analytics (scoreboard, wins, query details)"],
        ["frontend/index.html", "4-column grid, SM result cards with source_type badges, analytics charts"],
        ["backend/requirements.txt", "Added requests==2.32.3"],
    ]
    files_table = Table(files_data, colWidths=[W * 0.38, W * 0.62])
    files_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, PRIMARY_LIGHT]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(files_table)

    story.append(PageBreak())

    # ═══════════════════════════════════════════
    # 8. GOTCHAS
    # ═══════════════════════════════════════════
    story.append(Paragraph("8. Gotchas & Troubleshooting", styles["H1"]))
    story.append(Paragraph(
        "Issues discovered and resolved during development of the Supermemory integration:",
        styles["Body"]
    ))

    gotcha_data = [
        [Paragraph("<b>Issue</b>", styles["TableHeader"]),
         Paragraph("<b>Root Cause</b>", styles["TableHeader"]),
         Paragraph("<b>Fix Applied</b>", styles["TableHeader"])],
        ['"include" field causes\n0 search results',
         "Self-hosted instance doesn't support\nthe include parameter in v4/search",
         "Removed include field from request.\nResponse has all fields by default."],
        ['dreaming: "instant"\ncauses 0 chunks',
         "Dreaming finishes before embedding\ncompletes - race condition",
         "Use default 'dynamic' mode.\nNever pass dreaming: 'instant'."],
        ["v3/search returns empty",
         "Only v4/search with hybrid mode\nworks on this instance",
         "Switched to POST /v4/search\nwith searchMode: 'hybrid'."],
        ["File upload processing\nfails (413 or stuck)",
         "Internal URL localhost:6767 is\nunreachable behind reverse proxy",
         "Send pre-extracted text via\nPOST /v3/documents instead."],
        ["Search returns 0\nright after status=done",
         "Search index has 3-5 second lag\nafter status becomes done",
         "3s post-done pause + retry\nmechanism (3x with 5s gaps)."],
        ["Delete doesn't clean\nSM data properly",
         "Using playground ID instead of\nSupermemory internal ID",
         "Store SM ID in DB column,\nuse it for DELETE calls."],
        ["Health check 404",
         "/health endpoint doesn't exist\non this instance",
         "Changed to GET / which\nreturns 200 if alive."],
        ["nginx 413 on large\nfile uploads",
         "Default nginx body size limit\ntoo small for PDFs",
         "Needs client_max_body_size 50M\nin nginx config (server fix)."],
    ]
    gotcha_table = Table(gotcha_data, colWidths=[W * 0.25, W * 0.37, W * 0.38])
    gotcha_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), RED),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, HexColor("#fee2e2")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(gotcha_table)

    story.append(Spacer(1, 16))
    story.append(Paragraph("Server-Side Fixes Still Pending:", styles["H2"]))
    pending_data = [
        [Paragraph("<b>Fix</b>", styles["TableHeader"]),
         Paragraph("<b>Where</b>", styles["TableHeader"]),
         Paragraph("<b>Effect</b>", styles["TableHeader"])],
        ["PUBLIC_URL=https://supermemory.iconflux.dev",
         "Supermemory server config",
         "Enables raw file upload (Supermemory's own parser)"],
        ["client_max_body_size 50M",
         "nginx config",
         "Allows large PDF uploads via file endpoint"],
    ]
    pending_table = Table(pending_data, colWidths=[W * 0.40, W * 0.25, W * 0.35])
    pending_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ORANGE),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, ORANGE_LIGHT]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(pending_table)

    # Build
    doc.build(story)
    print(f"PDF generated: {output_path}")


if __name__ == "__main__":
    build_pdf()
