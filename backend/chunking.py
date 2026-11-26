"""
Chunking Strategies — 3 LlamaIndex strategies for RAG.

1. SentenceSplitter    — rule-based, splits on sentence boundaries
2. SemanticSplitter    — AI-based, detects topic shifts using embeddings
3. HierarchicalParser  — multi-level tree (parent → child → leaf)
"""

from llama_index.core import Document
from llama_index.core.node_parser import (
    SentenceSplitter,
    SemanticSplitterNodeParser,
    HierarchicalNodeParser,
    get_leaf_nodes,
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

SEMANTIC_MAX_TOKENS = 1024


def run_all_strategies(text: str, embed_model_ll: HuggingFaceEmbedding) -> dict:
    """
    Run all 3 chunking strategies on the given text.
    Returns a dict with strategy results.
    """
    document = Document(text=text, metadata={"source": "uploaded_file"})
    strategies = {}

    # ── Strategy 1: SentenceSplitter ──
    splitter = SentenceSplitter(chunk_size=256, chunk_overlap=30)
    nodes = splitter.get_nodes_from_documents([document])
    strategies["sentence_splitter"] = {
        "name": "SentenceSplitter",
        "description": "Splits on sentence boundaries (256 tokens, 30 overlap)",
        "chunks": [node.get_content() for node in nodes],
    }

    # ── Strategy 2: SemanticSplitter ──
    splitter = SemanticSplitterNodeParser(
        embed_model=embed_model_ll,
        breakpoint_percentile_threshold=85,
        buffer_size=1,
    )
    nodes = splitter.get_nodes_from_documents([document])
    # Topic shifts alone can produce huge chunks (e.g. a long one-topic slide deck),
    # so oversized ones are split again on sentence boundaries.
    size_cap = SentenceSplitter(chunk_size=SEMANTIC_MAX_TOKENS, chunk_overlap=50)
    chunks = []
    for node in nodes:
        chunks.extend(size_cap.split_text(node.get_content()))
    strategies["semantic_splitter"] = {
        "name": "SemanticSplitter",
        "description": f"AI-based, detects topic shifts using embeddings (max {SEMANTIC_MAX_TOKENS} tokens)",
        "chunks": chunks,
    }

    # ── Strategy 3: HierarchicalNodeParser ──
    splitter = HierarchicalNodeParser.from_defaults(chunk_sizes=[1024, 256, 64])
    all_nodes = splitter.get_nodes_from_documents([document])
    leaf_nodes = get_leaf_nodes(all_nodes)
    node_map = {node.node_id: node for node in all_nodes}

    def get_level(node):
        depth = 0
        current = node
        while current.parent_node and current.parent_node.node_id in node_map:
            depth += 1
            current = node_map[current.parent_node.node_id]
        if depth == 0:
            return "parent"
        elif depth == 1:
            return "child"
        return "leaf"

    hierarchical_nodes = []
    for node in all_nodes:
        parent_id = None
        if node.parent_node and node.parent_node.node_id in node_map:
            parent_id = node.parent_node.node_id
        hierarchical_nodes.append({
            "node_id": node.node_id,
            "parent_node_id": parent_id,
            "level": get_level(node),
            "content": node.get_content(),
        })

    strategies["hierarchical_splitter"] = {
        "name": "HierarchicalNodeParser",
        "description": "3 levels (1024/256/64 tokens) — search leaf, return parent",
        "chunks": [node.get_content() for node in leaf_nodes],
        "hierarchical_nodes": hierarchical_nodes,
    }

    return strategies
