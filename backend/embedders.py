"""
Embedders — turn text into vectors for any registered embedding model.

Providers:
  local   — any sentence-transformers model from Hugging Face (downloaded once, cached)
  openai  — OpenAI or any OpenAI-compatible embeddings API (api_key + optional base_url)

All vectors are L2-normalized so cosine distance behaves the same for every model.
"""

import threading

import numpy as np

_local_models = {}             # model_name -> SentenceTransformer
_locks = {}                    # model_name -> Lock (one encode at a time per model)
_registry_lock = threading.Lock()


def _lock_for(model_name: str) -> threading.Lock:
    with _registry_lock:
        return _locks.setdefault(model_name, threading.Lock())


def _load_local(model_name: str):
    from sentence_transformers import SentenceTransformer

    with _registry_lock:
        model = _local_models.get(model_name)
    if model is None:
        model = SentenceTransformer(model_name)
        with _registry_lock:
            _local_models[model_name] = model
    return model


def _normalize(vectors) -> list:
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return (arr / norms).tolist()


def _embed_openai(model: dict, texts: list) -> list:
    from openai import OpenAI, BadRequestError

    if not model.get("api_key"):
        raise RuntimeError("API key missing — add it in the Models tab")
    client = OpenAI(api_key=model["api_key"], base_url=model.get("base_url") or None)
    vectors = []
    for i in range(0, len(texts), 100):
        batch = texts[i:i + 100]
        try:
            resp = client.embeddings.create(model=model["model_name"], input=batch)
            vectors.extend(d.embedding for d in resp.data)
        except BadRequestError as e:
            if not model.get("max_input_tokens") or "context length" not in str(e):
                raise
            # Some texts (numbers, symbols, tables) use more tokens per character than
            # our estimate — embed one by one, shortening only the texts still too long
            vectors.extend(_embed_one_shortening(client, model["model_name"], t) for t in batch)
    return vectors


def _embed_one_shortening(client, model_name: str, text: str) -> list:
    from openai import BadRequestError

    for _ in range(6):
        try:
            return client.embeddings.create(model=model_name, input=[text]).data[0].embedding
        except BadRequestError as e:
            if "context length" not in str(e) or len(text) < 50:
                raise
            text = text[:int(len(text) * 0.75)]
    raise RuntimeError("Text still too long after shortening — lower Max input tokens")


# Tokenizers differ per model, so we budget conservatively: ~3 characters per token
# (English averages ~4), which keeps cut text safely under the model's limit.
CHARS_PER_TOKEN = 3


def _truncate(texts: list, prompt: str, max_tokens) -> list:
    """Cut texts so prompt + text fits the model's max input tokens —
    the same thing sentence-transformers does silently for local models."""
    if not max_tokens:
        return texts
    limit = max(max_tokens * CHARS_PER_TOKEN - len(prompt), 1)
    return [t[:limit] for t in texts]


def embed(model: dict, texts: list, kind: str = "doc", batch_size: int = 16) -> list:
    """Embed a list of texts. kind='query' or 'doc' picks the model's prompt prefix."""
    if not texts:
        return []
    prompt = model.get("query_prompt" if kind == "query" else "doc_prompt") or ""
    texts = _truncate(texts, prompt, model.get("max_input_tokens"))

    if model["provider"] == "local":
        st = _load_local(model["model_name"])
        with _lock_for(model["model_name"]):
            vectors = st.encode(texts, prompt=prompt or None, batch_size=batch_size,
                                normalize_embeddings=True, show_progress_bar=False)
        return _shorten(_normalize(vectors), model.get("output_dimensions"))

    if model["provider"] == "openai":
        vectors = _normalize(_embed_openai(model, [prompt + t for t in texts]))
        return _shorten(vectors, model.get("output_dimensions"))

    raise ValueError(f"Unknown provider: {model['provider']}")


def _shorten(vectors: list, output_dimensions) -> list:
    """Matryoshka shortening: keep the first N numbers, then re-normalize
    (without re-normalizing, cosine scores would be wrong)."""
    if not output_dimensions:
        return vectors
    return _normalize([v[:output_dimensions] for v in vectors])


def embed_query(model: dict, text: str) -> list:
    return embed(model, [text], kind="query")[0]


def test_model(model: dict) -> int:
    """Embed one sentence and return the vector size (raises if the model can't be used)."""
    return len(embed(model, ["connection test"], kind="doc")[0])
