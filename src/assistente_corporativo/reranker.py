from dataclasses import replace
from functools import lru_cache
import logging

from assistente_corporativo.config import settings
from assistente_corporativo.retriever import RetrievedChunk

logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _load_cross_encoder(model_name: str):
    """Carrega e mantém em cache o modelo Cross-Encoder do sentence-transformers."""
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise ImportError(
            "O pacote 'sentence-transformers' é necessário para o reranking com "
            "Cross-Encoder. Instale com: uv add sentence-transformers"
        ) from exc

    logger.info("Carregando Cross-Encoder para reranking: '%s'", model_name)
    return CrossEncoder(model_name)


def rerank_chunks(
    query: str,
    chunks: list[RetrievedChunk],
    top_n: int | None = None,
    model_name: str | None = None,
    score_threshold: float | None = None,
) -> list[RetrievedChunk]:
    """Reordena os chunks recuperados por relevância usando um Cross-Encoder.

    Filtra chunks com pontuação abaixo de `score_threshold` e retorna até `top_n`
    chunks mais relevantes com `score` atualizado para a pontuação do Cross-Encoder
    (quanto maior, mais relevante).
    """
    if not chunks:
        return []

    limit = top_n if top_n is not None else settings.rerank_top_n
    if limit <= 0:
        raise ValueError("O parâmetro top_n do reranking deve ser maior que zero.")

    threshold = (
        score_threshold
        if score_threshold is not None
        else settings.rerank_score_threshold
    )

    encoder = _load_cross_encoder(model_name or settings.rerank_model)
    pairs = [(query, chunk.content) for chunk in chunks]
    scores = encoder.predict(pairs)

    scored_chunks = [
        replace(chunk, score=float(score))
        for chunk, score in zip(chunks, scores, strict=True)
    ]
    scored_chunks.sort(key=lambda item: item.score, reverse=True)

    filtered = [item for item in scored_chunks if item.score >= threshold]
    reranked = filtered[:limit]

    summary = ", ".join(
        f"{chunk.chunk_id} ({chunk.score:.4f})" for chunk in reranked
    )
    logger.info(
        "Reranking concluído (top_n=%d, threshold=%.2f) | Aprovados (%d/%d): [%s]",
        limit,
        threshold,
        len(reranked),
        len(chunks),
        summary,
    )
    return reranked
