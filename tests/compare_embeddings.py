import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

# Permite importar EVAL_CASES de tests/eval_questions.py ao rodar diretamente
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from eval_questions import EVAL_CASES, _compute_reciprocal_rank

from assistente_corporativo.config import PROJECT_ROOT, settings
from assistente_corporativo.indexing import index_chunks, resolve_collection_name
from assistente_corporativo.reranker import rerank_chunks
from assistente_corporativo.retriever import retrieve_chunks

DEFAULT_MODELS = [
    "ollama:nomic-embed-text",
    "gemini:models/gemini-embedding-001",
]


def _parse_model_spec(spec: str) -> tuple[str, str]:
    if ":" not in spec:
        raise ValueError(
            f"Formato inválido '{spec}'. Use 'provedor:modelo' "
            "(ex.: 'ollama:nomic-embed-text' ou 'gemini:models/gemini-embedding-001')."
        )
    provider, model = spec.split(":", 1)
    return provider.strip().lower(), model.strip()


def evaluate_embedding_model(
    provider: str,
    model: str,
    top_k: int,
    skip_index: bool = False,
    with_rerank: bool = False,
) -> dict:
    collection = resolve_collection_name(
        embedding_provider=provider,
        embedding_model=model,
    )
    print(f"\n{'=' * 72}")
    print(f"Modelo: {provider}:{model} | Coleção: {collection}")
    print("=" * 72)

    index_seconds: float | None = None
    if not skip_index:
        t0 = time.perf_counter()
        index_chunks(embedding_provider=provider, embedding_model=model)
        index_seconds = round(time.perf_counter() - t0, 2)

    per_question: list[dict] = []
    fetch_k = max(top_k * 2, 8) if with_rerank else top_k

    for case in EVAL_CASES:
        t0 = time.perf_counter()
        docs = retrieve_chunks(
            query=case.question,
            top_k=fetch_k,
            embedding_provider=provider,
            embedding_model=model,
        )
        if with_rerank:
            docs = rerank_chunks(query=case.question, chunks=docs, top_n=top_k)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        retrieved_ids = [doc.chunk_id for doc in docs]
        if case.expected_chunks:
            hit: bool | None = all(cid in retrieved_ids for cid in case.expected_chunks)
        else:
            hit = None
        rr = _compute_reciprocal_rank(case.expected_chunks, retrieved_ids)

        per_question.append(
            {
                "id": case.id,
                "category": case.category,
                "expected_chunks": case.expected_chunks,
                "retrieved_chunk_ids": retrieved_ids,
                "scores": [round(doc.score, 4) for doc in docs],
                "hit": hit,
                "reciprocal_rank": rr,
                "latency_ms": elapsed_ms,
            }
        )
        label = "N/A" if hit is None else ("HIT" if hit else "MISS")
        print(
            f"  [{case.id}/9] Esperado={case.expected_chunks} | "
            f"Recuperado={retrieved_ids} | {label} ({elapsed_ms:.1f} ms)"
        )

    in_scope = [q for q in per_question if q["hit"] is not None]
    hits = sum(1 for q in in_scope if q["hit"])
    hit_rate = hits / len(in_scope) if in_scope else 0.0
    mrr_values = [q["reciprocal_rank"] for q in in_scope if q["reciprocal_rank"] is not None]
    mrr = sum(mrr_values) / len(mrr_values) if mrr_values else 0.0
    avg_latency_ms = sum(q["latency_ms"] for q in per_question) / len(per_question)

    return {
        "provider": provider,
        "model": model,
        "collection_name": collection,
        "top_k": top_k,
        "with_rerank": with_rerank,
        "index_seconds": index_seconds,
        "retrieval_hits": hits,
        "in_scope_questions": len(in_scope),
        "hit_rate_at_k": round(hit_rate, 4),
        "mrr": round(mrr, 4),
        "avg_query_latency_ms": round(avg_latency_ms, 1),
        "questions": per_question,
    }


def _render_markdown(comparison: dict) -> str:
    lines = [
        "# Comparação de Modelos de Embedding (Adicional 5)",
        "",
        f"- **Data (UTC):** `{comparison['timestamp_utc']}`",
        f"- **Top-K avaliado:** `{comparison['top_k']}`",
        f"- **Com Reranking:** `{comparison['with_rerank']}`",
        "",
        "## Resumo comparativo",
        "",
        "| Provedor | Modelo de Embedding | Hit Rate@K | MRR | Latência média de busca | Tempo de indexação |",
        "|---|---|---|---|---|---|",
    ]
    for item in comparison["models"]:
        idx_time = f"{item['index_seconds']:.2f}s" if item["index_seconds"] is not None else "reutilizado"
        lines.append(
            f"| `{item['provider']}` | `{item['model']}` | "
            f"`{item['retrieval_hits']}/{item['in_scope_questions']}` ({item['hit_rate_at_k'] * 100:.1f}%) | "
            f"`{item['mrr']:.4f}` | `{item['avg_query_latency_ms']:.1f} ms` | `{idx_time}` |"
        )

    lines.extend(["", "## Comparação por pergunta", ""])
    header = "| # | Cenário | Esperado | " + " | ".join(
        f"`{m['provider']}:{m['model']}`" for m in comparison["models"]
    ) + " |"
    sep = "|---|---|---|" + "---|" * len(comparison["models"])
    lines.extend([header, sep])

    for idx, case in enumerate(EVAL_CASES):
        expected = ", ".join(case.expected_chunks) if case.expected_chunks else "Nenhum"
        cols: list[str] = []
        for m in comparison["models"]:
            q = m["questions"][idx]
            ids_str = ", ".join(q["retrieved_chunk_ids"])
            status = "N/A" if q["hit"] is None else ("OK" if q["hit"] else "MISS")
            cols.append(f"`{ids_str}` ({status})")
        lines.append(
            f"| {case.id} | {case.category} | `{expected}` | " + " | ".join(cols) + " |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compara diferentes modelos de embedding nas 9 perguntas do README."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help=(
            "Lista de modelos no formato 'provedor:modelo'. "
            "Ex.: --models ollama:nomic-embed-text ollama:bge-m3 gemini:models/gemini-embedding-001"
        ),
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=settings.top_k,
        help="Quantidade de chunks retornados na busca (Top-K).",
    )
    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="Não reindexa; usa as coleções já existentes no PostgreSQL.",
    )
    parser.add_argument(
        "--with-rerank",
        action="store_true",
        help="Aplica o Cross-Encoder após a busca vetorial para avaliar o impacto.",
    )
    args = parser.parse_args()

    model_results: list[dict] = []
    for spec in args.models:
        provider, model = _parse_model_spec(spec)
        model_results.append(
            evaluate_embedding_model(
                provider=provider,
                model=model,
                top_k=args.top_k,
                skip_index=args.skip_index,
                with_rerank=args.with_rerank,
            )
        )

    comparison = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "top_k": args.top_k,
        "with_rerank": args.with_rerank,
        "models": model_results,
    }

    output_dir = PROJECT_ROOT / "tests" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "embedding_comparison.json"
    md_path = output_dir / "embedding_comparison.md"

    json_path.write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    md_path.write_text(_render_markdown(comparison), encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"Comparativo salvo em:\n  - {json_path}\n  - {md_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
