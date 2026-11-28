import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from eval_questions import run_evaluation

from assistente_corporativo.config import PROJECT_ROOT, settings
from assistente_corporativo.generator import get_llm
from assistente_corporativo.indexing import get_embeddings


def _safe_float(value) -> float | None:
    try:
        num = float(value)
        return None if math.isnan(num) or math.isinf(num) else round(num, 4)
    except (TypeError, ValueError):
        return None


def _render_markdown_report(payload: dict) -> str:
    s = payload["summary"]
    lines = [
        "# Relatório de Avaliação RAGAS — Assistente Corporativo",
        "",
        "## Configuração",
        "",
        f"- **Data (UTC):** `{s['timestamp_utc']}`",
        f"- **LLM Juiz (RAGAS):** `{s['llm_provider']}` (`{s['llm_model']}`)",
        f"- **Embeddings (RAGAS):** `{s['embedding_provider']}` (`{s['embedding_model']}`)",
        f"- **Perguntas avaliadas:** `{s['evaluated_questions']}`",
        "",
        "## Métricas médias (0.00 a 1.00)",
        "",
        "| Métrica RAGAS | Score Médio | O que mede |",
        "|---|---:|---|",
        f"| **Faithfulness** | `{s['metrics'].get('faithfulness', 'N/A')}` | Fidelidade da resposta aos chunks recuperados (anti-alucinação) |",
        f"| **Answer Relevancy** | `{s['metrics'].get('answer_relevancy', 'N/A')}` | Quão diretamente a resposta responde à pergunta |",
        f"| **Context Precision** | `{s['metrics'].get('context_precision', 'N/A')}` | Proporção de chunks úteis no topo da recuperação |",
        f"| **Context Recall** | `{s['metrics'].get('context_recall', 'N/A')}` | Cobertura dos chunks em relação à resposta esperada |",
        "",
        "## Resultado por pergunta",
        "",
        "| # | Cenário | Faithfulness | Answer Relevancy | Context Precision | Context Recall |",
        "|---|---|---:|---:|---:|---:|",
    ]

    for row in payload["per_question"]:
        lines.append(
            f"| {row['id']} | {row['category']} | "
            f"`{row.get('faithfulness', 'N/A')}` | "
            f"`{row.get('answer_relevancy', 'N/A')}` | "
            f"`{row.get('context_precision', 'N/A')}` | "
            f"`{row.get('context_recall', 'N/A')}` |"
        )

    lines.append("")
    return "\n".join(lines)


def evaluate_with_ragas(
    eval_payload: dict,
    include_out_of_scope: bool = False,
) -> dict:
    """Executa métricas RAGAS sobre os resultados do pipeline RAG."""
    try:
        from ragas import EvaluationDataset, SingleTurnSample, evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import (
            AnswerRelevancy,
            ContextPrecision,
            ContextRecall,
            Faithfulness,
        )
    except ImportError as exc:
        raise ImportError(
            "O pacote 'ragas' é necessário para esta avaliação. "
            "Instale com: uv add ragas datasets"
        ) from exc

    rows = eval_payload["results"]
    if not include_out_of_scope:
        rows = [r for r in rows if r.get("expected_chunks")]

    samples: list[SingleTurnSample] = []
    for r in rows:
        contexts = [doc["content"] for doc in r.get("retrieved_docs", [])]
        samples.append(
            SingleTurnSample(
                user_input=r["question"],
                response=r.get("generated_answer", ""),
                retrieved_contexts=contexts or ["Nenhum contexto recuperado."],
                reference=r["expected_answer"],
            )
        )

    dataset = EvaluationDataset(samples=samples)
    evaluator_llm = LangchainLLMWrapper(get_llm(temperature=0.0))
    evaluator_embeddings = LangchainEmbeddingsWrapper(get_embeddings())

    metrics = [
        Faithfulness(llm=evaluator_llm),
        AnswerRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
        ContextPrecision(llm=evaluator_llm),
        ContextRecall(llm=evaluator_llm),
    ]

    result = evaluate(dataset=dataset, metrics=metrics)
    df = result.to_pandas()

    metric_cols = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ]
    per_question: list[dict] = []
    for idx, r in enumerate(rows):
        entry: dict = {
            "id": r["id"],
            "category": r["category"],
            "question": r["question"],
        }
        for col in metric_cols:
            if col in df.columns:
                entry[col] = _safe_float(df.iloc[idx][col])
        per_question.append(entry)

    averages: dict[str, float | None] = {}
    for col in metric_cols:
        vals = [row[col] for row in per_question if row.get(col) is not None]
        averages[col] = round(sum(vals) / len(vals), 4) if vals else None

    return {
        "summary": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "llm_provider": settings.llm_provider,
            "llm_model": settings.llm_model,
            "embedding_provider": settings.embedding_provider,
            "embedding_model": settings.embedding_model,
            "evaluated_questions": len(rows),
            "metrics": averages,
        },
        "per_question": per_question,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Avalia o pipeline RAG usando métricas RAGAS (Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "tests" / "results" / "eval_results.json",
        help="Arquivo JSON gerado por tests/eval_questions.py.",
    )
    parser.add_argument(
        "--run-graph",
        action="store_true",
        help="Executa novamente o grafo nas 9 perguntas antes de rodar o RAGAS.",
    )
    parser.add_argument(
        "--include-out-of-scope",
        action="store_true",
        help="Inclui também a Pergunta 7 (fora da base) na avaliação RAGAS.",
    )
    args = parser.parse_args()

    if args.run_graph or not args.input.exists():
        print("Executando bateria de perguntas no grafo antes do RAGAS...")
        eval_payload = run_evaluation()
    else:
        print(f"Carregando resultados existentes de {args.input}...")
        eval_payload = json.loads(args.input.read_text(encoding="utf-8"))

    ragas_payload = evaluate_with_ragas(
        eval_payload=eval_payload,
        include_out_of_scope=args.include_out_of_scope,
    )

    output_dir = PROJECT_ROOT / "tests" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "ragas_results.json"
    md_path = output_dir / "ragas_report.md"

    json_path.write_text(
        json.dumps(ragas_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    md_path.write_text(_render_markdown_report(ragas_payload), encoding="utf-8")

    print("\n" + "=" * 72)
    print("Métricas RAGAS:", ragas_payload["summary"]["metrics"])
    print(f"Relatórios salvos em:\n  - {json_path}\n  - {md_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
