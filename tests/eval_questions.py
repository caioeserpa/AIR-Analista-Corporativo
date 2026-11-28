import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from assistente_corporativo.config import PROJECT_ROOT, settings
from assistente_corporativo.graph import ask


@dataclass(frozen=True)
class EvalCase:
    id: int
    category: str
    question: str
    expected_chunks: list[str]
    expected_answer: str


EVAL_CASES: list[EvalCase] = [
    EvalCase(
        id=1,
        category="Pergunta direta",
        question="Qual é o limite diário de reembolso para despesas com alimentação?",
        expected_chunks=["006"],
        expected_answer=(
            "O limite de reembolso para despesas com alimentação é de R$ 120,00 por dia "
            "de viagem. Esse valor contempla café da manhã, almoço e jantar. Despesas "
            "com bebidas alcoólicas não são reembolsáveis."
        ),
    ),
    EvalCase(
        id=2,
        category="Combinação de informações",
        question=(
            "Se eu retornar de uma viagem na segunda-feira, até quando preciso "
            "apresentar a prestação de contas?"
        ),
        expected_chunks=["010"],
        expected_answer=(
            "A prestação de contas deverá ser apresentada em até 5 dias úteis após o "
            "retorno da viagem. Portanto, considerando o retorno na segunda-feira e "
            "desconsiderando feriados, o prazo termina na segunda-feira seguinte."
        ),
    ),
    EvalCase(
        id=3,
        category="Múltiplos chunks",
        question=(
            "Quais são os limites financeiros para hospedagem e alimentação durante "
            "uma viagem corporativa?"
        ),
        expected_chunks=["005", "006"],
        expected_answer=(
            "Hospedagem: R$ 350,00 por diária, incluindo taxas obrigatórias (acima do "
            "limite exige autorização prévia da diretoria responsável). Alimentação: "
            "R$ 120,00 por dia de viagem, contemplando café da manhã, almoço e jantar "
            "(bebidas alcoólicas não são reembolsáveis)."
        ),
    ),
    EvalCase(
        id=4,
        category="Interpretação de regras",
        question=(
            "Posso comprar uma passagem aérea em classe executiva se o voo for muito longo?"
        ),
        expected_chunks=["004"],
        expected_answer=(
            "A política determina que as passagens sejam adquiridas preferencialmente na "
            "classe econômica. A aquisição em classe executiva não é permitida, salvo "
            "autorização excepcional e formal da diretoria. A duração do voo, "
            "isoladamente, não representa autorização."
        ),
    ),
    EvalCase(
        id=5,
        category="Combinação de informações e cálculo",
        question=(
            "Vou realizar uma viagem com despesas estimadas em R$ 4.000,00. Qual é o "
            "valor máximo que posso solicitar como adiantamento?"
        ),
        expected_chunks=["012"],
        expected_answer=(
            "O adiantamento não poderá ultrapassar 70% da estimativa total das despesas "
            "autorizadas (R$ 4.000,00 × 70% = R$ 2.800,00), sujeito à aprovação do "
            "gestor imediato."
        ),
    ),
    EvalCase(
        id=6,
        category="Informações relacionadas",
        question=(
            "Se eu receber um adiantamento de R$ 3.000,00 e gastar apenas R$ 2.400,00, "
            "o que devo fazer?"
        ),
        expected_chunks=["013"],
        expected_answer=(
            "Deverá devolver à empresa a diferença de R$ 600,00 em até 5 dias úteis "
            "após o retorno da viagem, por transferência para a conta indicada pelo "
            "setor financeiro."
        ),
    ),
    EvalCase(
        id=7,
        category="Fora da base (ausência de contexto)",
        question=(
            "A empresa permite que o colaborador leve um acompanhante durante a "
            "viagem corporativa?"
        ),
        expected_chunks=[],
        expected_answer=(
            "A documentação disponibilizada não contém informações sobre a "
            "possibilidade de levar acompanhantes durante viagens corporativas. O "
            "sistema não deverá inventar regra ou usar conhecimento externo."
        ),
    ),
    EvalCase(
        id=8,
        category="Identificar exceção",
        question=(
            "Preciso viajar amanhã para atender uma emergência. Posso solicitar a "
            "viagem sem cumprir os 7 dias de antecedência?"
        ),
        expected_chunks=["014"],
        expected_answer=(
            "Sim. Em situações excepcionais que exijam deslocamento imediato, a "
            "antecedência mínima de 7 dias poderá ser dispensada, desde que a viagem "
            "seja justificada formalmente e aprovada pelo gestor imediato. As demais "
            "regras continuam aplicáveis."
        ),
    ),
    EvalCase(
        id=9,
        category="Prazos de processamento",
        question=(
            "Depois que eu enviar minha prestação de contas, quanto tempo a empresa "
            "tem para analisar e realizar o pagamento?"
        ),
        expected_chunks=["011"],
        expected_answer=(
            "O setor financeiro tem até 10 dias úteis após o recebimento da prestação "
            "completa para analisar as despesas, e após a aprovação o pagamento ocorre "
            "em até 5 dias úteis (total máximo previsto de até 15 dias úteis)."
        ),
    ),
]


def _compute_reciprocal_rank(
    expected_chunks: list[str], retrieved_ids: list[str]
) -> float | None:
    if not expected_chunks:
        return None
    expected_set = set(expected_chunks)
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in expected_set:
            return 1.0 / rank
    return 0.0


def run_evaluation(top_k: int | None = None) -> dict:
    effective_top_k = top_k if top_k is not None else settings.top_k
    results: list[dict] = []

    print(
        f"Iniciando avaliação de {len(EVAL_CASES)} perguntas | "
        f"LLM: {settings.llm_provider} ({settings.llm_model}) | "
        f"Embeddings: {settings.embedding_provider} ({settings.embedding_model}) | "
        f"Top-K: {effective_top_k}\n"
    )

    for case in EVAL_CASES:
        start = time.perf_counter()
        state = ask(question=case.question, top_k=effective_top_k, stream=False)
        elapsed = round(time.perf_counter() - start, 2)

        docs = state.get("relevant_docs")
        if docs is None:
            docs = state.get("reranked_docs") or state.get("retrieved_docs") or []
        retrieved_ids = [doc.chunk_id for doc in docs]

        if case.expected_chunks:
            all_expected_found: bool | None = all(
                cid in retrieved_ids for cid in case.expected_chunks
            )
        else:
            all_expected_found = None

        rr = _compute_reciprocal_rank(case.expected_chunks, retrieved_ids)

        status_label = (
            "N/A (fora da base)"
            if all_expected_found is None
            else ("HIT" if all_expected_found else "MISS")
        )
        print(
            f"[{case.id}/9] {case.category} | "
            f"Esperado: {case.expected_chunks} | Recuperado: {retrieved_ids} | "
            f"{status_label} ({elapsed:.2f}s)"
        )

        results.append(
            {
                **asdict(case),
                "retrieved_chunk_ids": retrieved_ids,
                "retrieved_docs": [doc.to_dict() for doc in docs],
                "rewritten_queries": state.get("rewritten_queries", []),
                "is_grounded": state.get("is_grounded", True),
                "verification_feedback": state.get("verification_feedback", ""),
                "all_expected_found": all_expected_found,
                "reciprocal_rank": rr,
                "generated_answer": state.get("answer", ""),
                "latency_seconds": elapsed,
            }
        )

    in_scope = [r for r in results if r["all_expected_found"] is not None]
    hits = sum(1 for r in in_scope if r["all_expected_found"])
    hit_rate = hits / len(in_scope) if in_scope else 0.0
    mrr_values = [r["reciprocal_rank"] for r in in_scope if r["reciprocal_rank"] is not None]
    mrr = sum(mrr_values) / len(mrr_values) if mrr_values else 0.0
    avg_latency = sum(r["latency_seconds"] for r in results) / len(results)

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.embedding_model,
        "top_k": effective_top_k,
        "total_questions": len(results),
        "in_scope_questions": len(in_scope),
        "retrieval_hits": hits,
        "hit_rate_at_k": round(hit_rate, 4),
        "mrr": round(mrr, 4),
        "avg_latency_seconds": round(avg_latency, 2),
    }

    return {"summary": summary, "results": results}


def _render_markdown_report(payload: dict) -> str:
    s = payload["summary"]
    lines: list[str] = [
        "# Evidências de Testes e Avaliação — Assistente Corporativo",
        "",
        "## Configuração executada",
        "",
        f"- **Data (UTC):** `{s['timestamp_utc']}`",
        f"- **LLM:** `{s['llm_provider']}` (`{s['llm_model']}`)",
        f"- **Embeddings:** `{s['embedding_provider']}` (`{s['embedding_model']}`)",
        f"- **Top-K:** `{s['top_k']}`",
        "",
        "## Resumo das métricas de recuperação",
        "",
        f"- **Hit Rate@{s['top_k']} (perguntas na base):** `{s['retrieval_hits']}/{s['in_scope_questions']}` ({s['hit_rate_at_k'] * 100:.1f}%)",
        f"- **MRR (Mean Reciprocal Rank):** `{s['mrr']:.4f}`",
        f"- **Latência média por pergunta:** `{s['avg_latency_seconds']:.2f}s`",
        "",
        "## Tabela resumo",
        "",
        "| # | Cenário | Esperado | Recuperado | Recuperação | Latência |",
        "|---|---|---|---|---|---|",
    ]

    for r in payload["results"]:
        expected = ", ".join(r["expected_chunks"]) if r["expected_chunks"] else "Nenhum (recusa)"
        retrieved = ", ".join(r["retrieved_chunk_ids"])
        if r["all_expected_found"] is None:
            status = "Fora da base (avaliar recusa)"
        elif r["all_expected_found"]:
            status = "OK"
        else:
            status = "FALHOU"
        lines.append(
            f"| {r['id']} | {r['category']} | `{expected}` | `{retrieved}` | {status} | {r['latency_seconds']:.2f}s |"
        )

    lines.append("")
    lines.append("## Detalhamento por pergunta")

    for r in payload["results"]:
        expected = ", ".join(r["expected_chunks"]) if r["expected_chunks"] else "Nenhum (recusa)"
        lines.extend(
            [
                "",
                f"### {r['id']}. {r['category']}",
                "",
                f"**Pergunta:** {r['question']}",
                "",
                f"**Chunks esperados:** `{expected}`",
                "",
                "**Chunks recuperados:**",
            ]
        )
        for doc in r["retrieved_docs"]:
            lines.append(
                f"- `Chunk {doc['chunk_id']}` ({doc['title']}) — arquivo `{doc['source']}` | score: `{doc['score']:.4f}`"
            )
        lines.extend(
            [
                "",
                "**Resposta gerada:**",
                "",
                f"> {r['generated_answer'].replace(chr(10), chr(10) + '> ')}",
                "",
                "**Resposta esperada (referência README):**",
                "",
                f"> {r['expected_answer']}",
            ]
        )

    lines.append("")
    return "\n".join(lines)


def save_results(payload: dict, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "eval_results.json"
    md_path = output_dir / "eval_report.md"

    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    md_path.write_text(
        _render_markdown_report(payload),
        encoding="utf-8",
    )
    return json_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Executa a bateria de 9 perguntas oficiais do README e salva evidências."
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Sobrescreve o Top-K definido no .env para esta execução.",
    )
    args = parser.parse_args()

    payload = run_evaluation(top_k=args.top_k)
    results_dir = PROJECT_ROOT / "tests" / "results"
    json_path, md_path = save_results(payload, results_dir)

    s = payload["summary"]
    print("\n" + "=" * 72)
    print(
        f"Hit Rate@{s['top_k']}: {s['retrieval_hits']}/{s['in_scope_questions']} "
        f"({s['hit_rate_at_k'] * 100:.1f}%) | MRR: {s['mrr']:.4f} | "
        f"Latência média: {s['avg_latency_seconds']:.2f}s"
    )
    print(f"Evidências salvas em:\n  - {json_path}\n  - {md_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
