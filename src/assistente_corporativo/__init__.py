import argparse
import logging
import sys

from assistente_corporativo.config import settings
from assistente_corporativo.graph import ask


def _print_sources(state: dict) -> None:
    docs = state.get("relevant_docs")
    if docs is None:
        docs = state.get("reranked_docs") or state.get("retrieved_docs") or []

    rewritten = state.get("rewritten_queries") or []
    if rewritten:
        print(f"\nConsultas reformuladas ({len(rewritten)}): {rewritten}")

    if not docs:
        print("\nFontes utilizadas: nenhuma (ausência de contexto relevante).")
        return

    print("\nFontes utilizadas:")
    for doc in docs:
        print(
            f"  - Chunk {doc.chunk_id} ({doc.title}) | "
            f"arquivo: {doc.source} | score: {doc.score:.4f}"
        )


def run_single_question(question: str, top_k: int | None = None) -> None:
    print(f"\nPergunta: {question}\n")
    print("Resposta:")
    result = ask(question=question, top_k=top_k, stream=True)
    _print_sources(result)


def run_interactive(top_k: int | None = None) -> None:
    print("=" * 72)
    print("Assistente Corporativo — Política de Viagens e Reembolsos")
    print(
        f"LLM: {settings.llm_provider} ({settings.llm_model}) | "
        f"Embeddings: {settings.embedding_provider} ({settings.embedding_model}) | "
        f"Top-K: {top_k or settings.top_k}"
    )
    print(
        f"Rerank: {'ON' if settings.enable_rerank else 'OFF'} | "
        f"Grading: {'ON' if settings.enable_grading else 'OFF'} | "
        f"Verificação: {'ON' if settings.enable_verification else 'OFF'}"
    )
    print("Digite sua pergunta ou 'sair' para encerrar.")
    print("=" * 72)

    while True:
        try:
            question = input("\nVocê: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nEncerrando assistente.")
            break

        if not question:
            continue
        if question.lower() in {"sair", "exit", "quit", "q"}:
            print("Encerrando assistente.")
            break

        print("\nAssistente:")
        result = ask(question=question, top_k=top_k, stream=True)
        _print_sources(result)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Assistente corporativo de viagens e reembolsos (RAG + LangGraph)."
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="Pergunta única para consultar (se omitida, inicia o chat interativo).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Quantidade de chunks recuperados na busca semântica (Top-K).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Exibe logs detalhados de execução.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.debug else logging.WARNING,
        format="%(levelname)s | %(message)s",
    )

    if args.question:
        run_single_question(args.question, top_k=args.top_k)
    else:
        run_interactive(top_k=args.top_k)


if __name__ == "__main__":
    sys.exit(main())
