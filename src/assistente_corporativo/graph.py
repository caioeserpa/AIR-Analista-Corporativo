import time
from typing import Literal

from langgraph.graph import END, START, StateGraph

from assistente_corporativo.config import settings
from assistente_corporativo.nodes import (
    generate_node,
    grade_documents_node,
    no_context_node,
    rerank_node,
    retrieve_node,
    rewrite_query_node,
    verify_answer_node,
)
from assistente_corporativo.observability import build_run_config, record_telemetry
from assistente_corporativo.state import GraphState


def route_after_grade(
    state: GraphState,
) -> Literal["generate", "rewrite_query", "no_context"]:
    """Decide o próximo passo após avaliar a relevância dos chunks recuperados."""
    relevant_docs = state.get("relevant_docs", [])
    if relevant_docs:
        return "generate"

    if state.get("rewrite_count", 0) < settings.max_retries:
        return "rewrite_query"

    return "no_context"


def route_after_verify(
    state: GraphState,
) -> Literal["end", "generate"]:
    """Decide o próximo passo após auditar se a resposta está fundamentada.

    Se o limite de retentativas for atingido e já existirem chunks relevantes,
    encerra entregando a última resposta gerada (com `is_grounded=False` registrado
    na telemetria/UI), evitando sobrescrever com `no_context` uma pergunta cuja
    regra existe na base.
    """
    if state.get("is_grounded", True):
        return "end"

    if state.get("generation_retries", 0) <= settings.max_retries:
        return "generate"

    return "end"


def build_graph():
    """Constrói e compila o grafo RAG completo com LangGraph e arestas condicionais."""
    workflow = StateGraph(GraphState)

    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("rerank", rerank_node)
    workflow.add_node("grade_documents", grade_documents_node)
    workflow.add_node("rewrite_query", rewrite_query_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("verify_answer", verify_answer_node)
    workflow.add_node("no_context", no_context_node)

    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "rerank")
    workflow.add_edge("rerank", "grade_documents")

    workflow.add_conditional_edges(
        "grade_documents",
        route_after_grade,
        {
            "generate": "generate",
            "rewrite_query": "rewrite_query",
            "no_context": "no_context",
        },
    )

    workflow.add_edge("rewrite_query", "retrieve")
    workflow.add_edge("generate", "verify_answer")

    workflow.add_conditional_edges(
        "verify_answer",
        route_after_verify,
        {
            "end": END,
            "generate": "generate",
        },
    )

    workflow.add_edge("no_context", END)

    return workflow.compile()


rag_graph = build_graph()


def ask(
    question: str,
    top_k: int | None = None,
    stream: bool = False,
    user_email: str = "anonymous",
    user_role: str = "colaborador",
    session_id: str | None = None,
    log_telemetry: bool = True,
) -> GraphState:
    """Executa o fluxo completo do assistente com observabilidade (Langfuse + JSONL)."""
    initial_state: GraphState = {
        "question": question,
        "current_query": question,
        "top_k": top_k,
        "stream": stream,
        "rewrite_count": 0,
        "rewritten_queries": [],
        "generation_retries": 0,
    }
    run_config = build_run_config(
        user_id=user_email,
        session_id=session_id,
        metadata={"user_role": user_role},
    )
    start = time.perf_counter()
    result = rag_graph.invoke(initial_state, config=run_config)
    elapsed = time.perf_counter() - start

    if log_telemetry:
        record_telemetry(
            question=question,
            state=result,
            latency_seconds=elapsed,
            user_email=user_email,
            user_role=user_role,
        )
    return result


def get_mermaid_diagram() -> str:
    """Retorna a representação Mermaid do grafo compilado (útil para o README)."""
    return rag_graph.get_graph().draw_mermaid()


if __name__ == "__main__":
    print("Diagrama Mermaid do grafo:\n")
    print(get_mermaid_diagram())
