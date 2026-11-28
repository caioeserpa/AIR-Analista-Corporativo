from typing import TypedDict

from assistente_corporativo.retriever import RetrievedChunk


class GraphState(TypedDict, total=False):
    """Estado compartilhado entre todos os nós do grafo RAG no LangGraph."""

    # Entradas
    question: str
    top_k: int | None
    stream: bool

    # Seleção dinâmica de provedores/modelos (opcional — sobrescreve o .env)
    llm_provider: str | None
    llm_model: str | None
    embedding_provider: str | None
    embedding_model: str | None

    # Consulta ativa e controle de reformulação (Adicional 3)
    current_query: str
    rewritten_queries: list[str]
    rewrite_count: int

    # Documentos ao longo do pipeline (Retrieve -> Rerank -> Grade)
    retrieved_docs: list[RetrievedChunk]
    reranked_docs: list[RetrievedChunk]
    relevant_docs: list[RetrievedChunk]

    # Geração e verificação de fundamentação (Adicional 4)
    context: str
    answer: str
    sources: list[str]
    is_grounded: bool
    verification_feedback: str
    generation_retries: int
