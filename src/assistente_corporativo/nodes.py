import logging

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from assistente_corporativo.config import settings
from assistente_corporativo.generator import (
    NO_CONTEXT_RESPONSE,
    _extract_text,
    format_context,
    generate_answer,
    get_llm,
)
from assistente_corporativo.reranker import rerank_chunks
from assistente_corporativo.retriever import RetrievedChunk, retrieve_chunks
from assistente_corporativo.state import GraphState

logger = logging.getLogger(__name__)


# --- Schemas Pydantic para saídas estruturadas (Adicionais 2 e 4) ---


class DocumentGradeItem(BaseModel):
    chunk_id: str = Field(description="Identificador do chunk avaliado (ex.: '006').")
    relevant: bool = Field(
        description=(
            "True se o chunk contém informação útil para responder à pergunta "
            "(mesmo que parcialmente); False caso não tenha relação com a pergunta."
        )
    )
    reason: str = Field(description="Justificativa curta da avaliação.")


class BatchDocumentGrades(BaseModel):
    grades: list[DocumentGradeItem] = Field(
        description="Lista de avaliações de relevância para cada chunk fornecido."
    )


class AnswerVerification(BaseModel):
    grounded: bool = Field(
        description=(
            "True se TODAS as afirmações da resposta estão fundamentadas nos "
            "chunks fornecidos (incluindo cálculos corretos derivados das regras "
            "ou recusa por ausência de contexto). False se houver invenção, "
            "regra externa ou contradição."
        )
    )
    feedback: str = Field(
        description=(
            "Explicação breve. Se grounded=False, indique exatamente qual "
            "afirmação não está respaldada pelos chunks."
        )
    )


# --- Prompts dos nós adicionais ---

GRADE_SYSTEM_PROMPT = """Você é um avaliador de relevância de um sistema RAG sobre política de viagens corporativas e reembolsos.
Avalie cada chunk fornecido e decida se ele contém informações diretamente úteis (mesmo que parciais) para responder à pergunta do colaborador.
Seja rigoroso: se o chunk fala de um tema diferente ou não ajuda a responder à pergunta (por exemplo, a pergunta é sobre acompanhantes e nenhum chunk menciona acompanhantes), marque relevant=False."""

REWRITE_SYSTEM_PROMPT = """Você é um especialista em reformulação de consultas de busca (query rewriting) para uma base documental de política interna de viagens corporativas e reembolsos.
Reescreva a pergunta do colaborador para melhorar a recuperação semântica em um banco vetorial, usando termos claros e formais de política corporativa (ex.: diária, hospedagem, alimentação, adiantamento, prestação de contas, reembolso, aprovação, passagem aérea, transporte terrestre, emergência).
NÃO altere o sentido original da pergunta e NÃO invente informações. Retorne APENAS a nova pergunta reformulada, em uma única frase."""

VERIFY_SYSTEM_PROMPT = """Você é um auditor de fundamentação (hallucination checker) de um sistema RAG corporativo.
Compare a resposta gerada com os chunks da política fornecidos e decida se a resposta é fiel ao contexto.

Marque grounded=True quando:
- As regras, valores e prazos mencionados na resposta correspondem aos chunks fornecidos (mesmo que reescritos com outras palavras, resumidos ou formatados em tópicos);
- A resposta cita o identificador do chunk (ex.: "Chunk 006", "Fonte: Chunk 014");
- A resposta apresenta cálculos simples ou contagem de dias úteis derivados corretamente das regras dos chunks;
- A resposta informa corretamente que não há dados suficientes na documentação.

Marque grounded=False APENAS quando a resposta:
- Inventar valores financeiros, prazos ou regras que NÃO existem nos chunks;
- Contradizer diretamente o que está escrito nos chunks."""


# --- Nós do Grafo ---


def retrieve_node(state: GraphState) -> dict:
    """Nó `retrieve`: recupera chunks no PGVector usando a consulta ativa."""
    query = state.get("current_query") or state["question"]
    explicit_top_k = state.get("top_k")

    if explicit_top_k is not None:
        fetch_k = explicit_top_k
    elif settings.enable_rerank:
        fetch_k = settings.retrieve_top_k
    else:
        fetch_k = settings.top_k

    docs = retrieve_chunks(
        query=query,
        top_k=fetch_k,
        embedding_provider=state.get("embedding_provider"),
        embedding_model=state.get("embedding_model"),
    )
    sources = [f"{doc.chunk_id} ({doc.source})" for doc in docs]

    logger.info(
        "Nó [retrieve] | query='%s' | %d chunk(s): %s",
        query,
        len(docs),
        sources,
    )
    return {
        "current_query": query,
        "retrieved_docs": docs,
        "sources": sources,
    }


def rerank_node(state: GraphState) -> dict:
    """Nó `rerank` (Adicional 1): reordena os chunks recuperados via Cross-Encoder."""
    docs = state.get("retrieved_docs", [])
    if not docs or not settings.enable_rerank:
        return {"reranked_docs": docs}

    query = state.get("current_query") or state["question"]
    top_n = state.get("top_k") or settings.rerank_top_n

    try:
        reranked = rerank_chunks(query=query, chunks=docs, top_n=top_n)
    except ImportError as exc:
        logger.warning(
            "Reranking ignorado (%s). Usando ordem original da busca vetorial.",
            exc,
        )
        reranked = docs[:top_n]

    sources = [f"{doc.chunk_id} ({doc.source})" for doc in reranked]
    logger.info("Nó [rerank] | %d chunk(s) selecionados: %s", len(reranked), sources)
    return {
        "reranked_docs": reranked,
        "sources": sources,
    }


def grade_documents_node(state: GraphState) -> dict:
    """Nó `grade_documents` (Adicional 2): filtra chunks relevantes com LLM estruturado."""
    if state.get("reranked_docs") is not None:
        candidates: list[RetrievedChunk] = state["reranked_docs"]
    else:
        candidates = state.get("retrieved_docs") or []

    if not candidates or not settings.enable_grading:
        return {"relevant_docs": candidates}

    question = state["question"]
    context = format_context(candidates)
    llm = get_llm(
        provider=state.get("llm_provider"),
        model=state.get("llm_model"),
        temperature=0.0,
    )

    try:
        grader = llm.with_structured_output(BatchDocumentGrades)
        result: BatchDocumentGrades = grader.invoke(
            [
                SystemMessage(content=GRADE_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Pergunta do colaborador:\n{question}\n\n"
                        f"Chunks recuperados:\n{context}"
                    )
                ),
            ]
        )
        relevant_ids = {
            item.chunk_id.strip() for item in result.grades if item.relevant
        }
        relevant_docs = [
            doc for doc in candidates if doc.chunk_id in relevant_ids
        ]
        for item in result.grades:
            logger.info(
                "Nó [grade_documents] | Chunk %s -> relevant=%s (%s)",
                item.chunk_id,
                item.relevant,
                item.reason,
            )
    except Exception as exc:
        logger.warning(
            "Falha na saída estruturada de grade_documents (%s). "
            "Mantendo chunks candidatos como fallback.",
            exc,
        )
        relevant_docs = candidates

    sources = [f"{doc.chunk_id} ({doc.source})" for doc in relevant_docs]
    logger.info(
        "Nó [grade_documents] | %d/%d chunk(s) aprovados: %s",
        len(relevant_docs),
        len(candidates),
        sources,
    )
    return {
        "relevant_docs": relevant_docs,
        "sources": sources,
    }


def rewrite_query_node(state: GraphState) -> dict:
    """Nó `rewrite_query` (Adicional 3): reformula a pergunta para nova busca."""
    original = state["question"]
    previous = state.get("current_query") or original
    attempt = state.get("rewrite_count", 0) + 1
    history = list(state.get("rewritten_queries", []))

    llm = get_llm(
        provider=state.get("llm_provider"),
        model=state.get("llm_model"),
        temperature=0.0,
    )
    response = llm.invoke(
        [
            SystemMessage(content=REWRITE_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Pergunta original: {original}\n"
                    f"Consulta anterior sem resultados relevantes: {previous}\n"
                    f"Tentativa de reformulação: {attempt}"
                )
            ),
        ]
    )
    rewritten = _extract_text(response.content).strip().strip('"') or original
    history.append(rewritten)

    logger.info(
        "Nó [rewrite_query] | tentativa %d | nova consulta: '%s'",
        attempt,
        rewritten,
    )
    return {
        "current_query": rewritten,
        "rewritten_queries": history,
        "rewrite_count": attempt,
    }


def generate_node(state: GraphState) -> dict:
    """Nó `generate`: gera a resposta fundamentada usando os chunks relevantes."""
    question = state["question"]
    docs = state.get("relevant_docs")
    if docs is None:
        docs = state.get("reranked_docs") or state.get("retrieved_docs") or []

    stream = state.get("stream", False)
    feedback = state.get("verification_feedback") or None
    retries = state.get("generation_retries", 0)

    context = format_context(docs) if docs else ""
    answer = generate_answer(
        question=question,
        chunks=docs,
        provider=state.get("llm_provider"),
        model=state.get("llm_model"),
        stream=stream,
        feedback=feedback,
    )

    logger.info("Nó [generate] concluiu a geração da resposta (tentativa %d).", retries + 1)
    return {
        "context": context,
        "answer": answer,
        "generation_retries": retries + 1,
    }


def verify_answer_node(state: GraphState) -> dict:
    """Nó `verify_answer` (Adicional 4): audita se a resposta está fundamentada."""
    if not settings.enable_verification:
        return {"is_grounded": True, "verification_feedback": ""}

    docs = state.get("relevant_docs") or state.get("retrieved_docs") or []
    answer = state.get("answer", "")
    question = state["question"]

    if not docs:
        return {"is_grounded": True, "verification_feedback": ""}

    context = format_context(docs)
    llm = get_llm(
        provider=state.get("llm_provider"),
        model=state.get("llm_model"),
        temperature=0.0,
    )

    try:
        verifier = llm.with_structured_output(AnswerVerification)
        verdict: AnswerVerification = verifier.invoke(
            [
                SystemMessage(content=VERIFY_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Pergunta do colaborador:\n{question}\n\n"
                        f"Chunks da política:\n{context}\n\n"
                        f"Resposta gerada:\n{answer}"
                    )
                ),
            ]
        )
        logger.info(
            "Nó [verify_answer] | grounded=%s | feedback='%s'",
            verdict.grounded,
            verdict.feedback,
        )
        return {
            "is_grounded": verdict.grounded,
            "verification_feedback": verdict.feedback,
        }
    except Exception as exc:
        logger.warning(
            "Falha na saída estruturada de verify_answer (%s). "
            "Considerando resposta aceita como fallback.",
            exc,
        )
        return {"is_grounded": True, "verification_feedback": ""}


def no_context_node(state: GraphState) -> dict:
    """Nó `no_context`: resposta segura quando não há evidência na documentação (RF07)."""
    if state.get("stream", False):
        print(NO_CONTEXT_RESPONSE, flush=True)

    logger.info("Nó [no_context] acionado (ausência de contexto suficiente).")
    return {
        "answer": NO_CONTEXT_RESPONSE,
        "is_grounded": True,
        "sources": [],
    }
