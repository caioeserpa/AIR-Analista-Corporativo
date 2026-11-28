from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any
import uuid

from assistente_corporativo.config import PROJECT_ROOT, settings

logger = logging.getLogger(__name__)


def get_langfuse_callbacks(
    user_id: str | None = None,
    session_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> list[Any]:
    """Retorna o CallbackHandler do Langfuse quando habilitado e configurado.

    Mantém lazy import para que o sistema continue operando normalmente mesmo
    sem o pacote `langfuse` instalado ou sem chaves configuradas no `.env`.
    """
    if not settings.enable_langfuse:
        return []

    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        logger.warning(
            "ENABLE_LANGFUSE=true, mas LANGFUSE_PUBLIC_KEY/LANGFUSE_SECRET_KEY "
            "não estão definidas no .env. Seguindo apenas com telemetria local."
        )
        return []

    try:
        from langfuse.langchain import CallbackHandler
    except ImportError:
        try:
            from langfuse.callback import CallbackHandler  # compatibilidade v2
        except ImportError:
            logger.warning(
                "Pacote 'langfuse' não instalado. Instale com: uv add langfuse"
            )
            return []

    try:
        # Langfuse v3 usa variáveis de ambiente LANGFUSE_PUBLIC_KEY,
        # LANGFUSE_SECRET_KEY e LANGFUSE_HOST automaticamente.
        return [CallbackHandler()]
    except TypeError:
        # Compatibilidade com Langfuse v2
        return [
            CallbackHandler(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host,
                user_id=user_id,
                session_id=session_id,
                metadata=metadata or {},
            )
        ]


def build_run_config(
    user_id: str | None = None,
    session_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Monta o dict `config` do LangGraph com callbacks (Langfuse) e metadados."""
    run_metadata: dict[str, Any] = {
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.embedding_model,
        **(metadata or {}),
    }
    if user_id:
        run_metadata["langfuse_user_id"] = user_id
    if session_id:
        run_metadata["langfuse_session_id"] = session_id

    callbacks = get_langfuse_callbacks(
        user_id=user_id,
        session_id=session_id,
        metadata=run_metadata,
    )
    config: dict[str, Any] = {"metadata": run_metadata}
    if callbacks:
        config["callbacks"] = callbacks
    return config


def record_telemetry(
    *,
    question: str,
    state: dict[str, Any],
    latency_seconds: float,
    trace: list[str] | None = None,
    user_email: str = "anonymous",
    user_role: str = "colaborador",
    telemetry_file: Path | None = None,
) -> dict[str, Any]:
    """Grava um evento estruturado em JSONL para auditoria e observabilidade local."""
    docs = state.get("relevant_docs")
    if docs is None:
        docs = state.get("reranked_docs") or state.get("retrieved_docs") or []

    chunk_ids = [
        doc.chunk_id if hasattr(doc, "chunk_id") else str(doc.get("chunk_id", ""))
        for doc in docs
    ]

    event: dict[str, Any] = {
        "trace_id": str(uuid.uuid4()),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "user_email": user_email,
        "user_role": user_role,
        "question": question,
        "llm_provider": state.get("llm_provider") or settings.llm_provider,
        "llm_model": state.get("llm_model") or settings.llm_model,
        "embedding_provider": state.get("embedding_provider")
        or settings.embedding_provider,
        "embedding_model": state.get("embedding_model") or settings.embedding_model,
        "top_k": state.get("top_k") or settings.top_k,
        "nodes_executed": trace or [],
        "retrieved_chunk_ids": chunk_ids,
        "rewritten_queries": state.get("rewritten_queries", []),
        "is_grounded": bool(state.get("is_grounded", True)),
        "no_context": len(chunk_ids) == 0,
        "latency_seconds": round(latency_seconds, 3),
    }

    target_path = telemetry_file or settings.telemetry_file
    if not target_path.is_absolute():
        target_path = PROJECT_ROOT / target_path

    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, ensure_ascii=False) + "\n")

    return event


def load_telemetry(
    telemetry_file: Path | None = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    """Lê os eventos mais recentes da telemetria local JSONL."""
    target_path = telemetry_file or settings.telemetry_file
    if not target_path.is_absolute():
        target_path = PROJECT_ROOT / target_path

    if not target_path.exists():
        return []

    records: list[dict[str, Any]] = []
    for line in target_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    return records[-limit:]
