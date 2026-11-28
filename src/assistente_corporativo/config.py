from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

# Carrega variáveis do arquivo .env localizado na raiz do projeto (sem sobrescrever
# variáveis passadas explicitamente no shell ou via Streamlit Secrets)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)

VALID_LLM_PROVIDERS = ("ollama", "gemini", "claude")
VALID_EMBEDDING_PROVIDERS = ("ollama", "gemini")

DEFAULT_LLM_MODELS: dict[str, str] = {
    "ollama": "llama3.2",
    "gemini": "gemini-3.8-flash",
    "claude": "claude-sonnet-4-20250514",
}

DEFAULT_EMBEDDING_MODELS: dict[str, str] = {
    "ollama": "nomic-embed-text",
    "gemini": "models/gemini-embedding-001",
}


def _require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(
            f"Variável de ambiente obrigatória '{name}' não definida no arquivo .env."
        )
    return value


def _normalize_database_url(url: str) -> str:
    """Garante que a URL do PostgreSQL use o driver psycopg v3 (`postgresql+psycopg://`)."""
    cleaned = url.strip()
    if cleaned.startswith("postgres://"):
        return "postgresql+psycopg://" + cleaned.removeprefix("postgres://")
    if cleaned.startswith("postgresql://"):
        return "postgresql+psycopg://" + cleaned.removeprefix("postgresql://")
    return cleaned


def _parse_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on", "sim"}


@dataclass(frozen=True)
class Settings:
    # Provedores (padrão: ollama)
    llm_provider: str
    embedding_provider: str

    # Modelos e temperatura
    llm_model: str
    llm_temperature: float
    embedding_model: str

    # Credenciais / endpoints dos provedores
    ollama_base_url: str
    google_api_key: str | None
    anthropic_api_key: str | None

    # Banco vetorial e RAG
    database_url: str
    collection_name: str
    top_k: int
    retrieve_top_k: int
    chunks_dir: Path

    # Requisitos adicionais (Reranking, Grading, Rewrite, Verification)
    enable_rerank: bool
    rerank_model: str
    rerank_top_n: int
    rerank_score_threshold: float
    enable_grading: bool
    enable_verification: bool
    max_retries: int

    # Observabilidade (Langfuse + Telemetria local JSONL)
    enable_langfuse: bool
    langfuse_public_key: str | None
    langfuse_secret_key: str | None
    langfuse_host: str
    telemetry_file: Path

    # Autenticação corporativa (local | oidc | disabled)
    auth_mode: str
    corp_allowed_domain: str | None


def load_settings() -> Settings:
    llm_provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    if llm_provider not in VALID_LLM_PROVIDERS:
        raise ValueError(
            f"LLM_PROVIDER inválido: '{llm_provider}'. "
            f"Opções válidas: {', '.join(VALID_LLM_PROVIDERS)}."
        )

    embedding_provider = os.getenv("EMBEDDING_PROVIDER", "ollama").strip().lower()
    if embedding_provider not in VALID_EMBEDDING_PROVIDERS:
        raise ValueError(
            f"EMBEDDING_PROVIDER inválido: '{embedding_provider}'. "
            f"Opções válidas: {', '.join(VALID_EMBEDDING_PROVIDERS)} "
            "(Claude/Anthropic não possui modelo próprio de embeddings)."
        )

    llm_model = (
        os.getenv("LLM_MODEL", "").strip() or DEFAULT_LLM_MODELS[llm_provider]
    )
    embedding_model = (
        os.getenv("EMBEDDING_MODEL", "").strip()
        or DEFAULT_EMBEDDING_MODELS[embedding_provider]
    )

    google_api_key = os.getenv("GOOGLE_API_KEY", "").strip() or None
    anthropic_api_key = os.getenv("ANTHROPIC_API_KEY", "").strip() or None

    if "gemini" in (llm_provider, embedding_provider) and not google_api_key:
        raise ValueError(
            "GOOGLE_API_KEY é obrigatória quando LLM_PROVIDER ou EMBEDDING_PROVIDER é 'gemini'."
        )
    if llm_provider == "claude" and not anthropic_api_key:
        raise ValueError(
            "ANTHROPIC_API_KEY é obrigatória quando LLM_PROVIDER é 'claude'."
        )

    chunks_dir_raw = os.getenv("CHUNKS_DIR", "chunks").strip()
    chunks_dir = Path(chunks_dir_raw)
    if not chunks_dir.is_absolute():
        chunks_dir = PROJECT_ROOT / chunks_dir

    top_k = int(os.getenv("TOP_K", "4"))
    retrieve_top_k = int(os.getenv("RETRIEVE_TOP_K", str(max(top_k * 2, 8))))

    return Settings(
        llm_provider=llm_provider,
        embedding_provider=embedding_provider,
        llm_model=llm_model,
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0")),
        embedding_model=embedding_model,
        ollama_base_url=os.getenv(
            "OLLAMA_BASE_URL", "http://localhost:11434"
        ).strip(),
        google_api_key=google_api_key,
        anthropic_api_key=anthropic_api_key,
        database_url=_normalize_database_url(_require_env("DATABASE_URL")),
        collection_name=os.getenv("COLLECTION_NAME", "politica_viagens").strip(),
        top_k=top_k,
        retrieve_top_k=retrieve_top_k,
        chunks_dir=chunks_dir,
        enable_rerank=_parse_bool("ENABLE_RERANK", True),
        rerank_model=os.getenv(
            "RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
        ).strip(),
        rerank_top_n=int(os.getenv("RERANK_TOP_N", "3")),
        rerank_score_threshold=float(os.getenv("RERANK_SCORE_THRESHOLD", "-2.0")),
        enable_grading=_parse_bool("ENABLE_GRADING", True),
        enable_verification=_parse_bool("ENABLE_VERIFICATION", True),
        max_retries=int(os.getenv("MAX_RETRIES", "2")),
        enable_langfuse=_parse_bool("ENABLE_LANGFUSE", False),
        langfuse_public_key=os.getenv("LANGFUSE_PUBLIC_KEY", "").strip() or None,
        langfuse_secret_key=os.getenv("LANGFUSE_SECRET_KEY", "").strip() or None,
        langfuse_host=os.getenv(
            "LANGFUSE_HOST", "https://cloud.langfuse.com"
        ).strip(),
        telemetry_file=Path(
            os.getenv("TELEMETRY_FILE", "logs/telemetry.jsonl").strip()
        ),
        auth_mode=os.getenv("AUTH_MODE", "local").strip().lower(),
        corp_allowed_domain=os.getenv("CORP_ALLOWED_DOMAIN", "empresa.com").strip()
        or None,
    )


settings = load_settings()
