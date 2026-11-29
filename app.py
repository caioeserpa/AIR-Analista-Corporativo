import logging
import os
from pathlib import Path
import sys
import time
import urllib.request
import uuid

import streamlit as st

# Garante que `src/` esteja no sys.path em deploys via requirements.txt (ex.: Streamlit Cloud)
_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

# Sincroniza Streamlit Cloud Secrets (st.secrets) com os.environ antes de carregar config.py
try:
    for _key, _value in st.secrets.items():
        if isinstance(_value, (str, int, float, bool)) and _key not in os.environ:
            os.environ[_key] = str(_value)
except Exception:
    pass

from assistente_corporativo.auth import (
    AuthenticatedUser,
    authenticate_local,
    build_oidc_user,
    create_user,
    delete_user,
    list_users,
    set_user_active,
    update_user_password,
)
from assistente_corporativo.config import settings
from assistente_corporativo.graph import rag_graph
from assistente_corporativo.observability import (
    build_run_config,
    load_telemetry,
    record_telemetry,
)
from assistente_corporativo.state import GraphState

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Air Compass — Assistente Corporativo de Viagens",
    page_icon="✈️",
    layout="wide",
)

# --- Tema Visual Corporativo (Paleta inspirada em Compass UOL: Obsidian + Amber Gold) ---
CORPORATE_CSS = """
<style>
    /* Faixa de acento superior */
    .brand-banner {
        background: linear-gradient(90deg, #161A20 0%, #1E242D 100%);
        border: 1px solid #2A313C;
        border-left: 4px solid #FFB800;
        border-radius: 10px;
        padding: 1.15rem 1.4rem;
        margin-bottom: 1.25rem;
    }
    .brand-eyebrow {
        color: #FFB800;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 0.25rem;
    }
    .brand-title {
        color: #F5F7FA;
        font-size: 1.55rem;
        font-weight: 700;
        margin: 0;
        line-height: 1.25;
    }
    .brand-subtitle {
        color: #A0A8B8;
        font-size: 0.92rem;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    /* Card de sessão na sidebar */
    .user-card {
        background: #1C212A;
        border: 1px solid #2A313C;
        border-radius: 8px;
        padding: 0.75rem 0.9rem;
        margin-bottom: 0.75rem;
    }
    .user-role-badge {
        display: inline-block;
        background: rgba(255, 184, 0, 0.16);
        color: #FFB800;
        border: 1px solid rgba(255, 184, 0, 0.45);
        border-radius: 999px;
        padding: 0.1rem 0.55rem;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 0.3rem;
    }
    /* Botão primário com alto contraste (texto escuro sobre âmbar) */
    .stButton > button[kind="primary"],
    .stFormSubmitButton > button[kind="primary"] {
        background-color: #FFB800 !important;
        color: #0D0F12 !important;
        font-weight: 700 !important;
        border: none !important;
    }
    .stButton > button[kind="primary"]:hover,
    .stFormSubmitButton > button[kind="primary"]:hover {
        background-color: #E5A400 !important;
        color: #0D0F12 !important;
    }
    /* Cards de métricas */
    [data-testid="stMetric"] {
        background: #161A20;
        border: 1px solid #2A313C;
        border-radius: 10px;
        padding: 0.85rem 1rem;
    }
    /* Card de login centralizado */
    .login-header {
        text-align: center;
        padding: 1.25rem 0 0.75rem 0;
    }
    .login-accent {
        width: 56px;
        height: 4px;
        background: #FFB800;
        border-radius: 2px;
        margin: 0.6rem auto 0.9rem auto;
    }
</style>
"""

NODE_LABELS: dict[str, str] = {
    "retrieve": "🔎 Recuperando trechos relevantes no pgvector...",
    "rerank": "🔄 Reordenando trechos com Cross-Encoder...",
    "grade_documents": "📋 Avaliando relevância dos trechos...",
    "rewrite_query": "✍️ Reformulando consulta para nova busca...",
    "generate": "🤖 Gerando resposta fundamentada...",
    "verify_answer": "✅ Auditando fundamentação da resposta...",
    "no_context": "🚫 Sem contexto suficiente na documentação.",
}

QUICK_QUESTIONS = [
    "Qual é o limite diário de reembolso para despesas com alimentação?",
    "Quais são os limites financeiros para hospedagem e alimentação durante uma viagem corporativa?",
    "Vou realizar uma viagem com despesas estimadas em R$ 4.000,00. Qual é o valor máximo que posso solicitar como adiantamento?",
    "Preciso viajar amanhã para atender uma emergência. Posso solicitar a viagem sem cumprir os 7 dias de antecedência?",
    "A empresa permite que o colaborador leve um acompanhante durante a viagem corporativa?",
]

LLM_MODEL_SUGGESTIONS: dict[str, list[str]] = {
    "ollama": ["llama3.2:3b", "llama3.2", "qwen2.5:7b", "gemma3:4b"],
    "gemini": ["gemini-3.1-flash-lite", "gemini-3.8-flash", "gemini-2.5-flash"],
    "claude": ["claude-sonnet-4-20250514", "claude-3-5-haiku-latest"],
}

EMBEDDING_MODEL_SUGGESTIONS: dict[str, list[str]] = {
    "ollama": ["nomic-embed-text", "bge-m3"],
    "gemini": ["models/gemini-embedding-001"],
}


@st.cache_data(ttl=30, show_spinner=False)
def _is_ollama_reachable(base_url: str) -> bool:
    """Verifica rapidamente se há um servidor Ollama acessível no ambiente atual."""
    try:
        url = f"{base_url.rstrip('/')}/api/tags"
        with urllib.request.urlopen(url, timeout=0.6) as resp:
            return resp.status == 200
    except Exception:
        return False


def _get_available_llm_providers() -> list[str]:
    """Retorna apenas provedores de LLM realmente utilizáveis neste ambiente."""
    available: list[str] = []
    if _is_ollama_reachable(settings.ollama_base_url):
        available.append("ollama")
    if settings.google_api_key:
        available.append("gemini")
    if settings.anthropic_api_key:
        available.append("claude")
    return available or [settings.llm_provider]


def _get_available_embedding_providers() -> list[str]:
    """Retorna apenas provedores de embedding realmente utilizáveis neste ambiente."""
    available: list[str] = []
    if _is_ollama_reachable(settings.ollama_base_url):
        available.append("ollama")
    if settings.google_api_key:
        available.append("gemini")
    return available or [settings.embedding_provider]


def _require_authentication() -> AuthenticatedUser | None:
    """Controla autenticação corporativa (local com PBKDF2 ou OIDC/SSO)."""
    if settings.auth_mode == "disabled":
        return AuthenticatedUser(
            email="dev@empresa.com",
            name="Modo Desenvolvimento",
            role="admin",
            auth_method="local",
        )

    if settings.auth_mode == "oidc":
        oidc_user = getattr(st, "user", None)
        if oidc_user and getattr(oidc_user, "is_logged_in", False):
            mapped = build_oidc_user(dict(oidc_user))
            if mapped:
                return mapped
            st.error(
                f"Acesso restrito ao domínio corporativo @{settings.corp_allowed_domain}."
            )
            if hasattr(st, "logout") and st.button("Sair"):
                st.logout()
            return None

        st.markdown(
            '<div class="login-header">'
            '<div class="brand-eyebrow">Air Compass · Portal Interno</div>'
            '<h1 class="brand-title">Acesso Corporativo (SSO / OIDC)</h1>'
            '<div class="login-accent"></div>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.info(
            "Entre com sua conta corporativa configurada via OIDC "
            "(`.streamlit/secrets.toml`)."
        )
        if hasattr(st, "login") and st.button(
            "Entrar com SSO Corporativo", type="primary"
        ):
            st.login()
        return None

    current_user: AuthenticatedUser | None = st.session_state.get("auth_user")
    if current_user is not None:
        return current_user

    _, col_center, _ = st.columns([1.2, 1.8, 1.2])
    with col_center:
        st.markdown(
            '<div class="login-header">'
            '<div class="brand-eyebrow">Air Compass · Portal Corporativo</div>'
            '<h1 class="brand-title">✈️ Assistente de Viagens e Reembolsos</h1>'
            '<div class="login-accent"></div>'
            '<p class="brand-subtitle">Acesso autenticado à política interna da empresa.</p>'
            "</div>",
            unsafe_allow_html=True,
        )

        if settings.corp_allowed_domain:
            st.info(f"Domínio corporativo autorizado: `@{settings.corp_allowed_domain}`")

        with st.form("corporate_login_form"):
            email = st.text_input(
                "E-mail corporativo",
                placeholder=f"nome@{settings.corp_allowed_domain or 'empresa.com'}",
            )
            password = st.text_input("Senha", type="password")
            submitted = st.form_submit_button(
                "Entrar no Portal", type="primary", use_container_width=True
            )

        if submitted:
            user = authenticate_local(email, password)
            if user is not None:
                st.session_state.auth_user = user
                st.session_state.session_id = str(uuid.uuid4())
                st.rerun()
            else:
                st.error(
                    "Credenciais inválidas ou domínio corporativo não autorizado."
                )

        st.caption(
            "Não possui acesso? Solicite o cadastro ao administrador corporativo "
            "ou configure as credenciais iniciais no arquivo `.env`."
        )

    return None


def _render_metadata(meta: dict, is_admin: bool = False) -> None:
    """Exibe fontes recuperadas, reformulações e status de verificação abaixo da resposta."""
    docs = meta.get("docs", [])
    rewritten = meta.get("rewritten_queries", [])
    latency = meta.get("latency_seconds")
    is_grounded = meta.get("is_grounded", True)
    feedback = meta.get("verification_feedback", "")
    trace = meta.get("trace", [])

    badges: list[str] = []
    if latency is not None:
        badges.append(f"⏱️ {latency:.2f}s")
    if docs:
        badges.append(f"📄 {len(docs)} fonte(s) oficial(is)")
    else:
        badges.append("🚫 Sem previsão na documentação")
    if settings.enable_verification:
        badges.append("✅ Fundamentada" if is_grounded else "⚠️ Revisão sinalizada")

    st.caption(" · ".join(badges))

    if rewritten and is_admin:
        st.info(f"**Consultas reformuladas:** {' → '.join(rewritten)}")

    if docs:
        with st.expander(f"Fontes consultadas ({len(docs)} trecho(s))", expanded=False):
            for doc in docs:
                score_info = f" · Score: `{doc['score']:.4f}`" if is_admin else ""
                st.markdown(
                    f"**Chunk `{doc['chunk_id']}` — {doc['title']}**  \n"
                    f"Arquivo: `{doc['source']}`{score_info}"
                )
                st.caption(doc["content"])
                st.divider()

    if is_admin and (trace or feedback):
        with st.expander("Detalhes técnicos do LangGraph (Admin)", expanded=False):
            if trace:
                st.markdown("**Fluxo executado:** `" + " → ".join(trace) + "`")
            if feedback:
                st.markdown(f"**Auditoria de fundamentação:** {feedback}")


def _run_graph_with_status(
    question: str,
    top_k: int,
    user: AuthenticatedUser,
    llm_provider: str,
    llm_model: str,
    embedding_provider: str,
    embedding_model: str,
) -> tuple[str, dict]:
    """Executa o grafo LangGraph com callbacks (Langfuse) e telemetria local JSONL."""
    initial_state: GraphState = {
        "question": question,
        "current_query": question,
        "top_k": top_k,
        "stream": False,
        "llm_provider": llm_provider,
        "llm_model": llm_model,
        "embedding_provider": embedding_provider,
        "embedding_model": embedding_model,
        "rewrite_count": 0,
        "rewritten_queries": [],
        "generation_retries": 0,
    }

    session_id = st.session_state.get("session_id") or str(uuid.uuid4())
    run_config = build_run_config(
        user_id=user.email,
        session_id=session_id,
        metadata={
            "user_role": user.role,
            "channel": "streamlit",
            "llm_provider": llm_provider,
            "llm_model": llm_model,
            "embedding_provider": embedding_provider,
            "embedding_model": embedding_model,
        },
    )

    final_state: dict = dict(initial_state)
    trace: list[str] = []
    start = time.perf_counter()

    with st.status("Consultando política de viagens...", expanded=True) as status:
        for step in rag_graph.stream(
            initial_state,
            config=run_config,
            stream_mode="updates",
        ):
            for node_name, node_output in step.items():
                trace.append(node_name)
                if isinstance(node_output, dict):
                    final_state.update(node_output)
                st.write(NODE_LABELS.get(node_name, f"Executando etapa `{node_name}`..."))

        elapsed = round(time.perf_counter() - start, 2)
        summary_label = (
            f"Concluído em {elapsed:.2f}s ({' → '.join(trace)})"
            if user.role == "admin"
            else f"Consulta concluída em {elapsed:.2f}s"
        )
        status.update(label=summary_label, state="complete", expanded=False)

    record_telemetry(
        question=question,
        state=final_state,
        latency_seconds=elapsed,
        trace=trace,
        user_email=user.email,
        user_role=user.role,
    )

    docs = final_state.get("relevant_docs")
    if docs is None:
        docs = final_state.get("reranked_docs") or final_state.get("retrieved_docs") or []

    answer = final_state.get("answer", "")
    meta = {
        "docs": [doc.to_dict() for doc in docs],
        "rewritten_queries": final_state.get("rewritten_queries", []),
        "is_grounded": final_state.get("is_grounded", True),
        "verification_feedback": final_state.get("verification_feedback", ""),
        "latency_seconds": elapsed,
        "trace": trace,
    }
    return answer, meta


def _render_observability_panel() -> None:
    """Painel de observabilidade exclusivo para perfil admin."""
    st.subheader("📊 Observabilidade e Auditoria")
    st.caption(
        f"Telemetria local: `{settings.telemetry_file}` · "
        f"Langfuse: `{'ATIVO' if settings.enable_langfuse else 'DESATIVADO'}`"
    )

    records = load_telemetry(limit=200)
    if not records:
        st.info("Nenhuma consulta registrada ainda. Faça uma pergunta na aba Assistente.")
        return

    total = len(records)
    avg_latency = sum(r.get("latency_seconds", 0.0) for r in records) / total
    grounded_rate = (
        sum(1 for r in records if r.get("is_grounded", True)) / total * 100
    )
    no_context_rate = (
        sum(1 for r in records if r.get("no_context", False)) / total * 100
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total de consultas", total)
    c2.metric("Latência média", f"{avg_latency:.2f}s")
    c3.metric("Taxa de fundamentação", f"{grounded_rate:.1f}%")
    c4.metric("Taxa sem contexto (RF07)", f"{no_context_rate:.1f}%")

    st.markdown("### Últimas execuções")
    table_rows = [
        {
            "Data (UTC)": r.get("timestamp_utc", "")[:19].replace("T", " "),
            "Usuário": r.get("user_email", ""),
            "Perfil": r.get("user_role", ""),
            "Modelo": f"{r.get('llm_provider', '')}:{r.get('llm_model', '')}",
            "Pergunta": r.get("question", "")[:70],
            "Chunks": ", ".join(r.get("retrieved_chunk_ids", [])) or "—",
            "Fundamentada": "Sim" if r.get("is_grounded", True) else "Não",
            "Latência (s)": r.get("latency_seconds", 0.0),
        }
        for r in reversed(records[-30:])
    ]
    st.dataframe(table_rows, use_container_width=True)


def _render_users_panel(current_admin: AuthenticatedUser) -> None:
    """Painel de gestão de logins corporativos no PostgreSQL (exclusivo para admin)."""
    st.subheader("👥 Gestão de Usuários Corporativos")
    st.caption(
        "Usuários armazenados na tabela `corp_users` do PostgreSQL com senhas em hash PBKDF2-HMAC-SHA256."
    )

    try:
        users = list_users()
    except Exception:
        logger.exception("Erro ao carregar usuários do PostgreSQL.")
        st.error(
            "Não foi possível consultar a tabela de usuários no PostgreSQL. "
            "Verifique se o banco está rodando."
        )
        return

    st.markdown(f"### Usuários cadastrados ({len(users)})")
    st.dataframe(
        [
            {
                "E-mail": u.email,
                "Nome": u.name,
                "Perfil": u.role,
                "Status": "Ativo" if u.active else "Desativado",
                "Criado em": u.created_at,
            }
            for u in users
        ],
        use_container_width=True,
    )

    col_add, col_manage = st.columns(2)

    with col_add:
        st.markdown("### ➕ Adicionar novo usuário")
        with st.form("create_user_form", clear_on_submit=True):
            new_name = st.text_input("Nome completo", placeholder="Ex.: Ana Silva")
            new_email = st.text_input(
                "E-mail corporativo",
                placeholder=f"ana.silva@{settings.corp_allowed_domain or 'empresa.com'}",
            )
            new_role = st.selectbox("Perfil", ["colaborador", "admin"])
            new_password = st.text_input(
                "Senha inicial (mín. 6 caracteres)", type="password"
            )
            submitted_create = st.form_submit_button(
                "Cadastrar usuário", type="primary"
            )

        if submitted_create:
            try:
                created = create_user(
                    email=new_email,
                    name=new_name,
                    password=new_password,
                    role=new_role,
                )
                st.success(
                    f"Usuário `{created.email}` ({created.role}) cadastrado com sucesso!"
                )
                st.rerun()
            except ValueError as exc:
                st.warning(str(exc))
            except Exception:
                logger.exception("Erro ao cadastrar usuário.")
                st.error("Erro ao salvar usuário no PostgreSQL.")

    with col_manage:
        st.markdown("### 🛠️ Gerenciar acesso existente")
        emails = [u.email for u in users]
        selected_email = st.selectbox("Selecionar usuário", emails)
        selected_user = next((u for u in users if u.email == selected_email), None)

        if selected_user:
            is_self = selected_user.email == current_admin.email

            with st.form("reset_password_form", clear_on_submit=True):
                reset_pwd = st.text_input(
                    "Nova senha (mín. 6 caracteres)", type="password"
                )
                submitted_pwd = st.form_submit_button("Redefinir senha")

            if submitted_pwd:
                try:
                    update_user_password(selected_user.email, reset_pwd)
                    st.success(f"Senha de `{selected_user.email}` atualizada!")
                except ValueError as exc:
                    st.warning(str(exc))
                except Exception:
                    logger.exception("Erro ao redefinir senha.")
                    st.error("Erro ao atualizar senha no PostgreSQL.")

            btn_col1, btn_col2 = st.columns(2)
            with btn_col1:
                toggle_label = (
                    "Desativar acesso" if selected_user.active else "Reativar acesso"
                )
                if st.button(
                    toggle_label,
                    disabled=is_self,
                    use_container_width=True,
                ):
                    set_user_active(selected_user.email, not selected_user.active)
                    st.rerun()
            with btn_col2:
                if st.button(
                    "🗑️ Remover usuário",
                    disabled=is_self,
                    use_container_width=True,
                ):
                    delete_user(selected_user.email)
                    st.rerun()

            if is_self:
                st.caption("Você não pode desativar ou remover a própria conta logada.")


def _render_chat_tab(
    user: AuthenticatedUser,
    top_k: int,
    llm_provider: str,
    llm_model: str,
    embedding_provider: str,
    embedding_model: str,
) -> None:
    is_admin = user.role == "admin"

    if not st.session_state.messages:
        st.info(
            "Olá! Faça uma pergunta sobre limites de hospedagem, alimentação, "
            "passagens aéreas, adiantamentos, prazos de reembolso ou viagens emergenciais — "
            "ou escolha uma sugestão na barra lateral."
        )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("meta"):
                _render_metadata(msg["meta"], is_admin=is_admin)

    typed_question = st.chat_input(
        "Pergunte sobre limites de despesas, prazos, adiantamentos ou exceções..."
    )
    question = typed_question or st.session_state.pending_question
    st.session_state.pending_question = None

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                answer, meta = _run_graph_with_status(
                    question=question,
                    top_k=top_k,
                    user=user,
                    llm_provider=llm_provider,
                    llm_model=llm_model,
                    embedding_provider=embedding_provider,
                    embedding_model=embedding_model,
                )
                st.markdown(answer)
                _render_metadata(meta, is_admin=is_admin)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "meta": meta}
                )
            except Exception:
                logger.exception("Erro ao processar a pergunta no frontend Streamlit.")
                st.error(
                    "Não foi possível processar sua pergunta no momento. "
                    "Tente novamente em instantes ou acione o administrador."
                )


def main() -> None:
    st.markdown(CORPORATE_CSS, unsafe_allow_html=True)

    user = _require_authentication()
    if user is None:
        return

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())

    is_admin = user.role == "admin"

    # Valores padrão (usados automaticamente para o perfil colaborador)
    available_llm = _get_available_llm_providers()
    available_emb = _get_available_embedding_providers()

    selected_llm_provider = (
        settings.llm_provider
        if settings.llm_provider in available_llm
        else available_llm[0]
    )
    selected_llm_model = (
        settings.llm_model
        if selected_llm_provider == settings.llm_provider
        else LLM_MODEL_SUGGESTIONS[selected_llm_provider][0]
    )
    selected_emb_provider = (
        settings.embedding_provider
        if settings.embedding_provider in available_emb
        else available_emb[0]
    )
    selected_emb_model = (
        settings.embedding_model
        if selected_emb_provider == settings.embedding_provider
        else EMBEDDING_MODEL_SUGGESTIONS[selected_emb_provider][0]
    )
    top_k = settings.top_k

    # --- Sidebar ---
    with st.sidebar:
        st.markdown(
            f'<div class="user-card">'
            f'<div style="font-weight:700;color:#F5F7FA;">{user.name}</div>'
            f'<div style="font-size:0.82rem;color:#A0A8B8;">{user.email}</div>'
            f'<span class="user-role-badge">{user.role}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
        if settings.auth_mode != "disabled" and st.button(
            "🚪 Sair", use_container_width=True
        ):
            st.session_state.pop("auth_user", None)
            st.session_state.messages = []
            if settings.auth_mode == "oidc" and hasattr(st, "logout"):
                st.logout()
            st.rerun()

        # Controles técnicos avançados visíveis apenas para Admin (RBAC limpo)
        if is_admin:
            st.divider()
            st.subheader("⚙️ Modelos e Configurações")

            selected_llm_provider = st.selectbox(
                "Provedor de LLM",
                options=available_llm,
                index=available_llm.index(selected_llm_provider),
                help="Exibe apenas provedores ativos neste ambiente (Ollama local ou APIs configuradas).",
            )

            llm_options = list(LLM_MODEL_SUGGESTIONS.get(selected_llm_provider, []))
            if (
                selected_llm_provider == settings.llm_provider
                and settings.llm_model not in llm_options
            ):
                llm_options.insert(0, settings.llm_model)
            llm_options.append("Outro (digitar)")

            default_model_idx = (
                llm_options.index(settings.llm_model)
                if selected_llm_provider == settings.llm_provider
                and settings.llm_model in llm_options
                else 0
            )
            chosen_llm = st.selectbox(
                "Modelo de LLM",
                options=llm_options,
                index=default_model_idx,
            )
            if chosen_llm == "Outro (digitar)":
                selected_llm_model = (
                    st.text_input(
                        "Nome exato do modelo LLM",
                        value=settings.llm_model,
                    ).strip()
                    or settings.llm_model
                )
            else:
                selected_llm_model = chosen_llm

            selected_emb_provider = st.selectbox(
                "Provedor de Embeddings",
                options=available_emb,
                index=available_emb.index(selected_emb_provider),
                help="As coleções são isoladas automaticamente no pgvector.",
            )
            emb_options = list(
                EMBEDDING_MODEL_SUGGESTIONS.get(selected_emb_provider, [])
            )
            if (
                selected_emb_provider == settings.embedding_provider
                and settings.embedding_model not in emb_options
            ):
                emb_options.insert(0, settings.embedding_model)
            selected_emb_model = st.selectbox(
                "Modelo de Embeddings",
                options=emb_options,
                index=(
                    emb_options.index(settings.embedding_model)
                    if selected_emb_provider == settings.embedding_provider
                    and settings.embedding_model in emb_options
                    else 0
                ),
            )

            top_k = st.slider(
                "Top-K (trechos recuperados)",
                min_value=1,
                max_value=10,
                value=settings.top_k,
            )

            st.caption(
                f"Rerank: `{'ON' if settings.enable_rerank else 'OFF'}` · "
                f"Grading: `{'ON' if settings.enable_grading else 'OFF'}` · "
                f"Verificação: `{'ON' if settings.enable_verification else 'OFF'}` · "
                f"Langfuse: `{'ON' if settings.enable_langfuse else 'OFF'}`"
            )

        st.divider()
        st.subheader("💡 Perguntas frequentes")
        for idx, example in enumerate(QUICK_QUESTIONS):
            if st.button(example, key=f"quick_q_{idx}", use_container_width=True):
                st.session_state.pending_question = example

        st.divider()
        if st.button("🗑️ Limpar conversa", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pending_question = None
            st.rerun()

    # --- Cabeçalho Corporativo ---
    st.markdown(
        '<div class="brand-banner">'
        '<div class="brand-eyebrow">Air Compass · Assistente Interno de Políticas</div>'
        '<h1 class="brand-title">✈️ Viagens Corporativas e Reembolsos</h1>'
        '<p class="brand-subtitle">'
        "Respostas fundamentadas exclusivamente na documentação oficial da empresa "
        "com rastreabilidade de fontes."
        "</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    if is_admin:
        tab_chat, tab_obs, tab_users = st.tabs(
            ["💬 Assistente", "📊 Observabilidade (Admin)", "👥 Usuários (Admin)"]
        )
        with tab_chat:
            _render_chat_tab(
                user=user,
                top_k=top_k,
                llm_provider=selected_llm_provider,
                llm_model=selected_llm_model,
                embedding_provider=selected_emb_provider,
                embedding_model=selected_emb_model,
            )
        with tab_obs:
            _render_observability_panel()
        with tab_users:
            _render_users_panel(current_admin=user)
    else:
        _render_chat_tab(
            user=user,
            top_k=top_k,
            llm_provider=selected_llm_provider,
            llm_model=selected_llm_model,
            embedding_provider=selected_emb_provider,
            embedding_model=selected_emb_model,
        )


if __name__ == "__main__":
    main()
