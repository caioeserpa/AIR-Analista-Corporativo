from dataclasses import dataclass
import hashlib
import hmac
import logging
import os
import secrets

import psycopg
from psycopg.rows import dict_row

from assistente_corporativo.config import settings

logger = logging.getLogger(__name__)

PBKDF2_ITERATIONS = 120_000
VALID_ROLES = ("colaborador", "admin")


@dataclass(frozen=True)
class AuthenticatedUser:
    email: str
    name: str
    role: str  # "colaborador" | "admin"
    auth_method: str = "local"  # "local" | "oidc"


@dataclass(frozen=True)
class UserRecord:
    email: str
    name: str
    role: str
    active: bool
    created_at: str


def hash_password(password: str, salt: str | None = None) -> str:
    """Gera hash PBKDF2-HMAC-SHA256 com salt aleatório no formato `salt$hex`."""
    used_salt = salt or secrets.token_hex(16)
    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        used_salt.encode("utf-8"),
        PBKDF2_ITERATIONS,
    )
    return f"{used_salt}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Valida senha em tempo constante contra hash `salt$hex`."""
    if "$" not in stored_hash:
        return False
    salt, expected_hex = stored_hash.split("$", 1)
    candidate = hash_password(password, salt=salt)
    return hmac.compare_digest(candidate, f"{salt}${expected_hex}")


def is_allowed_corporate_email(email: str) -> bool:
    """Valida se o e-mail pertence ao domínio corporativo configurado (se houver)."""
    cleaned = email.strip().lower()
    if "@" not in cleaned:
        return False
    allowed_domain = settings.corp_allowed_domain
    if not allowed_domain:
        return True
    domain = allowed_domain.lstrip("@").lower()
    return cleaned.endswith(f"@{domain}")


def _build_default_users() -> dict[str, dict[str, str]]:
    """Carrega usuários iniciais apenas a partir das variáveis do .env.

    Nenhuma senha é hardcoded no código-fonte: um usuário inicial só é
    registrado se o respectivo e-mail e senha estiverem definidos no `.env`.
    """
    users: dict[str, dict[str, str]] = {}

    admin_email = os.getenv("AUTH_ADMIN_EMAIL", "").strip().lower()
    admin_pass = os.getenv("AUTH_ADMIN_PASSWORD", "").strip()
    if admin_email and admin_pass:
        users[admin_email] = {
            "name": "Administrador Corporativo",
            "role": "admin",
            "password_hash": hash_password(admin_pass),
        }

    colab_email = os.getenv("AUTH_USER_EMAIL", "").strip().lower()
    colab_pass = os.getenv("AUTH_USER_PASSWORD", "").strip()
    if colab_email and colab_pass:
        users[colab_email] = {
            "name": "Colaborador",
            "role": "colaborador",
            "password_hash": hash_password(colab_pass),
        }

    return users


_DEFAULT_USER_STORE = _build_default_users()
_TABLE_INITIALIZED = False


def _psycopg_dsn() -> str:
    """Converte SQLAlchemy DSN (`postgresql+psycopg://`) para DSN nativo do psycopg."""
    dsn = settings.database_url
    if dsn.startswith("postgresql+psycopg://"):
        return "postgresql://" + dsn.removeprefix("postgresql+psycopg://")
    return dsn


def _get_connection() -> psycopg.Connection:
    return psycopg.connect(_psycopg_dsn(), row_factory=dict_row, connect_timeout=3)


def ensure_user_table(force: bool = False) -> None:
    """Cria a tabela `corp_users` no PostgreSQL e faz seed dos usuários iniciais."""
    global _TABLE_INITIALIZED
    if _TABLE_INITIALIZED and not force:
        return

    with _get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS corp_users (
                    email TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('colaborador', 'admin')),
                    password_hash TEXT NOT NULL,
                    active BOOLEAN NOT NULL DEFAULT TRUE,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            for email, info in _DEFAULT_USER_STORE.items():
                cur.execute(
                    """
                    INSERT INTO corp_users (email, name, role, password_hash, active)
                    VALUES (%s, %s, %s, %s, TRUE)
                    ON CONFLICT (email) DO NOTHING;
                    """,
                    (email, info["name"], info["role"], info["password_hash"]),
                )
        conn.commit()

    _TABLE_INITIALIZED = True


def list_users() -> list[UserRecord]:
    """Lista todos os usuários cadastrados no PostgreSQL (sem expor hashes)."""
    ensure_user_table()
    with _get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT email, name, role, active, created_at
                FROM corp_users
                ORDER BY role ASC, email ASC;
                """
            )
            rows = cur.fetchall()

    return [
        UserRecord(
            email=row["email"],
            name=row["name"],
            role=row["role"],
            active=bool(row["active"]),
            created_at=row["created_at"].strftime("%Y-%m-%d %H:%M")
            if row.get("created_at")
            else "",
        )
        for row in rows
    ]


def create_user(
    email: str,
    name: str,
    password: str,
    role: str = "colaborador",
) -> UserRecord:
    """Cadastra um novo usuário corporativo no PostgreSQL com senha em PBKDF2."""
    cleaned_email = email.strip().lower()
    cleaned_name = name.strip()
    cleaned_role = role.strip().lower()

    if not cleaned_name:
        raise ValueError("O nome do usuário é obrigatório.")
    if not is_allowed_corporate_email(cleaned_email):
        domain_msg = (
            f"@{settings.corp_allowed_domain}"
            if settings.corp_allowed_domain
            else "um e-mail válido"
        )
        raise ValueError(f"E-mail inválido. Utilize {domain_msg}.")
    if cleaned_role not in VALID_ROLES:
        raise ValueError(f"Perfil inválido. Use: {', '.join(VALID_ROLES)}.")
    if len(password) < 6:
        raise ValueError("A senha deve ter pelo menos 6 caracteres.")

    ensure_user_table()
    pwd_hash = hash_password(password)

    with _get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM corp_users WHERE email = %s;",
                (cleaned_email,),
            )
            if cur.fetchone():
                raise ValueError(f"Já existe um usuário cadastrado com '{cleaned_email}'.")

            cur.execute(
                """
                INSERT INTO corp_users (email, name, role, password_hash, active)
                VALUES (%s, %s, %s, %s, TRUE)
                RETURNING email, name, role, active, created_at;
                """,
                (cleaned_email, cleaned_name, cleaned_role, pwd_hash),
            )
            row = cur.fetchone()
        conn.commit()

    return UserRecord(
        email=row["email"],
        name=row["name"],
        role=row["role"],
        active=bool(row["active"]),
        created_at=row["created_at"].strftime("%Y-%m-%d %H:%M"),
    )


def set_user_active(email: str, active: bool) -> bool:
    """Ativa ou desativa o acesso de um usuário."""
    cleaned_email = email.strip().lower()
    ensure_user_table()
    with _get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE corp_users SET active = %s WHERE email = %s;",
                (active, cleaned_email),
            )
            updated = cur.rowcount > 0
        conn.commit()
    return updated


def update_user_password(email: str, new_password: str) -> bool:
    """Redefine a senha de um usuário armazenando novo hash PBKDF2."""
    if len(new_password) < 6:
        raise ValueError("A nova senha deve ter pelo menos 6 caracteres.")
    cleaned_email = email.strip().lower()
    ensure_user_table()
    pwd_hash = hash_password(new_password)
    with _get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE corp_users SET password_hash = %s WHERE email = %s;",
                (pwd_hash, cleaned_email),
            )
            updated = cur.rowcount > 0
        conn.commit()
    return updated


def delete_user(email: str) -> bool:
    """Remove um usuário da tabela `corp_users`."""
    cleaned_email = email.strip().lower()
    ensure_user_table()
    with _get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM corp_users WHERE email = %s;",
                (cleaned_email,),
            )
            deleted = cur.rowcount > 0
        conn.commit()
    return deleted


def authenticate_local(email: str, password: str) -> AuthenticatedUser | None:
    """Autentica um colaborador no PostgreSQL (`corp_users`) com fallback offline."""
    cleaned_email = email.strip().lower()
    if not cleaned_email or not password:
        return None
    if not is_allowed_corporate_email(cleaned_email):
        return None

    try:
        ensure_user_table()
        with _get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT email, name, role, password_hash, active
                    FROM corp_users
                    WHERE email = %s;
                    """,
                    (cleaned_email,),
                )
                row = cur.fetchone()
        if not row or not row["active"]:
            return None
        if not verify_password(password, row["password_hash"]):
            return None
        return AuthenticatedUser(
            email=row["email"],
            name=row["name"],
            role=row["role"],
            auth_method="local",
        )
    except Exception as exc:
        logger.warning(
            "PostgreSQL indisponível na autenticação (%s); usando diretório local padrão.",
            exc,
        )
        record = _DEFAULT_USER_STORE.get(cleaned_email)
        if not record or not verify_password(password, record["password_hash"]):
            return None
        return AuthenticatedUser(
            email=cleaned_email,
            name=record["name"],
            role=record["role"],
            auth_method="local",
        )


def build_oidc_user(claims: dict) -> AuthenticatedUser | None:
    """Constrói AuthenticatedUser a partir das claims OIDC/SSO (ex.: st.user)."""
    email = str(claims.get("email", "")).strip().lower()
    if not email or not is_allowed_corporate_email(email):
        return None

    admin_email = os.getenv("AUTH_ADMIN_EMAIL", "admin@empresa.com").strip().lower()
    role = "admin" if email == admin_email else "colaborador"
    name = str(claims.get("name") or email.split("@")[0]).strip()
    return AuthenticatedUser(
        email=email,
        name=name,
        role=role,
        auth_method="oidc",
    )
