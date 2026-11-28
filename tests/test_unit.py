from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from assistente_corporativo.auth import (
    authenticate_local,
    build_oidc_user,
    hash_password,
    is_allowed_corporate_email,
    verify_password,
)
from assistente_corporativo.config import settings
from assistente_corporativo.generator import (
    NO_CONTEXT_RESPONSE,
    format_context,
    generate_answer,
)
from assistente_corporativo.graph import route_after_grade, route_after_verify
from assistente_corporativo.indexing import load_chunks, resolve_collection_name
from assistente_corporativo.observability import (
    build_run_config,
    load_telemetry,
    record_telemetry,
)
from assistente_corporativo.reranker import rerank_chunks
from assistente_corporativo.retriever import RetrievedChunk


class TestIndexingHelpers(unittest.TestCase):
    def test_load_chunks_reads_all_15_files_with_metadata(self) -> None:
        docs = load_chunks()
        self.assertEqual(len(docs), 15)
        self.assertEqual(docs[0].metadata["chunk_id"], "001")
        self.assertEqual(docs[0].metadata["source"], "001_objetivo_e_abrangencia.txt")
        self.assertEqual(docs[5].metadata["chunk_id"], "006")
        self.assertEqual(docs[5].metadata["title"], "alimentacao")
        self.assertIn("120,00", docs[5].page_content)

    def test_resolve_collection_name_separates_providers_and_models(self) -> None:
        ollama_col = resolve_collection_name(
            embedding_provider="ollama",
            embedding_model="nomic-embed-text",
        )
        gemini_col = resolve_collection_name(
            embedding_provider="gemini",
            embedding_model="models/gemini-embedding-001",
        )
        explicit_col = resolve_collection_name(collection_name="custom_col")

        self.assertEqual(
            ollama_col, f"{settings.collection_name}__ollama__nomic_embed_text"
        )
        self.assertEqual(
            gemini_col, f"{settings.collection_name}__gemini__gemini_embedding_001"
        )
        self.assertEqual(explicit_col, "custom_col")


class TestGeneratorHelpers(unittest.TestCase):
    def test_format_context_includes_source_metadata(self) -> None:
        chunks = [
            RetrievedChunk(
                chunk_id="006",
                title="alimentacao",
                source="006_alimentacao.txt",
                content="Limite de R$ 120,00 por dia.",
                score=0.15,
            )
        ]
        ctx = format_context(chunks)
        self.assertIn("Chunk 006", ctx)
        self.assertIn("alimentacao", ctx)
        self.assertIn("006_alimentacao.txt", ctx)
        self.assertIn("R$ 120,00", ctx)

    def test_generate_answer_returns_safe_fallback_when_no_chunks(self) -> None:
        answer = generate_answer("Qualquer pergunta?", chunks=[], stream=False)
        self.assertEqual(answer, NO_CONTEXT_RESPONSE)


class TestReranker(unittest.TestCase):
    def test_rerank_sorts_and_filters_by_score_threshold(self) -> None:
        chunks = [
            RetrievedChunk("001", "objetivo", "001.txt", "Texto A", 0.30),
            RetrievedChunk("006", "alimentacao", "006.txt", "Texto B", 0.20),
            RetrievedChunk("005", "hospedagem", "005.txt", "Texto C", 0.25),
        ]
        fake_encoder = MagicMock()
        fake_encoder.predict.return_value = [-3.5, 6.2, 1.4]

        with patch(
            "assistente_corporativo.reranker._load_cross_encoder",
            return_value=fake_encoder,
        ):
            reranked = rerank_chunks(
                query="Limites de alimentação e hospedagem?",
                chunks=chunks,
                top_n=3,
                score_threshold=0.0,
            )

        self.assertEqual([c.chunk_id for c in reranked], ["006", "005"])
        self.assertAlmostEqual(reranked[0].score, 6.2)
        self.assertAlmostEqual(reranked[1].score, 1.4)

    def test_rerank_returns_empty_when_all_below_threshold(self) -> None:
        chunks = [
            RetrievedChunk("001", "objetivo", "001.txt", "Texto A", 0.50),
        ]
        fake_encoder = MagicMock()
        fake_encoder.predict.return_value = [-4.2]

        with patch(
            "assistente_corporativo.reranker._load_cross_encoder",
            return_value=fake_encoder,
        ):
            reranked = rerank_chunks(
                query="Posso levar acompanhante?",
                chunks=chunks,
                top_n=3,
                score_threshold=0.0,
            )

        self.assertEqual(reranked, [])


class TestGraphRouting(unittest.TestCase):
    def test_route_after_grade(self) -> None:
        sample = RetrievedChunk("006", "alimentacao", "006.txt", "Texto", 5.0)
        self.assertEqual(
            route_after_grade({"relevant_docs": [sample], "rewrite_count": 0}),
            "generate",
        )
        self.assertEqual(
            route_after_grade({"relevant_docs": [], "rewrite_count": 0}),
            "rewrite_query",
        )
        self.assertEqual(
            route_after_grade(
                {"relevant_docs": [], "rewrite_count": settings.max_retries}
            ),
            "no_context",
        )

    def test_route_after_verify(self) -> None:
        self.assertEqual(
            route_after_verify({"is_grounded": True, "generation_retries": 1}),
            "end",
        )
        self.assertEqual(
            route_after_verify({"is_grounded": False, "generation_retries": 1}),
            "generate",
        )
        self.assertEqual(
            route_after_verify(
                {
                    "is_grounded": False,
                    "generation_retries": settings.max_retries + 1,
                }
            ),
            "end",
        )


class TestAuth(unittest.TestCase):
    def test_password_hash_and_verify(self) -> None:
        hashed = hash_password("SenhaForte@2026")
        self.assertIn("$", hashed)
        self.assertTrue(verify_password("SenhaForte@2026", hashed))
        self.assertFalse(verify_password("SenhaErrada", hashed))

    def test_corporate_domain_and_local_login(self) -> None:
        self.assertTrue(is_allowed_corporate_email("colaborador@empresa.com"))
        self.assertFalse(is_allowed_corporate_email("externo@gmail.com"))

        fake_store = {
            "admin@empresa.com": {
                "name": "Admin Teste",
                "role": "admin",
                "password_hash": hash_password("test-admin-secret"),
            },
            "colaborador@empresa.com": {
                "name": "Colaborador Teste",
                "role": "colaborador",
                "password_hash": hash_password("test-user-secret"),
            },
        }
        with (
            patch(
                "assistente_corporativo.auth.ensure_user_table",
                side_effect=RuntimeError("offline-test"),
            ),
            patch("assistente_corporativo.auth._DEFAULT_USER_STORE", fake_store),
        ):
            admin = authenticate_local("admin@empresa.com", "test-admin-secret")
            self.assertIsNotNone(admin)
            self.assertEqual(admin.role, "admin")

            colab = authenticate_local("colaborador@empresa.com", "test-user-secret")
            self.assertIsNotNone(colab)
            self.assertEqual(colab.role, "colaborador")

            self.assertIsNone(authenticate_local("admin@empresa.com", "errada"))
            self.assertIsNone(authenticate_local("externo@gmail.com", "test-admin-secret"))

    def test_oidc_user_mapping(self) -> None:
        user = build_oidc_user({"email": "maria@empresa.com", "name": "Maria"})
        self.assertIsNotNone(user)
        self.assertEqual(user.role, "colaborador")
        self.assertEqual(user.auth_method, "oidc")
        self.assertIsNone(build_oidc_user({"email": "externo@gmail.com"}))


class TestObservability(unittest.TestCase):
    def test_record_and_load_telemetry_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "telemetry.jsonl"
            sample_chunk = RetrievedChunk(
                "006", "alimentacao", "006_alimentacao.txt", "Texto", 6.1
            )
            event = record_telemetry(
                question="Qual o limite de alimentação?",
                state={
                    "relevant_docs": [sample_chunk],
                    "is_grounded": True,
                    "top_k": 4,
                },
                latency_seconds=1.234,
                trace=["retrieve", "rerank", "generate"],
                user_email="colaborador@empresa.com",
                user_role="colaborador",
                telemetry_file=log_path,
            )
            loaded = load_telemetry(telemetry_file=log_path)

        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0]["trace_id"], event["trace_id"])
        self.assertEqual(loaded[0]["retrieved_chunk_ids"], ["006"])
        self.assertFalse(loaded[0]["no_context"])

    def test_build_run_config_includes_metadata(self) -> None:
        cfg = build_run_config(
            user_id="admin@empresa.com",
            session_id="sess-1",
            metadata={"channel": "streamlit"},
        )
        self.assertEqual(cfg["metadata"]["langfuse_user_id"], "admin@empresa.com")
        self.assertEqual(cfg["metadata"]["langfuse_session_id"], "sess-1")
        self.assertEqual(cfg["metadata"]["channel"], "streamlit")


if __name__ == "__main__":
    unittest.main()
