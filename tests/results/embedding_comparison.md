# Comparação de Modelos de Embedding (Adicional 5)

- **Data (UTC):** `2026-11-24T21:18:05.228907+00:00`
- **Top-K avaliado:** `4`
- **Com Reranking:** `False`

## Resumo comparativo

| Provedor | Modelo de Embedding | Hit Rate@K | MRR | Latência média de busca | Tempo de indexação |
|---|---|---|---|---|---|
| `ollama` | `nomic-embed-text` | `8/8` (100.0%) | `0.7917` | `142.4 ms` | `1.14s` |
| `gemini` | `models/gemini-embedding-001` | `8/8` (100.0%) | `1.0000` | `953.5 ms` | `2.98s` |

## Comparação por pergunta

| # | Cenário | Esperado | `ollama:nomic-embed-text` | `gemini:models/gemini-embedding-001` |
|---|---|---|---|---|
| 1 | Pergunta direta | `006` | `006, 005, 008, 007` (OK) | `006, 005, 008, 007` (OK) |
| 2 | Combinação de informações | `010` | `010, 014, 002, 011` (OK) | `010, 011, 013, 015` (OK) |
| 3 | Múltiplos chunks | `005, 006` | `006, 005, 012, 015` (OK) | `006, 005, 001, 007` (OK) |
| 4 | Interpretação de regras | `004` | `004, 012, 005, 002` (OK) | `004, 003, 002, 001` (OK) |
| 5 | Combinação de informações e cálculo | `012` | `012, 003, 013, 005` (OK) | `012, 013, 006, 003` (OK) |
| 6 | Informações relacionadas | `013` | `005, 003, 013, 012` (OK) | `013, 015, 011, 012` (OK) |
| 7 | Fora da base (ausência de contexto) | `Nenhum` | `001, 007, 013, 012` (N/A) | `001, 007, 003, 002` (N/A) |
| 8 | Identificar exceção | `014` | `002, 014, 012, 010` (OK) | `014, 002, 012, 003` (OK) |
| 9 | Prazos de processamento | `011` | `010, 011, 002, 005` (OK) | `011, 010, 015, 013` (OK) |
