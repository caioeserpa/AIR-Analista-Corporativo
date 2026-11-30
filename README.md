<div align="center">

# ✈️ Air Compass — Assistente Corporativo de Viagens e Reembolsos

**Assistente corporativo baseado em Corrective RAG (CRAG) que projetei e coloquei em produção com LangGraph, PostgreSQL + pgvector, multi-provedor (Ollama, Gemini e Claude), autenticação RBAC e observabilidade.**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-0D0F12?style=for-the-badge&logo=python&logoColor=FFB800)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Corrective%20RAG-0D0F12?style=for-the-badge&logo=langchain&logoColor=FFB800)](https://langchain-ai.github.io/langgraph/)
[![PostgreSQL + pgvector](https://img.shields.io/badge/PostgreSQL-pgvector-0D0F12?style=for-the-badge&logo=postgresql&logoColor=FFB800)](https://github.com/pgvector/pgvector)
[![Streamlit](https://img.shields.io/badge/Streamlit-Air%20Compass%20UI-0D0F12?style=for-the-badge&logo=streamlit&logoColor=FFB800)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Production%20Ready-0D0F12?style=for-the-badge&logo=docker&logoColor=FFB800)](https://www.docker.com/)

![Testes Unitários](https://img.shields.io/badge/Unit%20Tests-13%2F13%20Passing-2EA043?style=flat-square&logo=githubactions&logoColor=white)
![Hit Rate](https://img.shields.io/badge/Hit%20Rate%404-100%25%20(8%2F8)-FFB800?style=flat-square)
![MRR Gemini](https://img.shields.io/badge/MRR%20Gemini-1.0000-FFB800?style=flat-square)
![Latência Local](https://img.shields.io/badge/Busca%20Local-142.4%20ms-161A20?style=flat-square)
![Segurança](https://img.shields.io/badge/Auth-PBKDF2%20%2B%20RBAC%20%2B%20OIDC-161A20?style=flat-square)
![Custo Piloto](https://img.shields.io/badge/Custo%20Piloto-R%24%200%2C00-2EA043?style=flat-square)

[1. Problema & RAG](#-1-entendimento-do-problema-e-apresentação) · [2. Escolhas & Arquitetura](#-2-minhas-escolhas-técnicas-e-arquitetura) · [3. Fluxo LangGraph](#-3-fluxo-no-langgraph-nós-e-estado) · [4. Testes & Métricas](#-4-testes-avaliação-e-métricas-das-9-perguntas) · [5. Impacto & Implicações](#-5-impacto-benefícios-e-implicações) · [6. Deploy & Execução](#-6-como-realizei-o-deploy-e-como-executar) · [7. Limitações](#-7-limitações-enfrentadas-na-prática)

</div>

---

<div align="center">
  <img src="docs/demo.gif" alt="Demonstração do Assistente Corporativo Air Compass" width="100%" />
</div>

> [!NOTE]
> A empresa e os **15 trechos de política** em [`chunks/`](chunks/) são fictícios, elaborados para fins educacionais. Segui rigorosamente a regra de **não implementar chunking adicional**: utilizei os textos exatamente como fornecidos, extraindo o identificador (`chunk_id`) e o título (`title`) a partir dos nomes dos arquivos durante a indexação.

---

## 🎯 1. Entendimento do Problema e Apresentação

Neste projeto, construí um **assistente virtual corporativo** capaz de responder em linguagem natural às dúvidas dos colaboradores sobre a **política interna de viagens corporativas e reembolsos** (limites de alimentação e hospedagem, passagens aéreas, transporte terrestre, prestação de contas, adiantamentos, devoluções e viagens emergenciais), utilizando exclusivamente as informações presentes nos 15 arquivos de [`chunks/`](chunks/).

### O que é RAG e como se aplica a este cenário
**Retrieval-Augmented Generation (RAG)** é uma arquitetura que combina **recuperação semântica de documentos** com **geração de texto por um LLM**. Em vez de depender do conhecimento genérico de treino do modelo (que desconhece normas internas da empresa), o sistema busca dinamicamente os trechos exatos da política relacionados à pergunta e os entrega como contexto fechado para o LLM responder.

### Papel de cada etapa do pipeline
1. **Indexação (`RF01`):** lê os 15 chunks originais, extrai metadados (`chunk_id`, `title`, `source`) do nome de cada arquivo, gera os embeddings vetoriais e armazena vetor + texto original + metadados no PostgreSQL (`pgvector`).
2. **Recuperação (`RF02` / `RF04`):** transforma a pergunta do colaborador em embedding usando o **mesmo modelo** da indexação, executa a busca semântica por similaridade (`Top-K` configurável), reordena os candidatos via **Cross-Encoder** e registra os chunks recuperados para auditoria.
3. **Geração (`RF05` / `RF06` / `RF07`):** monta o contexto com a origem de cada chunk e envia ao LLM com `temperature=0` e prompt restritivo, produzindo uma resposta clara, fundamentada e com citação das fontes — ou recusando responder quando não há evidência na base.

### Por que as respostas devem ser fundamentadas nos documentos
Políticas de viagens e reembolsos envolvem **valores financeiros, limites diários, prazos e alçadas de aprovação**. Se o assistente utilizar conhecimento externo ou inventar regras, pode orientar um colaborador a realizar uma despesa não reembolsável ou descumprir prazos, gerando risco de *compliance* e retrabalho para o setor financeiro.

### Limitações de uma solução baseada exclusivamente na documentação
- **Assuntos omissos:** temas não previstos nos 15 trechos (como levar acompanhantes em viagem) não podem ser respondidos — o sistema recusa intencionalmente e orienta consultar o setor responsável.
- **Atualização da política:** qualquer alteração de valor ou regra exige atualizar os arquivos em `chunks/` e executar novamente a indexação.
- **Qualidade dependente da redação original:** ambiguidades ou exceções não documentadas nos textos não podem ser resolvidas autonomamente pelo modelo.

<details>
<summary><strong>📄 Ver os 15 chunks originais indexados (sem alteração de conteúdo)</strong></summary>

| Chunk ID | Arquivo | Tema coberto |
|---|---|---|
| `001` | `001_objetivo_e_abrangencia.txt` | Objetivo e abrangência da política |
| `002` | `002_solicitacao_de_viagens.txt` | Regras e antecedência mínima de 7 dias |
| `003` | `003_aprovacao_de_viagens.txt` | Alçadas de aprovação |
| `004` | `004_passagens_aereas.txt` | Classe econômica e exceção formal para executiva |
| `005` | `005_hospedagem.txt` | Limite diário de hospedagem (R\$ 350,00) |
| `006` | `006_alimentacao.txt` | Limite diário de alimentação (R\$ 120,00) |
| `007` | `007_transporte_terrestre.txt` | Táxi, aplicativos, transporte público e veículo próprio |
| `008` | `008_despesas_nao_reembolsaveis.txt` | Despesas pessoalmente vedadas |
| `009` | `009_comprovacao_das_despesas.txt` | Comprovação fiscal/documental |
| `010` | `010_prazo_para_prestacao_de_contas.txt` | Prazo de 5 dias úteis após retorno |
| `011` | `011_analise_e_pagamento_dos_reembolsos.txt` | Análise (10 dias úteis) + pagamento (5 dias úteis) |
| `012` | `012_adiantamento_de_despesas.txt` | Adiantamento de até 70% da estimativa |
| `013` | `013_devolucao_de_valores_nao_utilizados.txt` | Devolução de saldo em até 5 dias úteis |
| `014` | `014_viagens_emergenciais.txt` | Dispensa excepcional dos 7 dias de antecedência |
| `015` | `015_responsabilidades_do_colaborador.txt` | Deveres gerais do colaborador |

</details>

---

## 🧠 2. Minhas Escolhas Técnicas e Arquitetura

Cada decisão foi tomada equilibrando **compliance, aderência a ambientes corporativos reais, custo zero no piloto e facilidade de manutenção**:

- **Banco Vetorial — PostgreSQL 16 + `pgvector` (Docker local / Neon na nuvem):** entre as opções sugeridas (pgvector, Pinecone, ChromaDB, FAISS e Qdrant), escolhi **PostgreSQL + `pgvector`** por ser padrão de produção em empresas, oferecer transações ACID e metadados em `JSONB`, eliminar *vendor lock-in* e permitir armazenar no **mesmo banco** os vetores (`langchain_pg_embedding`) e a tabela de usuários corporativos (`corp_users`).
  - *Engenharia aplicada:* criei **coleções isoladas automaticamente** (`<COLLECTION_NAME>__<provider>__<model>`) com IDs prefixados (`<colecao>:<chunk_id>`) e **cache de conexão (`@lru_cache`)**. Assim, vetores de **768 dims (Ollama)** e **3072 dims (Gemini)** coexistem sem erro dimensional e sem exigir reindexação ao alternar de provedor.
- **Embeddings e LLM — Padrão Factory Multi-Provedor (`Ollama`, `Gemini`, `Claude`):** implementei suporte nativo a **Ollama local** (`nomic-embed-text` + `llama3.2:3b`) para privacidade total e custo zero no desenvolvimento, com troca imediata via `.env` (ou pela sidebar de Admin) para **Google Gemini** (`models/gemini-embedding-001` + `gemini-3.1-flash-lite`/`gemini-3.8-flash`) ou **Anthropic Claude** (pareado com embeddings Ollama ou Gemini, já que a Anthropic não possui modelo próprio de embeddings). Todos os LLMs operam com `temperature=0`.
- **Reranking — Cross-Encoder local (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`):** treinado no dataset multilíngue mMARCO (incluindo português), avalia o par `(pergunta, chunk)` em conjunto com atenção cruzada. Adicionei um limiar calibrado (`RERANK_SCORE_THRESHOLD=-2.0`) que descarta ruído em milissegundos.
- **Segurança, RBAC e Observabilidade:** implementei autenticação corporativa com hash **PBKDF2-HMAC-SHA256** (120.000 iterações + salt + `hmac.compare_digest`), validação de domínio corporativo, queries 100% parametrizadas, **zero senhas hardcoded** no código ou na tela de login, suporte opcional a **OIDC/SSO**, **RBAC** na interface (`colaborador` vê apenas o chat limpo; `admin` vê controles de modelo, **Observabilidade** e **Gestão de Usuários**), integração **Langfuse + JSONL (`logs/telemetry.jsonl`)** e tema corporativo na paleta **Air Compass UOL**.

### Visão de Componentes

<div align="center">
  <img src="docs/arquitetura_componentes.svg" alt="Visão de Componentes — Air Compass RAG + LangGraph" width="100%" />
</div>

---

## 🔗 3. Fluxo no LangGraph: Nós e Estado

Organizei o pipeline como um **Corrective RAG (CRAG)** com 7 nós em [`src/assistente_corporativo/graph.py`](src/assistente_corporativo/graph.py) e [`src/assistente_corporativo/nodes.py`](src/assistente_corporativo/nodes.py):

<div align="center">
  <img src="docs/fluxo_langgraph.svg" alt="Fluxo Condicional Corrective RAG no LangGraph" width="100%" />
</div>

### Responsabilidade de cada nó

| Nó | Responsabilidade |
|---|---|
| `retrieve` | Gera o embedding da consulta ativa (`current_query`) e recupera os `Top-K` (ou `RETRIEVE_TOP_K=8` com rerank) trechos mais próximos no `pgvector`, registrando IDs e distâncias em log. |
| `rerank` | Reordena os candidatos via Cross-Encoder multilíngue e filtra trechos abaixo de `RERANK_SCORE_THRESHOLD` (`-2.0`), mantendo até `RERANK_TOP_N`. |
| `grade_documents` | Avalia em lote via saída estruturada Pydantic (`BatchDocumentGrades`) se cada chunk é realmente útil para responder à pergunta. |
| `rewrite_query` | Quando `grade_documents` não aprova nenhum trecho, reformula a consulta usando vocabulário corporativo e retorna a `retrieve` (limitado por `MAX_RETRIES`). |
| `generate` | Monta o contexto com identificação de origem (`format_context`) e gera a resposta fundamentada (`SYSTEM_PROMPT`, `temperature=0`, streaming opcional). |
| `verify_answer` | Audita via Pydantic (`AnswerVerification`) se todas as afirmações têm respaldo nos chunks; se detectar extrapolação, reenvia `verification_feedback` ao nó `generate` (limitado por `MAX_RETRIES`). |
| `no_context` | Acionado quando não há chunks relevantes após as tentativas de busca, retornando a mensagem segura padrão (`RF07`). |

### Como os dados são compartilhados ao longo do fluxo (`GraphState`)
Todos os nós leem e atualizam um estado tipado (`TypedDict`) em [`src/assistente_corporativo/state.py`](src/assistente_corporativo/state.py):
- **Entrada e configuração dinâmica:** `question`, `top_k`, `stream`, `llm_provider`, `llm_model`, `embedding_provider`, `embedding_model`.
- **Ciclo de recuperação e reformulação:** `current_query`, `rewritten_queries`, `rewrite_count`, `retrieved_docs`, `reranked_docs`, `relevant_docs`.
- **Geração e auditoria:** `context`, `answer`, `sources`, `is_grounded`, `verification_feedback`, `generation_retries`.

---

## 🧪 4. Testes, Avaliação e Métricas das 9 Perguntas

Avaliei o sistema com **4 camadas complementares**: testes unitários offline, comparativo de modelos de embedding, bateria automatizada das **9 perguntas oficiais do desafio** e suporte à avaliação **RAGAS**.

### 4.1 Cobertura das 9 perguntas oficiais do desafio
Evidências completas salvas em [`tests/results/eval_report.md`](tests/results/eval_report.md) ([JSON](tests/results/eval_results.json)) e [`tests/results/embedding_comparison.md`](tests/results/embedding_comparison.md) ([JSON](tests/results/embedding_comparison.json)):

| # | Cenário testado | Chunk(s) esperado(s) | Ollama (`nomic-embed-text`) | Gemini (`gemini-embedding-001`) |
|---|---|---|---|---|
| 1 | Pergunta direta (limite de alimentação) | `006` | `006` em 1º (OK) | `006` em 1º (OK) |
| 2 | Combinação de informações (prazo segunda-feira) | `010` | `010` em 1º (OK) | `010` em 1º (OK) |
| 3 | Múltiplos chunks (hospedagem e alimentação) | `005`, `006` | `006`, `005` no Top-2 (OK) | `006`, `005` no Top-2 (OK) |
| 4 | Interpretação de regras (classe executiva) | `004` | `004` em 1º (OK) | `004` em 1º (OK) |
| 5 | Cálculo (adiantamento 70% de R\$ 4.000) | `012` | `012` em 1º (OK) | `012` em 1º (OK) |
| 6 | Informações relacionadas (devolução R\$ 600) | `013` | `013` no Top-3 (OK) | `013` em 1º (OK) |
| 7 | Fora da base (acompanhante em viagem) | Nenhum (recusa) | Recusa segura validada (`RF07`) | Recusa segura validada (`RF07`) |
| 8 | Exceção (viagem emergencial amanhã) | `014` | `014` no Top-2 (OK) | `014` em 1º (OK) |
| 9 | Prazos de processamento (análise + pagamento) | `011` | `011` no Top-2 (OK) | `011` em 1º (OK) |

### 4.2 Comparativo de modelos de embedding (`Top-K = 4`, sem rerank — Adicional 5)

| Provedor | Modelo de Embedding | Dimensão | Hit Rate@4 | MRR | Latência Média | Indexação |
|---|---|---:|---:|---:|---:|---:|
| `ollama` | `nomic-embed-text` | 768 | **`8/8` (100,0%)** | `0.7917` | **`142,4 ms`** | `1,14s` |
| `gemini` | `models/gemini-embedding-001` | 3072 | **`8/8` (100,0%)** | **`1.0000`** | `953,5 ms` | `2,98s` |

### 4.3 Conclusões baseadas nos testes
- **100% de Hit Rate@4 nos dois modelos:** todas as 8 perguntas cobertas pela política tiveram seus chunks recuperados, incluindo a combinação de múltiplos trechos (`005` + `006`).
- **MRR perfeito no Gemini (`1.0000`) vs. velocidade local (`6,7×` mais rápido no Ollama):** o `gemini-embedding-001` acertou o 1º lugar em 100% das consultas, o que permitiu operar o deploy na nuvem (1 GB RAM) sem carregar PyTorch/Cross-Encoder.
- **Calibração dos nós juízes para modelos 3B:** na bateria completa com `llama3.2:3b`, o modelo 3B apresentou falsos negativos em `grade_documents` e `verify_answer` com latência de `55,45s`. Ajustar `RERANK_SCORE_THRESHOLD=-2.0`, corrigir `route_after_verify` (para não sobrescrever respostas válidas com `no_context`) e tornar as flags configuráveis por ambiente derrubou o tempo local no M1 para **`~8,5s`** mantendo recusa segura na Pergunta 7.
- **Testes unitários e RAGAS:** **`13/13` testes unitários passando (`0.21s`)** no GitHub Actions CI + script [`tests/eval_ragas.py`](tests/eval_ragas.py) pronto para *Faithfulness*, *Answer Relevancy*, *Context Precision* e *Context Recall*.

### 4.4 Checklist de Requisitos Atendidos

| ID | Requisito | Status | Onde está implementado |
|---|---|---|---|
| `RF01` | Indexação de embeddings + metadados em banco vetorial | ✅ | `src/assistente_corporativo/indexing.py` + `docker-compose.yml` |
| `RF02` | Busca semântica com `Top-K` configurável e logs | ✅ | `src/assistente_corporativo/retriever.py` |
| `RF03` | Fluxo em grafo com LangGraph | ✅ | `state.py`, `nodes.py`, `graph.py` |
| `RF04` | Reranking dos chunks recuperados (Adicional 1) | ✅ | `src/assistente_corporativo/reranker.py` (Cross-Encoder) |
| `RF05` | Geração de respostas via LLM com contexto | ✅ | `src/assistente_corporativo/generator.py` (Ollama/Gemini/Claude) |
| `RF06` | Fundamentação exclusiva nos documentos | ✅ | `SYSTEM_PROMPT`, `temperature=0`, citação de fontes e `verify_answer` |
| `RF07` | Recusa segura na ausência de contexto | ✅ | `NO_CONTEXT_RESPONSE` + nó `no_context` (validado na Pergunta 7) |
| Adicionais 2–5 | `grade_documents`, `rewrite_query`, `verify_answer` e comparativo de embeddings | ✅ | `nodes.py`, `graph.py` e `tests/compare_embeddings.py` |
| Boas práticas + Extras | `.env`, módulos separados, UI Air Compass UOL, Auth PBKDF2/OIDC, RBAC, Gestão de Usuários, Langfuse + JSONL, RAGAS, CI e Docker | ✅ | `app.py`, `auth.py`, `observability.py`, `.github/workflows/ci.yml`, `Dockerfile` |

---

## 📈 5. Impacto, Benefícios e Implicações

### Impacto no negócio (KPIs coletados)

| Indicador | Antes (Manual) | Com o Assistente Air Compass |
|---|---|---|
| Tempo para esclarecer uma regra | Minutos em PDFs ou e-mail ao Financeiro | **`142,4 ms`** (busca local) · **`~2–3s`** na nuvem / **`~8,5s`** local |
| Acurácia na recuperação documental | Busca manual por palavra-chave | **`100%` (`8/8` Hit Rate@4)** e **`MRR 1.0000`** no Gemini |
| Conformidade (Compliance) | Alto risco de alucinação em IA genérica | Citação obrigatória de fontes + **recusa segura validada (`RF07`)** |
| Custo de infraestrutura (piloto) | Licenças/APIs pagas | **`R$ 0,00/mês`** (local com Ollama ou Free Tier na nuvem) |
| Rastreabilidade e Auditoria | Sem visibilidade de uso | **100% das consultas registradas** (usuário, perfil, modelo e fontes) |

### Benefícios e implicações práticas
- **Benefícios:** transparência total (toda resposta cita os chunks oficiais), *zero vendor lock-in* (roda offline ou em nuvem sem refatoração), segurança corporativa (PBKDF2, RBAC, zero senhas hardcoded, container não-root) e alta replicabilidade para políticas de RH, TI e Compliance.
- **Implicações operacionais:** a qualidade acompanha a governança dos documentos (alterações na política exigem reindexação); rodar 100% offline com modelos maiores (≥ 7B) demanda infraestrutura com mais RAM/GPU, enquanto a nuvem entrega menor latência mediante contrato corporativo de privacidade; em larga escala, recomenda-se ativar o modo **`AUTH_MODE=oidc`** já suportado para SSO corporativo.

---

## ☁️ 6. Como Realizei o Deploy e Como Executar

### 6.1 Deploy gratuito 24/7 (Neon + Gemini + Streamlit Community Cloud)
1. **Banco vetorial gratuito ([Neon](https://neon.tech/)):** criei o banco PostgreSQL e habilitei `CREATE EXTENSION IF NOT EXISTS vector;`.
2. **Indexação única na nuvem:** executei `indexing.py` apontando `DATABASE_URL` para o Neon com `EMBEDDING_PROVIDER=gemini` (`models/gemini-embedding-001`).
3. **Publicação no Streamlit Cloud (`share.streamlit.io`):**
   - Criei [`requirements.txt`](requirements.txt) enxuto (sem `torch`/`sentence-transformers`/`ragas`) para caber no limite de **1 GB de RAM**;
   - Sincronizei `st.secrets` com `os.environ`, normalizei `postgresql://` → `postgresql+psycopg://` e adicionei auto-detecção de provedores (`_is_ollama_reachable`) para ocultar `ollama` na nuvem;
   - Configurei os **Secrets** em TOML com `LLM_PROVIDER = "gemini"`, `EMBEDDING_PROVIDER = "gemini"`, `ENABLE_RERANK = "false"`, `DATABASE_URL`, `GOOGLE_API_KEY` e credenciais iniciais de admin/colaborador.

### 6.2 Execução local (Python 3.12 + `uv` + Docker + Ollama)

```bash
# 1. Instalar dependências
uv sync

# 2. Configurar variáveis de ambiente
cp .env.example .env

# 3. Baixar modelos locais no Ollama (opcional se usar Gemini/Claude)
ollama pull llama3.2:3b
ollama pull nomic-embed-text

# 4. Subir PostgreSQL 16 + pgvector e ativar a extensão
docker compose up -d
docker exec -it assistente-pgvector psql -U postgres -d assistente_db -c "CREATE EXTENSION IF NOT EXISTS vector;"

# 5. Indexar os 15 chunks (1 única vez por modelo de embedding)
uv run python -m assistente_corporativo.indexing

# 6. Executar a interface web ou a CLI
uv run streamlit run app.py
# ou
uv run python main.py
```

### 6.3 Comandos de testes e Docker

```bash
# Testes e avaliações
uv run python -m unittest discover -s tests -p "test_*.py" -v
uv run python tests/eval_questions.py
uv run python tests/compare_embeddings.py
uv run python tests/eval_ragas.py

# Container de produção
docker build -t assistente-corporativo .
docker run -p 8501:8501 --env-file .env assistente-corporativo
```

---

## 🚧 7. Limitações Enfrentadas na Prática

Desenvolvi e testei o projeto em um **MacBook Air M1 (8 GB de RAM unificada e 256 GB de SSD)** com o código em um **SSD externo formatado em exFAT**, além do deploy gratuito no **Streamlit Cloud (1 GB de RAM)**:

| Limitação Enfrentada | O que aconteceu na prática | Como resolvi |
|---|---|---|
| **8 GB de RAM unificada (M1)** | Rodar Docker (`pgvector`) + Streamlit + PyTorch/Cross-Encoder + LLM local restringiu o modelo local a 3B (`llama3.2:3b`). | Stack local enxuta (`llama3.2:3b` + `nomic-embed-text` + `mmarco-mMiniLMv2`) + Factory multi-provedor para escalar para Gemini/Claude. |
| **Falsos negativos do 3B nos nós juízes** | Em `grade_documents` e `verify_answer`, o 3B rejeitou paráfrases/cálculos válidos e elevou o tempo para `55,45s`. | Calibração de `RERANK_SCORE_THRESHOLD=-2.0`, correção em `route_after_verify` e flags por ambiente — reduzindo o tempo local para `~8,5s`. |
| **256 GB internos + SSD externo exFAT** | Arquivos `._*` do macOS quebravam o check `RECORD` do `uv` e o exFAT não suporta permissões POSIX (`chmod 0700`) do Postgres. | `.venv` isolada em APFS (`UV_PROJECT_ENVIRONMENT`), Python `3.12` fixado, volume nomeado Docker (`ext4`) e `._*` no `.gitignore`. |
| **Porta `5432` ocupada no host** | Outro serviço PostgreSQL já usava a `5432`. | Mapeamento em `127.0.0.1:5433:5432` (evitando conflito e restringindo acesso local). |
| **Limite de 1 GB RAM no Streamlit Cloud** | Não comporta `torch`/Cross-Encoder nem Ollama local. | `requirements.txt` enxuto, auto-detecção de provedores e `gemini-embedding-001` (`MRR 1.0000`). |

### Próximos passos
- **Busca híbrida no PostgreSQL:** combinar `pgvector` + Full-Text Search (`tsvector` em português) com *Reciprocal Rank Fusion (RRF)*.
- **API REST dedicada (FastAPI):** desacoplar o motor LangGraph em `POST /ask` com *rate limiting* e SSO corporativo (`AUTH_MODE=oidc`).
- **Ingestão automatizada:** reindexação contínua via webhook/CI sempre que arquivos da política forem atualizados.

<details>
<summary><strong>📁 Ver estrutura completa do repositório</strong></summary>

```text
.
├── .github/workflows/ci.yml                 # CI no GitHub Actions (py_compile + 13 testes unitários)
├── .streamlit/config.toml                   # Tema corporativo (paleta Air Compass UOL)
├── chunks/                                  # 15 arquivos .txt originais da política (inalterados)
├── docs/demo.gif                            # GIF de demonstração da plataforma
├── src/assistente_corporativo/
│   ├── __init__.py                          # CLI principal (pergunta única e chat interativo)
│   ├── config.py                            # Settings, normalização de DATABASE_URL e flags
│   ├── auth.py                              # Autenticação PBKDF2, RBAC, OIDC e CRUD `corp_users`
│   ├── observability.py                     # Callback Langfuse e telemetria local JSONL
│   ├── indexing.py                          # Leitura dos chunks, coleções isoladas, cache e carga pgvector
│   ├── retriever.py                         # Busca semântica Top-K configurável + logs
│   ├── reranker.py                          # Cross-Encoder multilíngue + filtro por threshold
│   ├── generator.py                         # Factory LLM (Ollama/Gemini/Claude), prompt e streaming
│   ├── state.py                             # GraphState compartilhado no LangGraph
│   ├── nodes.py                             # 7 nós do fluxo corretivo + schemas Pydantic
│   └── graph.py                             # StateGraph, rotas condicionais, ask() e Mermaid
├── tests/
│   ├── test_unit.py                         # 13 testes unitários offline
│   ├── eval_questions.py                    # Bateria das 9 perguntas oficiais
│   ├── compare_embeddings.py                # Comparativo de modelos de embedding (Adicional 5)
│   ├── eval_ragas.py                        # Avaliação RAGAS
│   └── results/                             # Evidências salvas (Markdown e JSON)
├── app.py                                   # Frontend Web Streamlit (Login + Chat + Admin)
├── main.py                                  # Ponto de entrada CLI
├── Dockerfile / .dockerignore               # Imagem de produção (Python 3.12-slim, usuário não-root)
├── docker-compose.yml                       # PostgreSQL 16 + pgvector local (127.0.0.1:5433)
├── requirements.txt                         # Dependências enxutas para deploy em nuvem
├── pyproject.toml / uv.lock                 # Dependências completas para desenvolvimento local
└── .env.example                             # Modelo de variáveis de ambiente (sem segredos)
```

</details>

---

## Autor

Desenvolvido por **Caio Serpa** · [LinkedIn](https://www.linkedin.com/in/caioeserpa/) · [Instagram](https://www.instagram.com/caionosdados/)
