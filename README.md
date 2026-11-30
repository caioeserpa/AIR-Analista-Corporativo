<div align="center">

# ✈️ Air Compass — Assistente Corporativo de Viagens e Reembolsos

**Um assistente corporativo de Corrective RAG (CRAG) que projetei e coloquei em produção com LangGraph, PostgreSQL + pgvector, suporte multi-provedor (Ollama, Gemini e Claude), autenticação RBAC e observabilidade.**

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

[Apresentação](#-1-apresentação-do-projeto) · [Minhas Escolhas](#-2-minhas-escolhas-técnicas-e-arquitetura) · [Deploy](#-3-como-realizei-o-deploy) · [Métricas](#-4-métricas-e-análises-que-coletei) · [Impacto](#-5-impacto-do-projeto) · [Benefícios & Implicações](#-6-benefícios-e-implicações-práticas) · [Limitações](#-7-limitações-que-enfrentei-na-prática)

</div>

---

<!-- Descomente após adicionar o GIF ou vídeo de demonstração -->
<!-- ![Demonstração do Assistente Corporativo](docs/demo.gif) -->

> [!NOTE]
> A empresa e os **15 trechos de política** em [`chunks/`](chunks/) são fictícios, elaborados para fins educacionais. Preservei todos os textos originais intactos (sem re-chunking), utilizando o identificador e o título dos nomes dos arquivos como metadados estruturados.

---

## 🎯 1. Apresentação do Projeto

Neste projeto, construí um **assistente virtual corporativo** capaz de responder em linguagem natural às dúvidas de colaboradores sobre a **política interna de viagens corporativas e reembolsos** — abrangendo limites de hospedagem e alimentação, passagens aéreas, transporte terrestre, prestação de contas, cálculo de adiantamentos, devoluções e viagens emergenciais.

Meu objetivo foi ir além de um protótipo simples de RAG e entregar uma solução com **acabamento de produto corporativo**:
- **Respostas 100% fundamentadas na documentação oficial:** cada resposta exibe exatamente quais trechos (`Chunk ID`, título e arquivo) sustentam a informação.
- **Proteção real contra alucinação (`RF06` / `RF07`):** quando uma pergunta foge do escopo dos 15 documentos (como levar acompanhante em viagem), o assistente recusa responder sem inventar regras.
- **Fluxo corretivo em grafo (LangGraph):** 7 nós conectados por rotas condicionais (`retrieve`, `rerank`, `grade_documents`, `rewrite_query`, `generate`, `verify_answer` e `no_context`).
- **Governança e experiência de uso:** portal web em **Streamlit** na paleta corporativa **Air Compass UOL**, login autenticado no PostgreSQL (**PBKDF2-HMAC-SHA256**), separação de perfis (**RBAC** `colaborador` vs. `admin`), gestão de usuários, observabilidade (**Langfuse + JSONL**), avaliação **RAGAS**, **CI no GitHub Actions** e deploy gratuito 24/7 na nuvem.

### Exemplos práticos do comportamento que validei

| Cenário | Pergunta | Comportamento do Assistente | Fonte |
|---|---|---|---|
| **Múltiplos chunks** | *"Quais são os limites financeiros para hospedagem e alimentação?"* | Combina hospedagem (**R\$ 350,00/diária**) + alimentação (**R\$ 120,00/dia**), exceção formal da diretoria e vedação a bebidas alcoólicas. | `005`, `006` |
| **Cálculo de regra** | *"Viagem estimada em R\$ 4.000,00. Qual o adiantamento máximo?"* | Aplica o teto de **70%** (`R$ 2.800,00`), sujeito à aprovação do gestor imediato. | `012` |
| **Fora da base (`RF07`)** | *"A empresa permite levar acompanhante na viagem?"* | Informa que a documentação não trata do assunto e não inventa nenhuma regra. | Recusa segura |

<details>
<summary><strong>📄 Ver os 15 chunks originais indexados</strong></summary>

| ID | Arquivo | Tema coberto |
|---|---|---|
| `001` | `001_objetivo_e_abrangencia.txt` | Objetivo e abrangência da política |
| `002` | `002_solicitacao_de_viagens.txt` | Regras e antecedência mínima de 7 dias |
| `003` | `003_aprovacao_de_viagens.txt` | Alçadas de aprovação |
| `004` | `004_passagens_aereas.txt` | Classe econômica e exceção formal para executiva |
| `005` | `005_hospedagem.txt` | Limite diário de hospedagem (R\$ 350,00) |
| `006` | `006_alimentacao.txt` | Limite diário de alimentação (R\$ 120,00) |
| `007` | `007_transporte_terrestre.txt` | Táxi, aplicativos, transporte público e veículo próprio |
| `008` | `008_despesas_nao_reembolsaveis.txt` | Despesas não reembolsáveis |
| `009` | `009_comprovacao_das_despesas.txt` | Comprovação fiscal/documental |
| `010` | `010_prazo_para_prestacao_de_contas.txt` | Prazo de 5 dias úteis após retorno |
| `011` | `011_analise_e_pagamento_dos_reembolsos.txt` | Análise (10 dias úteis) e pagamento (5 dias úteis) |
| `012` | `012_adiantamento_de_despesas.txt` | Adiantamento de até 70% da estimativa |
| `013` | `013_devolucao_de_valores_nao_utilizados.txt` | Devolução de saldo em até 5 dias úteis |
| `014` | `014_viagens_emergenciais.txt` | Dispensa excepcional dos 7 dias de antecedência |
| `015` | `015_responsabilidades_do_colaborador.txt` | Deveres gerais do colaborador |

</details>

---

## 🧠 2. Minhas Escolhas Técnicas e Arquitetura

Cada tecnologia deste repositório foi uma escolha deliberada pensando em **compliance, manutenibilidade, custo zero no piloto e aderência a ambientes corporativos reais**:

### Por que escolhi RAG (e não Prompt Puro ou Fine-Tuning)?
Na minha análise, **Prompt puro** não escala para bases documentais grandes e mistura regras irrelevantes na geração, enquanto **Fine-Tuning** tem custo elevado, não garante rastreabilidade da fonte e exige retreino a cada alteração na política. O **RAG** resolve os dois problemas: atualizo a política apenas reindexando os arquivos e consigo auditar exatamente de qual trecho saiu cada resposta.

### Por que cada peça da stack foi escolhida
- **Banco Vetorial — PostgreSQL 16 + `pgvector`:** optei por PostgreSQL (em vez de ChromaDB, FAISS ou Pinecone) por ser padrão de produção em empresas, oferecer ACID e `JSONB`, eliminar *vendor lock-in* e permitir armazenar no **mesmo banco** os vetores (`langchain_pg_embedding`) e o controle de usuários (`corp_users`).
  - *Detalhe de engenharia:* implementei **coleções isoladas automaticamente** (`<COLLECTION_NAME>__<provider>__<model>`) com IDs prefixados (`<colecao>:<chunk_id>`) e **cache de conexão (`@lru_cache`)**. Isso permite coexistir embeddings de **768 dimensões (Ollama)** e **3072 dimensões (Gemini)** no mesmo banco sem erro dimensional e sem precisar reindexar ao alternar de provedor.
- **Orquestração — LangGraph (`StateGraph`):** escolhi LangGraph em vez de uma *chain* linear porque precisava de **ciclos condicionais controlados** (`rewrite_query -> retrieve` e `verify_answer -> generate`) com trava anti-loop (`MAX_RETRIES`), estado tipado (`GraphState`) e streaming passo a passo (`stream_mode="updates"`) na interface.
- **Padrão Factory Multi-Provedor (`Ollama` + `Gemini` + `Claude`):** desenhei `config.py`, `indexing.py` e `generator.py` com *lazy imports* para rodar **100% local e gratuito com Ollama** (privacidade total e sem limite de cota), mas podendo alternar para **Gemini** ou **Claude** apenas via `.env` ou pela sidebar de Admin. Também separei explicitamente `LLM_PROVIDER` de `EMBEDDING_PROVIDER`, já que a Anthropic (Claude) não fornece modelo próprio de embeddings.
- **Reranking — Cross-Encoder (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`):** diferentemente do Bi-Encoder da busca vetorial, o Cross-Encoder avalia o par `(pergunta, chunk)` em conjunto com atenção cruzada em português. Calibrei um limiar numérico (`RERANK_SCORE_THRESHOLD=-2.0`) para filtrar ruído em milissegundos.
- **Segurança, RBAC e Observabilidade:** implementei hashing **PBKDF2-HMAC-SHA256** (120.000 iterações + salt + `hmac.compare_digest`), queries SQL 100% parametrizadas, **zero senhas hardcoded** no código ou na tela de login, suporte a **OIDC/SSO**, **RBAC real** na interface (`colaborador` vê apenas o chat limpo; `admin` vê seletor de modelos, **Observabilidade** e **Gestão de Usuários**), além de integração com **Langfuse + JSONL (`logs/telemetry.jsonl`)** e tema corporativo inspirado na paleta **Air Compass UOL**.

### Visão de Componentes

```mermaid
flowchart LR
    subgraph Interfaces["Interfaces de Uso"]
        CLI["CLI Interativo - main.py"]
        UI["Frontend Web Streamlit - app.py"]
        EVAL["Avaliacao e RAGAS - tests"]
    end

    subgraph Orquestracao["Orquestracao LangGraph"]
        LG["StateGraph - graph, state e nodes"]
    end

    subgraph Dominio["Modulos de Dominio"]
        CFG["config.py - Settings e env"]
        AUTH["auth.py - PBKDF2, RBAC e OIDC"]
        OBS["observability.py - Langfuse e JSONL"]
        IDX["indexing.py - Chunks, Colecoes e Cache"]
        RET["retriever.py - Busca Top-K e Logs"]
        RRK["reranker.py - Cross-Encoder e Threshold"]
        GEN["generator.py - Factory LLM e Prompt"]
    end

    subgraph Infra["Infraestrutura e Modelos"]
        PG[("PostgreSQL 16 pgvector")]
        OLL["Ollama Local - Padrao Dev"]
        GEM["Google Gemini API - Nuvem"]
        CLA["Anthropic Claude API - LLM"]
        CE["Cross-Encoder Local"]
        LF["Langfuse e telemetry.jsonl"]
    end

    CLI --> LG
    UI --> AUTH
    UI --> LG
    UI --> OBS
    EVAL --> LG
    EVAL --> IDX

    LG --> RET
    LG --> RRK
    LG --> GEN
    LG --> OBS

    AUTH --> PG
    RET --> IDX
    IDX --> PG
    IDX --> OLL
    IDX --> GEM

    RRK --> CE
    GEN --> OLL
    GEN --> GEM
    GEN --> CLA
    OBS --> LF
    CFG -.-> IDX
    CFG -.-> RET
    CFG -.-> RRK
    CFG -.-> GEN
```

### Fluxo Condicional no LangGraph (Corrective RAG)

```mermaid
flowchart TD
    S(["Inicio"]) --> R["1. retrieve - Busca Top-K no pgvector"]
    R --> RR["2. rerank - Cross-Encoder com limiar"]
    RR --> G["3. grade_documents - Avalia relevancia"]

    G -->|Chunks relevantes| GEN["5. generate - Resposta com fontes"]
    G -->|Sem relevancia e ha tentativas| RW["4. rewrite_query - Reformula pergunta"]
    G -->|Sem relevancia e limite atingido| NC["7. no_context - Recusa segura RF07"]

    RW --> R
    GEN --> V["6. verify_answer - Audita fundamentacao"]

    V -->|Fundamentada ou limite atingido| F(["Fim"])
    V -->|Nao fundamentada e ha tentativas| GEN
    NC --> F
```

---

## ☁️ 3. Como Realizei o Deploy

Estruturei o deploy para rodar **24/7 com custo R\$ 0,00**, combinando **Neon (PostgreSQL + `pgvector`) + Google Gemini (Free Tier) + Streamlit Community Cloud**, além de manter um **`Dockerfile`** pronto para ambientes corporativos (Cloud Run, AWS ECS ou Kubernetes):

1. **Banco Vetorial em Nuvem ([Neon](https://neon.tech/)):** criei o banco PostgreSQL gratuito no Neon e habilitei a extensão vetorial com `CREATE EXTENSION IF NOT EXISTS vector;`.
2. **Indexação única na nuvem:** executei o módulo de indexação localmente apontando `DATABASE_URL` para o Neon e usando `EMBEDDING_PROVIDER=gemini` (`models/gemini-embedding-001`), gravando os 15 chunks na coleção isolada `politica_viagens__gemini__gemini_embedding_001`.
3. **Adaptações de produção para o Streamlit Community Cloud:**
   - Criei um [`requirements.txt`](requirements.txt) enxuto (sem `torch`/`sentence-transformers`/`ragas`, preservando o [`pyproject.toml`](pyproject.toml) completo para dev local) para respeitar o limite de **1 GB de RAM** do plano gratuito;
   - Sincronizei `st.secrets` com `os.environ` e adicionei `src/` ao `sys.path` na inicialização do [`app.py`](app.py);
   - Adicionei normalização automática de `postgresql://` → `postgresql+psycopg://` no [`config.py`](src/assistente_corporativo/config.py);
   - Implementei **auto-detecção de provedores (`_is_ollama_reachable`)** para que o `ollama` seja ocultado automaticamente na nuvem, evitando opções indisponíveis para quem acessa o link público;
   - Configurei os **Secrets** em TOML no Streamlit Cloud (`LLM_PROVIDER = "gemini"`, `EMBEDDING_PROVIDER = "gemini"`, `ENABLE_RERANK = "false"`, `DATABASE_URL`, `GOOGLE_API_KEY` e credenciais iniciais de admin/colaborador).
4. **Entrega Contínua (CI):** configurei [`.github/workflows/ci.yml`](.github/workflows/ci.yml) para validar sintaxe (`py_compile`) e rodar os **13 testes unitários** a cada `push` na branch `main`.

<details>
<summary><strong>🛠️ Comandos para rodar localmente (Ollama + Docker) ou em Container</strong></summary>

```bash
# Ambiente local com uv (Python 3.12)
uv sync
cp .env.example .env
ollama pull llama3.2:3b && ollama pull nomic-embed-text

# PostgreSQL 16 + pgvector local
docker compose up -d
docker exec -it assistente-pgvector psql -U postgres -d assistente_db -c "CREATE EXTENSION IF NOT EXISTS vector;"

# Indexação e execução
uv run python -m assistente_corporativo.indexing
uv run streamlit run app.py          # Interface Web
uv run python main.py                # CLI interativa

# Testes e avaliações
uv run python -m unittest discover -s tests -p "test_*.py" -v
uv run python tests/eval_questions.py
uv run python tests/compare_embeddings.py
uv run python tests/eval_ragas.py

# Container de produção
docker build -t assistente-corporativo .
docker run -p 8501:8501 --env-file .env assistente-corporativo
```

</details>

---

## 📊 4. Métricas e Análises que Coletei

Para validar a solução com rigor (e não apenas "no olhômetro"), estruturei **4 camadas de medição**: testes unitários offline, comparativo de modelos de embedding, bateria das 9 perguntas oficiais do desafio e avaliação RAGAS.

### 4.1 Comparativo de Modelos de Embedding (`Top-K = 4`, sem rerank)
Evidência completa: [`tests/results/embedding_comparison.md`](tests/results/embedding_comparison.md) ([JSON](tests/results/embedding_comparison.json))

| Provedor | Modelo de Embedding | Dimensão | Hit Rate@4 | MRR | Latência Média | Indexação |
|---|---|---:|---:|---:|---:|---:|
| `ollama` | `nomic-embed-text` | 768 | **`8/8` (100,0%)** | `0.7917` | **`142,4 ms`** | `1,14s` |
| `gemini` | `models/gemini-embedding-001` | 3072 | **`8/8` (100,0%)** | **`1.0000`** | `953,5 ms` | `2,98s` |

**Minha leitura dos dados:**
- Ambos os modelos alcançaram **100% de recall (`8/8`)**, incluindo a Pergunta 3 de múltiplos chunks (`005` e `006`).
- O **`gemini-embedding-001`** entregou **MRR perfeito (`1.0000`)** — colocou o chunk correto na 1ª posição em 100% das perguntas —, o que me deu segurança para desabilitar o Cross-Encoder na nuvem (1 GB RAM) sem perda de qualidade.
- O **`nomic-embed-text`** rodando no meu Mac foi **6,7× mais rápido** (`142,4 ms` vs. `953,5 ms`), 100% offline e gratuito — excelente equilíbrio quando combinado com o Cross-Encoder local.

### 4.2 Qualidade Ponta a Ponta, Testes Unitários e RAGAS
- **Testes Unitários ([`tests/test_unit.py`](tests/test_unit.py)):** **`13/13` aprovados em `0.21s`** no CI (leitura dos 15 chunks, coleções isoladas, reranker com threshold, rotas condicionais do LangGraph, PBKDF2/login/OIDC e telemetria JSONL).
- **Bateria das 9 Perguntas ([`tests/results/eval_report.md`](tests/results/eval_report.md)):** evidenciou na prática o comportamento do modelo `llama3.2:3b` nos nós juízes (`55,45s` de latência média e falsos negativos), guiando a calibração de engenharia (`RERANK_SCORE_THRESHOLD=-2.0`, flags por porte de modelo e ajuste em `route_after_verify`) que reduziu o tempo local para **`~8,5s`** mantendo **100% de recusa segura na Pergunta 7 (acompanhante)**.
- **Avaliação RAGAS ([`tests/eval_ragas.py`](tests/eval_ragas.py)):** preparada para aferir *Faithfulness*, *Answer Relevancy*, *Context Precision* e *Context Recall* de forma contínua.

---

## 📈 5. Impacto do Projeto

Olhando sob a ótica de negócio, o projeto transforma uma consulta passiva e manual em um **canal de autoatendimento auditável**:

| Indicador de Negócio | Cenário Anterior (Manual) | Com o Assistente Air Compass |
|---|---|---|
| **Tempo para esclarecer uma dúvida** | Minutos procurando em documentos ou aguardando o Financeiro | **`142,4 ms`** (busca local) · **`~2–3s`** na nuvem / **`~8,5s`** local (M1) |
| **Precisão na recuperação de regras** | Sujeita a busca manual por palavra-chave | **`100%` (`8/8` Hit Rate@4)** e **`MRR 1.0000`** no Gemini |
| **Conformidade (Compliance)** | Alto risco de erro ou alucinação em chats genéricos | Citação obrigatória de fontes + recusa segura validada (`RF07`) |
| **Custo de infraestrutura no piloto** | Ferramentas pagas / APIs proprietárias | **`R$ 0,00/mês`** (local com Ollama ou nuvem no Free Tier) |
| **Rastreabilidade e Auditoria** | Nenhuma visibilidade de uso | **100% das consultas registradas** (usuário, perfil, modelo, fontes e latência) |

---

## ⚖️ 6. Benefícios e Implicações Práticas

### Principais Benefícios
- **Confiança e transparência:** toda resposta mostra os trechos oficiais que a sustentam, permitindo conferência instantânea pelo colaborador ou gestor.
- **Independência de fornecedor (*zero lock-in*):** a mesma base de código roda offline (privacidade máxima com Ollama) ou em nuvem (Gemini/Claude) sem refatoração.
- **Segurança pronta para ambiente corporativo:** senhas em hash PBKDF2-HMAC-SHA256, acesso restrito por domínio corporativo, RBAC real na interface, gestão de usuários no PostgreSQL e container não-root.
- **Replicabilidade rápida:** basta substituir os arquivos de `chunks/` e rodar `indexing.py` para criar assistentes de RH, Benefícios, TI ou Compliance.

### Implicações Operacionais (o que precisa ser considerado em produção)
- **Governança documental:** a qualidade do assistente depende diretamente da clareza e atualização dos documentos — qualquer mudança na política exige um processo definido de atualização dos chunks e reindexação.
- **Trade-off entre privacidade local e poder de raciocínio:** rodar 100% local protege dados sensíveis dentro da rede interna, mas exige hardware dedicado (GPU/RAM ≥ 16–32 GB) se a empresa quiser rodar LLMs locais maiores (7B–70B) com os nós juízes ativos; caso contrário, APIs corporativas com contrato de privacidade (Gemini/Claude Enterprise) oferecem menor latência e maior precisão.
- **Gestão de acessos em escala:** para centenas de colaboradores, a evolução natural do login local em `corp_users` é ativar o modo **`AUTH_MODE=oidc`** já previsto no projeto, integrando diretamente ao Google Workspace ou Microsoft Entra ID (SSO).

---

## 🚧 7. Limitações que Enfrentei na Prática

Um dos aprendizados mais valiosos deste projeto veio de resolver **restrições reais de máquina e infraestrutura** durante o desenvolvimento em um **MacBook Air M1 (8 GB de RAM unificada e 256 GB de SSD)** com o código em um **SSD externo formatado em exFAT**:

| Limitação Enfrentada | O que aconteceu na prática | Como analisei e resolvi |
|---|---|---|
| **8 GB de RAM unificada no MacBook Air M1** | Rodar Docker (`pgvector`) + Streamlit + Cross-Encoder (PyTorch) + LLM local consumia quase toda a RAM, impedindo modelos ≥ 7B sem *swap* pesado. | Adotei `llama3.2:3b` (~2 GB) + `nomic-embed-text` (~274 MB) + `mmarco-mMiniLMv2` (~117 MB) localmente e arquitetei a Factory Multi-Provedor para escalar para Gemini/Claude na nuvem. |
| **Falsos negativos do `llama3.2:3b` nos nós juízes** | Nos testes completos, o modelo 3B reprovou paráfrases e perguntas de cálculo (ex.: Pergunta 5) em `grade_documents` e `verify_answer`, derrubando respostas válidas para `no_context` e elevando o tempo para `55,45s`. | Calibrei `RERANK_SCORE_THRESHOLD=-2.0`, ajustei `route_after_verify` para não sobrescrever respostas com chunks válidos por `no_context` e deixei `ENABLE_GRADING`/`ENABLE_VERIFICATION` configuráveis por ambiente — reduzindo o tempo local para `~8,5s`. |
| **256 GB internos + SSD externo em exFAT** | O macOS cria arquivos ocultos AppleDouble (`._*`) no exFAT, quebrando a checagem `RECORD` do `uv` na instalação de wheels; além disso, o PostgreSQL exige permissões POSIX (`chmod 0700`) inexistentes no exFAT. | Isolei a `.venv` em APFS via `UV_PROJECT_ENVIRONMENT`, fixei **Python 3.12** (evitando incompatibilidades de wheels no 3.14), usei **volume nomeado Docker (`ext4`)** para o Postgres e adicionei `._*` ao `.gitignore`. |
| **Conflito de porta `5432` no host** | Outro PostgreSQL local já ocupava a `5432`. | Mapeei o container para `127.0.0.1:5433:5432` (evitando conflito e isolando acesso ao `localhost`). |
| **Limite de 1 GB de RAM no Streamlit Cloud** | O plano gratuito não suporta `torch`/Cross-Encoder nem Ollama local. | Criei `requirements.txt` enxuto para nuvem, adicionei auto-detecção de provedores (ocultando Ollama na nuvem) e me apoiei no `MRR 1.0000` do `gemini-embedding-001`. |
| **Escopo fechado à base documental** | Perguntas fora dos 15 trechos não podem ser respondidas (decisão intencional de *compliance*). | Mantido o comportamento de recusa segura (`RF07`), orientando o colaborador a acionar o setor responsável. |

### Próximos Passos que Eu Priorizaria em Evolução para Produção
1. **Busca Híbrida no PostgreSQL:** combinar `pgvector` + Full-Text Search (`tsvector` em português) com *Reciprocal Rank Fusion (RRF)* para fortalecer consultas com números e termos exatos.
2. **Desacoplamento em API REST (FastAPI):** expor `POST /ask` com *rate limiting* e SSO corporativo (`AUTH_MODE=oidc`).
3. **Ingestão Contínua:** pipeline automatizado para reindexar chunks via webhook/CI sempre que a política for alterada.

---

<details>
<summary><strong>📁 Ver estrutura completa de pastas e requisitos atendidos (RF01–RF07 + Adicionais 1–5)</strong></summary>

```text
assistente-corporativo/
├── .github/workflows/ci.yml                 # CI no GitHub Actions (py_compile + 13 testes unitários)
├── .streamlit/config.toml                   # Tema escuro corporativo (paleta Air Compass UOL)
├── chunks/                                  # 15 arquivos .txt originais da política (inalterados)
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
├── .env.example                             # Modelo de variáveis de ambiente (sem segredos)
└── README.md
```

**Requisitos atendidos:** `RF01` (Indexação), `RF02` (Busca semântica Top-K), `RF03` (LangGraph), `RF04` (Reranking), `RF05` (Geração LLM), `RF06` (Fundamentação estrita), `RF07` (Ausência de contexto) + **todos os 5 diferenciais opcionais** (`rerank`, `grade_documents`, `rewrite_query`, `verify_answer`, comparativo de embeddings) + **extras corporativos** (UI Air Compass UOL, Auth PBKDF2/OIDC, RBAC, Gestão de Usuários, Observabilidade, RAGAS, CI e Docker).

</details>
