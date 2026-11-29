# ✈️ Assistente Corporativo — Política de Viagens e Reembolsos (RAG + LangGraph)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/Orquestra%C3%A7%C3%A3o-LangGraph-1C3C3C)
![PostgreSQL](https://img.shields.io/badge/Vector%20DB-PostgreSQL%20%2B%20pgvector-4169E1?logo=postgresql&logoColor=white)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Deploy-Docker%20%26%20Cloud-2496ED?logo=docker&logoColor=white)

Assistente virtual desenvolvido em Python com arquitetura **Retrieval-Augmented Generation (RAG)**, orquestrado com **LangGraph** e persistência vetorial em **PostgreSQL + pgvector**, capaz de responder em linguagem natural às dúvidas de colaboradores sobre a política interna de viagens corporativas e reembolsos com base exclusivamente na documentação fornecida.

> **Nota:** A empresa e os 15 trechos de política em [`chunks/`](chunks/) são fictícios, elaborados para fins educacionais.  
> **Relatório executivo (visão de negócios):** veja [`README_NEGOCIOS.md`](README_NEGOCIOS.md).  
> **Documentação completa para apresentação técnica:** veja [`docs/APRESENTACAO.md`](docs/APRESENTACAO.md).  
> **Demo ao vivo (Streamlit Cloud):** adicione aqui o link do seu app publicado em `share.streamlit.io`.

---

## 1. Entendimento do Problema (Etapa 1)

### O que é RAG e como se aplica ao cenário
**Retrieval-Augmented Generation (RAG)** combina **busca semântica em uma base documental** com **geração de texto via LLM**. Em vez de depender do conhecimento genérico pré-treinado do modelo (que não conhece políticas internas da empresa e pode alucinar regras), o RAG recupera dinamicamente os trechos mais relevantes da política e os entrega como contexto fechado para o LLM responder.

### Papel de cada etapa do pipeline
1. **Indexação (`RF01`):** lê os 15 chunks originais (sem re-chunking), extrai metadados do nome dos arquivos (`chunk_id`, `title`, `source`), gera vetores numéricos (*embeddings*) e os armazena no PostgreSQL com `pgvector`.
2. **Recuperação (`RF02` / `RF04`):** converte a pergunta do colaborador em embedding com o **mesmo modelo** da indexação, executa busca vetorial por similaridade (`Top-K` configurável) e, opcionalmente, reordena os resultados com um **Cross-Encoder**.
3. **Geração (`RF05` / `RF06` / `RF07`):** envia apenas os trechos recuperados ao LLM sob um prompt restritivo (`temperature=0`), garantindo respostas claras, com citação de fontes e recusa explícita quando a informação não existir na base.

### Por que fundamentar exclusivamente nos documentos
Políticas de viagens e reembolsos envolvem **valores financeiros, limites diários, alçadas de aprovação e prazos legais/administrativos**. Qualquer extrapolação ou regra inventada pelo LLM gera risco de *compliance*, retrabalho no setor financeiro e expectativas incorretas para o colaborador.

### Limitações da solução baseada exclusivamente na documentação
- **Lacunas normativas:** assuntos não previstos nos 15 chunks (ex.: acompanhantes em viagem) resultam em recusa intencional, exigindo encaminhamento ao setor responsável.
- **Atualização da base:** alterações na política exigem atualização dos arquivos e nova execução da indexação.
- **Sensibilidade à qualidade do modelo:** modelos locais muito compactos (ex.: 3B parâmetros) podem apresentar falsos negativos em nós de auditoria/julgamento estruturado (`grade_documents` e `verify_answer`), como observado na análise de testes abaixo.

---

## 2. Arquitetura e Decisões Técnicas

### Stack escolhida e justificativas
- **Banco vetorial — PostgreSQL + `pgvector` (Docker):** solução robusta, amplamente utilizada em produção, que une SQL tradicional, metadados em `JSONB` e busca vetorial em um único serviço reprodutível via [`docker-compose.yml`](docker-compose.yml). As coleções são isoladas automaticamente por provedor e modelo (`<COLLECTION_NAME>__<provider>__<model>`), permitindo coexistência de vetores com dimensões distintas (ex.: 768 vs. 3072) sem reindexação ao alternar de provedor.
- **Multi-provedor (Factory Pattern) — Ollama (padrão) + Gemini e Claude:**
  - **Ollama** como padrão local (`llama3.2` + `nomic-embed-text`), sem custo de API e sem limites de cota.
  - **Google Gemini** (`gemini-3.8-flash` + `models/gemini-embedding-001`) e **Anthropic Claude** (`claude-sonnet-4-20250514`, pareado com embeddings Ollama ou Gemini) como alternativas configuráveis apenas pelo `.env`.
- **Reranking (`RF04`):** Cross-Encoder multilíngue `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (`sentence-transformers`), otimizado para português e execução local.
- **Orquestração — LangGraph (`RF03`):** separa o pipeline em nós testáveis com estado tipado (`GraphState`) e arestas condicionais para avaliação de relevância, reformulação de consulta e verificação de fundamentação.
- **Interfaces:** CLI interativo com streaming ([`main.py`](main.py)) e interface web em **Streamlit** ([`app.py`](app.py)) exibindo o progresso de cada nó do grafo em tempo real e as fontes utilizadas.

### Fluxo do grafo no LangGraph

```mermaid
flowchart TD
    startNode(["START"]) --> retrieve["retrieve - Busca Top-K no pgvector"]
    retrieve --> rerank["rerank - Cross-Encoder Top-N"]
    rerank --> grade["grade_documents - Avalia relevancia via Pydantic"]

    grade -->|"Chunks relevantes"| generate["generate - Gera resposta fundamentada"]
    grade -->|"Sem relevancia e retries disponiveis"| rewrite["rewrite_query - Reformula consulta"]
    grade -->|"Sem relevancia e limite atingido"| nocontext["no_context - Resposta padrao RF07"]

    rewrite --> retrieve
    generate --> verify["verify_answer - Audita fundamentacao"]

    verify -->|"Fundamentada ou limite de retries"| endNode(["END"])
    verify -->|"Nao fundamentada e retries disponiveis"| generate
    nocontext --> endNode
```

**Compartilhamento de dados (`GraphState`):** todos os nós leem e atualizam um `TypedDict` centralizado em [`src/assistente_corporativo/state.py`](src/assistente_corporativo/state.py), carregando `question`, `current_query`, `rewritten_queries`, `rewrite_count`, `retrieved_docs`, `reranked_docs`, `relevant_docs`, `context`, `answer`, `sources`, `is_grounded`, `verification_feedback` e `generation_retries`.

---

## 3. Estrutura do Projeto

```text
assistente-corporativo/
├── chunks/                                  # 15 arquivos .txt originais da política (inalterados)
├── src/assistente_corporativo/
│   ├── __init__.py                          # CLI principal (pergunta única e chat interativo)
│   ├── config.py                            # Carregamento/validação do .env e flags de recursos
│   ├── indexing.py                          # Leitura dos chunks, metadados, coleções isoladas e carga no pgvector
│   ├── retriever.py                         # Busca semântica Top-K configurável + logging
│   ├── reranker.py                          # Reranking local com Cross-Encoder (Adicional 1)
│   ├── generator.py                         # Factory LLM (Ollama/Gemini/Claude), prompt fundamentado e streaming
│   ├── state.py                             # Definição do GraphState compartilhado no LangGraph
│   ├── nodes.py                             # Nós: retrieve, rerank, grade_documents, rewrite_query, generate, verify_answer, no_context
│   └── graph.py                             # Compilação do StateGraph, arestas condicionais e diagrama Mermaid
├── tests/
│   ├── eval_questions.py                    # Bateria automatizada das 9 perguntas oficiais do desafio
│   ├── compare_embeddings.py                # Comparativo entre modelos de embedding (Adicional 5)
│   └── results/                             # Evidências geradas (eval_report.md, eval_results.json, embedding_comparison.*)
├── app.py                                   # Frontend web em Streamlit
├── main.py                                  # Ponto de entrada CLI
├── docker-compose.yml                       # PostgreSQL 16 + extensão pgvector
├── .env.example                             # Modelo de variáveis de ambiente
├── pyproject.toml                           # Dependências gerenciadas com uv
└── README.md
```

---

## 4. Requisitos Atendidos

| ID | Requisito | Status |
|---|---|---|
| `RF01` | Indexação dos chunks + metadados em banco vetorial (`pgvector`) | ✅ |
| `RF02` | Busca semântica com `Top-K` configurável e registro de chunks | ✅ |
| `RF03` | Fluxo RAG organizado em grafo com LangGraph | ✅ |
| `RF04` | Reranking com Cross-Encoder (`sentence-transformers`) | ✅ |
| `RF05` | Geração de respostas via LLM com contexto recuperado | ✅ |
| `RF06` | Fundamentação estrita nos documentos com citação de fontes | ✅ |
| `RF07` | Recusa segura quando a informação não consta na base | ✅ |
| Adicional 1–5 | Reranking, `grade_documents`, `rewrite_query`, `verify_answer` e comparativo de embeddings | ✅ |

---

## 5. Instalação e Execução

### Pré-requisitos
- Python **3.12** e [`uv`](https://docs.astral.sh/uv/)
- Docker (para subir o PostgreSQL com `pgvector`)
- [Ollama](https://ollama.com/) rodando localmente (ou chave de API Gemini/Claude no `.env`)

### Passo a passo

1. **Instalar dependências:**
   ```bash
   uv sync
   ```

2. **Configurar variáveis de ambiente:**
   ```bash
   cp .env.example .env
   ```
   Ajuste o `.env` conforme o provedor desejado (por padrão usa `LLM_PROVIDER=ollama` e `EMBEDDING_PROVIDER=ollama`).

3. **Baixar os modelos no Ollama (se usar o padrão local):**
   ```bash
   ollama pull llama3.2
   ollama pull nomic-embed-text
   ```

4. **Subir o PostgreSQL com `pgvector`:**
   ```bash
   docker compose up -d
   docker exec -it assistente-pgvector psql -U postgres -d assistente_db -c "CREATE EXTENSION IF NOT EXISTS vector;"
   ```

5. **Indexar os 15 chunks:**
   ```bash
   uv run python -m assistente_corporativo.indexing
   ```

6. **Executar o assistente:**
   - **Frontend Web (Streamlit):**
     ```bash
     uv run streamlit run app.py
     ```
   - **CLI (chat interativo ou pergunta única):**
     ```bash
     uv run python main.py
     uv run python main.py "Qual é o limite diário de reembolso para despesas com alimentação?" --top-k 4 --debug
     ```

7. **Executar os testes e o comparativo de embeddings:**
   ```bash
   uv run python tests/eval_questions.py
   uv run python tests/compare_embeddings.py
   ```

---

## 6. Evidências de Testes e Análise Crítica

As evidências completas estão versionadas em [`tests/results/`](tests/results/):
- **Avaliação das 9 perguntas oficiais:** [`tests/results/eval_report.md`](tests/results/eval_report.md) ([JSON](tests/results/eval_results.json))
- **Comparação de modelos de embedding (Adicional 5):** [`tests/results/embedding_comparison.md`](tests/results/embedding_comparison.md) ([JSON](tests/results/embedding_comparison.json))

### Comparativo de modelos de embedding (`Top-K = 4`, sem rerank)

| Provedor | Modelo de Embedding | Hit Rate@4 | MRR | Latência média de busca | Tempo de indexação |
|---|---|---:|---:|---:|---:|
| `ollama` | `nomic-embed-text` | `8/8` (100,0%) | `0.7917` | `142,4 ms` | `1,14s` |
| `gemini` | `models/gemini-embedding-001` | `8/8` (100,0%) | `1.0000` | `953,5 ms` | `2,98s` |

- Ambos os modelos alcançaram **100% de Hit Rate@4** nas 8 perguntas cobertas pela política (incluindo a Pergunta 3 de múltiplos chunks `005` e `006`).
- O `gemini-embedding-001` atingiu **MRR perfeito (`1.0000`)**, colocando o chunk esperado sempre na 1ª posição, enquanto o `nomic-embed-text` local foi **~6,7× mais rápido** na busca (`142,4 ms` vs. `953,5 ms`) e sem custo de API.

### Achados da avaliação ponta a ponta e oportunidades de melhoria
Na execução do pipeline completo com todos os nós opcionais ativos (`ENABLE_RERANK=true`, `ENABLE_GRADING=true`, `ENABLE_VERIFICATION=true`) usando o modelo local compacto `llama3.2:3b`:
- A **Pergunta 3** (múltiplos chunks `005` e `006`) foi respondida corretamente com citação das fontes, e a **Pergunta 7** (fora da base — acompanhante) foi recusada adequadamente (`RF07`), sem alucinação.
- Entretanto, observou-se uma limitação importante: o `llama3.2:3b`, por ser um modelo pequeno (3B parâmetros), foi excessivamente conservador ao atuar como **juiz estruturado** em `grade_documents` e `verify_answer`, descartando chunks corretos (como `004`, `011`, `012`, `013`) ou reprovando respostas válidas até acionar o fallback `no_context`, além de elevar a latência média (`55,45s`) devido às múltiplas chamadas locais por pergunta.
- **Oportunidades de melhoria identificadas:**
  1. Utilizar um modelo mais capaz (ex.: `gemini-3.8-flash`, `claude-sonnet-4-20250514` ou um modelo local de 7B/8B+ como `qwen2.5:7b`) para os nós de julgamento (`grade_documents` e `verify_answer`).
  2. Em hardware limitado com modelos de 3B, desativar `ENABLE_GRADING=false` e `ENABLE_VERIFICATION=false` no `.env` para aproveitar o **Hit Rate@4 de 100%** da recuperação com menor latência.
  3. Calibrar um limiar numérico no score do Cross-Encoder para pré-filtrar chunks antes de acionar o LLM juiz.
