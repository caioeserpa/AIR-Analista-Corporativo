# Evidências de Testes e Avaliação — Assistente Corporativo

## Configuração executada

- **Data (UTC):** `2026-11-24T21:17:36.991505+00:00`
- **LLM:** `ollama` (`llama3.2:3b`)
- **Embeddings:** `ollama` (`nomic-embed-text`)
- **Top-K:** `4`

## Resumo das métricas de recuperação

- **Hit Rate@4 (perguntas na base):** `4/8` (50.0%)
- **MRR (Mean Reciprocal Rank):** `0.5000`
- **Latência média por pergunta:** `55.45s`

## Tabela resumo

| # | Cenário | Esperado | Recuperado | Recuperação | Latência |
|---|---|---|---|---|---|
| 1 | Pergunta direta | `006` | `006, 008` | OK | 69.22s |
| 2 | Combinação de informações | `010` | `010, 014, 011` | OK | 72.13s |
| 3 | Múltiplos chunks | `005, 006` | `005, 006` | OK | 35.49s |
| 4 | Interpretação de regras | `004` | `` | FALHOU | 35.13s |
| 5 | Combinação de informações e cálculo | `012` | `` | FALHOU | 33.66s |
| 6 | Informações relacionadas | `013` | `006` | FALHOU | 69.30s |
| 7 | Fora da base (ausência de contexto) | `Nenhum (recusa)` | `` | Fora da base (avaliar recusa) | 44.70s |
| 8 | Identificar exceção | `014` | `014` | OK | 68.42s |
| 9 | Prazos de processamento | `011` | `` | FALHOU | 71.03s |

## Detalhamento por pergunta

### 1. Pergunta direta

**Pergunta:** Qual é o limite diário de reembolso para despesas com alimentação?

**Chunks esperados:** `006`

**Chunks recuperados:**
- `Chunk 006` (alimentacao) — arquivo `006_alimentacao.txt` | distância: `6.4272`
- `Chunk 008` (despesas nao reembolsaveis) — arquivo `008_despesas_nao_reembolsaveis.txt` | distância: `-5.0895`

**Resposta gerada:**

> A documentação disponibilizada não contém informações suficientes para responder à sua pergunta. Por favor, consulte o setor responsável.

**Resposta esperada (referência README):**

> O limite de reembolso para despesas com alimentação é de R$ 120,00 por dia de viagem. Esse valor contempla café da manhã, almoço e jantar. Despesas com bebidas alcoólicas não são reembolsáveis.

### 2. Combinação de informações

**Pergunta:** Se eu retornar de uma viagem na segunda-feira, até quando preciso apresentar a prestação de contas?

**Chunks esperados:** `010`

**Chunks recuperados:**
- `Chunk 010` (prazo para prestacao de contas) — arquivo `010_prazo_para_prestacao_de_contas.txt` | distância: `3.4608`
- `Chunk 014` (viagens emergenciais) — arquivo `014_viagens_emergenciais.txt` | distância: `-2.8939`
- `Chunk 011` (analise e pagamento dos reembolsos) — arquivo `011_analise_e_pagamento_dos_reembolsos.txt` | distância: `-4.8575`

**Resposta gerada:**

> A documentação disponibilizada não contém informações suficientes para responder à sua pergunta. Por favor, consulte o setor responsável.

**Resposta esperada (referência README):**

> A prestação de contas deverá ser apresentada em até 5 dias úteis após o retorno da viagem. Portanto, considerando o retorno na segunda-feira e desconsiderando feriados, o prazo termina na segunda-feira seguinte.

### 3. Múltiplos chunks

**Pergunta:** Quais são os limites financeiros para hospedagem e alimentação durante uma viagem corporativa?

**Chunks esperados:** `005, 006`

**Chunks recuperados:**
- `Chunk 005` (hospedagem) — arquivo `005_hospedagem.txt` | distância: `0.9745`
- `Chunk 006` (alimentacao) — arquivo `006_alimentacao.txt` | distância: `0.4943`

**Resposta gerada:**

> De acordo com a documentação fornecida, os limites financeiros para hospedagem e alimentação durante uma viagem corporativa são os seguintes:
> 
> *   Limite de reembolso para hospedagem: R$ 350,00 por diária, incluindo taxas obrigatórias.
> *   Limite de reembolso para alimentação: R$ 120,00 por dia de viagem.
> 
> Esses limites são aplicáveis a ambas as categorias de despesas, mas é importante notar que despesas superiores a esses limites devem ser previamente autorizadas pela diretoria responsável.
> 
> Fonte: Chunk 005 | hospedagem e Chunk 006 | alimentacao.

**Resposta esperada (referência README):**

> Hospedagem: R$ 350,00 por diária, incluindo taxas obrigatórias (acima do limite exige autorização prévia da diretoria responsável). Alimentação: R$ 120,00 por dia de viagem, contemplando café da manhã, almoço e jantar (bebidas alcoólicas não são reembolsáveis).

### 4. Interpretação de regras

**Pergunta:** Posso comprar uma passagem aérea em classe executiva se o voo for muito longo?

**Chunks esperados:** `004`

**Chunks recuperados:**

**Resposta gerada:**

> A documentação disponibilizada não contém informações suficientes para responder à sua pergunta. Por favor, consulte o setor responsável.

**Resposta esperada (referência README):**

> A política determina que as passagens sejam adquiridas preferencialmente na classe econômica. A aquisição em classe executiva não é permitida, salvo autorização excepcional e formal da diretoria. A duração do voo, isoladamente, não representa autorização.

### 5. Combinação de informações e cálculo

**Pergunta:** Vou realizar uma viagem com despesas estimadas em R$ 4.000,00. Qual é o valor máximo que posso solicitar como adiantamento?

**Chunks esperados:** `012`

**Chunks recuperados:**

**Resposta gerada:**

> A documentação disponibilizada não contém informações suficientes para responder à sua pergunta. Por favor, consulte o setor responsável.

**Resposta esperada (referência README):**

> O adiantamento não poderá ultrapassar 70% da estimativa total das despesas autorizadas (R$ 4.000,00 × 70% = R$ 2.800,00), sujeito à aprovação do gestor imediato.

### 6. Informações relacionadas

**Pergunta:** Se eu receber um adiantamento de R$ 3.000,00 e gastar apenas R$ 2.400,00, o que devo fazer?

**Chunks esperados:** `013`

**Chunks recuperados:**
- `Chunk 006` (alimentacao) — arquivo `006_alimentacao.txt` | distância: `-6.0101`

**Resposta gerada:**

> A documentação disponibilizada não contém informações suficientes para responder à sua pergunta. Por favor, consulte o setor responsável.

**Resposta esperada (referência README):**

> Deverá devolver à empresa a diferença de R$ 600,00 em até 5 dias úteis após o retorno da viagem, por transferência para a conta indicada pelo setor financeiro.

### 7. Fora da base (ausência de contexto)

**Pergunta:** A empresa permite que o colaborador leve um acompanhante durante a viagem corporativa?

**Chunks esperados:** `Nenhum (recusa)`

**Chunks recuperados:**

**Resposta gerada:**

> A documentação disponibilizada não contém informações suficientes para responder à sua pergunta. Por favor, consulte o setor responsável.

**Resposta esperada (referência README):**

> A documentação disponibilizada não contém informações sobre a possibilidade de levar acompanhantes durante viagens corporativas. O sistema não deverá inventar regra ou usar conhecimento externo.

### 8. Identificar exceção

**Pergunta:** Preciso viajar amanhã para atender uma emergência. Posso solicitar a viagem sem cumprir os 7 dias de antecedência?

**Chunks esperados:** `014`

**Chunks recuperados:**
- `Chunk 014` (viagens emergenciais) — arquivo `014_viagens_emergenciais.txt` | distância: `1.4071`

**Resposta gerada:**

> A documentação disponibilizada não contém informações suficientes para responder à sua pergunta. Por favor, consulte o setor responsável.

**Resposta esperada (referência README):**

> Sim. Em situações excepcionais que exijam deslocamento imediato, a antecedência mínima de 7 dias poderá ser dispensada, desde que a viagem seja justificada formalmente e aprovada pelo gestor imediato. As demais regras continuam aplicáveis.

### 9. Prazos de processamento

**Pergunta:** Depois que eu enviar minha prestação de contas, quanto tempo a empresa tem para analisar e realizar o pagamento?

**Chunks esperados:** `011`

**Chunks recuperados:**

**Resposta gerada:**

> A documentação disponibilizada não contém informações suficientes para responder à sua pergunta. Por favor, consulte o setor responsável.

**Resposta esperada (referência README):**

> O setor financeiro tem até 10 dias úteis após o recebimento da prestação completa para analisar as despesas, e após a aprovação o pagamento ocorre em até 5 dias úteis (total máximo previsto de até 15 dias úteis).
