# T09 — Pruning proativo de regras no UnimNeuron Safe

**Data Stream Mining (M5) · Grupo 09** · Beatriz Partidário, João Silva, Ricardo Rafael

Este README explica o projeto e como reproduzi-lo. As regras completas do protocolo estão no [PROTOCOL.md](PROTOCOL.md), que prevalece em caso de diferença; o histórico das decisões (o quê, quando, porquê e com que evidência) está no [DECISIONS_LOG.md](DECISIONS_LOG.md).

---

## 1. Visão geral

O UnimNeuron Safe é um sistema neuro-fuzzy evolutivo para classificação em data streams: cria regras à medida que chegam dados novos, mas quase nunca as remove (o merge não fundiu nenhuma regra nas nossas corridas). Depois de um concept drift, as regras do conceito antigo ficam no modelo e continuam a pesar nas previsões.

Neste projeto acrescentámos ao modelo três mecanismos de **pruning proativo** — remover regras que deixaram de ser usadas — e comparámo-los com o modelo original em três streams com tipos de drift diferentes, com um protocolo pré-registado (grelhas congeladas a 29/11/2026, antes de qualquer accuracy das variantes).

## 2. Pergunta de investigação e objetivos

> Qual dos três sinais de pruning proativo — inatividade fixa (S1), inatividade adaptativa (S2) ou uso médio EMA (S3) — oferece o melhor compromisso entre compacidade do rule base e accuracy, face ao UnimNeuron Safe sem pruning (B0), em streams com tipos de drift diferentes?

Objetivos:
- implementar S1, S2 e S3 sem alterar o modelo base, para que a única diferença seja o pruning;
- verificar se o pruning reduz o nº de regras sem perder mais de 1 p.p. de accuracy face ao B0 (não-inferioridade);
- perceber em que tipo de drift cada sinal funciona melhor, incluindo um stream onde o pruning não deve ajudar (controlo negativo).

## 3. Baseline e métodos propostos

**B0 — baseline.** `EvolvingNeuroFuzzyUnimSafe` (`ENF_UnimNeuron_Safe.py`), código do professor, **sem alterações**. Nas experiências usa-se `B0Counted`: o mesmo modelo com contadores de regras criadas e de remoções por capacidade (previsões e nº de regras idênticos ao original, testado).

**Variantes** (`t09/prunning.py`) — subclasses do B0 que só acrescentam monitorização e pruning. O uso das regras é medido sobre x_t antes de aprender y_t, por isso o pruning nunca usa a label.

| Variante | Uma regra é removida quando… | Hiperparâmetros |
|---|---|---|
| S1 — inatividade fixa | está há mais de H observações sem uma ativação relevante | H |
| S2 — inatividade adaptativa | está inativa há mais de max(H₀, k · Δ_r), com Δ_r o intervalo médio entre as suas ativações (só H₀ se tiver < 6 ativações) | k, H₀ |
| S3 — uso EMA | o seu uso médio (EMA de a_r / Σa) cai abaixo de θ · média(EMA) e tem idade ≥ G | memória m (α = 1/m, G = m), θ |

Ativação relevante (S1, S2): a_r ≥ 0,90 · a_max, a_max ≥ 0,30 e d_r ≤ 3σ_r — os limites que o Safe usa para atualizar consequentes.

**Salvaguardas**, iguais nas três variantes: nunca remover a última regra, nem a última regra de cada classe dominante. `max_rules` = 1000 em todos os modelos; uma corrida com remoções por capacidade seria inválida (não aconteceu).

## 4. Desenho experimental

**Streams** (`t09/streams.py`):

| Stream | Tipo de drift | N |
|---|---|---|
| A–B–A (nosso) | recorrente abrupto: P(x) e P(y\|x) mudam a n/3 e voltam a 2n/3 | 5 000 |
| `slide` (nosso) | gradual: o conceito desliza de A para B no 2.º terço | 20 000 |
| ConceptDrift_Agrawal | controlo negativo: só P(y\|x) muda (função 0 → 4 a n/2) | 20 000 |

RandomRBFDrift e Elec2 foram **excluídos** pela regra de elegibilidade definida antes das corridas: o B0 não ficou ≥ 5 p.p. acima da classe maioritária (RBF: −0,9 a +1,1 p.p.; Elec2: +2,3 p.p.). Se o B0 não aprende, o pruning não pode mudar a accuracy. O Agrawal passou essa regra, mas foi **excluído do artigo depois dos resultados**, porque o B0 também não aprende com x nele (secção 6); os seus resultados ficam no repositório.

**Avaliação.** Prequential (test-then-train), ordem cronológica, warm-up de 200 observações, min-max para [0, 1]. Todos os modelos veem exatamente o mesmo stream (comparação emparelhada).

**Pipeline:**

```
1. Medidas do B0 → grelhas (9 configurações por variante e stream, só com informação do B0)
2. Verificação estrutural das grelhas (sem accuracy)
3. Tuning nas seeds de desenvolvimento (A–B–A e slide: 100–119; Agrawal: 100–109) — 1 400 corridas
4. Escolha: a configuração mais compacta entre as não-inferiores ao B0
5. Avaliação final nas seeds 1–10, usadas uma única vez — 120 corridas
6. Análise estatística e verificações de robustez
```

**Não-inferioridade.** d_i = accuracy(variante) − accuracy(B0) por seed; a variante é não-inferior se o limite inferior do IC 95 % da diferença média (LI) for ≥ −1 p.p.

**Melhor variante.** Entre as não-inferiores, a com menos regras em média. Uma variante com **churn** (mais de metade das regras removidas são recriadas no mesmo segmento do stream) não conta como compacta.

**Testes estatísticos**, por stream: Friedman + Nemenyi; Wilcoxon de cada variante contra o B0 com correção de Holm (α = 0,05).

## 5. Resultados principais

Avaliação final, seeds 1–10 (média das 10 seeds; detalhe em [`results/analysis/report.md`](results/analysis/report.md)):

| Stream | Accuracy (%) B0 / S1 / S2 / S3 | Regras / B0 — S1 / S2 / S3 | Melhor variante |
|---|---|---|---|
| A–B–A | 69,1 / 74,6 / 74,8 / 70,4 | 0,48 / 0,45 / 0,48 | **S2** |
| `slide` | 75,1 / 81,8 / 82,5 / 80,1 | 0,57 / 0,61 / 0,62 | **S1** |
| Agrawal | 73,0 / 73,0 / 73,0 / 73,0 | 0,79 / 0,63 / 0,59 | nenhuma válida (todas com churn)¹ |

¹ Verificação depois dos resultados: no Agrawal o B0 não usa x (a mesma accuracy que prever a classe mais frequente nas últimas 100 labels), por isso esta comparação de accuracy não distingue métodos. O Agrawal foi excluído da comparação no artigo; a linha fica aqui por transparência. Ver secção 6.

![Accuracy em janela nos três streams](results/figures/fig1_curves.png)

- No A–B–A e no `slide`, S1 e S2 reduzem o rule base para cerca de metade e **aumentam** a accuracy em 5,5–7,4 p.p. face ao B0 (Wilcoxon com Holm, p ≤ 0,012); entre si não se distinguem (Nemenyi).
- O S3 é não-inferior no `slide`, mas não no A–B–A (LI = −1,14 p.p.).
- No Agrawal 90–96 % das regras removidas voltam a ser criadas: o pruning não traz compacidade real. A accuracy é igual à do B0, mas isso não é evidência sobre o pruning: nenhum modelo usa x neste stream (secção 6).
- A melhor variante não muda com margem de 0,5 ou 2 p.p., com warm-up de 100 ou 400, nem deixando uma seed de fora. **Muda com N = 15 000 no A–B–A** (passa a ser o S3).

Configurações escolhidas no tuning: [`results/chosen.json`](results/chosen.json). Notebooks: [`results.ipynb`](notebooks/results.ipynb) (tabelas), [`robustness.ipynb`](notebooks/robustness.ipynb) (verificações), [`figures.ipynb`](notebooks/figures.ipynb) (figuras em `results/figures/`).

## 6. Discussão e limitações

**Porque é que o pruning melhora a accuracy.** Depois do drift, o B0 continua a dar peso a regras do conceito antigo: na fase B do A–B–A, ≈ 39 % do peso da previsão do B0 vem de regras do conceito A, contra ≈ 4 % no S1. Remover essas regras melhora a previsão no conceito novo. No regresso do conceito A o B0 recupera mais depressa, porque ainda tem as regras antigas.

**A escolha entre sinais é frágil.** S1 e S2 têm resultados muito parecidos e a "melhor" decide-se por diferenças pequenas de compressão; com fases mais longas (N = 15 000) a ordem muda. A vantagem do pruning sobre o B0 é robusta; a escolha da melhor variante não.

**O S3 é o sinal mais frágil.** No UnimNeuron, uma regra abandonada continua a ter ≈ 0,6 × o uso médio, por isso a separação entre regras vivas e abandonadas é estreita. No tuning do A–B–A, todas as configurações do S3 ficam abaixo das do S1/S2 em qualquer nível de compressão.

**O Agrawal não funciona como controlo negativo** (verificação feita depois dos resultados, 03/12). O B0 tem 73,0 % de accuracy, a mesma de um classificador que ignora x e prevê a classe mais frequente nas últimas 100 labels (diferença +0,01 ± 0,03 p.p.); no A–B–A e no `slide` o B0 fica ≈ 20 p.p. acima dessa referência. A classe maioritária troca no drift (≈ 65 % de classe 0 antes, ≈ 80 % de classe 1 depois), e o B0 passou a regra de elegibilidade (+16 p.p. sobre a classe maioritária do stream inteiro) por acompanhar essa troca, não por aprender com as features. As variantes dão as mesmas previsões que o B0 em 99,9 % das observações. Por isso a igualdade de accuracy não mostra que o pruning é inofensivo quando só P(y|x) muda; esse caso fica por testar. O que o Agrawal mostra é estrutural: com P(x) estável, o pruning remove regras que o modelo volta logo a criar. Por isso o grupo excluiu o Agrawal da comparação no artigo (decisão de 03/12, depois dos resultados, declarada como tal); os resultados ficam no repositório por transparência (DECISIONS_LOG.md, 03/12).

**Limitações** (lista completa no PROTOCOL.md, secção 12):
- sem dados reais: o Elec2 e o RBF foram excluídos porque o B0 não aprende neles;
- a regra de elegibilidade compara o B0 com a classe maioritária do stream inteiro, uma referência fraca quando a proporção das classes muda com o drift: no Agrawal o B0 também não aprende com x, e o caso "só P(y|x) muda" ficou sem um controlo negativo válido;
- o `slide` foi construído pelo grupo e tem 2 features;
- com 10 seeds, a decisão de não-inferioridade a 1 p.p. tem pouca potência;
- a métrica de recuperação após drift (voltar a 95 % da accuracy anterior) revelou-se pouco informativa; a reação ao drift é descrita pelas curvas;
- as variantes calculam as ativações duas vezes por observação (≈ +47 % de custo por regra face ao B0);
- a contagem de recriações guarda um histórico que cresce com as remoções; é só diagnóstico e não entra em nenhuma decisão. O tempo é medido com ela desligada (`--no-track-recreation`), e assim a memória das variantes é limitada (estado fixo por regra, nº de regras ≤ `max_rules`). O "tamanho do modelo" mede compacidade estrutural, não RAM;
- a normalização min-max usa o stream inteiro (leakage leve, igual para todos); no Agrawal difere no máximo 0,0006 de usar os limites conhecidos do gerador;
- não há testes automáticos. As verificações foram feitas à mão: `B0Counted` igual ao original; S2 com k = 0 igual a S1; S1 com H enorme igual a B0; o modelo nunca fica sem regras; salvaguarda de classe; contadores do CSV iguais aos do `.json`; erro com hiperparâmetros desconhecidos.

## 7. Estrutura do repositório

```
UnimNeuron-EvolvingNF/
├── ENF_UnimNeuron_Safe.py      # B0 — código do professor, não alterado
├── baseline_original/          # restante código e resultados originais do professor
├── t09/
│   ├── prunning.py             # B0Counted, S1Fixed, S2Adaptive, S3EMA
│   ├── streams.py              # geradores de streams (registo STREAMS)
│   ├── run_experiment.py       # uma corrida prequential → CSV + .json
│   ├── run_batch.py            # corridas em paralelo
│   ├── pilot.py                # estudo piloto
│   ├── screening/rbf_screen.py # triagem do RBF
│   ├── grids.py                # passo 1: medidas do B0 e grelhas
│   ├── check_grids.py          # passo 2: verificação estrutural
│   ├── tune.py                 # passo 3: tuning
│   ├── choose.py               # passo 4: escolha das configurações
│   ├── evaluate.py             # passo 5: avaliação final
│   ├── analysis.py             # passo 6: métricas, testes e relatório
│   └── obsolete/               # ficheiros antigos, só histórico
├── notebooks/                  # results, robustness, figures
├── results/
│   ├── grids/grids.json        # grelhas congeladas
│   ├── check_grids/            # verificação estrutural
│   ├── tuning/summary.csv      # resumo do tuning
│   ├── chosen.json             # configurações escolhidas
│   ├── analysis/               # report.md, summary.csv, stats.json
│   └── figures/                # figuras (PNG e PDF)
├── PROTOCOL.md                 # protocolo em vigor
├── DECISIONS_LOG.md            # histórico das decisões
└── pyproject.toml, uv.lock     # ambiente (uv)
```

## 8. Instalação e reprodução

Requer [uv](https://docs.astral.sh/uv/). Os comandos correm **a partir da raiz do repositório** e como módulo (`python -m`); correr os ficheiros diretamente dá `ModuleNotFoundError: No module named 't09'`.

```bash
uv sync                                                      # instalar o ambiente

# uma corrida
uv run python -m t09.run_experiment --stream aba --variant S2 --seed 1 --n 5000 --warmup 200 --param H=30 --param k=6

# pipeline completo
uv run python -m t09.grids run --streams aba slide agrawal   # 1. medidas do B0
uv run python -m t09.grids build                             #    -> results/grids/grids.json
uv run python -m t09.check_grids --stream aba                # 2. verificação (repetir para slide e agrawal)
uv run python -m t09.tune                                    # 3. tuning (--dry-run conta as corridas)
uv run python -m t09.choose                                  # 4. -> results/chosen.json
uv run python -m t09.evaluate                                # 5. -> results/eval/
uv run python -m t09.evaluate --timing                       #    tempos sem contabilidade -> results/timing/
uv run python -m t09.analysis                                # 6. -> results/analysis/
```

Os resultados por corrida (`results/eval/`, `results/timing/`, corridas do tuning, piloto) **não estão no git** por serem grandes; geram-se com os comandos acima. No git ficam os ficheiros que documentam o protocolo congelado e a análise. Depois do passo 6, os notebooks reproduzem as tabelas e as figuras.

Para medir tempos sem a contabilidade de recriações (mesmas previsões; métricas de recriação ficam `None`): numa corrida, `--no-track-recreation --out results/timing`; para a avaliação toda, `t09.evaluate --timing`. Se `results/timing/` existir, o `t09.analysis` tira de lá o tempo por observação e confirma que as previsões são iguais às de `results/eval/`.

Cada corrida grava um CSV (uma linha por observação: `t, y_true, y_pred, n_rules, pruned_now, created_now, recreated_now, capacity_deletions, time_s`) e um `.json` com a configuração, os parâmetros efetivos, o resumo, o commit do git e as versões.

## 9. Autores e contribuições

| Pessoa | Responsável por |
|---|---|
| João Silva — Modelos | código das variantes e runner; grelhas |
| Ricardo Rafael — Dados e protocolo | streams e `PROTOCOL.md` |
| Beatriz Partidário — Avaliação | métricas, checkpoints e estatística |

Baseline (UnimNeuron Safe): Dr. Paulo Vitor Campos Souza.

## 10. Referências

- P. Angelov e X. Zhou, "On line learning fuzzy rule-based system structure from data streams", FUZZ-IEEE, 2008.
- J. Gama, I. Žliobaitė, A. Bifet, M. Pechenizkiy e A. Bouchachia, "A survey on concept drift adaptation", ACM Computing Surveys 46(4), 2014.
