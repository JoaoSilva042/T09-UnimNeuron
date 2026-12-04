# PROTOCOL.md — Protocolo experimental (T09, Grupo 09)

Este ficheiro descreve o protocolo **em vigor**. O histórico das decisões (o que mudou, quando, porquê e com que evidência) está em [`DECISIONS_LOG.md`](DECISIONS_LOG.md). Uma explicação em linguagem simples está no documento "Protocolo T09 explicado do início ao fim".

Estado: grelhas congeladas a 29/11/2026, antes de qualquer resultado de accuracy das variantes. Qualquer alteração a partir daqui é registada no log.

---

## 1. Objetivo

**Pergunta de investigação.** Qual dos três sinais de pruning proativo — inatividade fixa (S1), inatividade adaptativa (S2) ou uso médio EMA (S3) — oferece o melhor compromisso entre compacidade do rule base e accuracy, face ao UnimNeuron Safe sem pruning (B0), em streams com tipos de drift diferentes?

**Conclusão pretendida.** Se uma variante for a melhor (secção 8.2) em todos os streams, poderá afirmar-se: *nos streams avaliados, que cobrem drift recorrente abrupto, drift gradual, drift apenas em P(y|x), a variante X obteve o melhor compromisso*. A generalização limita-se aos tipos de drift e geradores testados; o estudo não inclui dados reais (secção 3).

## 2. Princípio de comparação justa

Nenhuma escolha do protocolo pode inclinar a comparação a favor de um modelo. As decisões estão em três níveis:

| Nível | O que inclui | Como se decide |
|---|---|---|
| 1. Fixo em toda a experiência | modelo base, `max_rules`, salvaguardas, warm-up, seeds, avaliação, métricas, critério de escolha, definição de "melhor" | antes de qualquer corrida; igual para todos os modelos e streams |
| 2. Fixo por stream | comprimento, medidas de escala (s, Δ_med, uso das regras vivas), elegibilidade do stream | só com o **B0** (sem pruning); igual para todos nesse stream |
| 3. Por modelo e por stream | hiperparâmetros | o mesmo orçamento (9 configurações), as mesmas seeds e o mesmo critério para todos |

Favorecimento **legítimo**: uma propriedade do stream favorece um método (é o que se mede). Favorecimento **ilegítimo**: uma escolha do protocolo inclina a comparação (é o que se evita). Nenhuma decisão é tomada a olhar para a accuracy das variantes.

## 3. Streams

Código: `t09/streams.py`. Cada loader recebe `(n, seed)` e devolve `(X, y, info)` em ordem cronológica, com X normalizado e `info["drift_points"]` com as mudanças conhecidas.

| Stream | Papel | Configuração | N |
|---|---|---|---|
| `aba` (A–B–A) | drift recorrente abrupto | A: x ~ U[0; 0,6]², y = 1[x₀ > 0,3]; B: x ~ U[0,4; 1]², y = 1[x₁ > 0,7]; mudanças a n/3 (A→B) e 2n/3 (B→A) | 5 000 |
| `slide` | drift gradual em P(x) e P(y\|x) | 1.º terço: conceito A; 2.º terço: o quadrado (lado 0,6) desliza de [0; 0,6]² para [0,4; 1]² e a fronteira, que passa no seu centro, roda de "x₀ decide" para "x₁ decide"; 3.º terço: conceito B; drift_points = [n/3, 2n/3] | 20 000 |
| `agrawal` | controlo negativo (só P(y\|x) muda) | River `ConceptDriftStream`: `Agrawal(classification_function=0)` → `Agrawal(classification_function=4)`, mesma seed, drift em n/2, largura 1 000 | 20 000 |

Justificações:
- O pruning por atividade só pode ajudar quando P(x) muda. O A–B–A e o `slide` mudam P(x) (abrupto com regresso; gradual sem regresso); o Agrawal não muda P(x) e serve de controlo negativo.
- **N.** A–B–A: cada fase (≈ 1 667) é muito maior do que o warm-up e a recuperação; N = 15 000 não reduziu a variância no piloto. `slide` e Agrawal: 20 000 dá segmentos longos para medir recuperação.
- **Agrawal.** Funções 0 → 4 explícitas: o script do baseline usava a função 0 nos dois lados (sem drift real). Com o mesmo x, ≈ 47 % das labels diferem entre as funções. Drift a meio para ter o mesmo número de observações antes e depois.
- **Elegibilidade.** Um stream só entra se a accuracy do B0 (depois do warm-up, média das seeds de desenvolvimento) ficar ≥ 5 p.p. acima de um classificador que prevê a classe maioritária. Se o B0 não aprende, nenhum pruning muda a accuracy e o stream não distingue métodos. Dois streams previstos falharam esta regra e foram **excluídos** (resultado reportado; detalhe no log):
    - **RandomRBFDrift:** o B0 ficou entre −0,9 e +1,1 p.p. da classe maioritária em todas as configurações testadas.
    - **Elec2** (completo, sem `date`): B0 59,9 % contra 57,6 % da classe maioritária (+2,3 p.p.). Coincide com o benchmark do professor (Safe 59,1 % nas primeiras 10 000 obs., com `date`; a variante UnimNeuron PA chega a 79,7 %).
    - Hipótese comum: com muitas features, a contribuição h_j = w_j·a_j + (1 − w_j)·0,5 das features fracas fica perto de 0,5 e a ativação de regras próximas e afastadas torna-se parecida; a previsão (média dos histogramas de classes pesada pela ativação) aproxima-se da proporção global das classes.
- Elegibilidade confirmada no passo 1 (todas as seeds de desenvolvimento): A–B–A 69,1 % contra 50,6 %; `slide` 72,7 % contra 50,3 %; Agrawal 72,8 % contra ≈ 56 %.
- **Verificação depois dos resultados (03/12): a referência da elegibilidade é fraca quando a proporção das classes muda com o drift.** No Agrawal a classe maioritária troca no drift (≈ 65 % de classe 0 com a função 0; ≈ 80 % de classe 1 com a função 4), por isso a classe maioritária do stream inteiro só acerta ≈ 57 %. Nas seeds de avaliação, o B0 tem a mesma accuracy que um classificador que não usa x e prevê a classe mais frequente nas últimas 100 labels (73,0 % contra 73,0 %; diferença +0,01 ± 0,03 p.p.), prevê a mesma classe em ≥ 98,5 % das observações de cada metade (todas as seeds), e as variantes dão as mesmas previsões do que o B0 em 99,92–99,96 % das observações. Ou seja, no Agrawal o B0 também não aprende com x: passou a regra por acompanhar a proporção recente das classes. No A–B–A e no `slide` o B0 fica +19,5 e +25,4 p.p. acima desta referência. A regra pré-registada não é reescrita a posteriori; o Agrawal **foi excluído da comparação no artigo** (decisão do grupo, 03/12, depois dos resultados, declarada como tal), porque a sua comparação de accuracy não distingue métodos (como no RBF) e não serve de controlo negativo (limitação 10). Os seus resultados ficam no repositório, por transparência. Cálculo em `t09/analysis.py` (`recent_majority_acc`, secção "Verificação depois dos resultados" de `results/analysis/report.md`). Num estudo futuro, a referência da elegibilidade deve ser a classe maioritária recente (janela de 100 labels), além da global.
- Versão da River: 0.27.0.

## 4. Avaliação e pré-processamento

| Decisão | Valor | Justificação |
|---|---|---|
| Avaliação | prequential (test-then-train): prever x_t, depois aprender (x_t, y_t) | cada observação é avaliada antes de ser usada para aprender (Gama et al., 2014) |
| Ordem | cronológica, nunca baralhada; o mesmo stream (mesma seed) para todos os modelos | comparação emparelhada |
| Warm-up | 200 observações, em todos os streams e modelos; o modelo aprende e poda normalmente durante o warm-up | a maior instabilidade inicial observada no piloto foi de 116 obs. (A–B–A); 200 cobre-a com margem e fica antes de qualquer drift |
| Normalização | min-max para [0, 1] por feature, sobre as N observações carregadas; denominador 0 → 1. A–B–A e `slide` já são gerados em [0, 1] e não são normalizados | igual ao baseline; usa informação futura (leakage leve, igual para todos). No Agrawal difere no máximo 0,0006 de normalizar com os limites conhecidos do gerador (DECISIONS_LOG, 02/12) |
| Labels | inteiros 0..C−1 pela ordem de primeira aparição | igual ao baseline |
| Features categóricas do Agrawal | `elevel`, `car`, `zipcode` tratadas como numéricas | o modelo só aceita numéricas; igual ao baseline |

## 5. Modelo base, variantes e salvaguardas

| Decisão | Valor |
|---|---|
| B0 | `EvolvingNeuroFuzzyUnimSafe` do professor, sem alterações; nas corridas usa-se `B0Counted` (mesmo modelo + contadores; previsões e nº de regras idênticos ao original, testado) |
| Variantes | subclasses do B0 que só acrescentam monitorização e pruning (`t09/prunning.py`) |
| `max_rules` | 1000 em todos os streams e modelos (o B0 nunca passou de 188 no piloto); uma corrida com `capacity_deletions > 0` é inválida. Se o B0 passar de 1000 num stream, o limite sobe nesse stream para todos |
| Medição do uso | sobre x_t, antes de aprender y_t; o pruning nunca usa y_t |
| Inspeção | o critério de pruning é verificado a cada observação, nas três variantes |
| Salvaguarda 1 | nunca remover a última regra |
| Salvaguarda 2 | nunca remover a última regra cuja classe dominante é c (contador de bloqueios) |
| Regra mantida por uma salvaguarda | a "menos má" segundo o sinal da própria variante (S1/S2: menor inatividade; S3: maior EMA) |
| Implementação | salvaguardas num único `_prune` comum às três variantes |
| Validação de parâmetros | um hiperparâmetro com nome desconhecido dá erro (o modelo base ignorava-os em silêncio) |

**Sinais de pruning:**

| Variante | Uma regra r é candidata a remoção quando… | Hiperparâmetros |
|---|---|---|
| S1 | inatividade_r > H | H |
| S2 | inatividade_r > max(H₀, k · Δ_r), com Δ_r = intervalo médio entre ativações de r; se r tem menos de `n_min` = 6 ativações, a tolerância é só H₀ | k, H₀ (passado ao código como `H`) |
| S3 | ema_r < θ · média(ema) e idade_r ≥ G, com ema_r = (1 − α)·ema_r + α·u_r, u_r = a_r / Σa | α, θ, G |

Definições comuns:
- **Ativação relevante (S1, S2):** a_r ≥ 0,90 · a_max, a_max ≥ 0,30 e d_r ≤ 3σ_r. 0,30 e 3σ são os limites que o Safe usa para atualizar consequentes. Inatividade = observações desde a última ativação relevante.
- **Estado inicial do EMA (S3):** a média dos EMA das regras existentes.

## 6. Seeds

| Conjunto | Seeds | Uso |
|---|---|---|
| Desenvolvimento | A–B–A e `slide`: 100–119 (20); Agrawal: 100–109 (10) | medidas do B0 (passo 1) e tuning |
| Avaliação | 1–10 (10) | resultados finais; usadas uma única vez |

- Conjuntos disjuntos: a configuração é escolhida sem ver os dados dos resultados reportados.
- **20 seeds de desenvolvimento no A–B–A e no `slide`.** Com 10 seeds e dp ≈ 1,6 p.p. (piloto do A–B–A), LI ≈ d̄ − 1,15 p.p.: uma configuração igual ao B0 seria rejeitada pela margem de 1 p.p. Com 20, LI ≈ d̄ − 0,75 p.p.
- **10 no Agrawal:** o dp da diferença é ≈ 0,01 p.p.
- Em cada stream reporta-se a menor diferença detetável com as seeds de avaliação (potência 80 %, α = 0,05).

## 7. Grelhas de hiperparâmetros

As grelhas estão escritas à mão em `t09/grids.py`, por stream e por variante, nos parâmetros próprios de cada variante. Foram escolhidas **só com informação do B0** e **antes de qualquer accuracy das variantes**. Cada variante tem **9 configurações por stream**. Os valores efetivos (com os θ medidos) ficam congelados em `results/grids/grids.json`.

**Medidas do B0** (monitorização sombra, nada é removido; seeds de desenvolvimento; depois do warm-up):
- s = percentil 99 dos intervalos entre ativações relevantes das regras vivas;
- Δ_med = mediana dos intervalos médios das regras com ≥ 6 ativações;
- uso relativo das regras vivas = ema / média(ema) das regras com inatividade ≤ s (média sobre as α da monitorização sombra); p1, p2, p5 = percentis 1, 2 e 5.

Valores medidos com 4 seeds (recalculados com todas no passo 1): A–B–A s = 32, Δ_med = 6,7, θ (p1/p2/p5) = 0,72/0,76/0,84; `slide` s = 40, Δ_med = 7,9, θ = 0,65/0,70/0,78; Agrawal s = 15, Δ_med = 2,8, θ = 0,85/0,87/0,90.

| Stream | S1: H | S2: k × H₀ | S3: memória m × θ (α = 1/m, G = m) |
|---|---|---|---|
| A–B–A | 50, 75, 100, 150, 200, 300, 400, 600, 800 | {6, 8, 10} × {20, 30, 40} | {50, 100, 200} × {p1, p2, p5} |
| `slide` | 60, 100, 150, 250, 400, 600, 1000, 1600, 3000 | {6, 8, 10} × {20, 30, 45} | {60, 120, 250} × {p1, p2, p5} |
| Agrawal | 25, 40, 60, 100, 150, 250, 400, 600, 1000 | {6, 8, 10} × {10, 13, 16} | {30, 60, 120} × {p1, p2, p5} |

Justificações:
- **S1, H:** o mínimo fica perto de 1,5–2·s, abaixo do qual se removem regras vivas por rotina. O máximo fica perto de meio segmento estável (A–B–A e `slide`: N/3; Agrawal: N/2), para que mesmo a configuração mais tolerante remova uma regra obsoleta dentro da fase. Valores intermédios em escala aproximadamente geométrica.
- **S2, k:** os intervalos de uma regra viva são aproximadamente exponenciais (s/Δ_med ≈ 4,8–5,4 ≈ ln 100), logo P(ausência > k·Δ) ≈ e^(−k). Com ≈ 240 intervalos por fase do A–B–A, a probabilidade de uma regra viva ser removida por engano na fase é ≈ 45 % (k = 6), 8 % (k = 8) e 1 % (k = 10). É o mesmo k em todos os streams.
- **S2, H₀:** fica na parte de cima de [≈ s/2, 6·Δ_med]. Acima de 6·Δ_med o termo adaptativo deixa de contar e o S2 comporta-se como o S1. Muito abaixo de s, as regras novas (cuja tolerância é só H₀) são removidas e recriadas em massa.
- **S3, θ:** remove-se quando o uso cai abaixo do que uma regra viva atinge só 1 %, 2 % ou 5 % das vezes. É medido no B0 porque no UnimNeuron o uso de uma regra abandonada estabiliza em ≈ 0,6 × a média e não desce até 0 (cada feature contribui (1 − w)·0,5 para a ativação).
- **S3, memória:** uma regra abandonada cruza θ ao fim de ≈ 0,5·m a 1,2·m observações. Com m entre ≈ s e ≈ 6·s, a gama fica na ordem de grandeza da do S1. G = m: uma regra nova só pode ser removida depois de o seu EMA "aquecer".
- **Extremos:** não há alargamento da grelha. Uma escolha num extremo é reportada como resultado.

**Verificação estrutural** (`t09/check_grids.py`; feita antes do tuning, sem calcular accuracy; 4 seeds para o B0 e 2 para as variantes). Critérios:
1. todas as configurações removem regras;
2. no S1, um H maior não dá menos regras (tolerância de 2 %);
3. no S1, a compressão no maior H é < 0,95 e difere ≥ 0,10 da do menor H;
4. reportam-se a compressão, as remoções e as recriações de todas as configurações.

Os critérios 1 a 3 aplicam-se ao A–B–A e ao `slide`; no Agrawal (controlo negativo) só se reporta. Resultado: o A–B–A e o `slide` passaram; o Agrawal falhou, como esperado (≈ 95 % das regras removidas são recriadas). Outputs em `results/check_grids/final_*.txt`.

**Elec2.** Excluído (secção 3); não há regra de transferência.

## 8. Escolha da configuração e definição de "melhor"

### 8.1 Escolha da configuração (por variante e por stream, seeds de desenvolvimento)

1. d_i = accuracy(c, seed i) − accuracy(B0, seed i), em p.p.
2. LI = d̄ − t₀,₉₇₅;ₙ₋₁ · dp(d) / √n (limite inferior do IC 95 % da diferença média).
3. c é **elegível** se LI ≥ −1 p.p. (não-inferioridade).
4. Entre as elegíveis, escolhe-se a com menos regras em média; em empate, a de maior accuracy. Configurações com **taxa de recriação precoce > 0,5** (secção 9) só são escolhidas se não houver outra elegível.
5. Se nenhuma for elegível, escolhe-se a de maior LI.

A margem é unilateral: só limita a perda. Entre elegíveis ganha a mais compacta. O IC torna a escolha conservadora face ao ruído entre seeds; uma variante mais instável é aceite com mais dificuldade, o que se considera legítimo.

### 8.2 Definição de "melhor" (por stream, seeds de avaliação)

1. São não-inferiores ao B0 as variantes com LI ≥ −1 p.p.
2. Entre elas, a melhor é a de maior compressão (menos regras em média). Uma variante com taxa de recriação precoce > 0,5 é reportada, mas a sua compressão é descrita como instabilidade estrutural (churn) e não como compacidade; a melhor escolhe-se entre as restantes não-inferiores.
3. Se nenhuma for não-inferior, a melhor é a de maior LI.

## 9. Métricas

Todas são calculadas depois do warm-up, salvo indicação em contrário.

| Métrica | Definição |
|---|---|
| Accuracy prequential (principal) | % de previsões certas |
| Macro-F1 | média do F1 por classe |
| Accuracy em janela | janela de 500 observações, registada a cada 100 |
| Nº de regras | média, máximo, final e curva |
| Compression ratio | regras médias da variante / regras médias do B0 |
| Remoções | nº de regras removidas pelo pruning |
| Regras recriadas | regra nova cujo centro fica a menos de σ (Chebyshev, σ da removida) de uma regra removida em qualquer momento anterior; cada removida conta uma vez |
| Recriação precoce | recriação em que a regra foi removida e recriada no mesmo segmento do stream (entre mudanças conhecidas: A–B–A, as 3 fases; `slide`, os 3 terços; Agrawal, antes e depois do drift). Taxa = recriações precoces / remoções. |
| Recuperação após drift | accuracy em janela antes do drift, mínimo depois, e observações até voltar a 95 % do valor anterior (A–B–A e Agrawal: desde o drift; `slide`: desde o fim do drift, com referência ao 1.º terço) |
| Tempo | total e por observação; corridas com a mesma carga para todos os modelos e ordem aleatorizada. Medido com a contabilidade de recriações desligada (`--no-track-recreation`), que não altera nenhuma decisão do modelo; as restantes métricas vêm das corridas com contabilidade |
| Tamanho do modelo | parâmetros por regra × nº de regras + estado de monitorização (S1: 2, S2: 4, S3: 2 valores por regra; inclui `born_t`). Mede compacidade estrutural, não RAM; não inclui a contabilidade de recriações |

## 10. Análise estatística

Só nos streams sintéticos, **cada stream em separado**, com cada seed de avaliação como bloco emparelhado:
- **Friedman** entre B0, S1, S2 e S3 (accuracy e nº médio de regras); se for significativo, **Nemenyi** para os pares;
- **Wilcoxon signed-rank** de cada variante contra o B0, com **Holm** sobre as 3 comparações de cada métrica em cada stream, α = 0,05;
- tabela por stream com média ± desvio padrão.

O LI responde a "quanto se perde, no máximo?" (não-inferioridade); o Wilcoxon responde a "há diferença?". Usam-se os dois. Um teste não significativo não prova igualdade: reporta-se a menor diferença detetável.

**Agrawal:** antes de interpretar a compressão, verifica-se a recriação. Desde 03/12 (depois dos resultados), antes de interpretar a accuracy verifica-se também se o B0 ganha à classe maioritária recente (secção 3): não ganha, por isso a igualdade de accuracy não é evidência sobre o pruning.

## 11. Robustez

A conclusão principal só se mantém se a ordem das variantes não mudar; se mudar, reporta-se.

| Verificação | Novas corridas? |
|---|---|
| Margem de 0,5 e 2 p.p. na definição de "melhor" | não |
| Warm-up de 100 e 400 | não |
| Outro N no A–B–A | sim |
| A vencedora ganha só na configuração escolhida ou em boa parte da grelha (resultados do tuning) | não |

## 12. Limitações a declarar

1. Com 10 seeds de avaliação e dp ≈ 1,6 p.p. (A–B–A), a decisão de não-inferioridade a 1 p.p. é pouco potente (por isso a verificação com 2 p.p.).
2. As grelhas foram escolhidas à mão, só com informação do B0 e antes de qualquer accuracy: não se pode provar que nenhuma grelha favorece uma variante, só que nenhuma escolha usou resultados das variantes.
3. O `slide` foi construído pelo grupo e tem 2 features: a conclusão sobre drift gradual limita-se a este gerador.
4. No S3 a separação entre o uso de regras vivas e abandonadas é estreita (θ = 0,72 contra mediana 0,62 no A–B–A): pode remover regras vivas, e ≈ metade das abandonadas nunca desce abaixo de θ.
5. No S2 o mesmo H₀ protege as regras novas e define o mínimo de todas: baixo dá recriação em massa, alto torna o S2 parecido com o S1.
6. Normalização com o stream inteiro (leakage leve, igual para todos; no Agrawal equivale na prática aos limites conhecidos do gerador).
7. O pruning atua durante o warm-up (igual para todos).
8. **Sem dados reais.** O Elec2 foi excluído porque o B0 não aprende nele (+2,3 p.p. sobre a classe maioritária); a conclusão vale só para os geradores sintéticos. O pruning foi implementado sobre o UnimNeuron Safe, que não aprende em streams de dimensão mais alta (Elec2, RBF); a variante PA aprende no Elec2, mas mudar de baseline está fora do âmbito.
9. O RandomRBFDrift foi excluído porque o B0 não aprende nele: o drift contínuo "clássico" não está coberto.
10. **O Agrawal não funciona como controlo negativo** (descoberto depois dos resultados, 03/12; excluído da comparação no artigo, resultados mantidos no repositório). A regra de elegibilidade compara o B0 com a classe maioritária do stream inteiro; no Agrawal a proporção das classes troca no drift e o B0 passou a regra sem usar x (mesma accuracy que a classe maioritária das últimas 100 labels). A igualdade de accuracy entre modelos vem de nenhum deles usar x, não de o pruning ser inofensivo. Fica por testar o caso "só P(y|x) muda" num stream em que o B0 aprenda. A conclusão estrutural mantém-se: com P(x) estável, 90–96 % das regras removidas são recriadas.

## 13. Pipeline

| Passo | Script | Saída | Estado |
|---|---|---|---|
| 0. Piloto | `t09/pilot.py` | `results/pilot/` | feito |
| Triagem do RBF | `t09/screening/rbf_screen.py` | `results/rbf_screen/` | feito |
| 1. Medidas do B0 e grelhas | `t09/grids.py run` / `build` | `results/grids/grids.json` | por correr com todas as seeds |
| 2. Verificação estrutural | `t09/check_grids.py` | `results/check_grids/` | feito |
| 3. Tuning | `t09/tune.py` | `results/tuning/` | feito |
| 4. Escolha | `t09/choose.py` | `results/chosen.json` | feito |
| 5. Avaliação | `t09/evaluate.py` | `results/eval/` | feito |
| 6. Análise | `t09/analysis.py`; `notebooks/` | `results/analysis/`, `results/figures/` | feito |

Cada corrida grava um CSV (uma linha por observação) e um JSON com a configuração, os parâmetros efetivos, o resumo (incluindo as recriações precoces), os pares (removida, recriada), o commit do git e as versões.
