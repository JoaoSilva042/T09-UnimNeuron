# PROTOCOL.md — Protocolo experimental (T09, Grupo 09)

Este ficheiro é a referência do protocolo (versão final, revista a 27/11/2026). Cada decisão tem a sua justificação. Os valores das grelhas de cada stream são calculados pela regra da secção 7.2 a partir de corridas do B0, antes do tuning (`t09/grids.py`). O RandomRBFDrift foi excluído pela regra da secção 1.4 e substituído pelo stream `slide`. Qualquer alteração posterior fica no [registo de alterações](#12-registo-de-alterações).

## 0. Objetivo e princípio de comparação justa

**Objetivo.** Determinar qual dos três sinais de pruning proativo — inatividade fixa (S1), inatividade adaptativa (S2) ou utilização EMA (S3) — oferece o melhor compromisso entre compacidade do rule base e accuracy preditiva, em streams com tipos de drift diferentes, face ao UnimNeuron Safe sem pruning (B0).

**Conclusão pretendida.** Se uma variante for a melhor (secção 7.5) em todos os streams avaliados, poderá afirmar-se: *nos streams avaliados, que cobrem drift recorrente abrupto, drift gradual, drift apenas em P(y|x) e dados reais, a variante X obteve o melhor compromisso*. A generalização limita-se aos tipos de drift e geradores testados.

**Princípio.** Para que a comparação seja possível, nenhuma escolha do protocolo pode favorecer um modelo. As decisões estão organizadas em três níveis:

| Nível | O que inclui | Como se decide |
|---|---|---|
| 1. Fixo em toda a experiência | modelo base, `max_rules`, N de inspeção, salvaguardas, warm-up, seeds, avaliação, métricas, critério de tuning, definição de "melhor" | antes de qualquer corrida; igual para todos os modelos e streams |
| 2. Fixo por stream | comprimento, escala de tempo s (para as grelhas), verificação de que o stream serve | só com o **B0** (sem pruning), igual para todos os modelos nesse stream |
| 3. Por modelo e por stream | hiperparâmetros (tuning) | o mesmo procedimento, o mesmo orçamento, as mesmas seeds e o mesmo critério para todos os modelos |

Decidir o nível 2 com o B0 garante que nenhuma escolha foi feita a olhar para os resultados de uma variante, mas não garante que a escolha afete todas as variantes da mesma forma (ex.: o comprimento do stream limita o efeito de tolerâncias de inatividade grandes). Por isso a conclusão é sujeita a verificações de robustez (secção 9).

Distingue-se favorecimento **legítimo** (uma propriedade do stream favorece um método — é o que se pretende medir) de favorecimento **ilegítimo** (uma escolha do protocolo inclina a comparação — é o que este protocolo procura evitar e verificar).

---

## 1. Datasets

Código dos streams: `t09/streams.py`. Cada loader recebe `(n, seed)` e devolve `(X, y, info)` por ordem cronológica, com o X já normalizado.

| Stream | Papel | Configuração fixada | N |
| --- | --- | --- | --- |
| `aba` (A–B–A) | drift recorrente; false pruning e recriação | A: x ~ U[0; 0,6]², y = 1[x₀ > 0,3]; B: x ~ U[0,4; 1]², y = 1[x₁ > 0,7]; A regressa; drifts a 1/3 e 2/3 do stream | 5 000 |
| `agrawal` (ConceptDrift_Agrawal) | controlo negativo: só P(y\|x) muda | `Agrawal(classification_function=0)` → `Agrawal(classification_function=4)`; drift em `n // 2` (observação 10000 para N = 20000); largura 1000; mesma seed nos dois geradores | 20 000 |
| `slide` | drift gradual em P(x) e P(y\|x) (substitui o RBF) | em terços: 1.º terço estável no conceito A do A–B–A; no 2.º terço o quadrado onde caem os pontos (lado 0,6) desliza de [0; 0,6]² para [0,4; 1]² e a fronteira de classes, que passa no seu centro, roda de "x₀ decide" para "x₁ decide"; 3.º terço estável no conceito B; drift entre n/3 e 2n/3 | 20 000 |
| `elec2` | dados reais (P(x) muda) | stream completo, em ordem cronológica; **sem a feature `date`** (secção 1.2); sem seed | 45 312 |

Porquê estes quatro: o pruning por atividade só pode atuar quando a zona do espaço usada pelos dados (P(x)) muda. O A–B–A e o `slide` mudam P(x) (abrupto e recorrente; gradual e sem regresso), o Agrawal muda só P(y|x) e serve de controlo negativo (espera-se pouco pruning útil), e o Elec2 testa o comportamento em dados reais. O RandomRBFDrift estava previsto para o drift contínuo, mas foi excluído (secção 1.4); a exclusão é reportada como resultado.

### 1.1 Verificações feitas

- Versão da River: 0.27.0.
- `synth.RandomRBFDrift()` tem por omissão `change_speed = 0.0` (sem drift) e seeds `None` (sem reprodutibilidade). Aqui usamos `change_speed = 0,001` e seeds explícitas.
- O `ConceptDrift_Agrawal` do baseline (`exp_sota_comparison.py`) usa `Agrawal(seed=1)` e `Agrawal(seed=2)` sem `classification_function`, ou seja, a função 0 nos dois lados: não tem drift real, só muda a seed. Aqui as funções são explícitas (0 → 4). Verificado: com o mesmo x, cerca de 47 % das labels diferem entre as duas funções.
- Elec2: `river.datasets.Elec2`, descarregado de `maxhalford.github.io/files/datasets/electricity.zip`; 45312 observações no total; 8 features (`date`, `day`, `period`, `nswprice`, `nswdemand`, `vicprice`, `vicdemand`, `transfer`); classificação binária (a label vem como `True`/`False`). Uma observação é o registo de um período de 30 minutos do mercado de eletricidade de Nova Gales do Sul. A feature `date` é removida (secção 1.2); ficam 7 features.

### 1.2 Justificação dos parâmetros dos geradores

- **RBF, `change_speed = 0,001`:** valor diferente de zero para haver drift contínuo, pequeno o suficiente para o modelo conseguir acompanhar. Escolhido sem correr nenhuma variante. O piloto mostrou que, com 10 features, o B0 não aprende neste stream (secção 1.4).
- **Agrawal, drift a meio com largura 1000:** a meio para haver o mesmo número de observações antes e depois (medir a recuperação); largura 1000 para um drift gradual, mais realista do que uma mudança instantânea. O ponto de drift registado é o centro da transição.
- **Elec2 completo:** são só 4 corridas (secção 6), por isso usar o stream inteiro é viável e evita a escolha arbitrária de um prefixo.
- **Elec2 sem `date`:** a `date` só cresce ao longo do stream; normalizada, qualquer regra fica obsoleta por construção quando a data avança, o que daria compressão "grátis" a qualquer pruning por inatividade e não testaria nada. `day` e `period` são cíclicos e ficam. Decidido antes de qualquer corrida no Elec2. Consequência: o B0 no Elec2 não é exatamente a configuração do benchmark do professor (fica registado).
- **`slide` em terços:** os terços estáveis antes e depois do drift permitem medir a accuracy antes do drift e a recuperação depois dele (secção 8), e separam o `slide` do A–B–A (mudança gradual, sem regresso do conceito).

### 1.3 Comprimento dos streams (N)

| Stream | N | Justificação |
|---|---|---|
| A–B–A | 5 000 | cada fase (≈ 1 667 obs.) é bem maior do que o warm-up (200) e do que a recuperação após drift; no piloto, N = 15 000 **não** reduziu a variância entre seeds (desvio padrão da diferença emparelhada 2,5 p.p. contra 1,6 p.p. com N = 5 000) e custa 4× mais |
| Agrawal | 20 000 | 10 000 observações antes e depois do drift, para medir a recuperação; ≈ 130 s por corrida do B0 |
| `slide` | 20 000 | cada terço (≈ 6 667 obs.) é muito maior do que o warm-up e o drift (≈ 6 667 obs.) é lento o suficiente para o modelo acompanhar; igual ao Agrawal em custo |
| Elec2 | 45 312 (completo) | secção 1.2 |

Em todos os streams o B0 ficou abaixo de `max_rules` = 1000 (no piloto, máximo de 188 regras no Agrawal; o RBF, excluído, chegou a 424).

### 1.4 Verificação de que o stream serve para comparar métodos

**Regra.** Um stream só entra na comparação se a accuracy do **B0** (média das seeds de desenvolvimento, depois do warm-up) ficar **pelo menos 5 p.p.** acima da de um classificador que prevê sempre a classe maioritária (média das seeds 100–102 na triagem; confirmada depois nas 10 seeds de desenvolvimento). Se o B0 não aprende, a previsão não depende das regras e nenhum método de pruning pode mudar a accuracy: o stream não distingue métodos e qualquer compressão pareceria "sem custo". A decisão usa só o B0, por isso não favorece nenhuma variante.

**Resultado do piloto.** No A–B–A (B0 70,6 % contra 50 %) e no Agrawal (72,8 % contra ≈ 56 %) o B0 aprende. No RandomRBFDrift com 10 features **não**: em várias seeds o B0 prevê quase sempre a mesma classe (seed 102: classe 0 em 100 % das observações; seed 103: 99,6 %) e a sua accuracy fica igual ou abaixo da da classe maioritária (seed 102: 65,2 % contra 65,2 %; seed 100: 54,4 % contra 55,0 %). As quatro variantes ficaram a 0,01 p.p. do B0.

Hipótese: no UnimNeuron, cada feature contribui para a ativação mesmo longe do centro da regra (termo (1 − w)·0,5); com 10 features as ativações de regras próximas e afastadas ficam parecidas, e a previsão tende para a média das classes de todas as regras.

**Triagem (só B0, seeds 100–102, 20 000 obs.).** Nenhuma configuração do RBF passou: 10, 4 ou 2 features; 50, 20, 5, 3 ou 2 centróides; `change_speed` 0,001 ou 0,0001. Em todas, o ganho face à classe maioritária ficou entre −0,9 e +1,1 p.p. e o B0 previu a mesma classe em 74–96 % das observações. O benchmark do próprio repositório confirma a limitação (UnimNeuron Safe: 50,3 % de accuracy no RandomRBFDrift, contra 66–80 % dos outros modelos). Hipótese: o Safe cria regras largas (σ a partir da dispersão global), que cobrem aglomerados de classes diferentes.

**Decisão.** O drift contínuo é coberto por um stream próprio, `slide`, da mesma família do A–B–A (mesmos dois conceitos, mudança gradual em vez de abrupta). Não existe na River outro gerador padrão com drift contínuo em P(x): o Hyperplane muda só P(y|x), o que não deixa regras obsoletas. Triagem do `slide` (versão contínua, sem terços) com o B0: 76–80 % de accuracy contra ≈ 50 % da classe maioritária (+26 a +30 p.p.) — elegível. A versão em terços repete esta verificação no passo 1 (`t09/grids.py`, só B0). A falha no RBF é reportada como resultado.

## 2. Ordem, avaliação e pré-processamento

| Decisão | Valor | Justificação |
|---|---|---|
| Ordem | cronológica, nunca baralhada; o mesmo stream (mesma seed) para todos os modelos | um stream com drift só tem sentido pela ordem; o mesmo stream para todos torna a comparação emparelhada |
| Avaliação | prequential (test-then-train): prever x_t, depois aprender (x_t, y_t) | cada observação é avaliada antes de ser usada para aprender; é o protocolo padrão em data streams (Gama et al., 2014) |
| Normalização | min-max para [0, 1] por feature, sobre as N observações carregadas; denominador 0 → 1 | igual ao baseline do professor, para B0 reproduzir o modelo fornecido |
| Limitação | o min/max usa informação de observações futuras (leakage leve) | igual para todos os modelos, por isso não altera a comparação; fica registado como limitação |
| Labels | inteiros 0..C−1 pela ordem de primeira aparição | igual ao baseline |
| Features categóricas do Agrawal | `elevel`, `car` e `zipcode` são tratadas como numéricas (códigos inteiros normalizados) | o modelo só aceita features numéricas e o baseline faz o mesmo; igual para todos os modelos |

---

## 3. Modelo base e variantes (nível 1)

| Decisão | Valor | Justificação |
|---|---|---|
| Modelo base (B0) | `EvolvingNeuroFuzzyUnimSafe` do professor, sem alterações; nas corridas usa-se `B0Counted` (o mesmo modelo + contadores) | é o baseline da proposta; verificado que `B0Counted` dá previsões e nº de regras idênticos ao original |
| Variantes | subclasses do B0 que só acrescentam monitorização e pruning | garante que a única diferença entre B0 e S1–S3 é o pruning |
| `max_rules` | 1000 em todos os streams e modelos | evita remoções por capacidade, que confundiriam o efeito do pruning proativo; no piloto o B0 não passou de 188 regras em nenhum stream usado. Se o B0 passar de 1000 em algum stream, o limite sobe **nesse stream, igual para todos os modelos** |
| Corridas inválidas | `capacity_deletions > 0` | isola o pruning proativo |
| Medição do uso | antes de aprender o label atual | o ponto atual não infla a ativação das regras; coerente com test-then-train; a decisão de pruning nunca usa y_t |
| N de inspeção | 1 (o critério é verificado a cada observação), igual nas três variantes | aplica o critério de cada variante sem atraso; igual para todos para a comparação ficar só no critério |
| Salvaguarda 1 | nunca remover a última regra | o modelo nunca fica vazio |
| Salvaguarda 2 (cobertura de classe) | nunca remover a última regra cuja classe dominante é c; um contador regista os bloqueios | sem ela o modelo deixaria de conseguir prever c até criar uma nova regra; se o contador ficar a 0 a salvaguarda não alterou os resultados |
| Regra a manter quando uma salvaguarda atua | a "menos má" segundo o sinal da própria variante (S1/S2: menor inatividade; S3: maior EMA) | nenhuma variante é avaliada com o sinal de outra |
| Implementação das salvaguardas | num único `_prune` comum às três variantes | garante que são idênticas |
| Validação dos parâmetros | um hiperparâmetro com nome desconhecido dá erro | o construtor do modelo base aceita e ignora argumentos desconhecidos (`**kwargs`): um nome mal escrito (ex.: `H0` em vez de `H`) faria a corrida usar o valor por defeito sem aviso; o `.json` de cada corrida guarda também os parâmetros efetivamente usados |

Parâmetros que definem os sinais (não afinados):

| Parâmetro | Valor | Justificação |
|---|---|---|
| Atividade relevante (S1, S2) | a_r ≥ β·a_max, a_max ≥ 0,30, d_r ≤ 3σ_r, com β = 0,90 | definição da proposta; 0,30 e 3σ coincidem com os limites que o próprio Safe usa para atualizar consequentes (`act_min_update`, `dist_safe_factor`) |
| `n_min` (S2) | 6 ativações (5 intervalos) | mínimo para a média dos intervalos ser minimamente estável; com gaps medianos ≈ 3 obs. no A–B–A, uma regra viva atinge-o em ≈ 20–35 obs. |
| Estado inicial do EMA (S3) | média dos EMA das regras existentes | uma regra nova começa "tão usada como a média", sem vantagem nem desvantagem |

---

## 4. Warm-up (nível 1)

**Valor:** 200 observações, igual em todos os streams e modelos.

**Justificação.** As previsões do warm-up não entram nas métricas. No arranque o modelo começa vazio (a primeira previsão é sempre a classe 0), a média global e o σ usados para criar regras ainda mudam muito e os pesos das features só são recalculados a cada 50 observações; se essas previsões entrassem nas métricas, a instabilidade inicial misturar-se-ia com o efeito do pruning. No piloto (B0, 10 seeds, accuracy em janela), a maior fase de instabilidade observada foi de 116 observações (A–B–A: 59 % nas obs. 1–50, 63 % em 51–100, 69 % em 101–150, 76 % em 151–200, ≈ 78 % na fase estável); o Agrawal e o RBF não mostram instabilidade inicial. 200 cobre o maior valor observado com margem e fica antes de qualquer drift conhecido. Um valor único é mais simples de explicar e igual para todos; a conclusão é verificada com 100 e 400 (secção 9).

O tempo de estabilização depende do modelo e do stream, não do comprimento do stream, por isso não se usa uma proporção de N. O modelo aprende normalmente durante o warm-up e o pruning já atua, igual em todos os modelos.

## 5. Seeds (nível 1)

| Conjunto | Seeds | Uso |
|---|---|---|
| Desenvolvimento | A–B–A e `slide`: 100–119 (20); Agrawal: 100–109 (10) | cálculo das grelhas e tuning (o piloto usou 100–109) |
| Avaliação | 1–10 (10) | usadas **uma única vez**, depois de fixados os hiperparâmetros |

Os conjuntos são disjuntos: os hiperparâmetros são escolhidos sem ver os dados com que se reportam os resultados, o que evita resultados inflacionados pela escolha. O mesmo número de seeds é usado para todos os modelos num stream (comparação emparelhada).

**Justificação.** O critério de tuning (secção 7.4) usa o limite inferior do IC 95 % da diferença emparelhada: LI = d̄ − t·dp/√n. Com 10 seeds e o dp observado no piloto do A–B–A (1,6 p.p.), LI ≈ d̄ − 1,15 p.p.: uma configuração com accuracy média **igual** à do B0 seria rejeitada pela margem de 1 p.p., ou seja, o critério passaria a exigir que a variante ganhasse ao B0. Com 20 seeds, LI ≈ d̄ − 0,75 p.p. e a regra volta a medir não-inferioridade. O `slide` tem custo baixo e a mesma família de geradores, por isso usa também 20. No Agrawal o dp da diferença é ≈ 0,01 p.p., por isso 10 seeds chegam e evitam ≈ 4 h de corridas extra. Nas seeds de avaliação ficam 10: o mesmo problema existe na definição de "melhor" (secção 7.5) e é declarado como limitação (secção 9), verificado com a margem de 2 p.p. Com 10 seeds de avaliação o Wilcoxon emparelhado consegue p ≈ 0,002, compatível com a correção de Holm. Uma regra que fixasse o nº de seeds pela variância falharia nos dois extremos: no Agrawal a variância da diferença é quase nula (pediria 1 seed, com a qual não se calcula um intervalo); no A–B–A, com configurações agressivas, pediria dezenas.

**Consequência reportada.** Com 10 seeds não se garante detetar uma diferença de 1 p.p.; em cada stream reporta-se a **menor diferença detetável** (potência 80 %, α = 0,05), calculada a partir da variância observada. No piloto do A–B–A foi ≈ 1,5 p.p.

**Elec2.** Uma corrida por modelo: o stream é fixo e o modelo é determinístico (`random_state` não é usado), por isso repetir daria resultados iguais.

## 6. Número de corridas e custo

| Fase | Corridas | Custo aproximado (7 processos em paralelo) |
|---|---|---|
| B0 para as grelhas (seeds 100–109) | 10 por stream | A–B–A ≈ 1 min; Agrawal ≈ 4 min |
| Tuning | (1 + 9 + 9 + 9) × nº de seeds de desenvolvimento por stream sintético | A–B–A ≈ 20 min; `slide` ≈ 4 h; Agrawal ≈ 2 h |
| Avaliação | 4 modelos × 10 seeds por stream sintético + 4 no Elec2 | ≈ 1–2 h |
| Robustez | secção 9 | sobretudo no A–B–A |

Tempos medidos no piloto: B0 ≈ 21 s (A–B–A, 5 000 obs.), ≈ 130 s (Agrawal, 20 000) e ≈ 376 s (RBF, 20 000) por corrida.

## 7. Tuning (nível 3)

### 7.1 Orçamento igual

Cada variante tem **9 configurações** por stream. Com orçamentos diferentes, a variante com mais configurações teria mais hipóteses de "acertar" por acaso.

### 7.2 Grelhas por stream e por variante

**Regra.** As grelhas são escolhidas à mão, por stream e por variante, nos parâmetros próprios de cada variante, de forma a cobrirem uma gama que faça sentido para cada uma (de podar muito a podar pouco). As escolhas usam **só informação do B0** (escala s, intervalo típico Δ_med, uso das regras vivas) e foram feitas **antes de qualquer resultado de accuracy das variantes**. Todas as variantes têm o mesmo orçamento: **9 configurações por stream**. Os valores estão em `t09/grids.py` e ficam congelados em `results/grids/grids.json`.

**Medidas do B0 usadas.** s = percentil 99 dos intervalos entre ativações relevantes das regras vivas (a maior ausência "normal" de uma regra em uso); Δ_med = mediana dos intervalos médios das regras com ≥ 6 ativações; distribuição de `ema / média(ema)` das regras vivas (inatividade ≤ s) na monitorização sombra. Valores com 4 seeds de desenvolvimento (a recalcular com todas): A–B–A s = 32, Δ_med = 6,7; `slide` s = 40, Δ_med = 7,9; Agrawal s = 15, Δ_med = 2,8.

| Stream | S1: H | S2: k × H₀ | S3: memória m × θ |
|---|---|---|---|
| A–B–A | 50, 75, 100, 150, 200, 300, 400, 600, 800 | {6, 8, 10} × {20, 30, 40} | {50, 100, 200} × {p1, p2, p5} |
| `slide` | 60, 100, 150, 250, 400, 600, 1000, 1600, 3000 | {6, 8, 10} × {20, 30, 45} | {60, 120, 250} × {p1, p2, p5} |
| Agrawal | 25, 40, 60, 100, 150, 250, 400, 600, 1000 | {6, 8, 10} × {10, 13, 16} | {30, 60, 120} × {p1, p2, p5} |

No S3, α = 1/m, o período de graça G = m (uma regra nova só pode ser removida depois de o seu `ema` ter "aquecido") e θ = p1, p2 ou p5 de `ema / média(ema)` das regras vivas no B0 desse stream (A–B–A: 0,72; 0,76; 0,84).

**Justificação de cada grelha.**
- **S1.** O mínimo fica perto de 1,5–2·s: abaixo disso removem-se regras vivas por rotina. O máximo fica perto de meio segmento do stream (N/3 no A–B–A e no `slide`; N/2 no Agrawal): mesmo a configuração mais conservadora remove uma regra obsoleta dentro da fase em que ficou obsoleta. Valores intermédios em escala aproximadamente geométrica.
- **S2, k.** Os intervalos entre ativações de uma regra viva são aproximadamente exponenciais (s / Δ_med ≈ 4,8–5,4 ≈ ln 100 nos três streams), por isso P(ausência > k·Δ) ≈ e^(−k). Numa fase do A–B–A uma regra viva tem ≈ 240 intervalos; a probabilidade de ser removida por engano pelo menos uma vez na fase é ≈ 45 % (k = 6), 8 % (k = 8) e 1 % (k = 10). k = 4 removeria praticamente todas as regras vivas em cada fase; k muito acima de 10 deixa de distinguir regras abandonadas. O mesmo k em todos os streams (no Agrawal, com Δ menor e mais intervalos por segmento, o mesmo k é mais agressivo; aceite por ser o controlo negativo).
- **S2, H₀.** O mesmo H₀ é o mínimo de tolerância de todas as regras e a única tolerância das regras com menos de 6 ativações. Acima de 6·Δ_med o termo adaptativo k·Δᵣ deixa de contar para a maioria das regras e o S2 comporta-se como o S1; muito abaixo de s as regras novas são removidas e recriadas em massa. Na verificação estrutural do A–B–A, H₀ = 10 deu taxa de recriação ≈ 0,88 e H₀ = 20 ≈ 0,70. Por isso o H₀ fica na parte de cima do intervalo [≈ s/2, 6·Δ_med]: A–B–A {20, 30, 40}, `slide` {20, 30, 45}, Agrawal {10, 13, 16}. O conflito entre as duas funções do H₀ é uma propriedade do S2 e é reportado.
- **S3, θ.** Remove-se uma regra quando o seu uso cai abaixo do que uma regra viva quase nunca atinge (1 %, 2 % ou 5 % das vezes). Um θ fixo do tipo e^(−1/r) não serve: o uso de uma regra abandonada não desce até 0 no UnimNeuron (cada feature contribui (1 − w)·0,5 para a ativação mesmo longe da regra) e estabiliza em ≈ 0,6 × a média (mediana no A–B–A); θ baixos nunca eram atingidos.
- **S3, memória.** Com o patamar ≈ 0,6, uma regra abandonada cruza θ ao fim de ≈ 0,5·m (θ = p5) a ≈ 1,2·m (θ = p1) observações; com m entre ≈ s e ≈ 6·s, o tempo até à remoção fica na mesma ordem de grandeza da grelha do S1. Memórias muito curtas tornam o `ema` ruidoso (no Agrawal, m = 8 removeu milhares de regras vivas); muito longas quase não podam (m = 833 no A–B–A: 0 remoções numa seed).

**Verificação estrutural (antes do tuning, sem calcular accuracy; `t09/check_grids.py`).** Critérios fixados antes de correr: (1) todas as configurações removem regras; (2) no S1, maior H não dá menos regras (tolerância de 2 %); (3) no S1, a compressão no maior H é < 0,95 e difere ≥ 0,10 da do menor H; (4) reportam-se compressão, remoções e recriações de todas as configurações. Os critérios 1–3 aplicam-se aos streams onde P(x) muda (A–B–A, `slide`); no Agrawal (controlo negativo) não há regras obsoletas e só se reportam.

Resultados das verificações das versões anteriores da grelha (unidade comum T, abandonada): no A–B–A e no `slide` o S1/S2 podavam em todas as configurações; com T comum o k do S2 chegava a 140–1800 e o período de graça do S3 a 5000, sem interpretação; com θ = e^(−1/r) o S3 quase não podava. No Agrawal quase todas as regras removidas eram recriadas (removidas ≈ recriadas em todas as configurações), como esperado num controlo negativo.

### 7.3 Extremos da grelha

Não há alargamento da grelha. Se a configuração escolhida ficar num extremo, isso é reportado como resultado. Alargar só a grelha de uma variante daria-lhe mais configurações do que às outras.

### 7.4 Critério de escolha (por variante e por stream)

Para cada configuração c, nas seeds de desenvolvimento:
1. d_i = accuracy(c, seed i) − accuracy(B0, seed i), em p.p. (emparelhado por seed);
2. limite inferior do IC 95 % da diferença média: LI = d̄ − t₀,₉₇₅;ₙ₋₁ · dp(d)/√n;
3. **c é elegível se LI ≥ −1 p.p.** (não-inferioridade: com 95 % de confiança, a perda face ao B0 não passa de 1 p.p.);
4. entre as elegíveis escolhe-se a com **menos regras em média**; em caso de empate, a de maior accuracy. Configurações com taxa de recriação precoce > 0,5 (secção 8) só são escolhidas se não houver outra elegível;
5. se nenhuma for elegível, escolhe-se a de maior LI (menor perda provável).

**A margem é unilateral:** só limita a perda. Uma configuração com accuracy superior ao B0, por qualquer margem, é sempre elegível. Consequência a ter presente: entre elegíveis ganha a mais compacta, por isso uma configuração com +3 p.p. e mais regras perde para outra com −0,5 p.p. e menos regras. É coerente com a pergunta de investigação (reduzir o rule base sem perder demasiada accuracy).

**Porquê o intervalo de confiança.** Com poucas seeds e a variância observada, usar só a média faria a escolha depender do ruído. Com o IC, o ruído torna a escolha mais conservadora em vez de aleatória. Efeito a declarar: uma variante com resultados mais variáveis entre seeds é aceite com mais dificuldade. Considera-se legítimo, porque a estabilidade preditiva faz parte da pergunta de investigação.

**Porquê 1 p.p.** É uma escolha (perda pequena face à redução de regras); por isso a conclusão é verificada com 0,5 e 2 p.p. (secção 9).

### 7.5 Definição de "melhor" (fixada antes dos resultados)

Em cada stream, com as configurações escolhidas e as seeds de avaliação:
1. são **não-inferiores** ao B0 as variantes com LI ≥ −1 p.p. (mesmo cálculo da secção 7.4);
2. entre as não-inferiores, a melhor é a de **maior compressão** (menor nº médio de regras). **Exceção (churn):** uma configuração com taxa de recriação precoce > 0,5 (mais de metade das remoções recriadas no mesmo segmento) continua a ser reportada, mas a sua compressão é descrita como instabilidade estrutural e não como ganho de compacidade; a "melhor" escolhe-se entre as restantes não-inferiores. A mesma exceção aplica-se no passo 4 da secção 7.4;
3. se nenhuma for não-inferior, a melhor é a de maior LI.

### 7.6 Elec2 (sem tuning)

O Elec2 não tem segmentos conhecidos nem tuning. Cada variante usa a configuração escolhida nos streams sintéticos, transferida assim: os parâmetros sem escala (k do S2, percentil de θ do S3) são os escolhidos mais vezes nos três streams (empate: o mais conservador); os parâmetros com escala de tempo (H do S1, H₀ do S2, memória m do S3) são o valor escolhido em unidades de s (valor / s do stream), mediano nos três streams, vezes o s do Elec2. O θ do S3 é o percentil escolhido, medido no B0 do Elec2. A mesma regra para todas as variantes; testa a transferência para dados reais.

---

## 8. Métricas

| Métrica | Definição | Justificação |
|---|---|---|
| Accuracy prequential (principal) | sobre todas as observações depois do warm-up | métrica da proposta |
| Macro-F1 | idem | complementa a accuracy em classes desequilibradas |
| Accuracy em janela | janela de **500** observações, registada a cada **100**, igual em todos os streams | janelas de 50 são demasiado ruidosas; 500 é pequena face às fases (≥ 1 667 obs.) e permite ver a reação a cada drift |
| Nº de regras | média, máximo, final e curva | compacidade |
| Compression ratio | regras médias da variante / regras médias do B0 | resume a redução |
| Eventos de pruning | nº de remoções | |
| Recriação precoce | recriação em que a regra foi removida e recriada **no mesmo segmento** do stream (sem mudança conhecida entre as duas: A–B–A, as 3 fases; `slide`, 1.º terço / drift / 3.º terço; Agrawal, antes / depois do drift); taxa = recriações precoces / remoções; no Elec2 não existe (sem segmentos) | separa o churn (remover uma regra que ainda era precisa) da recriação esperada quando um conceito volta (ex.: regra do A removida no B e recriada no regresso do A, que conta como recriação mas não como precoce) |
| Regras recriadas | regra nova cujo centro fica a menos de σ (Chebyshev) do centro de uma regra removida **em qualquer momento anterior do stream**; usa-se o σ da regra removida; cada regra removida conta no máximo uma vez | mede remoções prematuras; sem janela limitada para não perder a recriação no regresso do conceito A no A–B–A (≈ 1 600 obs. depois da remoção); igual para todos |
| Recuperação após drift | accuracy em janela antes do drift, mínimo depois, e nº de observações até voltar a **95 %** do valor anterior | para drifts conhecidos: A–B–A e Agrawal (a partir do ponto de drift); `slide` (a partir do fim do drift, 2n/3, com referência ao 1.º terço) |
| Tempo | total e por observação | custo da monitorização e do pruning |
| Tamanho do modelo | parâmetros por regra × nº de regras + estado de monitorização (S1: 1, S2: 3, S3: 2 valores por regra) | custo de memória |

**Condições de medição do tempo.** Os tempos reportados vêm de corridas feitas com a mesma carga para todos os modelos (o mesmo nº de processos em paralelo e ordem das corridas aleatorizada), para nenhum modelo parecer mais lento por correr ao lado de corridas mais pesadas.

---

## 9. Análise estatística e robustez

**Comparações principais** (só streams sintéticos; **cada stream analisado em separado**; cada seed de avaliação é um bloco emparelhado):
- **Friedman** entre B0, S1, S2 e S3, para accuracy e para nº médio de regras: em cada seed ordenam-se os 4 modelos (1 = melhor) e testa-se se algum fica consistentemente à frente ou atrás; se for significativo, **Nemenyi** diz entre que pares há diferença;
- **Wilcoxon signed-rank** de cada variante contra o B0 (diferenças por seed, ordenadas pelo tamanho; testa se as positivas e as negativas se equilibram), com **correção de Holm sobre as 3 comparações** (S1, S2, S3 vs B0) de cada métrica em cada stream, α = 0,05;
- tabela por stream: média ± desvio padrão sobre as seeds de avaliação.

**Porquê por stream.** Juntando os streams, o Agrawal (accuracies quase iguais entre modelos) contribuiria com rankings decididos por diferenças mínimas, e streams com comportamentos diferentes ficariam misturados num só teste.

**IC e Wilcoxon respondem a perguntas diferentes.** O limite inferior do IC (secções 7.4 e 7.5) responde a "quanto se perde, no máximo, face ao B0?", que é o que a margem de não-inferioridade precisa. O Wilcoxon responde a "há diferença?", sem assumir normalidade das diferenças. Usam-se os dois.

**Elec2** reportado à parte, como teste de transferência, sem teste estatístico: tem uma única corrida por modelo. Reporta-se também um classificador no-change (prevê a label anterior), como referência, porque o Elec2 é muito autocorrelacionado.

**Agrawal.** Como o pruning quase não altera a accuracy, o critério escolhe tendencialmente a configuração mais agressiva; antes de interpretar a compressão, verifica-se o nº de regras recriadas.

Um teste não significativo não prova igualdade; com o n usado, reporta-se a menor diferença detetável.

**Verificações de robustez** (a conclusão principal só se mantém se a ordem das variantes não mudar; se mudar, reporta-se):
1. **Margem:** aplicar a definição de "melhor" com 0,5 e 2 p.p. sobre os mesmos resultados (sem novas corridas);
2. **Comprimento:** repetir a comparação final no A–B–A com outro N;
3. **Warm-up:** recalcular as métricas com metade e o dobro do warm-up (sem novas corridas);
4. **Sensibilidade à configuração:** a partir dos resultados do tuning, verificar se a variante vencedora ganha só na configuração escolhida ou em grande parte da grelha.

**Limitações a declarar.** (i) Com 10 seeds de avaliação e dp ≈ 1,6 p.p. (A–B–A), a decisão de não-inferioridade a 1 p.p. é pouco potente: uma variante equivalente ao B0 pode não passar (por isso a verificação 1, com 2 p.p.). (ii) O `slide` foi construído pelo grupo e tem 2 features: a conclusão sobre drift gradual limita-se a este gerador. (iii) Normalização min-max sobre o stream carregado (leakage leve, igual para todos). (iv) As grelhas foram escolhidas à mão por stream e por variante (só com informação do B0, antes de qualquer accuracy): não se pode provar que nenhuma grelha favorece uma variante, só que nenhuma escolha usou resultados das variantes. (v) No S3 a separação entre o uso de regras vivas e abandonadas é estreita (θ = 0,72 contra mediana 0,62 no A–B–A): pode remover regras vivas, e cerca de metade das regras abandonadas nunca desce abaixo de θ. (vi) O pruning atua durante o warm-up (igual para todos).

---

## 10. Estudo piloto (feito)

Seeds 100–109, antes de qualquer tuning. Serviu para fixar o warm-up, o N, o número de seeds e as regras das grelhas, e para verificar se cada stream serve para comparar métodos. Os resultados do piloto não são usados para comparar métodos.

**Fase 1 (B0):** warm-up, `max_rules`, custo, verificação da secção 1.4. **Fase 2:** S1, S2 e S3 numa configuração intermédia (versão de calibração anterior às grelhas da secção 7.2), para medir a variância entre seeds.

| Stream | N | B0 accuracy (dp entre seeds) | Máx. regras B0 | Dp da diferença emparelhada (máx. das variantes) | Observação |
|---|---|---|---|---|---|
| A–B–A | 5 000 | 70,6 % (4,5) | 86 | 1,6 p.p. | arranque ≈ 116 obs. |
| A–B–A | 15 000 | 71,1 % (4,5) | 131 | 2,5 p.p. | mais longo não reduziu a variância |
| Agrawal | 20 000 | 72,8 % (0,2) | 188 | 0,01 p.p. | sem arranque instável; configurações intermédias quase não mudam as previsões |
| RandomRBFDrift | 20 000 | 57,0 % (6,0) | 424 | 0,02 p.p. | B0 colapsa para a classe maioritária (secção 1.4) |

Nenhuma corrida teve remoções por capacidade.

## 11. Calendário

| Fase | Quando |
|---|---|
| Piloto e fixação do protocolo | feito (27/11) |
| Decisão sobre o RBF (excluído); validação de parâmetros; recriação sem janela | feito (27/11) |
| B0 para as grelhas (secção 7.2, `t09/grids.py`), tuning | 28/11 – 1/12 |
| Avaliação, robustez, análise | antes do relatório final |

---

## 12. Registo de alterações

| Data | Alteração | Motivo |
|---|---|---|
| 26/11/2026 | secção 1 (datasets): loaders RBF, Agrawal e Elec2 | — |
| 27/11/2026 | protocolo completo: princípio de comparação justa em três níveis; warm-up por estabilização do B0; nº de seeds por piloto (erro padrão e potência); grelhas calibradas por intensidade de pruning com 9 configurações por variante; critério de tuning com IC 95 % e margem unilateral; definição de "melhor"; regra do Elec2; recriação sem janela limitada; janelas de 500/100; recuperação a 95 %; estatística só nos sintéticos; verificações de robustez | o piloto mostrou variância elevada entre seeds e arranque até ≈ 200 obs.; a grelha ancorada na escala dos intervalos entre ativações favorecia S1/S2 |
| 27/11/2026 | versão final: warm-up fixo de 200; 10 seeds de desenvolvimento (100–109) e 10 de avaliação (1–10); N do A–B–A = 5 000; Elec2 completo; grelhas numa unidade comum T (substitui a calibração por intensidade); verificação de que o B0 aprende em cada stream; validação de nomes de parâmetros | resultados do piloto: a regra de warm-up dava 0 em streams sem arranque instável; a regra de nº de seeds dava 1 no Agrawal; N = 15 000 não reduziu a variância; a calibração por intensidade deixava o k do S2 quase fixo; o B0 colapsa no RBF; um parâmetro mal escrito foi ignorado sem aviso numa corrida |
| 27/11/2026 | substitui propostas anteriores do README: seeds 100–104 / 1–10 fixas, warm-up 50, grelha relativa a s (p99 dos gaps), W = 500 | pelos motivos acima |
| 27/11/2026 | revisão: RBF excluído das tabelas; `slide` em terços (estável → drift → estável); Elec2 sem `date`; 20 seeds de desenvolvimento no A–B–A e no `slide`; grelha de T entre 2·s e meio segmento (todas as configurações podam), sem regra de alargamento nos extremos; Elec2 por c = T/s mediano; testes estatísticos por stream, Holm sobre 3 comparações; IC vs Wilcoxon explicado; baseline no-change no Elec2; limitações; recriação contada sem janela e nomes de parâmetros validados no código | com 10 seeds o LI rejeitava variantes iguais ao B0; configurações que nunca podam gastavam orçamento; a `date` tornava o pruning trivial no Elec2; o `slide` contínuo não permitia medir recuperação; juntar streams no Friedman misturava o ruído do Agrawal |
| 27/11/2026 | S3: θ medido no B0 (p1 do uso relativo das regras vivas) em vez de θ = e^(−1/r); G = r·T; verificação estrutural das grelhas antes do tuning (`t09/check_grids.py`) | a verificação estrutural mostrou que, com θ = e^(−1/r), o S3 quase não podava porque o uso de regras abandonadas não desce até 0 no UnimNeuron; seria uma desvantagem criada pelo protocolo |
| 28/11/2026 | grelhas escritas à mão por stream e por variante (S1: H; S2: k ∈ {6, 8, 10} × H₀ na parte de cima de [s/2, 6·Δ_med]; S3: memória × θ = p1/p2/p5 do uso das regras vivas, G = memória); abandonada a unidade comum T; regra de transferência do Elec2 revista; `rbf_screen.py` movido para `t09/screening/` | com T comum, o k do S2 chegava a 140–1800 e o período de graça do S3 a 5000, sem significado próprio; com H₀ ≥ k·Δ o S2 degenerava em S1; as verificações estruturais mostraram estes problemas sem usar accuracy |
| 29/11/2026 | recriação precoce (removida e recriada no mesmo segmento) registada por corrida; taxa > 0,5 = churn, excluída da escolha da configuração e da definição de "melhor" se houver alternativa; grelhas congeladas após a verificação estrutural nos três streams | na verificação estrutural do Agrawal, S2 e S3 chegavam a 0,51–0,54 de compressão com ≈ 96 % de recriação; a taxa total de recriação marcaria também a recriação legítima do regresso do conceito A no A–B–A |
