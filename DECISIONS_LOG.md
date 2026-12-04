# DECISIONS_LOG.md — Registo de decisões (T09, Grupo 09)

Histórico de todas as decisões do protocolo, por ordem de data: o que se decidiu, porquê e com que evidência. O protocolo em vigor está em [`PROTOCOL.md`](PROTOCOL.md). A versão do protocolo anterior à separação está em `t09/obsolete/PROTOCOL_2026-11-29_antes_reescrita.md`.

**Regra deste registo.** Uma entrada diz sempre se a decisão foi tomada **antes** de qualquer resultado de accuracy das variantes. Até à congelação das grelhas (29/11), nenhuma decisão usou accuracy de S1, S2 ou S3: as evidências vêm do B0 (que não poda), da contagem de regras removidas e recriadas, e da variância entre seeds no piloto.

---

## Resumo

| Data | Decisão | Motivo (evidência) |
|---|---|---|
| 26/11 | Loaders RBF, Agrawal (funções 0 → 4 explícitas) e Elec2 | o Agrawal do baseline não tinha drift real (função 0 nos dois lados) |
| 27/11 | Protocolo completo: três níveis de decisão, prequential, IC 95 % com margem de 1 p.p., definição de "melhor", janelas 500/100, recuperação a 95 % | primeira versão completa |
| 27/11 | Warm-up fixo de 200 | piloto: arranque instável até 116 obs.; a regra automática dava 0 em streams sem arranque instável |
| 27/11 | N do A–B–A = 5 000 | piloto: N = 15 000 não reduziu a variância (dp 2,5 contra 1,6 p.p.) e custa 4× mais |
| 27/11 | Seeds de avaliação 1–10, disjuntas das de desenvolvimento | evitar resultados inflacionados pela escolha |
| 27/11 | RandomRBFDrift excluído; criado o `slide` | o B0 não aprende no RBF em nenhuma configuração testada |
| 27/11 | Recriação contada sem janela | a janela de 500 não via o regresso do conceito A (≈ 1 600 obs. depois) |
| 27/11 | Nome de hiperparâmetro desconhecido dá erro | o modelo base ignorava-o em silêncio (aconteceu numa corrida) |
| 27/11 | `slide` em terços (estável → drift → estável) | o `slide` contínuo não permitia medir a recuperação |
| 27/11 | Elec2 sem `date` | a `date` tornaria o pruning trivialmente vantajoso |
| 27/11 | 20 seeds de desenvolvimento no A–B–A e no `slide`; 10 no Agrawal | com 10, o LI rejeitava uma variante igual ao B0 |
| 27/11 | Testes estatísticos por stream; Holm sobre 3 comparações | juntar streams misturava o ruído do Agrawal |
| 27/11 | Baseline no-change no Elec2 | o Elec2 é muito autocorrelacionado |
| 27/11 | `diagnostics.py` arquivado | substituído pelo cálculo de s e Δ_med no `pilot.py` / `grids.py` |
| 27/11 | Grelha numa unidade comum T, de 2·s a meio segmento | todas as configurações deviam podar (versão abandonada a 28/11) |
| 27/11 | S3: θ medido no B0 em vez de θ = e^(−1/r) | verificação estrutural: o S3 quase não podava |
| 28/11 | **Grelhas escritas à mão por stream e por variante**; abandonada a unidade comum T | com T comum, o k do S2 ia a 140–1 800 e o G do S3 a 5 000 |
| 28/11 | S2: k ∈ {6, 8, 10} | k = 4 removeria quase todas as regras vivas em cada fase; k = 20 demasiado alto |
| 28/11 | S2: H₀ na parte de cima de [s/2, 6·Δ_med] | H₀ = 10 recriava 88 % do que removia |
| 28/11 | S3: memória × θ (p1, p2, p5), G = memória | parâmetros com significado próprio |
| 28/11 | `rbf_screen.py` movido para `t09/screening/` | terminado, mas reproduz a exclusão do RBF |
| 29/11 | Recriação precoce (mesmo segmento); taxa > 0,5 = churn | Agrawal: S2 e S3 chegavam a 0,51–0,54 de compressão com ≈ 96 % de recriação |
| 29/11 | **Grelhas congeladas** | verificação estrutural nos três streams sintéticos |
| 29/11 | Protocolo separado em `PROTOCOL.md` (em vigor) e `DECISIONS_LOG.md` (histórico) | o protocolo tinha camadas de versões abandonadas |
| 29/11 | Passo 1 corrido com todas as seeds; `grids.json` congelado | elegibilidade confirmada nos três sintéticos |
| 29/11 | **Elec2 excluído** | B0 59,9 % contra 57,6 % da classe maioritária (+2,3 p.p. < 5 p.p.) |
| 30/11 | Tuning (1 400 corridas) e escolha das configurações | `t09/choose.py`; taxa de churn agregada nas seeds; t exato |
| 30/11 | Avaliação final, análise, notebooks e verificações de robustez | com N = 15 000 a vencedora no A–B–A passa de S2 para S3 |
| 02/12 | Flag `track_recreation`: o tempo é medido com a contabilidade de recriações desligada | o histórico de recriações cresce com as remoções e é pesquisado dentro do `partial_fit` |
| 02/12 | Tempos da avaliação final repetidos sem contabilidade (`evaluate --timing`); `MONITOR_STATE` corrigido (S1: 2, S2: 4) | tempo justo face ao B0; o `born_t` não era contado. Resultado: razão variante/B0 praticamente igual, conclusões sobre o tempo mantêm-se |
| 02/12 | Normalização min-max mantida; Agrawal verificado contra os limites do gerador | diferença máxima de 0,0006 em [0, 1]: não justifica repetir corridas |
| 03/12 | **Agrawal reinterpretado**: o B0 não usa x; a comparação de accuracy não distingue métodos e o stream não serve de controlo negativo. Regra de elegibilidade mantida (pré-registada); referência "classe maioritária recente" acrescentada à análise | B0 73,0 % = classe maioritária das últimas 100 labels 73,0 %; variantes com previsões iguais às do B0 em 99,9 % das observações |
| 03/12 | **Agrawal excluído da comparação no artigo** (decisão do grupo, depois dos resultados); resultados mantidos no repositório | o stream não distingue métodos; o critério de exclusão usa só o B0, como no RBF e no Elec2 |

---

## Detalhe por tema

### Streams

**Agrawal sem drift no baseline (26/11).** O `exp_sota_comparison.py` usa `Agrawal(seed=1)` e `Agrawal(seed=2)` sem `classification_function`, ou seja, a função 0 nos dois lados: só muda a seed. Passámos a usar as funções 0 → 4. Verificado: com o mesmo x, ≈ 47 % das labels diferem.

**RandomRBFDrift excluído (27/11).** Regra de elegibilidade: o B0 tem de ficar ≥ 5 p.p. acima da classe maioritária. No piloto (10 features) o B0 colapsou para a classe maioritária. Seed 102: previu a classe 0 em 100 % das observações, com 65,2 % de accuracy contra 65,2 % da maioritária; seed 100: 54,4 % contra 55,0 %. As variantes ficaram a 0,01 p.p. do B0. Na triagem (só B0, seeds 100–102, 20 000 obs.) testaram-se 10, 4 ou 2 features, 50, 20, 5, 3 ou 2 centróides e `change_speed` 0,001 ou 0,0001. Nenhuma configuração passou: o ganho ficou entre −0,9 e +1,1 p.p. e o B0 previu a mesma classe em 74–96 % das observações. O benchmark do repositório confirma (Safe: 50,3 % no RBF contra 66–80 % dos outros modelos). Hipóteses: o termo (1 − w)·0,5 torna parecidas as ativações de regras próximas e afastadas, e o Safe cria regras largas. Não há na River outro gerador padrão com drift contínuo em P(x): o Hyperplane muda só P(y|x). Daí o `slide`, da família do A–B–A. Triagem do `slide` contínuo: 76–80 % contra ≈ 50 % da maioritária.

**`slide` em terços (27/11).** A versão contínua não tinha um período estável antes nem depois do drift, por isso a recuperação não era mensurável. Os terços também separam o `slide` do A–B–A (gradual e sem regresso).

**Elec2 sem `date` (27/11).** Decidido antes de qualquer corrida no Elec2. Consequência registada: o B0 deixa de ser exatamente o do benchmark do professor.

### Desenho da avaliação

**Warm-up (27/11).** Primeiro proposto como 50 (README). Depois tentou-se uma regra automática (primeiro t em que a accuracy em janela do B0 atinge o nível estável menos 3 %), que dava 0 em streams sem arranque instável. Ficou um valor fixo de 200. No piloto do A–B–A: 59 % nas obs. 1–50, 63 % em 51–100, 69 % em 101–150, 76 % em 151–200 e ≈ 78 % estável; a maior instabilidade durou 116 observações.

**Número de seeds (27/11).**
- Proposta inicial: 100–104 de desenvolvimento e 1–10 de avaliação.
- A regra "nº de seeds pela variância" dava 1 seed no Agrawal (onde não se calcula um intervalo) e dezenas no A–B–A. Ficou 10 + 10.
- Revisão no mesmo dia: com 10 seeds e dp = 1,64 p.p. (piloto do A–B–A), LI ≈ d̄ − 1,15, e uma configuração igual ao B0 seria rejeitada. Passou a 20 no A–B–A e no `slide`; no Agrawal (dp ≈ 0,01 p.p.) ficou 10.

**Piloto.** Corrido uma única vez (`results/pilot`). A fase 2 usou uma configuração intermédia de uma calibração anterior às grelhas finais; serviu só para medir a variância entre seeds.

| Stream | N | B0 accuracy (dp) | Máx. regras B0 | Dp da diferença emparelhada |
|---|---|---|---|---|
| A–B–A | 5 000 | 70,6 % (4,5) | 86 | 1,64 p.p. |
| A–B–A | 15 000 | 71,1 % (4,5) | 131 | 2,54 p.p. |
| Agrawal | 20 000 | 72,8 % (0,2) | 188 | 0,01 p.p. |
| RandomRBFDrift | 20 000 | 57,0 % (6,0) | 424 | 0,02 p.p. |

Nenhuma corrida teve remoções por capacidade.

**Estatística por stream (27/11).** Na primeira versão, o Friedman juntava os três streams em 30 blocos. No Agrawal as accuracies quase não diferem, por isso os rankings eram decididos por ruído. Passou a ser por stream, com Holm sobre as 3 comparações (S1, S2, S3 vs B0) de cada métrica.

### Código

**Recriação sem janela (27/11).** A versão anterior contava só recriações nas 500 observações seguintes à remoção. Num teste no A–B–A com S1 (H = 60), 44 das 75 regras removidas foram recriadas, a maioria no regresso do conceito A, fora da janela.

**Validação de parâmetros (27/11).** O construtor do Safe aceita `**kwargs` e ignora nomes desconhecidos. Numa corrida, um parâmetro mal escrito foi ignorado sem aviso. Agora dá `TypeError`.

**Resumo das corridas (27/11).** `rules_mean` passou a ser calculado depois do warm-up, como a accuracy.

**Recriação precoce (29/11).** Passaram a guardar-se os pares (t da remoção, t da recriação), e o `run_experiment.py` calcula a contagem e a taxa de recriações no mesmo segmento. É só contabilidade: testado no A–B–A que S1, S2, S3 e B0 dão previsões, nº de regras e remoções idênticos aos de antes da alteração.

**Contabilidade de recriações opcional (02/12; depois dos resultados).** Uma revisão do código apontou que `prune_log`, `_not_recreated` e `recreation_pairs` crescem com o nº de remoções (memória não limitada em N) e que a pesquisa em `_not_recreated` corre dentro do `partial_fit`, ou seja, dentro do tempo medido; o B0 não tem esse custo. Estas estruturas só servem para contar recriações e nunca entram em nenhuma decisão do modelo. Alteração: parâmetro `track_recreation` (por omissão `True`, comportamento igual ao anterior) e opção `--no-track-recreation` no `run_experiment.py`. Desligado, só se guarda o contador de remoções (memória O(1)) e as métricas de recriação ficam `None`. Testado no A–B–A (N = 3 000) que S1, S2 e S3 dão previsões, nº de regras e remoções idênticos com e sem a contabilidade. Consequência: accuracy, regras, remoções, recriações e a escolha das configurações continuam a vir das corridas já feitas (com contabilidade); só o **tempo** se mede de novo, com as configurações finais e a contabilidade desligada. A memória das variantes sem contabilidade é limitada: estado fixo por regra e nº de regras ≤ `max_rules`.

**Tempos e tamanho do modelo (02/12; depois dos resultados).** `t09.evaluate --timing` repete as 120 corridas da avaliação final (mesmas configurações e seeds, ordem aleatorizada) com a contabilidade desligada, em `results/timing/`. O `t09.analysis` tira daí o tempo por observação e pára se as previsões ou o nº de regras diferirem dos de `results/eval/`. Nenhuma outra métrica muda. No mesmo passo corrigiu-se o estado de monitorização por regra usado no "tamanho do modelo": o `born_t` não era contado (S1: 1 → 2; S2: 3 → 4; S3 já o contava). Só muda o `model_size`, que não entra na escolha das configurações nem na definição de "melhor" (ambas usam o nº de regras). As conclusões sobre o tempo registadas a 30/11 (≈ +55 % por regra; S1 mais lento do que o B0 no Agrawal) mediam o modelo com a contabilidade e foram revistas com os tempos novos.

*Resultado (02/12).* As 120 corridas de `results/timing/` deram previsões e nº de regras idênticos aos de `results/eval/` (verificado pelo `t09.analysis`). Os tempos absolutos desceram ≈ 19 % em todos os modelos, **incluindo o B0**, que nunca teve contabilidade: a descida vem das condições da máquina, não da flag. A razão variante / B0 quase não mudou (A–B–A: S1 0,75 → 0,74, S2 0,71 → 0,71, S3 0,75 → 0,75; `slide`: 0,83 → 0,83, 0,91 → 0,92, 0,93 → 0,93; Agrawal: 1,21 → 1,20, 0,98 → 0,98, 0,91 → 0,94). Conclusão: o custo da contabilidade era desprezável, e as conclusões de 30/11 mantêm-se qualitativamente, explicadas pelo cálculo duplo das ativações. Custo por regra (declive do tempo por obs. contra o nº médio de regras, todas as corridas): com os tempos novos, ≈ 0,068 ms nas variantes contra ≈ 0,046 no B0 (**≈ +47 %**; correlação 0,99–1,00), contra 0,081 / 0,054 (+50 %) recalculado com `results/eval` (o ≈ 0,084 / +55 % de 30/11 foi um cálculo à parte). O S1 continua mais lento do que o B0 no Agrawal. O `model_size` sobe no S1 e no S2 (p.ex. A–B–A: 259 → 288 e 298 → 326) sem mudar a ordem entre modelos. Nenhuma outra métrica, vencedora ou teste mudou. Reportam-se os tempos de `results/timing/`.

**Normalização (02/12; depois dos resultados).** A mesma revisão apontou que o min-max sobre as N observações usa informação futura (já declarado como limitação). Alternativa considerada: normalizar o Agrawal com os limites do gerador da River (salary 20 000–150 000, commission 0–85 000, age 20–80, elevel 0–4, car 1–20, zipcode 0–8, hvalue 0–1 200 000, hyears 1–30, loan 0–500 000; tirados do código de `river/datasets/synth/agrawal.py`). Verificação nas 20 seeds usadas (N = 20 000, distribuição de x estacionária): a maior diferença entre os dois escalonamentos é 0,0006 (hvalue), em [0, 1]. Decisão: manter o min-max e não repetir corridas; declara-se que, no Agrawal, é na prática igual a usar os limites conhecidos do gerador. A–B–A e `slide` já são gerados em [0, 1] e não são normalizados. O Elec2 (excluído) vem normalizado de origem pelos autores sobre o dataset inteiro.

### Grelhas — as três versões

**Versão 1 (27/11, abandonada): calibração por intensidade de pruning.** As grelhas eram ancoradas na escala dos intervalos entre ativações e calibradas para uma intensidade de pruning. Abandonada porque favorecia S1/S2 e deixava o k do S2 quase fixo.

**Versão 2 (27/11, abandonada): unidade comum T.** T = observações até uma regra abandonada ser removida. S1: H = T; S2: k = T/Δ_med, H₀ = f·T; S3: α = 1/(r·T), θ = e^(−1/r), G = 1/α.
- Primeiro com T de 1,5·s a 48·s. O grupo notou que os valores altos quase nunca podavam (eram um "segundo B0") e gastavam orçamento.
- Revista para T de 2·s a meio segmento, sem regra de alargamento nos extremos (que daria mais configurações a uma só variante).
- **Verificação estrutural, A–B–A (2 seeds):** o S1 e o S2 podavam em todas as configurações; a compressão do S1 ia de 0,54 a 0,62 e a recriação de 39 para 14. O S3 com θ = e^(−1/r) removia 1–36 regras e 0 em T_max. Causa medida no B0: o uso de regras abandonadas há > 500 obs. tem mediana 0,62 × a média (p10 0,16), e o das regras vivas tem p5 0,84, para qualquer α. Os θ de 0,02 a 0,37 quase nunca eram atingidos. **Correção:** θ = p1 do uso das regras vivas, medido no B0 (0,72 no A–B–A), que apanha 55 % das abandonadas e 1 % das vivas. Com ela o S3 passou a podar com intensidade parecida à do S1.
- **`slide` (grelha v2):** S1 0,65–0,79; S2 passou. **Agrawal (grelha v2):** removidas ≈ recriadas em todas as configurações; o S1 removia as mesmas 14 regras a partir de T = 57; o S3 com memória 8 removeu 2 710 regras (2 662 recriadas).
- **Motivo do abandono:** para o S2 ter o mesmo T, o k chegava a 140–1 800 (Agrawal: Δ_med = 2,8), e o G do S3 a 5 000. Os parâmetros deixavam de ter significado próprio.

**Versão 3 (28/11, final): grelhas por stream e por variante.** Escritas à mão nos parâmetros de cada variante, só com informação do B0. Etapas:
- **k do S2.** O grupo achou k = 20 demasiado e propôs {4, 6, 9}. Com intervalos exponenciais, k = 4 removeria quase todas as regras vivas numa fase do A–B–A (≈ 240 intervalos). Ficou {6, 8, 10} (≈ 45 %, 8 % e 1 % de remoção por engano na fase).
- **H₀ do S2.** Com {10, 20, 30} no A–B–A a recriação era ≈ 0,88 / 0,70 / 0,55, porque as regras novas, cuja tolerância é só H₀, morriam logo. Subiu para {20, 30, 40} (A–B–A), {20, 30, 45} (`slide`) e {10, 13, 16} (Agrawal).
- **Memória do S3.** {50, 100, 200} no A–B–A. Confirmou-se que não é demasiado longa: uma regra abandonada cruza θ ao fim de ≈ 0,5–1,2 × m.

**Verificação estrutural da versão 3** (`results/check_grids/final_*.txt`):

| Stream | S1 (regras / B0) | S2 | S3 | Resultado |
|---|---|---|---|---|
| A–B–A | 0,52–0,63 | 0,44–0,54 (recriação 0,55–0,73) | 0,38–0,52 | passou |
| `slide` | 0,58–0,78 | 0,34–0,65 (recriação até 0,84) | 0,41–0,73 | passou |
| Agrawal | 0,88–1,26 (as mesmas 14 remoções) | 0,51–1,12 | 0,54–1,07 | falhou, como esperado (≈ 95 % de recriação) |

### Passo 1 e exclusão do Elec2 (29/11)

Passo 1 (`t09/grids.py`, B0 em todas as seeds de desenvolvimento): A–B–A s = 33, Δ_med = 6,9, θ = 0,70/0,75/0,83, B0 69,1 % (classe maioritária 50,6 %); `slide` s = 40, Δ_med = 7,9, θ = 0,65/0,70/0,78, B0 72,7 % (50,3 %); Agrawal s = 14, Δ_med = 2,7, θ = 0,85/0,87/0,90, B0 72,8 % (≈ 56 % no piloto); Elec2 s = 29, Δ_med = 4,3, θ = 0,97/0,99/1,03, B0 59,9 % (classe maioritária 57,6 %). Máximo de regras do B0: 256 (`slide`). Os valores com todas as seeds ficaram próximos dos medidos com 4 seeds, e as grelhas escritas à mão continuam coerentes com eles.

**Elec2 excluído** pela regra de elegibilidade (B0 ≥ 5 p.p. acima da classe maioritária), fixada antes de qualquer corrida: +2,3 p.p. Não é efeito de remover a `date`: no benchmark do professor (`exp_sota_comparison.py`: primeiras 10 000 obs., 8 features com `date`, min-max, prequential, uma corrida) o Safe tem 59,1 % (macro-F1 0,603), contra 57–80 % dos outros modelos. A variante UnimNeuron PA, com as mesmas regras e ativações mas um classificador linear sobre as ativações, chega a 79,7 %. Na ablação do professor, mudar o modo de agregação do Safe ou tirar os pesos das features deixa-o em 59,1–59,3 %. O θ do S3 medido no Elec2 (p5 = 1,03) indica que o uso das regras vivas é praticamente uniforme. Explicação proposta: a contribuição h_j = w_j·a_j + (1 − w_j)·0,5, com w_j ∈ [0,2; 1], fica perto de 0,5 nas features fracas; a ativação (média dos h_j na maior parte dos casos) de regras próximas e afastadas torna-se parecida; e a previsão, que é a média dos histogramas de classes pesada pela ativação, aproxima-se da proporção global das classes. O mesmo mecanismo explica o RBF. Consequência: o estudo fica sem dados reais (limitação).

### Tuning e escolha das configurações (30/11)

Tuning (`t09/tune.py`): 1 400 corridas (A–B–A 560, `slide` 560, Agrawal 280), nenhuma inválida por capacidade. Escolha (`t09/choose.py`, regra 8.1). Detalhes de implementação fixados antes de correr a escolha: taxa de recriação precoce de uma configuração = soma das recriações precoces / soma das remoções nas seeds de desenvolvimento (mais estável do que a média das taxas por seed); t₀,₉₇₅ exato (2,093 com 20 seeds; 2,262 com 10). Resultados em `results/tuning/summary.csv` e `results/chosen.json`.

### Avaliação final, análise e verificações depois dos resultados (30/11)

Avaliação (`t09/evaluate.py`, seeds 1–10, 120 corridas) e análise (`t09/analysis.py`, `results/analysis/`). Melhor variante (8.2): A–B–A **S2**, `slide` **S1**, Agrawal nenhuma de forma válida (todas as variantes com churn). Não muda com margem de 0,5 ou 2 p.p. nem com warm-up de 100 ou 400. Notebooks: `notebooks/results.ipynb` (resultados legíveis), `notebooks/robustness.ipynb` (verificações), `notebooks/figures.ipynb` (figuras em `results/figures/`).

**Verificações pré-registadas feitas agora:**
- *Sensibilidade à configuração* (tuning): no A–B–A, S1 e S2 têm 8 de 9 combinações elegíveis sem churn e o S3 tem 0; no `slide`, S1 9, S3 7 e S2 2 (as restantes são churn).
- *Outro N no A–B–A (15 000, mesmas configurações)*: **a vencedora muda de S2 para S3.** Com fases três vezes mais longas, o S3 passa a ser não-inferior (LI +3,47; com N = 5 000 era −1,14), e o S2 passa a ter churn (taxa precoce 0,54 > 0,5). Entre S1 (0,46 das regras) e S3 (0,45), a regra 8.2 escolhe o mais compacto, por uma diferença mínima. Em accuracy a ordem mantém-se (Friedman: S1 1,5; S2 1,6; S3 2,9; B0 4,0; p = 1,3e-5), e as três variantes ganham ao B0 (+5,5 a +7,9 p.p.). Conclusão: a vantagem do pruning sobre o B0 é robusta ao comprimento, mas a escolha da "melhor" variante no A–B–A não é. O S3 precisa de fases longas para acompanhar, e o limite de 0,5 do churn e diferenças mínimas de compressão decidem o resultado.

**Verificações exploratórias (acrescentadas depois de ver os resultados; reportar como tal):**
- Deixar uma seed de fora: a vencedora não muda em nenhuma das 10 repetições, em nenhum stream.
- Macro-F1 em vez de accuracy: as mesmas vencedoras.
- Curva de compromisso (tuning): no A–B–A, todas as combinações do S3 ficam abaixo das do S1/S2 em qualquer nível de compressão.
- Mecanismo (A–B–A, fase B, seeds 1–5): ≈ 39 % do peso da previsão do B0 vem de regras do conceito A, contra ≈ 4 % no S1; accuracy na fase B 59 % contra 69 %. A comparação "peso alto vs baixo" dentro do B0 está confundida pela posição do ponto (zona de sobreposição de A e B) e não é usada.

**Notas sobre métricas, descobertas depois dos resultados:**
- *Recuperação a 95 %* (secção 9 do protocolo): pouco informativa. No A–B–A a referência é a accuracy no conceito A, e o conceito B pode ser intrinsecamente mais difícil. No Agrawal o drift é gradual (1 000 obs. centradas no ponto de drift), e a referência já está a meio da transição. Reporta-se como definida, com esta limitação; a reação ao drift é descrita pelas curvas de accuracy em janela.
- *Tempo por observação*: depende quase só do nº de regras (correlação 0,97–1,00 nas variantes), mas cada regra custa ≈ 0,084 ms nas variantes contra ≈ 0,054 no B0 (+55 %). As variantes calculam as ativações duas vezes por observação (no `predict` e na monitorização) e atualizam o estado por regra. No Agrawal, onde o S1 só reduz para 0,79 das regras, o S1 fica mais lento do que o B0. Reutilizar as ativações do `predict` reduziria o custo sem mudar nenhuma decisão do modelo: fica como limitação da implementação e trabalho futuro.

### Agrawal: o B0 não usa x (03/12; depois dos resultados)

**Como se descobriu.** Ao rever a exclusão do RBF e do Elec2, perguntou-se porque é que no Agrawal as quatro accuracies são iguais (73,0 %). Os CSVs da avaliação final mostram que o B0 prevê quase sempre a mesma classe em cada metade do stream (seed 1: classe 0 em 9 702 de 9 800 observações antes do drift; classe 1 em todas as 10 000 depois) e que as variantes dão as mesmas previsões que o B0 em 99,92–99,96 % das observações, apesar de terem 59–79 % das regras.

**Verificação** (`t09/analysis.py`, `recent_majority_acc`; seeds 1–10, depois do warm-up). Referências que não usam x:

| Stream | B0 | Classe maioritária global (regra de elegibilidade) | Classe maioritária das últimas 100 labels | B0 − últimas 100 (p.p.) |
|---|---|---|---|---|
| A–B–A | 69,1 % | 50,6 % | 49,7 % | +19,45 ± 2,32 |
| `slide` | 75,1 % | 50,2 % | 49,7 % | +25,42 ± 3,01 |
| Agrawal | 73,0 % | 56,6 % | 73,0 % | +0,01 ± 0,03 |

Com uma janela de 500 labels a conclusão é a mesma (Agrawal: +0,11 ± 0,04 p.p.).

**Interpretação.** No Agrawal a classe maioritária troca no drift (≈ 65 % de classe 0 antes, ≈ 80 % de classe 1 depois). A classe maioritária do stream inteiro só acerta ≈ 57 %, e um classificador que acompanhe a troca chega a 73 % sem olhar para x. O B0 passou a regra de elegibilidade (+16 p.p.) por isso, não por aprender com as features: tem o mesmo problema do RBF e do Elec2. Explicação provável, não medida diretamente: cada ponto atualiza os histogramas de muitas regras, com esquecimento 0,99, e todos os histogramas seguem a proporção recente das classes (secção "Streams", hipótese comum).

**Decisão.** A regra de elegibilidade foi pré-registada e **não é alterada a posteriori**, nem o Agrawal é retirado: os resultados ficam reportados como estavam (accuracy, compressão, churn e "nenhuma válida"). Muda a interpretação: a igualdade de accuracy não mostra que o pruning é inofensivo, porque nenhum modelo usa x, e o Agrawal não funciona como controlo negativo. Mantém-se a conclusão estrutural (com P(x) estável, 90–96 % das regras removidas são recriadas). A–B–A e `slide` não são afetados. Registado no PROTOCOL.md (secção 3, secção 10 e limitação 10) e no README.

**Atualização (03/12, decisão do grupo).** O Agrawal é **excluído da comparação apresentada no artigo**. O artigo declara que a exclusão foi feita depois dos resultados e porquê: passou o critério pré-registado só porque a referência (classe maioritária do stream inteiro) é fraca quando a proporção das classes muda no drift. A exclusão usa o mesmo princípio do RBF e do Elec2 (o B0 não aprende com x) e só informação do B0, por isso não pode favorecer nenhuma variante. Os resultados do Agrawal (corridas, `results/analysis/`, notebooks) **ficam no repositório**, por transparência. Nenhuma corrida foi repetida e nenhum outro número de `results/analysis/` mudou (verificado: `summary.csv` e o resto de `stats.json` idênticos).

### Recriação precoce e churn (29/11)

Primeira proposta: marcar como churn uma taxa total de recriação > 0,5. Rejeitada porque marcaria também o S1 do A–B–A (0,55) e do `slide` (0,51), onde parte da recriação é legítima: uma regra do A removida na fase B e recriada no regresso do A. A regra final conta só a recriação no mesmo segmento. É aplicada na escolha da configuração e na definição de "melhor", não na validação das grelhas, por isso não foi preciso repetir a verificação estrutural.

### Organização

- **27/11:** `diagnostics.py` arquivado em `t09/obsolete/`. Era a primeira calibração das grelhas, feita à mão, só no A–B–A e numa seed.
- **27/11:** o `pilot.py` passou a escrever em `results/pilot`, a pasta do único piloto corrido; a pasta `pilot_v2` nunca existiu.
- **28/11:** `rbf_screen.py` movido para `t09/screening/`.
- **29/11:** protocolo separado em `PROTOCOL.md` e `DECISIONS_LOG.md`.

### Notas de transparência

- No teste da recriação precoce (29/11), o `run_experiment.py` imprimiu a accuracy de uma configuração da grelha (S1, H = 50, A–B–A, seed de desenvolvimento 100). Não foi usada para nenhuma decisão: as grelhas e a regra já estavam decididas.
