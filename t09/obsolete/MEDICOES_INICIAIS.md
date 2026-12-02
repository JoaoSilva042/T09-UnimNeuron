# Medições iniciais (antes do protocolo final)

> Medições feitas antes do protocolo final (seed 100, sem tuning, warm-up 50). Servem só de registo; os resultados oficiais estão em [`results/analysis/report.md`](../../results/analysis/report.md).

**B0, 20 000 obs., A–B–A do protocolo, seed 100 (escolhida só para esta medição, não faz parte das seeds da experiência)** (VM Linux no portátil, 4 núcleos):

| Medida | Valor |
|---|---|
| Tempo total | 77 s (3,9 ms/obs.) |
| Tempo por bloco de 5 000 | 8,7 / 18,7 / 23,7 / 26,3 s (cresce com o nº de regras) |
| Regras máx. / média / final | 139 / 101 / 139 |
| Regras criadas | 139 |
| Merges | 0 — o merge nunca fundiu regras |
| Remoções por capacidade | 0 |

**MVE: B0, S1, S2 e S3 no A–B–A** (5 000 obs., seed 100, `max_rules` = 1000, resumo com warm-up 50 — valores iniciais, **sem tuning**):

| Variante | Hiperparâmetros | Accuracy | Δ face a B0 | Regras médias | Removidas | Criadas | Recriadas (W = 500) | Bloqueios de classe | ms/obs. | Válida |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 | — | **0,742** | — | 54,1 | 0 | 80 | 0 | — | 2,1 | sim |
| S1 | H = 100 | 0,729 | −1,3 p.p. | 29,5 | 68 | 114 | 11 | 0 | 1,8 | sim |
| S2 | H₀ = 30, k = 5 | 0,721 | −2,1 p.p. | 25,3 | 94 | 130 | 41 | 0 | 1,4 | sim |
| S3 | α = 0,01, θ = 0,3, G = 200 | 0,666 | −7,6 p.p. | 41,6 | 27 | 80 | 0 | 0 | 2,4 | sim |

(ms/obs. medidos no container de desenvolvimento; os valores no portátil são diferentes. O B0 teve a melhor accuracy também nas corridas feitas no portátil.)

O que o MVE valida (critérios da proposta):
1. B0 reproduz o modelo fornecido — sim (`B0Counted` idêntico ao original);
2. S1, S2 e S3 correm no mesmo stream e removem regras sem deixar o modelo vazio — sim;
3. o termo adaptativo do S2 atua (k·Δ > H₀ em parte das regras) — sim, com H₀ = 30 e k = 5 em ≈ 45 % das regras;
4. o estado EMA do S3 fica consistente com criações, merges e remoções — sim.

Primeiras observações (uma seed, sem tuning — **não são conclusões**):
- o B0 teve a melhor accuracy; nenhuma variante ficou dentro da margem de 1 p.p. com estes valores iniciais. Com o tuning, o critério escolhe a configuração mais compacta **dentro** da margem — se nenhuma combinação da grelha a respeitar, aplica-se a regra da secção 3.5;
- S1 e S2 reduzem as regras para cerca de metade com perdas de 1–2 p.p., e são mais rápidos por observação do que o B0;
- S1 e S2 criam mais regras do que o B0 (114 e 130 contra 80): parte das regras removidas é substituída por novas — o fenómeno de recriação;
- o S3 removeu 27 regras e não criou nenhuma a mais do que o B0: as zonas onde removeu regras ficam sem cobertura. Hipótese para a queda de 7,6 p.p.: o Safe só cria regras novas quando o ponto cai fora do intervalo de distâncias à média global, não quando uma zona fica descoberta;
- o S3 é mais lento por observação apesar de ter menos regras, porque atualiza o `ema` de todas as regras em cada observação.

Estimativa de custo: cada corrida de 20 000 obs. demora ≈ 77 s no pior caso (B0), por isso o tempo total ≈ nº de corridas × 77 s, dividido por até 4 se correrem em paralelo. O nº de corridas depende das seeds e repetições ainda por fixar. O Agrawal (9 features) vai ser mais lento — [a medir].
