# Resultados preliminares do M8 (não são os resultados finais)

Corridas e avaliação feitas para o relatório do M8 (27/11/2026), antes do protocolo final:
uma só seed (100), sem tuning, warm-up de 50, Agrawal e RBF com 5 000 observações.

Diferenças em relação ao protocolo final (`PROTOCOL.md`):
- `prune_every = 50`: o pruning só era verificado de 50 em 50 observações (final: em todas);
- `H0 = 50` no S2: nome ignorado em silêncio pelo modelo (a corrida usou os valores por defeito);
- S3 com θ = 0,3: não removeu nenhuma regra no Agrawal nem no RBF;
- RandomRBFDrift: depois excluído (o B0 não aprende nele).

`evaluation/` contém o resumo (`summary_runs.csv`) e as figuras gerados por `t09/metrics.py`.
