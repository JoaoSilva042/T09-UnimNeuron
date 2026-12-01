# Ficheiros obsoletos

Guardados só para histórico (o processo de decisão fica documentado). Não são usados em nenhuma corrida do protocolo final.

| Ficheiro | Para que servia | Porque ficou obsoleto |
|---|---|---|
| `diagnostics.py` | Primeira tentativa de calibrar as grelhas: corria o B0 sem pruning no A–B–A (uma seed) e mostrava os intervalos entre ativações, a inatividade das regras obsoletas na fase B e o rácio ema/média do S3, para escolher H, H0, k, alpha e theta à mão. | O protocolo final (PROTOCOL.md, secção 7.2) define as grelhas numa unidade comum T, a partir de s (p99 dos intervalos) e Δ_med medidos no B0 em 10 seeds de cada stream. Esse cálculo está em `t09/pilot.py` (`time_scales`, `build_grids`). |
| `PROTOCOL_2026-11-29_antes_reescrita.md` | Protocolo antes de ser separado em `PROTOCOL.md` (em vigor) e `DECISIONS_LOG.md` (histórico). | Tinha camadas de versões abandonadas misturadas com as regras em vigor; o conteúdo foi reorganizado nos dois ficheiros novos. |
