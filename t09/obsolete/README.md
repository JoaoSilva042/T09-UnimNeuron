# Ficheiros obsoletos

Guardados só para histórico (o processo de decisão fica documentado). Não são usados em nenhuma corrida do protocolo final.

| Ficheiro | Para que servia | Porque ficou obsoleto |
|---|---|---|
| `diagnostics.py` | Primeira tentativa de calibrar as grelhas: corria o B0 sem pruning no A–B–A (uma seed) e mostrava os intervalos entre ativações, a inatividade das regras obsoletas na fase B e o rácio ema/média do S3, para escolher H, H0, k, alpha e theta à mão. | O protocolo final (PROTOCOL.md, secção 7.2) define as grelhas numa unidade comum T, a partir de s (p99 dos intervalos) e Δ_med medidos no B0 em 10 seeds de cada stream. Esse cálculo está em `t09/pilot.py` (`time_scales`, `build_grids`). |
| `PROTOCOL_2026-11-29_antes_reescrita.md` | Protocolo antes de ser separado em `PROTOCOL.md` (em vigor) e `DECISIONS_LOG.md` (histórico). | Tinha camadas de versões abandonadas misturadas com as regras em vigor; o conteúdo foi reorganizado nos dois ficheiros novos. |
| `metrics.py` | Métricas da avaliação preliminar do M8 (accuracy, macro-F1, regras, compressão, gráficos em janela; warm-up 50). | Substituído por `t09/analysis.py`, que segue o protocolo final (warm-up 200, recriação precoce, LI). |
| `stats.py` | Testes estatísticos do M8 (Wilcoxon com Holm, Friedman com os streams juntos). | Substituído por `t09/analysis.py`: testes por stream, Nemenyi e LI. |
| `t09_baseline_demo.py` | Primeiro teste do modelo do professor, antes de existir o runner. | Substituído por `t09/run_experiment.py`. |
| `preliminary_M8/` | Resultados da avaliação preliminar do M8 (seed 100, sem tuning, A–B–A, Agrawal e RBF). | Substituídos pela avaliação final (`results/analysis/`). |
| `MEDICOES_INICIAIS.md` | Medição do B0 com 20 000 obs. e MVE das quatro variantes (seed 100, sem tuning), antes no README. | Histórico; os resultados oficiais estão em `results/analysis/`. |
