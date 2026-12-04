# Resultados da avaliação final (seeds 1–10)


## aba

| Modelo | Accuracy (%) | Macro-F1 (%) | Regras | Compressão | Removidas | Recriadas (precoces) | Taxa precoce | ms/obs |
|---|---|---|---|---|---|---|---|---|
| B0 | 69.12 ± 2.30 | 68.78 ± 2.44 | 59.8 ± 2.9 | 1.00 | 0 | 0 (0) | 0.00 | 2.71 |
| S1 | 74.60 ± 1.52 | 74.41 ± 1.51 | 28.8 ± 1.8 | 0.48 | 77 | 45 (24) | 0.31 | 2.01 |
| S2 | 74.80 ± 1.41 | 74.62 ± 1.45 | 27.1 ± 1.8 | 0.45 | 95 | 62 (38) | 0.40 | 1.92 |
| S3 | 70.39 ± 2.91 | 69.77 ± 3.35 | 28.9 ± 1.9 | 0.48 | 74 | 34 (14) | 0.19 | 2.04 |

| Variante | Δ accuracy (p.p.) | LI | Wilcoxon p (Holm) | Δ regras | Wilcoxon p (Holm) | MDE accuracy |
|---|---|---|---|---|---|---|
| S1 | +5.48 ± 1.70 | +4.26 | 0.0020 (0.0059) | -31.1 | 0.0020 (0.0059) | 1.51 |
| S2 | +5.68 ± 2.19 | +4.11 | 0.0020 (0.0059) | -32.7 | 0.0020 (0.0059) | 1.94 |
| S3 | +1.26 ± 3.35 | -1.14 | 0.2754 (0.2754) | -31.0 | 0.0020 (0.0059) | 2.97 |

Friedman (acc): χ² = 21.96, p = 6.6e-05; rankings médios {'B0': 3.5, 'S1': 1.7, 'S2': 1.4, 'S3': 3.4}; Nemenyi CD = 1.483

Friedman (rules_mean): χ² = 19.56, p = 0.00021; rankings médios {'B0': 4.0, 'S1': 2.1, 'S2': 1.6, 'S3': 2.3}; Nemenyi CD = 1.483

**Melhor (8.2):** S2 (non-inferior). Robustez: margin_0.5 → S2; margin_2.0 → S2; warmup_100 → S2; warmup_400 → S2

Recuperação (janela de 500, 95 % do valor antes do drift):
- B0 drift 1: mínimo 53.0 % (≈ 1380 obs depois), recuperou em 3/10 seeds, mediana 2200 obs
- B0 drift 2: mínimo 55.9 % (≈ 330 obs depois), recuperou em 8/10 seeds, mediana 100.0 obs
- S1 drift 1: mínimo 60.5 % (≈ 1600 obs depois), recuperou em 2/10 seeds, mediana 2000.0 obs
- S1 drift 2: mínimo 61.5 % (≈ 620 obs depois), recuperou em 8/10 seeds, mediana 800.0 obs
- S2 drift 1: mínimo 60.3 % (≈ 1810 obs depois), recuperou em 1/10 seeds, mediana 3300 obs
- S2 drift 2: mínimo 60.6 % (≈ 600 obs depois), recuperou em 7/10 seeds, mediana 800 obs
- S3 drift 1: mínimo 55.5 % (≈ 2470 obs depois), recuperou em 3/10 seeds, mediana 3000 obs
- S3 drift 2: mínimo 55.6 % (≈ 770 obs depois), recuperou em 7/10 seeds, mediana 1000 obs

**Verificação depois dos resultados (03/12): o B0 ganha a classificadores que não usam x?**

| Referência (não usa x) | Accuracy (%) | B0 − referência (p.p.) | Mínimo nas seeds |
|---|---|---|---|
| classe maioritária global (regra de elegibilidade) | 50.57 | +18.56 ± 2.34 | +15.38 |
| classe maioritária das últimas 100 labels | 49.67 | +19.45 ± 2.32 | +16.38 |
| classe maioritária das últimas 500 labels | 50.00 | +19.13 ± 2.55 | +15.85 |

Previsões iguais às do B0 (% das observações depois do warm-up): S1 74.50 %; S2 75.83 %; S3 76.59 %

## slide

| Modelo | Accuracy (%) | Macro-F1 (%) | Regras | Compressão | Removidas | Recriadas (precoces) | Taxa precoce | ms/obs |
|---|---|---|---|---|---|---|---|---|
| B0 | 75.09 ± 3.01 | 74.10 ± 3.47 | 139.4 ± 4.8 | 1.00 | 0 | 0 (0) | 0.00 | 6.42 |
| S1 | 81.82 ± 1.87 | 81.77 ± 1.91 | 79.8 ± 4.6 | 0.57 | 157 | 92 (73) | 0.46 | 5.35 |
| S2 | 82.47 ± 1.92 | 82.40 ± 1.96 | 85.4 ± 4.0 | 0.61 | 141 | 68 (56) | 0.40 | 5.91 |
| S3 | 80.12 ± 1.17 | 80.06 ± 1.22 | 86.5 ± 3.1 | 0.62 | 138 | 82 (61) | 0.44 | 5.94 |

| Variante | Δ accuracy (p.p.) | LI | Wilcoxon p (Holm) | Δ regras | Wilcoxon p (Holm) | MDE accuracy |
|---|---|---|---|---|---|---|
| S1 | +6.73 ± 4.40 | +3.58 | 0.0039 (0.0117) | -59.6 | 0.0020 (0.0059) | 3.90 |
| S2 | +7.38 ± 4.16 | +4.40 | 0.0039 (0.0117) | -54.0 | 0.0020 (0.0059) | 3.68 |
| S3 | +5.02 ± 2.93 | +2.93 | 0.0039 (0.0117) | -52.9 | 0.0020 (0.0059) | 2.59 |

Friedman (acc): χ² = 16.68, p = 0.00082; rankings médios {'B0': 3.7, 'S1': 2.0, 'S2': 1.5, 'S3': 2.8}; Nemenyi CD = 1.483

Friedman (rules_mean): χ² = 26.04, p = 9.4e-06; rankings médios {'B0': 4.0, 'S1': 1.1, 'S2': 2.2, 'S3': 2.7}; Nemenyi CD = 1.483

**Melhor (8.2):** S1 (non-inferior). Robustez: margin_0.5 → S1; margin_2.0 → S1; warmup_100 → S1; warmup_400 → S1

Recuperação (janela de 500, 95 % do valor antes do drift):
- B0 drift 1: mínimo 56.4 % (≈ 2640 obs depois), recuperou em 3/10 seeds, mediana 4200 obs
- S1 drift 1: mínimo 62.4 % (≈ 3300 obs depois), recuperou em 5/10 seeds, mediana 5100 obs
- S2 drift 1: mínimo 64.9 % (≈ 3680 obs depois), recuperou em 6/10 seeds, mediana 5600.0 obs
- S3 drift 1: mínimo 65.7 % (≈ 3110 obs depois), recuperou em 9/10 seeds, mediana 4100 obs

**Verificação depois dos resultados (03/12): o B0 ganha a classificadores que não usam x?**

| Referência (não usa x) | Accuracy (%) | B0 − referência (p.p.) | Mínimo nas seeds |
|---|---|---|---|
| classe maioritária global (regra de elegibilidade) | 50.19 | +24.91 ± 3.05 | +19.78 |
| classe maioritária das últimas 100 labels | 49.67 | +25.42 ± 3.01 | +20.24 |
| classe maioritária das últimas 500 labels | 49.77 | +25.33 ± 3.11 | +20.51 |

Previsões iguais às do B0 (% das observações depois do warm-up): S1 74.72 %; S2 74.96 %; S3 79.46 %

## agrawal

| Modelo | Accuracy (%) | Macro-F1 (%) | Regras | Compressão | Removidas | Recriadas (precoces) | Taxa precoce | ms/obs |
|---|---|---|---|---|---|---|---|---|
| B0 | 72.99 ± 0.27 | 72.84 ± 0.28 | 81.8 ± 19.9 | 1.00 | 0 | 0 (0) | 0.00 | 3.64 |
| S1 | 72.99 ± 0.26 | 72.83 ± 0.28 | 64.3 ± 19.6 | 0.79 | 186 | 175 (168) | 0.90 | 4.38 |
| S2 | 72.98 ± 0.26 | 72.83 ± 0.28 | 51.8 ± 8.8 | 0.63 | 385 | 365 (353) | 0.92 | 3.58 |
| S3 | 72.98 ± 0.26 | 72.83 ± 0.28 | 48.5 ± 10.5 | 0.59 | 1212 | 1178 (1157) | 0.96 | 3.44 |

| Variante | Δ accuracy (p.p.) | LI | Wilcoxon p (Holm) | Δ regras | Wilcoxon p (Holm) | MDE accuracy |
|---|---|---|---|---|---|---|
| S1 | -0.01 ± 0.01 | -0.01 | 0.2148 (0.2148) | -17.6 | 0.0273 (0.0273) | 0.01 |
| S2 | -0.01 ± 0.01 | -0.02 | 0.0273 (0.0820) | -30.1 | 0.0039 (0.0117) | 0.01 |
| S3 | -0.01 ± 0.02 | -0.03 | 0.0312 (0.0820) | -33.4 | 0.0039 (0.0117) | 0.01 |

Friedman (acc): χ² = 3.99, p = 0.26; rankings médios {'B0': 2.0, 'S1': 2.2, 'S2': 2.85, 'S3': 2.95}; Nemenyi CD = 1.483

Friedman (rules_mean): χ² = 13.08, p = 0.0045; rankings médios {'B0': 3.7, 'S1': 2.5, 'S2': 2.0, 'S3': 1.8}; Nemenyi CD = 1.483

**Melhor (8.2):** S3 (non-inferior (only churn variants)). Robustez: margin_0.5 → S3; margin_2.0 → S3; warmup_100 → S3; warmup_400 → S3

Recuperação (janela de 500, 95 % do valor antes do drift):
- B0 drift 1: mínimo 53.9 % (≈ 110 obs depois), recuperou em 10/10 seeds, mediana 100.0 obs
- S1 drift 1: mínimo 53.7 % (≈ 110 obs depois), recuperou em 10/10 seeds, mediana 100.0 obs
- S2 drift 1: mínimo 53.6 % (≈ 110 obs depois), recuperou em 10/10 seeds, mediana 100.0 obs
- S3 drift 1: mínimo 53.6 % (≈ 110 obs depois), recuperou em 10/10 seeds, mediana 100.0 obs

**Verificação depois dos resultados (03/12): o B0 ganha a classificadores que não usam x?**

| Referência (não usa x) | Accuracy (%) | B0 − referência (p.p.) | Mínimo nas seeds |
|---|---|---|---|
| classe maioritária global (regra de elegibilidade) | 56.65 | +16.34 ± 0.52 | +15.39 |
| classe maioritária das últimas 100 labels | 72.99 | +0.01 ± 0.03 | -0.04 |
| classe maioritária das últimas 500 labels | 72.88 | +0.11 ± 0.04 | +0.04 |

Previsões iguais às do B0 (% das observações depois do warm-up): S1 99.96 %; S2 99.95 %; S3 99.92 %
