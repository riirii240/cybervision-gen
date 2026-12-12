# Tâche 3 — calibration de λ_plaus (seed 42, budget C2, λ_cls = 0)

Règle (fixée avant les runs) : admissible si distance ≤ distance(A) × 1.10 ; parmi les admissibles qui réduisent la pénalité de A, pénalité de validation la plus faible ; égalité : plus petit λ ; aucun : λ = 0 (aucune pénalité bénéfique).
Seuil de distance : 0.11458 (A réentraîné : 0.10416).
A-C2 de P2 (autres données, information) : 0.10477.
Une seule seed : résultat non définitif. Validation de DoS Slowhttptest bruitée (161 flux).

| run                    |   lambda_plaus |   distance_finale |   ecart_distance_A_relatif |   ecart_distance_A_P2 |   penalite_validation |   reduction_penalite_vs_A | admissible   | retenu   |
|:-----------------------|---------------:|------------------:|---------------------------:|----------------------:|----------------------:|--------------------------:|:-------------|:---------|
| A_c2_seed42            |           0    |           0.10416 |                   0        |           -0.00060766 |              0.20433  |                   0       |              | False    |
| B_c2_lambda0p03_seed42 |           0.03 |           0.10615 |                   0.019057 |            0.0013774  |              0.098202 |                   0.51939 | True         | False    |
| B_c2_lambda0p1_seed42  |           0.1  |           0.10721 |                   0.02922  |            0.0024359  |              0.06199  |                   0.69662 | True         | False    |
| B_c2_lambda0p3_seed42  |           0.3  |           0.10702 |                   0.027468 |            0.0022534  |              0.057224 |                   0.71994 | True         | True     |

**λ retenu : 0.3**
