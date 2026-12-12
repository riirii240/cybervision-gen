# Tâche 5 — calibration de λ_cls (seed 42, budget C2)

Règle (fixée avant les runs) : admissible si distance ≤ 1,10 × distance(A) ; parmi les admissibles dont la pénalité ≤ 1,10 × pénalité(B retenu) et dont la diversité ≥ 0,90 × diversité(A), meilleur rappel moyen des classes rares (RF de fidélité, validation) ; égalité : plus petit λ_cls ; aucun : λ_cls = 0.
B retenu (tâche 3) : B_c2_lambda0p3_seed42. Seuils : distance ≤ 0.11458, pénalité ≤ 0.062947, diversité ≥ 0.5837.
Une seule seed : résultat non définitif. Validation de DoS Slowhttptest bruitée (161 flux).

| run                     |   lambda_cls |   lambda_plaus |   distance_finale |   ecart_distance_A_relatif |   penalite_validation |   variation_penalite_vs_B |   rappel_rare_moyen |   diversite_rare_moyenne |   variation_diversite_vs_A | admissible   | penalite_ok   | diversite_ok   | candidat   | retenu   |
|:------------------------|-------------:|---------------:|------------------:|---------------------------:|----------------------:|--------------------------:|--------------------:|-------------------------:|---------------------------:|:-------------|:--------------|:---------------|:-----------|:---------|
| B_cls_c2_lcls0p1_seed42 |          0.1 |            0.3 |           0.11547 |                    0.10855 |              0.05995  |                  0.047631 |             0.28247 |                  0.6453  |                 -0.0050387 | False        | True          | True           | False      | False    |
| B_cls_c2_lcls0p5_seed42 |          0.5 |            0.3 |           0.14889 |                    0.42942 |              0.076638 |                  0.33925  |             0.3318  |                  0.62562 |                 -0.035374  | False        | False         | True           | False      | False    |
| B_cls_c2_lcls1p0_seed42 |          1   |            0.3 |           0.17837 |                    0.71246 |              0.087347 |                  0.52639  |             0.34187 |                  0.64043 |                 -0.012549  | False        | False         | True           | False      | False    |

**λ_cls retenu : 0.0** (aucun λ_cls ne satisfait distance ≤ 1,10 × A, pénalité ≤ 1,10 × B retenu et diversité ≥ 0,90 × A : λ_cls = 0 (B retenu))
