# Choix de la variante retenue (généré par `choix_variante.py`)

Règle : admissible si distance ≤ 1,10 × A, pénalité ≤ 1,10 × pénalité(B retenu), diversité des classes rares ≥ 0,90 × A et taux de quasi-copies ≤ taux de A + 0,1 % des exemples générés ; parmi les admissibles, meilleure fidélité RF équilibrée moyenne des classes rares (après réparation) ; égalité : ordre B, B_recon, C_aux, C_proj, C_proj_aux ; aucune admissible : B (C_aux, sinon la plus simple, si λ_plaus = 0).

Référence A : {'distance': 0.10416234, 'penalite': 0.20432732, 'diversite': 0.66139779, 'copies': 0.0, 'fidelite': 0.33513333}
Seuils : {'distance_max': 0.11457857400000002, 'penalite_max': 0.06294693900000001, 'diversite_min': 0.595258011, 'copies_max': 0.001}

| variante   |   distance |   penalite |   diversite |   copies |   fidelite | distance_ok   | penalite_ok   | diversite_ok   | copies_ok   | admissible   |
|:-----------|-----------:|-----------:|------------:|---------:|-----------:|:--------------|:--------------|:---------------|:------------|:-------------|
| B          |    0.10702 |   0.057224 |     0.6959  |        0 |    0.30553 | True          | True          | True           | True        | True         |
| B_recon    |    0.10347 |   0.019451 |     0.67606 |        0 |    0.3126  | True          | True          | True           | True        | True         |
| C_proj     |    0.11568 |   0.058959 |     0.66153 |        0 |    0.32833 | False         | True          | True           | True        | False        |

**Variante retenue : B_recon** — admissible — meilleure fidélité RF équilibrée moyenne des classes rares (0.3126) parmi 2 admissible(s) : B, B_recon.

une seule seed pour le choix ; validation de DoS Slowhttptest bruitée (161 flux).
