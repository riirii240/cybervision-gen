# Tâche 8 — comparaison finale (généré par `comparaison_finale.py` ; aucun chiffre recopié à la main)

Graines : [42]. Génération `mesures_generation.generer_protocole` (graine 4242), checkpoint `latest.pt`. Moyenne ± écart-type (ddof = 1) ; « seed unique » = pas d'écart-type, résultat non définitif. Validation de DoS Slowhttptest bruitée (161 flux) : ne pas sur-interpréter cette classe.

Modèles absents : C_aux (seed 42), C_proj_aux (seed 42)

## Fidélité RF (avant / après réparation)

RF équilibrée = règle de choix ; RF « distribution naturelle » = rapport seulement.

| classe           | métrique                    | A                     | B                     | C_proj                | B_recon               |
|:-----------------|:----------------------------|:----------------------|:----------------------|:----------------------|:----------------------|
| Bot              | fidelite_rf_avant           | 0.40 % (seed unique)  | 0.24 % (seed unique)  | 0.02 % (seed unique)  | 0.34 % (seed unique)  |
| Bot              | fidelite_rf_apres           | 0.50 % (seed unique)  | 0.24 % (seed unique)  | 0.00 % (seed unique)  | 0.36 % (seed unique)  |
| Bot              | fidelite_rf_naturelle_avant | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  |
| Bot              | fidelite_rf_naturelle_apres | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  |
| PortScan         | fidelite_rf_avant           | 73.24 % (seed unique) | 70.76 % (seed unique) | 70.22 % (seed unique) | 73.14 % (seed unique) |
| PortScan         | fidelite_rf_apres           | 73.24 % (seed unique) | 70.52 % (seed unique) | 70.10 % (seed unique) | 72.98 % (seed unique) |
| PortScan         | fidelite_rf_naturelle_avant | 3.20 % (seed unique)  | 2.72 % (seed unique)  | 4.22 % (seed unique)  | 4.70 % (seed unique)  |
| PortScan         | fidelite_rf_naturelle_apres | 3.10 % (seed unique)  | 2.44 % (seed unique)  | 3.50 % (seed unique)  | 5.18 % (seed unique)  |
| DoS Slowhttptest | fidelite_rf_avant           | 26.02 % (seed unique) | 19.78 % (seed unique) | 26.62 % (seed unique) | 19.42 % (seed unique) |
| DoS Slowhttptest | fidelite_rf_apres           | 26.80 % (seed unique) | 20.90 % (seed unique) | 28.40 % (seed unique) | 20.44 % (seed unique) |
| DoS Slowhttptest | fidelite_rf_naturelle_avant | 1.20 % (seed unique)  | 0.50 % (seed unique)  | 1.16 % (seed unique)  | 1.50 % (seed unique)  |
| DoS Slowhttptest | fidelite_rf_naturelle_apres | 1.38 % (seed unique)  | 0.64 % (seed unique)  | 1.90 % (seed unique)  | 1.82 % (seed unique)  |
| moyenne_rares    | fidelite_rf_avant           | 33.22 % (seed unique) | 30.26 % (seed unique) | 32.29 % (seed unique) | 30.97 % (seed unique) |
| moyenne_rares    | fidelite_rf_apres           | 33.51 % (seed unique) | 30.55 % (seed unique) | 32.83 % (seed unique) | 31.26 % (seed unique) |
| moyenne_rares    | fidelite_rf_naturelle_avant | 1.47 % (seed unique)  | 1.07 % (seed unique)  | 1.79 % (seed unique)  | 2.07 % (seed unique)  |
| moyenne_rares    | fidelite_rf_naturelle_apres | 1.49 % (seed unique)  | 1.03 % (seed unique)  | 1.80 % (seed unique)  | 2.33 % (seed unique)  |

## Diversité (σ_gén/σ_réel) et copies (DCR au train), avant réparation

| classe           | métrique             | A                    | B                    | C_proj               | B_recon              |
|:-----------------|:---------------------|:---------------------|:---------------------|:---------------------|:---------------------|
| Bot              | diversite_avant      | 0.80 (seed unique)   | 0.82 (seed unique)   | 0.77 (seed unique)   | 0.83 (seed unique)   |
| Bot              | quasi_copies_avant   | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) |
| Bot              | copies_exactes_avant | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) |
| Bot              | dcr_mediane_avant    | 1.03 (seed unique)   | 1.06 (seed unique)   | 1.08 (seed unique)   | 1.07 (seed unique)   |
| PortScan         | diversite_avant      | 0.58 (seed unique)   | 0.61 (seed unique)   | 0.57 (seed unique)   | 0.58 (seed unique)   |
| PortScan         | quasi_copies_avant   | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) |
| PortScan         | copies_exactes_avant | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) |
| PortScan         | dcr_mediane_avant    | 1.29 (seed unique)   | 1.32 (seed unique)   | 1.32 (seed unique)   | 1.28 (seed unique)   |
| DoS Slowhttptest | diversite_avant      | 0.57 (seed unique)   | 0.62 (seed unique)   | 0.59 (seed unique)   | 0.58 (seed unique)   |
| DoS Slowhttptest | quasi_copies_avant   | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) |
| DoS Slowhttptest | copies_exactes_avant | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) |
| DoS Slowhttptest | dcr_mediane_avant    | 1.40 (seed unique)   | 1.47 (seed unique)   | 1.39 (seed unique)   | 1.41 (seed unique)   |
| moyenne_rares    | diversite_avant      | 0.65 (seed unique)   | 0.68 (seed unique)   | 0.65 (seed unique)   | 0.66 (seed unique)   |
| moyenne_rares    | quasi_copies_avant   | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) |
| moyenne_rares    | copies_exactes_avant | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) |
| moyenne_rares    | dcr_mediane_avant    | 1.24 (seed unique)   | 1.28 (seed unique)   | 1.26 (seed unique)   | 1.25 (seed unique)   |

## Violations avant réparation (≥ 1 erreur relative > 10 %)

| classe           | métrique                      | A                      | B                      | C_proj                 | B_recon                |
|:-----------------|:------------------------------|:-----------------------|:-----------------------|:-----------------------|:-----------------------|
| Bot              | viol_gt10_egalites_imposees   | 99.96 % (seed unique)  | 99.32 % (seed unique)  | 99.60 % (seed unique)  | 0.00 % (seed unique)   |
| Bot              | viol_gt10_inegalites_imposees | 92.90 % (seed unique)  | 88.02 % (seed unique)  | 84.74 % (seed unique)  | 93.04 % (seed unique)  |
| Bot              | viol_gt10_surveiller          | 58.08 % (seed unique)  | 60.82 % (seed unique)  | 46.10 % (seed unique)  | 57.18 % (seed unique)  |
| Bot              | viol_taux_imposees_144        | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 % (seed unique) |
| PortScan         | viol_gt10_egalites_imposees   | 99.02 % (seed unique)  | 99.14 % (seed unique)  | 99.00 % (seed unique)  | 0.00 % (seed unique)   |
| PortScan         | viol_gt10_inegalites_imposees | 99.16 % (seed unique)  | 99.02 % (seed unique)  | 98.88 % (seed unique)  | 98.78 % (seed unique)  |
| PortScan         | viol_gt10_surveiller          | 51.44 % (seed unique)  | 47.28 % (seed unique)  | 32.32 % (seed unique)  | 39.98 % (seed unique)  |
| PortScan         | viol_taux_imposees_144        | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 % (seed unique) |
| DoS Slowhttptest | viol_gt10_egalites_imposees   | 82.78 % (seed unique)  | 89.42 % (seed unique)  | 86.84 % (seed unique)  | 0.00 % (seed unique)   |
| DoS Slowhttptest | viol_gt10_inegalites_imposees | 98.62 % (seed unique)  | 97.14 % (seed unique)  | 94.86 % (seed unique)  | 95.26 % (seed unique)  |
| DoS Slowhttptest | viol_gt10_surveiller          | 44.08 % (seed unique)  | 46.20 % (seed unique)  | 39.40 % (seed unique)  | 32.16 % (seed unique)  |
| DoS Slowhttptest | viol_taux_imposees_144        | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 % (seed unique) |
| moyenne_rares    | viol_gt10_egalites_imposees   | 93.92 % (seed unique)  | 95.96 % (seed unique)  | 95.15 % (seed unique)  | 0.00 % (seed unique)   |
| moyenne_rares    | viol_gt10_inegalites_imposees | 96.89 % (seed unique)  | 94.73 % (seed unique)  | 92.83 % (seed unique)  | 95.69 % (seed unique)  |
| moyenne_rares    | viol_gt10_surveiller          | 51.20 % (seed unique)  | 51.43 % (seed unique)  | 39.27 % (seed unique)  | 43.11 % (seed unique)  |
| moyenne_rares    | viol_taux_imposees_144        | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 % (seed unique) |

Le taux « ≥ 1 règle imposée cassée » sature avant réparation (sorties continues) : l'ampleur est la mesure discriminante. Détail par règle : `violations_par_regle.csv`.

## Anomalies IAT > durée (information, jamais imposées)

| classe           | métrique     | A                     | B                     | C_proj                | B_recon               |
|:-----------------|:-------------|:----------------------|:----------------------|:----------------------|:----------------------|
| Bot              | iat_taux_any | 68.06 % (seed unique) | 69.96 % (seed unique) | 56.84 % (seed unique) | 69.36 % (seed unique) |
| PortScan         | iat_taux_any | 61.34 % (seed unique) | 61.28 % (seed unique) | 56.70 % (seed unique) | 59.58 % (seed unique) |
| DoS Slowhttptest | iat_taux_any | 77.00 % (seed unique) | 72.76 % (seed unique) | 68.58 % (seed unique) | 68.40 % (seed unique) |
| moyenne_rares    | iat_taux_any | 68.80 % (seed unique) | 68.00 % (seed unique) | 60.71 % (seed unique) | 65.78 % (seed unique) |

Référence du train réel : `reference_reelle_iat.json`.

## Coût des runs (lu dans les runs)

| modele   |   seed |   temps_s |   memoire_gpu_pic_alloue_mio |   parametres_generateur |   parametres_critique | appareil   |
|:---------|-------:|----------:|-----------------------------:|------------------------:|----------------------:|:-----------|
| A        |     42 |     128.8 |                         30.3 |                  137247 |                123745 | Tesla T4   |
| B        |     42 |     139.7 |                         30.3 |                  137247 |                123745 | Tesla T4   |
| C_proj   |     42 |     137.7 |                         30.4 |                  137247 |                116609 | Tesla T4   |
| B_recon  |     42 |     148.7 |                         30.3 |                  137247 |                123745 | Tesla T4   |

Figures : `figures/01_fidelite_avant_apres.png`, `02_violations_ampleur.png`, `03_diversite_copies.png`, `04_sigma_par_variable.png`.

## B_recon : taux de valeurs bornées (égalité non exacte)

| classe           | métrique        | B_recon              |
|:-----------------|:----------------|:---------------------|
| Bot              | taux_bornes_max | 0.00 % (seed unique) |
| PortScan         | taux_bornes_max | 0.00 % (seed unique) |
| DoS Slowhttptest | taux_bornes_max | 0.00 % (seed unique) |
| moyenne_rares    | taux_bornes_max | 0.00 % (seed unique) |
