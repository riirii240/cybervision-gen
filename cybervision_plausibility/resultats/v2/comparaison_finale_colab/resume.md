# Tâche 8 — comparaison finale (généré par `comparaison_finale.py` ; aucun chiffre recopié à la main)

Graines : [42, 43]. Génération `mesures_generation.generer_protocole` (graine 4242), checkpoint `latest.pt`. Moyenne ± écart-type (ddof = 1) ; « seed unique » = pas d'écart-type, résultat non définitif. Validation de DoS Slowhttptest bruitée (161 flux) : ne pas sur-interpréter cette classe.

Modèles absents : C_aux (seed 42), C_proj_aux (seed 42), B (seed 43), C_aux (seed 43), C_proj (seed 43), C_proj_aux (seed 43)

## Fidélité RF (avant / après réparation)

RF équilibrée = règle de choix ; RF « distribution naturelle » = rapport seulement.

| classe           | métrique                    | A              | B                     | C_proj                | B_recon        |
|:-----------------|:----------------------------|:---------------|:----------------------|:----------------------|:---------------|
| Bot              | fidelite_rf_avant           | 0.91 ± 0.72 %  | 0.24 % (seed unique)  | 0.02 % (seed unique)  | 0.69 ± 0.49 %  |
| Bot              | fidelite_rf_apres           | 0.93 ± 0.61 %  | 0.24 % (seed unique)  | 0.00 % (seed unique)  | 0.74 ± 0.54 %  |
| Bot              | fidelite_rf_naturelle_avant | 0.00 ± 0.00 %  | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 ± 0.00 %  |
| Bot              | fidelite_rf_naturelle_apres | 0.00 ± 0.00 %  | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 ± 0.00 %  |
| PortScan         | fidelite_rf_avant           | 74.06 ± 1.16 % | 70.76 % (seed unique) | 70.22 % (seed unique) | 73.70 ± 0.79 % |
| PortScan         | fidelite_rf_apres           | 74.20 ± 1.36 % | 70.52 % (seed unique) | 70.10 % (seed unique) | 73.78 ± 1.13 % |
| PortScan         | fidelite_rf_naturelle_avant | 4.17 ± 1.37 %  | 2.72 % (seed unique)  | 4.22 % (seed unique)  | 3.69 ± 1.43 %  |
| PortScan         | fidelite_rf_naturelle_apres | 4.17 ± 1.51 %  | 2.44 % (seed unique)  | 3.50 % (seed unique)  | 4.29 ± 1.26 %  |
| DoS Slowhttptest | fidelite_rf_avant           | 21.27 ± 6.72 % | 19.78 % (seed unique) | 26.62 % (seed unique) | 18.50 ± 1.30 % |
| DoS Slowhttptest | fidelite_rf_apres           | 21.94 ± 6.87 % | 20.90 % (seed unique) | 28.40 % (seed unique) | 19.39 ± 1.48 % |
| DoS Slowhttptest | fidelite_rf_naturelle_avant | 1.32 ± 0.17 %  | 0.50 % (seed unique)  | 1.16 % (seed unique)  | 1.83 ± 0.47 %  |
| DoS Slowhttptest | fidelite_rf_naturelle_apres | 1.79 ± 0.58 %  | 0.64 % (seed unique)  | 1.90 % (seed unique)  | 2.07 ± 0.35 %  |
| moyenne_rares    | fidelite_rf_avant           | 32.08 ± 1.61 % | 30.26 % (seed unique) | 32.29 % (seed unique) | 30.96 ± 0.00 % |
| moyenne_rares    | fidelite_rf_apres           | 32.36 ± 1.64 % | 30.55 % (seed unique) | 32.83 % (seed unique) | 31.30 ± 0.06 % |
| moyenne_rares    | fidelite_rf_naturelle_avant | 1.83 ± 0.51 %  | 1.07 % (seed unique)  | 1.79 % (seed unique)  | 1.84 ± 0.32 %  |
| moyenne_rares    | fidelite_rf_naturelle_apres | 1.99 ± 0.70 %  | 1.03 % (seed unique)  | 1.80 % (seed unique)  | 2.12 ± 0.30 %  |

## Diversité (σ_gén/σ_réel) et copies (DCR au train), avant réparation

| classe           | métrique             | A             | B                    | C_proj               | B_recon       |
|:-----------------|:---------------------|:--------------|:---------------------|:---------------------|:--------------|
| Bot              | diversite_avant      | 0.82 ± 0.03   | 0.82 (seed unique)   | 0.77 (seed unique)   | 0.82 ± 0.01   |
| Bot              | quasi_copies_avant   | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 ± 0.00 % |
| Bot              | copies_exactes_avant | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 ± 0.00 % |
| Bot              | dcr_mediane_avant    | 1.02 ± 0.01   | 1.06 (seed unique)   | 1.08 (seed unique)   | 1.02 ± 0.06   |
| PortScan         | diversite_avant      | 0.59 ± 0.02   | 0.61 (seed unique)   | 0.57 (seed unique)   | 0.57 ± 0.01   |
| PortScan         | quasi_copies_avant   | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 ± 0.00 % |
| PortScan         | copies_exactes_avant | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 ± 0.00 % |
| PortScan         | dcr_mediane_avant    | 1.33 ± 0.06   | 1.32 (seed unique)   | 1.32 (seed unique)   | 1.31 ± 0.04   |
| DoS Slowhttptest | diversite_avant      | 0.61 ± 0.06   | 0.62 (seed unique)   | 0.59 (seed unique)   | 0.62 ± 0.05   |
| DoS Slowhttptest | quasi_copies_avant   | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 ± 0.00 % |
| DoS Slowhttptest | copies_exactes_avant | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 ± 0.00 % |
| DoS Slowhttptest | dcr_mediane_avant    | 1.51 ± 0.15   | 1.47 (seed unique)   | 1.39 (seed unique)   | 1.54 ± 0.18   |
| moyenne_rares    | diversite_avant      | 0.67 ± 0.04   | 0.68 (seed unique)   | 0.65 (seed unique)   | 0.67 ± 0.01   |
| moyenne_rares    | quasi_copies_avant   | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 ± 0.00 % |
| moyenne_rares    | copies_exactes_avant | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 ± 0.00 % |
| moyenne_rares    | dcr_mediane_avant    | 1.29 ± 0.07   | 1.28 (seed unique)   | 1.26 (seed unique)   | 1.29 ± 0.05   |

## Violations avant réparation (≥ 1 erreur relative > 10 %)

| classe           | métrique                      | A               | B                      | C_proj                 | B_recon         |
|:-----------------|:------------------------------|:----------------|:-----------------------|:-----------------------|:----------------|
| Bot              | viol_gt10_egalites_imposees   | 99.94 ± 0.03 %  | 99.32 % (seed unique)  | 99.60 % (seed unique)  | 0.00 ± 0.00 %   |
| Bot              | viol_gt10_inegalites_imposees | 90.79 ± 2.98 %  | 88.02 % (seed unique)  | 84.74 % (seed unique)  | 87.40 ± 7.98 %  |
| Bot              | viol_gt10_surveiller          | 61.54 ± 4.89 %  | 60.82 % (seed unique)  | 46.10 % (seed unique)  | 61.12 ± 5.57 %  |
| Bot              | viol_taux_imposees_144        | 100.00 ± 0.00 % | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 ± 0.00 % |
| PortScan         | viol_gt10_egalites_imposees   | 99.28 ± 0.37 %  | 99.14 % (seed unique)  | 99.00 % (seed unique)  | 0.00 ± 0.00 %   |
| PortScan         | viol_gt10_inegalites_imposees | 99.41 ± 0.35 %  | 99.02 % (seed unique)  | 98.88 % (seed unique)  | 99.14 ± 0.51 %  |
| PortScan         | viol_gt10_surveiller          | 53.09 ± 2.33 %  | 47.28 % (seed unique)  | 32.32 % (seed unique)  | 42.00 ± 2.86 %  |
| PortScan         | viol_taux_imposees_144        | 100.00 ± 0.00 % | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 ± 0.00 % |
| DoS Slowhttptest | viol_gt10_egalites_imposees   | 90.10 ± 10.35 % | 89.42 % (seed unique)  | 86.84 % (seed unique)  | 0.00 ± 0.00 %   |
| DoS Slowhttptest | viol_gt10_inegalites_imposees | 98.45 ± 0.24 %  | 97.14 % (seed unique)  | 94.86 % (seed unique)  | 96.14 ± 1.24 %  |
| DoS Slowhttptest | viol_gt10_surveiller          | 48.26 ± 5.91 %  | 46.20 % (seed unique)  | 39.40 % (seed unique)  | 38.40 ± 8.82 %  |
| DoS Slowhttptest | viol_taux_imposees_144        | 100.00 ± 0.00 % | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 ± 0.00 % |
| moyenne_rares    | viol_gt10_egalites_imposees   | 96.44 ± 3.56 %  | 95.96 % (seed unique)  | 95.15 % (seed unique)  | 0.00 ± 0.00 %   |
| moyenne_rares    | viol_gt10_inegalites_imposees | 96.22 ± 0.96 %  | 94.73 % (seed unique)  | 92.83 % (seed unique)  | 94.23 ± 2.07 %  |
| moyenne_rares    | viol_gt10_surveiller          | 54.30 ± 4.38 %  | 51.43 % (seed unique)  | 39.27 % (seed unique)  | 47.17 ± 5.75 %  |
| moyenne_rares    | viol_taux_imposees_144        | 100.00 ± 0.00 % | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 ± 0.00 % |

Le taux « ≥ 1 règle imposée cassée » sature avant réparation (sorties continues) : l'ampleur est la mesure discriminante. Détail par règle : `violations_par_regle.csv`.

## Anomalies IAT > durée (information, jamais imposées)

| classe           | métrique     | A              | B                     | C_proj                | B_recon         |
|:-----------------|:-------------|:---------------|:----------------------|:----------------------|:----------------|
| Bot              | iat_taux_any | 71.01 ± 4.17 % | 69.96 % (seed unique) | 56.84 % (seed unique) | 71.48 ± 3.00 %  |
| PortScan         | iat_taux_any | 63.05 ± 2.42 % | 61.28 % (seed unique) | 56.70 % (seed unique) | 58.63 ± 1.34 %  |
| DoS Slowhttptest | iat_taux_any | 74.92 ± 2.94 % | 72.76 % (seed unique) | 68.58 % (seed unique) | 76.83 ± 11.92 % |
| moyenne_rares    | iat_taux_any | 69.66 ± 1.22 % | 68.00 % (seed unique) | 60.71 % (seed unique) | 68.98 ± 4.53 %  |

Référence du train réel : `reference_reelle_iat.json`.

## Coût des runs (lu dans les runs)

| modele   |   seed |   temps_s |   memoire_gpu_pic_alloue_mio |   parametres_generateur |   parametres_critique | appareil   |
|:---------|-------:|----------:|-----------------------------:|------------------------:|----------------------:|:-----------|
| A        |     42 |     128.8 |                         30.3 |                  137247 |                123745 | Tesla T4   |
| B        |     42 |     139.7 |                         30.3 |                  137247 |                123745 | Tesla T4   |
| C_proj   |     42 |     137.7 |                         30.4 |                  137247 |                116609 | Tesla T4   |
| B_recon  |     42 |     148.7 |                         30.3 |                  137247 |                123745 | Tesla T4   |
| A        |     43 |     127.2 |                         30.3 |                  137247 |                123745 | Tesla T4   |
| B_recon  |     43 |     149.4 |                         30.3 |                  137247 |                123745 | Tesla T4   |

Figures : `figures/01_fidelite_avant_apres.png`, `02_violations_ampleur.png`, `03_diversite_copies.png`, `04_sigma_par_variable.png`.

## B_recon : taux de valeurs bornées (égalité non exacte)

| classe           | métrique        | B_recon       |
|:-----------------|:----------------|:--------------|
| Bot              | taux_bornes_max | 0.00 ± 0.00 % |
| PortScan         | taux_bornes_max | 0.00 ± 0.00 % |
| DoS Slowhttptest | taux_bornes_max | 0.00 ± 0.00 % |
| moyenne_rares    | taux_bornes_max | 0.00 ± 0.00 % |
