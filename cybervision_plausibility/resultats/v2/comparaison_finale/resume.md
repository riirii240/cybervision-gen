# Tâche 8 — comparaison finale (généré par `comparaison_finale.py` ; aucun chiffre recopié à la main)

Graines : [42, 43]. Génération `mesures_generation.generer_protocole` (graine 4242), checkpoint `latest.pt`. Moyenne ± écart-type (ddof = 1) ; « seed unique » = pas d'écart-type, résultat non définitif. Validation de DoS Slowhttptest bruitée (161 flux) : ne pas sur-interpréter cette classe.

Modèles absents : C_aux (seed 42), C_proj_aux (seed 42), B (seed 43), C_aux (seed 43), C_proj (seed 43), C_proj_aux (seed 43)

## Fidélité RF (avant / après réparation)

RF équilibrée = règle de choix ; RF « distribution naturelle » = rapport seulement.

| classe           | métrique                    | A              | B                     | C_aux_l0p1            | C_aux_l0p5            | C_aux_l1p0            | C_proj                | B_recon        |
|:-----------------|:----------------------------|:---------------|:----------------------|:----------------------|:----------------------|:----------------------|:----------------------|:---------------|
| Bot              | fidelite_rf_avant           | 0.82 ± 0.62 %  | 0.20 % (seed unique)  | 1.06 % (seed unique)  | 0.06 % (seed unique)  | 0.38 % (seed unique)  | 0.00 % (seed unique)  | 0.53 ± 0.52 %  |
| Bot              | fidelite_rf_apres           | 0.76 ± 0.54 %  | 0.10 % (seed unique)  | 1.54 % (seed unique)  | 0.16 % (seed unique)  | 0.34 % (seed unique)  | 0.00 % (seed unique)  | 0.60 ± 0.54 %  |
| Bot              | fidelite_rf_naturelle_avant | 0.00 ± 0.00 %  | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 ± 0.00 %  |
| Bot              | fidelite_rf_naturelle_apres | 0.00 ± 0.00 %  | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 ± 0.00 %  |
| PortScan         | fidelite_rf_avant           | 74.40 ± 1.19 % | 70.14 % (seed unique) | 74.56 % (seed unique) | 81.76 % (seed unique) | 79.42 % (seed unique) | 70.80 % (seed unique) | 73.85 ± 0.61 % |
| PortScan         | fidelite_rf_apres           | 74.26 ± 1.02 % | 69.92 % (seed unique) | 74.36 % (seed unique) | 81.66 % (seed unique) | 79.44 % (seed unique) | 70.58 % (seed unique) | 73.96 ± 0.79 % |
| PortScan         | fidelite_rf_naturelle_avant | 3.04 ± 0.03 %  | 2.64 % (seed unique)  | 3.00 % (seed unique)  | 1.16 % (seed unique)  | 0.34 % (seed unique)  | 4.28 % (seed unique)  | 2.53 ± 1.74 %  |
| PortScan         | fidelite_rf_naturelle_apres | 2.92 ± 0.31 %  | 2.40 % (seed unique)  | 2.66 % (seed unique)  | 1.16 % (seed unique)  | 0.30 % (seed unique)  | 3.68 % (seed unique)  | 2.73 ± 1.71 %  |
| DoS Slowhttptest | fidelite_rf_avant           | 24.44 ± 7.30 % | 19.68 % (seed unique) | 9.58 % (seed unique)  | 17.06 % (seed unique) | 25.30 % (seed unique) | 26.44 % (seed unique) | 17.73 ± 0.72 % |
| DoS Slowhttptest | fidelite_rf_apres           | 24.52 ± 6.87 % | 21.48 % (seed unique) | 10.10 % (seed unique) | 18.28 % (seed unique) | 26.52 % (seed unique) | 28.12 % (seed unique) | 19.22 ± 1.24 % |
| DoS Slowhttptest | fidelite_rf_naturelle_avant | 2.63 ± 0.18 %  | 1.48 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 2.88 % (seed unique)  | 3.03 ± 0.47 %  |
| DoS Slowhttptest | fidelite_rf_naturelle_apres | 2.80 ± 0.54 %  | 1.60 % (seed unique)  | 0.02 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 3.48 % (seed unique)  | 3.23 ± 0.41 %  |
| moyenne_rares    | fidelite_rf_avant           | 33.22 ± 1.83 % | 30.01 % (seed unique) | 28.40 % (seed unique) | 32.96 % (seed unique) | 35.03 % (seed unique) | 32.41 % (seed unique) | 30.70 ± 0.14 % |
| moyenne_rares    | fidelite_rf_apres           | 33.18 ± 1.77 % | 30.50 % (seed unique) | 28.67 % (seed unique) | 33.37 % (seed unique) | 35.43 % (seed unique) | 32.90 % (seed unique) | 31.26 ± 0.03 % |
| moyenne_rares    | fidelite_rf_naturelle_avant | 1.89 ± 0.05 %  | 1.37 % (seed unique)  | 1.00 % (seed unique)  | 0.39 % (seed unique)  | 0.11 % (seed unique)  | 2.39 % (seed unique)  | 1.85 ± 0.74 %  |
| moyenne_rares    | fidelite_rf_naturelle_apres | 1.91 ± 0.28 %  | 1.33 % (seed unique)  | 0.89 % (seed unique)  | 0.39 % (seed unique)  | 0.10 % (seed unique)  | 2.39 % (seed unique)  | 1.99 ± 0.71 %  |

## Diversité (σ_gén/σ_réel) et copies (DCR au train), avant réparation

| classe           | métrique             | A             | B                    | C_aux_l0p1           | C_aux_l0p5           | C_aux_l1p0           | C_proj               | B_recon       |
|:-----------------|:---------------------|:--------------|:---------------------|:---------------------|:---------------------|:---------------------|:---------------------|:--------------|
| Bot              | diversite_avant      | 0.82 ± 0.03   | 0.82 (seed unique)   | 0.75 (seed unique)   | 0.78 (seed unique)   | 0.87 (seed unique)   | 0.77 (seed unique)   | 0.82 ± 0.01   |
| Bot              | quasi_copies_avant   | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 ± 0.00 % |
| Bot              | copies_exactes_avant | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 ± 0.00 % |
| Bot              | dcr_mediane_avant    | 1.02 ± 0.01   | 1.06 (seed unique)   | 0.94 (seed unique)   | 1.13 (seed unique)   | 1.45 (seed unique)   | 1.08 (seed unique)   | 1.02 ± 0.06   |
| PortScan         | diversite_avant      | 0.59 ± 0.02   | 0.61 (seed unique)   | 0.53 (seed unique)   | 0.50 (seed unique)   | 0.54 (seed unique)   | 0.57 (seed unique)   | 0.57 ± 0.01   |
| PortScan         | quasi_copies_avant   | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 ± 0.00 % |
| PortScan         | copies_exactes_avant | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 ± 0.00 % |
| PortScan         | dcr_mediane_avant    | 1.33 ± 0.06   | 1.32 (seed unique)   | 1.24 (seed unique)   | 1.27 (seed unique)   | 1.30 (seed unique)   | 1.32 (seed unique)   | 1.31 ± 0.04   |
| DoS Slowhttptest | diversite_avant      | 0.61 ± 0.06   | 0.62 (seed unique)   | 0.65 (seed unique)   | 0.60 (seed unique)   | 0.52 (seed unique)   | 0.59 (seed unique)   | 0.62 ± 0.05   |
| DoS Slowhttptest | quasi_copies_avant   | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 ± 0.00 % |
| DoS Slowhttptest | copies_exactes_avant | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 ± 0.00 % |
| DoS Slowhttptest | dcr_mediane_avant    | 1.51 ± 0.15   | 1.47 (seed unique)   | 1.71 (seed unique)   | 2.11 (seed unique)   | 2.23 (seed unique)   | 1.39 (seed unique)   | 1.54 ± 0.18   |
| moyenne_rares    | diversite_avant      | 0.67 ± 0.04   | 0.68 (seed unique)   | 0.65 (seed unique)   | 0.63 (seed unique)   | 0.64 (seed unique)   | 0.65 (seed unique)   | 0.67 ± 0.01   |
| moyenne_rares    | quasi_copies_avant   | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 ± 0.00 % |
| moyenne_rares    | copies_exactes_avant | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 % (seed unique) | 0.00 ± 0.00 % |
| moyenne_rares    | dcr_mediane_avant    | 1.29 ± 0.07   | 1.28 (seed unique)   | 1.30 (seed unique)   | 1.50 (seed unique)   | 1.66 (seed unique)   | 1.26 (seed unique)   | 1.29 ± 0.05   |

## Violations avant réparation (≥ 1 erreur relative > 10 %)

| classe           | métrique                      | A               | B                      | C_aux_l0p1             | C_aux_l0p5             | C_aux_l1p0             | C_proj                 | B_recon         |
|:-----------------|:------------------------------|:----------------|:-----------------------|:-----------------------|:-----------------------|:-----------------------|:-----------------------|:----------------|
| Bot              | viol_gt10_egalites_imposees   | 99.94 ± 0.03 %  | 99.32 % (seed unique)  | 99.06 % (seed unique)  | 99.62 % (seed unique)  | 99.44 % (seed unique)  | 99.60 % (seed unique)  | 0.00 ± 0.00 %   |
| Bot              | viol_gt10_inegalites_imposees | 90.79 ± 2.98 %  | 88.02 % (seed unique)  | 89.46 % (seed unique)  | 91.44 % (seed unique)  | 97.86 % (seed unique)  | 84.74 % (seed unique)  | 87.40 ± 7.98 %  |
| Bot              | viol_gt10_surveiller          | 61.54 ± 4.89 %  | 60.82 % (seed unique)  | 55.54 % (seed unique)  | 73.22 % (seed unique)  | 59.32 % (seed unique)  | 46.10 % (seed unique)  | 61.12 ± 5.57 %  |
| Bot              | viol_taux_imposees_144        | 100.00 ± 0.00 % | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 ± 0.00 % |
| PortScan         | viol_gt10_egalites_imposees   | 99.28 ± 0.37 %  | 99.14 % (seed unique)  | 97.78 % (seed unique)  | 96.64 % (seed unique)  | 98.22 % (seed unique)  | 99.00 % (seed unique)  | 0.00 ± 0.00 %   |
| PortScan         | viol_gt10_inegalites_imposees | 99.41 ± 0.35 %  | 99.02 % (seed unique)  | 99.40 % (seed unique)  | 99.56 % (seed unique)  | 96.52 % (seed unique)  | 98.88 % (seed unique)  | 99.14 ± 0.51 %  |
| PortScan         | viol_gt10_surveiller          | 53.09 ± 2.33 %  | 47.28 % (seed unique)  | 48.82 % (seed unique)  | 42.72 % (seed unique)  | 42.82 % (seed unique)  | 32.32 % (seed unique)  | 42.00 ± 2.86 %  |
| PortScan         | viol_taux_imposees_144        | 100.00 ± 0.00 % | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 ± 0.00 % |
| DoS Slowhttptest | viol_gt10_egalites_imposees   | 90.10 ± 10.35 % | 89.42 % (seed unique)  | 79.56 % (seed unique)  | 85.74 % (seed unique)  | 95.26 % (seed unique)  | 86.84 % (seed unique)  | 0.00 ± 0.00 %   |
| DoS Slowhttptest | viol_gt10_inegalites_imposees | 98.45 ± 0.24 %  | 97.14 % (seed unique)  | 98.92 % (seed unique)  | 99.82 % (seed unique)  | 99.98 % (seed unique)  | 94.86 % (seed unique)  | 96.14 ± 1.24 %  |
| DoS Slowhttptest | viol_gt10_surveiller          | 48.26 ± 5.91 %  | 46.20 % (seed unique)  | 53.06 % (seed unique)  | 72.54 % (seed unique)  | 61.12 % (seed unique)  | 39.40 % (seed unique)  | 38.40 ± 8.82 %  |
| DoS Slowhttptest | viol_taux_imposees_144        | 100.00 ± 0.00 % | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 ± 0.00 % |
| moyenne_rares    | viol_gt10_egalites_imposees   | 96.44 ± 3.56 %  | 95.96 % (seed unique)  | 92.13 % (seed unique)  | 94.00 % (seed unique)  | 97.64 % (seed unique)  | 95.15 % (seed unique)  | 0.00 ± 0.00 %   |
| moyenne_rares    | viol_gt10_inegalites_imposees | 96.22 ± 0.96 %  | 94.73 % (seed unique)  | 95.93 % (seed unique)  | 96.94 % (seed unique)  | 98.12 % (seed unique)  | 92.83 % (seed unique)  | 94.23 ± 2.07 %  |
| moyenne_rares    | viol_gt10_surveiller          | 54.30 ± 4.38 %  | 51.43 % (seed unique)  | 52.47 % (seed unique)  | 62.83 % (seed unique)  | 54.42 % (seed unique)  | 39.27 % (seed unique)  | 47.17 ± 5.75 %  |
| moyenne_rares    | viol_taux_imposees_144        | 100.00 ± 0.00 % | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 % (seed unique) | 100.00 ± 0.00 % |

Le taux « ≥ 1 règle imposée cassée » sature avant réparation (sorties continues) : l'ampleur est la mesure discriminante. Détail par règle : `violations_par_regle.csv`.

## Anomalies IAT > durée (information, jamais imposées)

| classe           | métrique     | A              | B                     | C_aux_l0p1            | C_aux_l0p5            | C_aux_l1p0            | C_proj                | B_recon         |
|:-----------------|:-------------|:---------------|:----------------------|:----------------------|:----------------------|:----------------------|:----------------------|:----------------|
| Bot              | iat_taux_any | 71.01 ± 4.17 % | 69.96 % (seed unique) | 67.96 % (seed unique) | 77.28 % (seed unique) | 63.94 % (seed unique) | 56.84 % (seed unique) | 71.48 ± 3.00 %  |
| PortScan         | iat_taux_any | 63.05 ± 2.42 % | 61.28 % (seed unique) | 61.50 % (seed unique) | 53.66 % (seed unique) | 51.72 % (seed unique) | 56.70 % (seed unique) | 58.63 ± 1.34 %  |
| DoS Slowhttptest | iat_taux_any | 74.92 ± 2.94 % | 72.76 % (seed unique) | 78.04 % (seed unique) | 83.12 % (seed unique) | 74.54 % (seed unique) | 68.58 % (seed unique) | 76.83 ± 11.92 % |
| moyenne_rares    | iat_taux_any | 69.66 ± 1.22 % | 68.00 % (seed unique) | 69.17 % (seed unique) | 71.35 % (seed unique) | 63.40 % (seed unique) | 60.71 % (seed unique) | 68.98 ± 4.53 %  |

Référence du train réel : `reference_reelle_iat.json`.

## Coût des runs (lu dans les runs)

| modele     |   seed |   temps_s |   memoire_gpu_pic_alloue_mio |   parametres_generateur |   parametres_critique | appareil   |
|:-----------|-------:|----------:|-----------------------------:|------------------------:|----------------------:|:-----------|
| A          |     42 |     128.8 |                         30.3 |                  137247 |                123745 | Tesla T4   |
| B          |     42 |     139.7 |                         30.3 |                  137247 |                123745 | Tesla T4   |
| C_proj     |     42 |     137.7 |                         30.4 |                  137247 |                116609 | Tesla T4   |
| B_recon    |     42 |     148.7 |                         30.3 |                  137247 |                123745 | Tesla T4   |
| C_aux_l0p1 |     42 |     137.7 |                         30.8 |                  137247 |                123745 | Tesla T4   |
| C_aux_l0p5 |     42 |     138.0 |                         30.8 |                  137247 |                123745 | Tesla T4   |
| C_aux_l1p0 |     42 |     136.4 |                         30.8 |                  137247 |                123745 | Tesla T4   |
| A          |     43 |     127.2 |                         30.3 |                  137247 |                123745 | Tesla T4   |
| B_recon    |     43 |     149.4 |                         30.3 |                  137247 |                123745 | Tesla T4   |

Figures : `figures/01_fidelite_avant_apres.png`, `02_violations_ampleur.png`, `03_diversite_copies.png`, `04_sigma_par_variable.png`.

## Candidats C_aux (classification auxiliaire) — NON RETENUS par la règle de la tâche 5

Les colonnes `C_aux_l…` sont les trois λ_cls de la tâche 5 (seed 42, au λ_plaus retenu), mesurés avec exactement le même protocole que les autres modèles. Ils sont **candidats C_aux, non retenus par la règle** (aucun n'est admissible : voir `calibration_cls/tableau.md`) ; ils sont reportés parce que la classification auxiliaire est la contribution centrale demandée. Seed unique : résultat non définitif.

| classe           | métrique                      | A               | B                     | C_aux_l0p1            | C_aux_l0p5            | C_aux_l1p0            |
|:-----------------|:------------------------------|:----------------|:----------------------|:----------------------|:----------------------|:----------------------|
| Bot              | fidelite_rf_avant             | 0.82 ± 0.62 %   | 0.20 % (seed unique)  | 1.06 % (seed unique)  | 0.06 % (seed unique)  | 0.38 % (seed unique)  |
| Bot              | fidelite_rf_apres             | 0.76 ± 0.54 %   | 0.10 % (seed unique)  | 1.54 % (seed unique)  | 0.16 % (seed unique)  | 0.34 % (seed unique)  |
| Bot              | fidelite_rf_naturelle_avant   | 0.00 ± 0.00 %   | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  |
| Bot              | fidelite_rf_naturelle_apres   | 0.00 ± 0.00 %   | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  |
| Bot              | diversite_avant               | 0.82 ± 0.03     | 0.82 (seed unique)    | 0.75 (seed unique)    | 0.78 (seed unique)    | 0.87 (seed unique)    |
| Bot              | diversite_apres               | 0.83 ± 0.03     | 0.83 (seed unique)    | 0.76 (seed unique)    | 0.78 (seed unique)    | 0.86 (seed unique)    |
| Bot              | quasi_copies_apres            | 0.00 ± 0.00 %   | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  |
| Bot              | viol_gt10_egalites_imposees   | 99.94 ± 0.03 %  | 99.32 % (seed unique) | 99.06 % (seed unique) | 99.62 % (seed unique) | 99.44 % (seed unique) |
| Bot              | viol_gt10_inegalites_imposees | 90.79 ± 2.98 %  | 88.02 % (seed unique) | 89.46 % (seed unique) | 91.44 % (seed unique) | 97.86 % (seed unique) |
| PortScan         | fidelite_rf_avant             | 74.40 ± 1.19 %  | 70.14 % (seed unique) | 74.56 % (seed unique) | 81.76 % (seed unique) | 79.42 % (seed unique) |
| PortScan         | fidelite_rf_apres             | 74.26 ± 1.02 %  | 69.92 % (seed unique) | 74.36 % (seed unique) | 81.66 % (seed unique) | 79.44 % (seed unique) |
| PortScan         | fidelite_rf_naturelle_avant   | 3.04 ± 0.03 %   | 2.64 % (seed unique)  | 3.00 % (seed unique)  | 1.16 % (seed unique)  | 0.34 % (seed unique)  |
| PortScan         | fidelite_rf_naturelle_apres   | 2.92 ± 0.31 %   | 2.40 % (seed unique)  | 2.66 % (seed unique)  | 1.16 % (seed unique)  | 0.30 % (seed unique)  |
| PortScan         | diversite_avant               | 0.59 ± 0.02     | 0.61 (seed unique)    | 0.53 (seed unique)    | 0.50 (seed unique)    | 0.54 (seed unique)    |
| PortScan         | diversite_apres               | 0.61 ± 0.01     | 0.63 (seed unique)    | 0.56 (seed unique)    | 0.50 (seed unique)    | 0.53 (seed unique)    |
| PortScan         | quasi_copies_apres            | 0.00 ± 0.00 %   | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  |
| PortScan         | viol_gt10_egalites_imposees   | 99.28 ± 0.37 %  | 99.14 % (seed unique) | 97.78 % (seed unique) | 96.64 % (seed unique) | 98.22 % (seed unique) |
| PortScan         | viol_gt10_inegalites_imposees | 99.41 ± 0.35 %  | 99.02 % (seed unique) | 99.40 % (seed unique) | 99.56 % (seed unique) | 96.52 % (seed unique) |
| DoS Slowhttptest | fidelite_rf_avant             | 24.44 ± 7.30 %  | 19.68 % (seed unique) | 9.58 % (seed unique)  | 17.06 % (seed unique) | 25.30 % (seed unique) |
| DoS Slowhttptest | fidelite_rf_apres             | 24.52 ± 6.87 %  | 21.48 % (seed unique) | 10.10 % (seed unique) | 18.28 % (seed unique) | 26.52 % (seed unique) |
| DoS Slowhttptest | fidelite_rf_naturelle_avant   | 2.63 ± 0.18 %   | 1.48 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  |
| DoS Slowhttptest | fidelite_rf_naturelle_apres   | 2.80 ± 0.54 %   | 1.60 % (seed unique)  | 0.02 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  |
| DoS Slowhttptest | diversite_avant               | 0.61 ± 0.06     | 0.62 (seed unique)    | 0.65 (seed unique)    | 0.60 (seed unique)    | 0.52 (seed unique)    |
| DoS Slowhttptest | diversite_apres               | 0.61 ± 0.05     | 0.62 (seed unique)    | 0.66 (seed unique)    | 0.60 (seed unique)    | 0.51 (seed unique)    |
| DoS Slowhttptest | quasi_copies_apres            | 0.00 ± 0.00 %   | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  |
| DoS Slowhttptest | viol_gt10_egalites_imposees   | 90.10 ± 10.35 % | 89.42 % (seed unique) | 79.56 % (seed unique) | 85.74 % (seed unique) | 95.26 % (seed unique) |
| DoS Slowhttptest | viol_gt10_inegalites_imposees | 98.45 ± 0.24 %  | 97.14 % (seed unique) | 98.92 % (seed unique) | 99.82 % (seed unique) | 99.98 % (seed unique) |
| moyenne_rares    | fidelite_rf_avant             | 33.22 ± 1.83 %  | 30.01 % (seed unique) | 28.40 % (seed unique) | 32.96 % (seed unique) | 35.03 % (seed unique) |
| moyenne_rares    | fidelite_rf_apres             | 33.18 ± 1.77 %  | 30.50 % (seed unique) | 28.67 % (seed unique) | 33.37 % (seed unique) | 35.43 % (seed unique) |
| moyenne_rares    | fidelite_rf_naturelle_avant   | 1.89 ± 0.05 %   | 1.37 % (seed unique)  | 1.00 % (seed unique)  | 0.39 % (seed unique)  | 0.11 % (seed unique)  |
| moyenne_rares    | fidelite_rf_naturelle_apres   | 1.91 ± 0.28 %   | 1.33 % (seed unique)  | 0.89 % (seed unique)  | 0.39 % (seed unique)  | 0.10 % (seed unique)  |
| moyenne_rares    | diversite_avant               | 0.67 ± 0.04     | 0.68 (seed unique)    | 0.65 (seed unique)    | 0.63 (seed unique)    | 0.64 (seed unique)    |
| moyenne_rares    | diversite_apres               | 0.68 ± 0.03     | 0.70 (seed unique)    | 0.66 (seed unique)    | 0.63 (seed unique)    | 0.64 (seed unique)    |
| moyenne_rares    | quasi_copies_apres            | 0.00 ± 0.00 %   | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  | 0.00 % (seed unique)  |
| moyenne_rares    | viol_gt10_egalites_imposees   | 96.44 ± 3.56 %  | 95.96 % (seed unique) | 92.13 % (seed unique) | 94.00 % (seed unique) | 97.64 % (seed unique) |
| moyenne_rares    | viol_gt10_inegalites_imposees | 96.22 ± 0.96 %  | 94.73 % (seed unique) | 95.93 % (seed unique) | 96.94 % (seed unique) | 98.12 % (seed unique) |

## B_recon : taux de valeurs bornées (égalité non exacte)

| classe           | métrique        | B_recon       |
|:-----------------|:----------------|:--------------|
| Bot              | taux_bornes_max | 0.00 ± 0.00 % |
| PortScan         | taux_bornes_max | 0.00 ± 0.00 % |
| DoS Slowhttptest | taux_bornes_max | 0.00 ± 0.00 % |
| moyenne_rares    | taux_bornes_max | 0.00 ± 0.00 % |
