# Tâche 8 — comparaison finale (généré par `comparaison_finale.py` ; aucun chiffre recopié à la main)

Graines : [42, 43]. Génération `mesures_generation.generer_protocole` (graine 4242), checkpoint `latest.pt`. Moyenne ± écart-type (ddof = 1) ; « seed unique » = pas d'écart-type, résultat non définitif. Validation de DoS Slowhttptest bruitée (161 flux) : ne pas sur-interpréter cette classe.

Modèles absents : C_aux (seed 42), C_proj_aux (seed 42), C_aux (seed 43), C_proj (seed 43), C_proj_aux (seed 43)

## Fidélité RF (avant / après réparation)

RF équilibrée = règle de choix ; RF « distribution naturelle » = rapport seulement.

| classe           | métrique                    | A              | B              | C_aux_l0p1     | C_aux_l0p5            | C_aux_l1p0      | C_proj                | B_recon        |
|:-----------------|:----------------------------|:---------------|:---------------|:---------------|:----------------------|:----------------|:----------------------|:---------------|
| Bot              | fidelite_rf_avant           | 0.91 ± 0.72 %  | 0.31 ± 0.10 %  | 1.09 ± 0.01 %  | 0.08 % (seed unique)  | 0.25 ± 0.30 %   | 0.02 % (seed unique)  | 0.69 ± 0.49 %  |
| Bot              | fidelite_rf_apres           | 0.93 ± 0.61 %  | 0.36 ± 0.17 %  | 1.29 ± 0.10 %  | 0.22 % (seed unique)  | 0.36 ± 0.37 %   | 0.00 % (seed unique)  | 0.74 ± 0.54 %  |
| Bot              | fidelite_rf_naturelle_avant | 0.00 ± 0.00 %  | 0.00 ± 0.00 %  | 0.00 ± 0.00 %  | 0.00 % (seed unique)  | 0.00 ± 0.00 %   | 0.00 % (seed unique)  | 0.00 ± 0.00 %  |
| Bot              | fidelite_rf_naturelle_apres | 0.00 ± 0.00 %  | 0.00 ± 0.00 %  | 0.00 ± 0.00 %  | 0.00 % (seed unique)  | 0.00 ± 0.00 %   | 0.00 % (seed unique)  | 0.00 ± 0.00 %  |
| PortScan         | fidelite_rf_avant           | 74.06 ± 1.16 % | 71.56 ± 1.13 % | 74.25 ± 0.18 % | 81.78 % (seed unique) | 80.22 ± 2.06 %  | 70.22 % (seed unique) | 73.70 ± 0.79 % |
| PortScan         | fidelite_rf_apres           | 74.20 ± 1.36 % | 71.22 ± 0.99 % | 74.01 ± 0.07 % | 81.82 % (seed unique) | 80.65 ± 2.16 %  | 70.10 % (seed unique) | 73.78 ± 1.13 % |
| PortScan         | fidelite_rf_naturelle_avant | 4.17 ± 1.37 %  | 3.07 ± 0.49 %  | 2.74 ± 1.47 %  | 1.10 % (seed unique)  | 0.11 ± 0.13 %   | 4.22 % (seed unique)  | 3.69 ± 1.43 %  |
| PortScan         | fidelite_rf_naturelle_apres | 4.17 ± 1.51 %  | 2.90 ± 0.65 %  | 3.25 ± 1.32 %  | 1.52 % (seed unique)  | 0.24 ± 0.20 %   | 3.50 % (seed unique)  | 4.29 ± 1.26 %  |
| DoS Slowhttptest | fidelite_rf_avant           | 21.27 ± 6.72 % | 13.84 ± 8.40 % | 6.82 ± 3.82 %  | 17.68 % (seed unique) | 14.64 ± 12.30 % | 26.62 % (seed unique) | 18.50 ± 1.30 % |
| DoS Slowhttptest | fidelite_rf_apres           | 21.94 ± 6.87 % | 14.66 ± 8.82 % | 7.29 ± 4.29 %  | 18.38 % (seed unique) | 15.21 ± 12.71 % | 28.40 % (seed unique) | 19.39 ± 1.48 % |
| DoS Slowhttptest | fidelite_rf_naturelle_avant | 1.32 ± 0.17 %  | 0.48 ± 0.03 %  | 0.00 ± 0.00 %  | 0.00 % (seed unique)  | 0.00 ± 0.00 %   | 1.16 % (seed unique)  | 1.83 ± 0.47 %  |
| DoS Slowhttptest | fidelite_rf_naturelle_apres | 1.79 ± 0.58 %  | 0.65 ± 0.01 %  | 0.00 ± 0.00 %  | 0.00 % (seed unique)  | 0.00 ± 0.00 %   | 1.90 % (seed unique)  | 2.07 ± 0.35 %  |
| moyenne_rares    | fidelite_rf_avant           | 32.08 ± 1.61 % | 28.57 ± 2.39 % | 27.39 ± 1.22 % | 33.18 % (seed unique) | 31.70 ± 3.51 %  | 32.29 % (seed unique) | 30.96 ± 0.00 % |
| moyenne_rares    | fidelite_rf_apres           | 32.36 ± 1.64 % | 28.75 ± 2.56 % | 27.53 ± 1.42 % | 33.47 % (seed unique) | 32.07 ± 3.64 %  | 32.83 % (seed unique) | 31.30 ± 0.06 % |
| moyenne_rares    | fidelite_rf_naturelle_avant | 1.83 ± 0.51 %  | 1.18 ± 0.16 %  | 0.91 ± 0.49 %  | 0.37 % (seed unique)  | 0.04 ± 0.04 %   | 1.79 % (seed unique)  | 1.84 ± 0.32 %  |
| moyenne_rares    | fidelite_rf_naturelle_apres | 1.99 ± 0.70 %  | 1.18 ± 0.22 %  | 1.08 ± 0.44 %  | 0.51 % (seed unique)  | 0.08 ± 0.07 %   | 1.80 % (seed unique)  | 2.12 ± 0.30 %  |

## Diversité (σ_gén/σ_réel) et copies (DCR au train), avant réparation

| classe           | métrique             | A             | B             | C_aux_l0p1    | C_aux_l0p5           | C_aux_l1p0    | C_proj               | B_recon       |
|:-----------------|:---------------------|:--------------|:--------------|:--------------|:---------------------|:--------------|:---------------------|:--------------|
| Bot              | diversite_avant      | 0.82 ± 0.03   | 0.82 ± 0.00   | 0.74 ± 0.01   | 0.78 (seed unique)   | 0.92 ± 0.07   | 0.77 (seed unique)   | 0.82 ± 0.01   |
| Bot              | quasi_copies_avant   | 0.00 ± 0.00 % | 0.00 ± 0.00 % | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 ± 0.00 % |
| Bot              | copies_exactes_avant | 0.00 ± 0.00 % | 0.00 ± 0.00 % | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 ± 0.00 % |
| Bot              | dcr_mediane_avant    | 1.02 ± 0.01   | 1.04 ± 0.03   | 0.95 ± 0.02   | 1.13 (seed unique)   | 1.55 ± 0.15   | 1.08 (seed unique)   | 1.02 ± 0.06   |
| PortScan         | diversite_avant      | 0.59 ± 0.02   | 0.61 ± 0.01   | 0.54 ± 0.01   | 0.50 (seed unique)   | 0.53 ± 0.02   | 0.57 (seed unique)   | 0.57 ± 0.01   |
| PortScan         | quasi_copies_avant   | 0.00 ± 0.00 % | 0.00 ± 0.00 % | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 ± 0.00 % |
| PortScan         | copies_exactes_avant | 0.00 ± 0.00 % | 0.00 ± 0.00 % | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 ± 0.00 % |
| PortScan         | dcr_mediane_avant    | 1.33 ± 0.06   | 1.32 ± 0.00   | 1.27 ± 0.03   | 1.27 (seed unique)   | 1.37 ± 0.10   | 1.32 (seed unique)   | 1.31 ± 0.04   |
| DoS Slowhttptest | diversite_avant      | 0.61 ± 0.06   | 0.63 ± 0.02   | 0.65 ± 0.01   | 0.60 (seed unique)   | 0.56 ± 0.06   | 0.59 (seed unique)   | 0.62 ± 0.05   |
| DoS Slowhttptest | quasi_copies_avant   | 0.00 ± 0.00 % | 0.00 ± 0.00 % | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 ± 0.00 % |
| DoS Slowhttptest | copies_exactes_avant | 0.00 ± 0.00 % | 0.00 ± 0.00 % | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 ± 0.00 % |
| DoS Slowhttptest | dcr_mediane_avant    | 1.51 ± 0.15   | 1.58 ± 0.15   | 1.82 ± 0.16   | 2.11 (seed unique)   | 2.56 ± 0.46   | 1.39 (seed unique)   | 1.54 ± 0.18   |
| moyenne_rares    | diversite_avant      | 0.67 ± 0.04   | 0.69 ± 0.00   | 0.64 ± 0.00   | 0.63 (seed unique)   | 0.67 ± 0.04   | 0.65 (seed unique)   | 0.67 ± 0.01   |
| moyenne_rares    | quasi_copies_avant   | 0.00 ± 0.00 % | 0.00 ± 0.00 % | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 ± 0.00 % |
| moyenne_rares    | copies_exactes_avant | 0.00 ± 0.00 % | 0.00 ± 0.00 % | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 ± 0.00 % | 0.00 % (seed unique) | 0.00 ± 0.00 % |
| moyenne_rares    | dcr_mediane_avant    | 1.29 ± 0.07   | 1.31 ± 0.04   | 1.35 ± 0.07   | 1.50 (seed unique)   | 1.83 ± 0.24   | 1.26 (seed unique)   | 1.29 ± 0.05   |

## Violations avant réparation (≥ 1 erreur relative > 10 %)

| classe           | métrique                      | A               | B               | C_aux_l0p1      | C_aux_l0p5             | C_aux_l1p0      | C_proj                 | B_recon         |
|:-----------------|:------------------------------|:----------------|:----------------|:----------------|:-----------------------|:----------------|:-----------------------|:----------------|
| Bot              | viol_gt10_egalites_imposees   | 99.94 ± 0.03 %  | 99.53 ± 0.30 %  | 99.12 ± 0.08 %  | 99.62 % (seed unique)  | 99.61 ± 0.24 %  | 99.60 % (seed unique)  | 0.00 ± 0.00 %   |
| Bot              | viol_gt10_inegalites_imposees | 90.79 ± 2.98 %  | 83.61 ± 6.24 %  | 88.49 ± 1.37 %  | 91.44 % (seed unique)  | 98.54 ± 0.96 %  | 84.74 % (seed unique)  | 87.40 ± 7.98 %  |
| Bot              | viol_gt10_surveiller          | 61.54 ± 4.89 %  | 60.47 ± 0.49 %  | 65.88 ± 14.62 % | 73.22 % (seed unique)  | 69.07 ± 13.79 % | 46.10 % (seed unique)  | 61.12 ± 5.57 %  |
| Bot              | viol_taux_imposees_144        | 100.00 ± 0.00 % | 100.00 ± 0.00 % | 100.00 ± 0.00 % | 100.00 % (seed unique) | 100.00 ± 0.00 % | 100.00 % (seed unique) | 100.00 ± 0.00 % |
| PortScan         | viol_gt10_egalites_imposees   | 99.28 ± 0.37 %  | 99.00 ± 0.20 %  | 97.63 ± 0.21 %  | 96.64 % (seed unique)  | 98.10 ± 0.17 %  | 99.00 % (seed unique)  | 0.00 ± 0.00 %   |
| PortScan         | viol_gt10_inegalites_imposees | 99.41 ± 0.35 %  | 99.30 ± 0.40 %  | 99.43 ± 0.04 %  | 99.56 % (seed unique)  | 98.15 ± 2.31 %  | 98.88 % (seed unique)  | 99.14 ± 0.51 %  |
| PortScan         | viol_gt10_surveiller          | 53.09 ± 2.33 %  | 50.80 ± 4.98 %  | 55.06 ± 8.82 %  | 42.72 % (seed unique)  | 58.08 ± 21.58 % | 32.32 % (seed unique)  | 42.00 ± 2.86 %  |
| PortScan         | viol_taux_imposees_144        | 100.00 ± 0.00 % | 100.00 ± 0.00 % | 100.00 ± 0.00 % | 100.00 % (seed unique) | 100.00 ± 0.00 % | 100.00 % (seed unique) | 100.00 ± 0.00 % |
| DoS Slowhttptest | viol_gt10_egalites_imposees   | 90.10 ± 10.35 % | 88.46 ± 1.36 %  | 83.41 ± 5.44 %  | 85.74 % (seed unique)  | 97.51 ± 3.18 %  | 86.84 % (seed unique)  | 0.00 ± 0.00 %   |
| DoS Slowhttptest | viol_gt10_inegalites_imposees | 98.45 ± 0.24 %  | 96.83 ± 0.44 %  | 98.94 ± 0.03 %  | 99.82 % (seed unique)  | 99.83 ± 0.21 %  | 94.86 % (seed unique)  | 96.14 ± 1.24 %  |
| DoS Slowhttptest | viol_gt10_surveiller          | 48.26 ± 5.91 %  | 44.53 ± 2.36 %  | 55.18 ± 3.00 %  | 72.54 % (seed unique)  | 39.44 ± 30.66 % | 39.40 % (seed unique)  | 38.40 ± 8.82 %  |
| DoS Slowhttptest | viol_taux_imposees_144        | 100.00 ± 0.00 % | 100.00 ± 0.00 % | 100.00 ± 0.00 % | 100.00 % (seed unique) | 100.00 ± 0.00 % | 100.00 % (seed unique) | 100.00 ± 0.00 % |
| moyenne_rares    | viol_gt10_egalites_imposees   | 96.44 ± 3.56 %  | 95.66 ± 0.42 %  | 93.39 ± 1.77 %  | 94.00 % (seed unique)  | 98.41 ± 1.08 %  | 95.15 % (seed unique)  | 0.00 ± 0.00 %   |
| moyenne_rares    | viol_gt10_inegalites_imposees | 96.22 ± 0.96 %  | 93.25 ± 2.09 %  | 95.62 ± 0.43 %  | 96.94 % (seed unique)  | 98.84 ± 1.02 %  | 92.83 % (seed unique)  | 94.23 ± 2.07 %  |
| moyenne_rares    | viol_gt10_surveiller          | 54.30 ± 4.38 %  | 51.93 ± 0.71 %  | 58.71 ± 8.82 %  | 62.83 % (seed unique)  | 55.53 ± 1.57 %  | 39.27 % (seed unique)  | 47.17 ± 5.75 %  |
| moyenne_rares    | viol_taux_imposees_144        | 100.00 ± 0.00 % | 100.00 ± 0.00 % | 100.00 ± 0.00 % | 100.00 % (seed unique) | 100.00 ± 0.00 % | 100.00 % (seed unique) | 100.00 ± 0.00 % |

Le taux « ≥ 1 règle imposée cassée » sature avant réparation (sorties continues) : l'ampleur est la mesure discriminante. Détail par règle : `violations_par_regle.csv`.

## Anomalies IAT > durée (information, jamais imposées)

| classe           | métrique     | A              | B              | C_aux_l0p1     | C_aux_l0p5            | C_aux_l1p0      | C_proj                | B_recon         |
|:-----------------|:-------------|:---------------|:---------------|:---------------|:----------------------|:----------------|:----------------------|:----------------|
| Bot              | iat_taux_any | 71.01 ± 4.17 % | 70.73 ± 1.09 % | 74.74 ± 9.59 % | 77.28 % (seed unique) | 72.91 ± 12.69 % | 56.84 % (seed unique) | 71.48 ± 3.00 %  |
| PortScan         | iat_taux_any | 63.05 ± 2.42 % | 63.46 ± 3.08 % | 63.92 ± 3.42 % | 53.66 % (seed unique) | 66.94 ± 21.52 % | 56.70 % (seed unique) | 58.63 ± 1.34 %  |
| DoS Slowhttptest | iat_taux_any | 74.92 ± 2.94 % | 66.12 ± 9.39 % | 72.03 ± 8.50 % | 83.12 % (seed unique) | 60.52 ± 19.80 % | 68.58 % (seed unique) | 76.83 ± 11.92 % |
| moyenne_rares    | iat_taux_any | 69.66 ± 1.22 % | 66.77 ± 1.74 % | 70.23 ± 1.50 % | 71.35 % (seed unique) | 66.79 ± 4.80 %  | 60.71 % (seed unique) | 68.98 ± 4.53 %  |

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
| B          |     43 |     136.3 |                         30.3 |                  137247 |                123745 | Tesla T4   |
| B_recon    |     43 |     149.4 |                         30.3 |                  137247 |                123745 | Tesla T4   |
| C_aux_l0p1 |     43 |     137.4 |                         30.8 |                  137247 |                123745 | Tesla T4   |
| C_aux_l1p0 |     43 |     137.1 |                         30.8 |                  137247 |                123745 | Tesla T4   |

Figures : `figures/01_fidelite_avant_apres.png`, `02_violations_ampleur.png`, `03_diversite_copies.png`, `04_sigma_par_variable.png`.

## Candidats C_aux (classification auxiliaire) — NON RETENUS par la règle de la tâche 5

Les colonnes `C_aux_l…` sont les trois λ_cls de la tâche 5 (seed 42, au λ_plaus retenu), mesurés avec exactement le même protocole que les autres modèles. Ils sont **candidats C_aux, non retenus par la règle** (aucun n'est admissible : voir `calibration_cls/tableau.md`) ; ils sont reportés parce que la classification auxiliaire est la contribution centrale demandée. Seed unique : résultat non définitif.

| classe           | métrique                      | A               | B              | C_aux_l0p1     | C_aux_l0p5            | C_aux_l1p0      |
|:-----------------|:------------------------------|:----------------|:---------------|:---------------|:----------------------|:----------------|
| Bot              | fidelite_rf_avant             | 0.91 ± 0.72 %   | 0.31 ± 0.10 %  | 1.09 ± 0.01 %  | 0.08 % (seed unique)  | 0.25 ± 0.30 %   |
| Bot              | fidelite_rf_apres             | 0.93 ± 0.61 %   | 0.36 ± 0.17 %  | 1.29 ± 0.10 %  | 0.22 % (seed unique)  | 0.36 ± 0.37 %   |
| Bot              | fidelite_rf_naturelle_avant   | 0.00 ± 0.00 %   | 0.00 ± 0.00 %  | 0.00 ± 0.00 %  | 0.00 % (seed unique)  | 0.00 ± 0.00 %   |
| Bot              | fidelite_rf_naturelle_apres   | 0.00 ± 0.00 %   | 0.00 ± 0.00 %  | 0.00 ± 0.00 %  | 0.00 % (seed unique)  | 0.00 ± 0.00 %   |
| Bot              | diversite_avant               | 0.82 ± 0.03     | 0.82 ± 0.00    | 0.74 ± 0.01    | 0.78 (seed unique)    | 0.92 ± 0.07     |
| Bot              | diversite_apres               | 0.83 ± 0.03     | 0.83 ± 0.00    | 0.75 ± 0.01    | 0.78 (seed unique)    | 0.90 ± 0.06     |
| Bot              | quasi_copies_apres            | 0.00 ± 0.00 %   | 0.00 ± 0.00 %  | 0.00 ± 0.00 %  | 0.00 % (seed unique)  | 0.00 ± 0.00 %   |
| Bot              | viol_gt10_egalites_imposees   | 99.94 ± 0.03 %  | 99.53 ± 0.30 % | 99.12 ± 0.08 % | 99.62 % (seed unique) | 99.61 ± 0.24 %  |
| Bot              | viol_gt10_inegalites_imposees | 90.79 ± 2.98 %  | 83.61 ± 6.24 % | 88.49 ± 1.37 % | 91.44 % (seed unique) | 98.54 ± 0.96 %  |
| PortScan         | fidelite_rf_avant             | 74.06 ± 1.16 %  | 71.56 ± 1.13 % | 74.25 ± 0.18 % | 81.78 % (seed unique) | 80.22 ± 2.06 %  |
| PortScan         | fidelite_rf_apres             | 74.20 ± 1.36 %  | 71.22 ± 0.99 % | 74.01 ± 0.07 % | 81.82 % (seed unique) | 80.65 ± 2.16 %  |
| PortScan         | fidelite_rf_naturelle_avant   | 4.17 ± 1.37 %   | 3.07 ± 0.49 %  | 2.74 ± 1.47 %  | 1.10 % (seed unique)  | 0.11 ± 0.13 %   |
| PortScan         | fidelite_rf_naturelle_apres   | 4.17 ± 1.51 %   | 2.90 ± 0.65 %  | 3.25 ± 1.32 %  | 1.52 % (seed unique)  | 0.24 ± 0.20 %   |
| PortScan         | diversite_avant               | 0.59 ± 0.02     | 0.61 ± 0.01    | 0.54 ± 0.01    | 0.50 (seed unique)    | 0.53 ± 0.02     |
| PortScan         | diversite_apres               | 0.61 ± 0.01     | 0.63 ± 0.01    | 0.56 ± 0.00    | 0.50 (seed unique)    | 0.53 ± 0.00     |
| PortScan         | quasi_copies_apres            | 0.00 ± 0.00 %   | 0.00 ± 0.00 %  | 0.00 ± 0.00 %  | 0.00 % (seed unique)  | 0.00 ± 0.00 %   |
| PortScan         | viol_gt10_egalites_imposees   | 99.28 ± 0.37 %  | 99.00 ± 0.20 % | 97.63 ± 0.21 % | 96.64 % (seed unique) | 98.10 ± 0.17 %  |
| PortScan         | viol_gt10_inegalites_imposees | 99.41 ± 0.35 %  | 99.30 ± 0.40 % | 99.43 ± 0.04 % | 99.56 % (seed unique) | 98.15 ± 2.31 %  |
| DoS Slowhttptest | fidelite_rf_avant             | 21.27 ± 6.72 %  | 13.84 ± 8.40 % | 6.82 ± 3.82 %  | 17.68 % (seed unique) | 14.64 ± 12.30 % |
| DoS Slowhttptest | fidelite_rf_apres             | 21.94 ± 6.87 %  | 14.66 ± 8.82 % | 7.29 ± 4.29 %  | 18.38 % (seed unique) | 15.21 ± 12.71 % |
| DoS Slowhttptest | fidelite_rf_naturelle_avant   | 1.32 ± 0.17 %   | 0.48 ± 0.03 %  | 0.00 ± 0.00 %  | 0.00 % (seed unique)  | 0.00 ± 0.00 %   |
| DoS Slowhttptest | fidelite_rf_naturelle_apres   | 1.79 ± 0.58 %   | 0.65 ± 0.01 %  | 0.00 ± 0.00 %  | 0.00 % (seed unique)  | 0.00 ± 0.00 %   |
| DoS Slowhttptest | diversite_avant               | 0.61 ± 0.06     | 0.63 ± 0.02    | 0.65 ± 0.01    | 0.60 (seed unique)    | 0.56 ± 0.06     |
| DoS Slowhttptest | diversite_apres               | 0.61 ± 0.05     | 0.64 ± 0.02    | 0.65 ± 0.01    | 0.60 (seed unique)    | 0.57 ± 0.08     |
| DoS Slowhttptest | quasi_copies_apres            | 0.00 ± 0.00 %   | 0.00 ± 0.00 %  | 0.00 ± 0.00 %  | 0.00 % (seed unique)  | 0.00 ± 0.00 %   |
| DoS Slowhttptest | viol_gt10_egalites_imposees   | 90.10 ± 10.35 % | 88.46 ± 1.36 % | 83.41 ± 5.44 % | 85.74 % (seed unique) | 97.51 ± 3.18 %  |
| DoS Slowhttptest | viol_gt10_inegalites_imposees | 98.45 ± 0.24 %  | 96.83 ± 0.44 % | 98.94 ± 0.03 % | 99.82 % (seed unique) | 99.83 ± 0.21 %  |
| moyenne_rares    | fidelite_rf_avant             | 32.08 ± 1.61 %  | 28.57 ± 2.39 % | 27.39 ± 1.22 % | 33.18 % (seed unique) | 31.70 ± 3.51 %  |
| moyenne_rares    | fidelite_rf_apres             | 32.36 ± 1.64 %  | 28.75 ± 2.56 % | 27.53 ± 1.42 % | 33.47 % (seed unique) | 32.07 ± 3.64 %  |
| moyenne_rares    | fidelite_rf_naturelle_avant   | 1.83 ± 0.51 %   | 1.18 ± 0.16 %  | 0.91 ± 0.49 %  | 0.37 % (seed unique)  | 0.04 ± 0.04 %   |
| moyenne_rares    | fidelite_rf_naturelle_apres   | 1.99 ± 0.70 %   | 1.18 ± 0.22 %  | 1.08 ± 0.44 %  | 0.51 % (seed unique)  | 0.08 ± 0.07 %   |
| moyenne_rares    | diversite_avant               | 0.67 ± 0.04     | 0.69 ± 0.00    | 0.64 ± 0.00    | 0.63 (seed unique)    | 0.67 ± 0.04     |
| moyenne_rares    | diversite_apres               | 0.68 ± 0.03     | 0.70 ± 0.00    | 0.66 ± 0.01    | 0.63 (seed unique)    | 0.67 ± 0.04     |
| moyenne_rares    | quasi_copies_apres            | 0.00 ± 0.00 %   | 0.00 ± 0.00 %  | 0.00 ± 0.00 %  | 0.00 % (seed unique)  | 0.00 ± 0.00 %   |
| moyenne_rares    | viol_gt10_egalites_imposees   | 96.44 ± 3.56 %  | 95.66 ± 0.42 % | 93.39 ± 1.77 % | 94.00 % (seed unique) | 98.41 ± 1.08 %  |
| moyenne_rares    | viol_gt10_inegalites_imposees | 96.22 ± 0.96 %  | 93.25 ± 2.09 % | 95.62 ± 0.43 % | 96.94 % (seed unique) | 98.84 ± 1.02 %  |

## B_recon : taux de valeurs bornées (égalité non exacte)

| classe           | métrique        | B_recon       |
|:-----------------|:----------------|:--------------|
| Bot              | taux_bornes_max | 0.00 ± 0.00 % |
| PortScan         | taux_bornes_max | 0.00 ± 0.00 % |
| DoS Slowhttptest | taux_bornes_max | 0.00 ± 0.00 % |
| moyenne_rares    | taux_bornes_max | 0.00 ± 0.00 % |
