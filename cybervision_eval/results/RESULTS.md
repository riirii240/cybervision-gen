# CyberVision Gen — Évaluation (Personne 4)

_Généré automatiquement par `cvgen_eval`. Test = flux réels jamais utilisés pour entraîner ni pour choisir._

## 1. Protocole

- Partitions figées de la Personne 1 ; 63 variables ; 11 classes.
- Train réel plafonné à 200000 flux par classe (mêmes lignes pour tous les scénarios) ; 435411 flux utilisés.
- Classes rares : Bot, PortScan, DoS Slowhttptest ; **5000 exemples ajoutés par classe** pour SMOTE et pour chaque GAN.
- Synthétique principal : `synthetic_repaired.parquet` ; ablation : `synthetic_raw_inverse.parquet`.
- Random Forest (100 arbres, unités réelles) et MLP (256, 128) (espace normalisé P1), hyperparamètres fixes.
- Graines : [0, 1, 2] → moyenne ± écart-type.
- `Réel + poids` : RF avec poids de classes équilibrés, sans données ajoutées.

## 2. Résultats principaux (test réel)

### RF

| Scénario     | F1 macro        | F1 attaques     | F1 rares        | Exactitude équilibrée   | Fausses alertes BENIGN   |
|:-------------|:----------------|:----------------|:----------------|:------------------------|:-------------------------|
| Réel seul    | 0.8166 ± 0.0016 | 0.8000 ± 0.0018 | 0.5620 ± 0.0045 | 0.8600 ± 0.0015         | 0.0268 ± 0.0008          |
| Réel + poids | 0.8205 ± 0.0056 | 0.8041 ± 0.0061 | 0.5868 ± 0.0181 | 0.9107 ± 0.0022         | 0.0237 ± 0.0021          |
| Réel + SMOTE | 0.8218 ± 0.0020 | 0.8058 ± 0.0022 | 0.5779 ± 0.0066 | 0.8600 ± 0.0010         | 0.0263 ± 0.0004          |
| Réel + GAN A | 0.8205 ± 0.0019 | 0.8043 ± 0.0021 | 0.5785 ± 0.0074 | 0.8600 ± 0.0012         | 0.0263 ± 0.0003          |
| Réel + GAN B | 0.8144 ± 0.0010 | 0.7975 ± 0.0011 | 0.5614 ± 0.0011 | 0.8591 ± 0.0017         | 0.0257 ± 0.0005          |
| Réel + GAN C | 0.8169 ± 0.0029 | 0.8004 ± 0.0031 | 0.5695 ± 0.0034 | 0.8592 ± 0.0025         | 0.0267 ± 0.0009          |

### MLP

| Scénario     | F1 macro        | F1 attaques     | F1 rares        | Exactitude équilibrée   | Fausses alertes BENIGN   |
|:-------------|:----------------|:----------------|:----------------|:------------------------|:-------------------------|
| Réel seul    | 0.8095 ± 0.0526 | 0.7919 ± 0.0580 | 0.5743 ± 0.1904 | 0.8332 ± 0.0544         | 0.0200 ± 0.0150          |
| Réel + SMOTE | 0.7954 ± 0.0040 | 0.7765 ± 0.0048 | 0.5209 ± 0.0243 | 0.9005 ± 0.0129         | 0.0191 ± 0.0131          |
| Réel + GAN A | 0.7916 ± 0.0439 | 0.7730 ± 0.0478 | 0.5313 ± 0.1263 | 0.8161 ± 0.0230         | 0.0266 ± 0.0099          |
| Réel + GAN B | 0.8587 ± 0.0252 | 0.8459 ± 0.0270 | 0.7700 ± 0.0548 | 0.8674 ± 0.0339         | 0.0092 ± 0.0107          |
| Réel + GAN C | 0.8106 ± 0.0485 | 0.7933 ± 0.0534 | 0.5916 ± 0.1644 | 0.8424 ± 0.0447         | 0.0218 ± 0.0019          |

![F1 macro](figures/02_f1_macro_test.png)

![F1 rares](figures/03_f1_classes_rares_test.png)

## 3. Classes rares (test réel)

### RF

| Scénario     | Bot rappel      | Bot précision   | PortScan rappel   | PortScan précision   | DoS Slowhttptest rappel   | DoS Slowhttptest précision   |
|:-------------|:----------------|:----------------|:------------------|:---------------------|:--------------------------|:-----------------------------|
| Réel seul    | 0.4048 ± 0.0165 | 0.6605 ± 0.0198 | 0.8024 ± 0.0000   | 0.1935 ± 0.0077      | 0.9743 ± 0.0000           | 0.7896 ± 0.0070              |
| Réel + poids | 0.9476 ± 0.0247 | 0.4975 ± 0.0021 | 0.8024 ± 0.0000   | 0.1248 ± 0.0094      | 0.9743 ± 0.0000           | 0.8245 ± 0.0672              |
| Réel + SMOTE | 0.4095 ± 0.0082 | 0.6685 ± 0.0104 | 0.8024 ± 0.0000   | 0.1776 ± 0.0077      | 0.9743 ± 0.0000           | 0.8992 ± 0.0297              |
| Réel + GAN A | 0.4175 ± 0.0110 | 0.6641 ± 0.0153 | 0.8011 ± 0.0023   | 0.2200 ± 0.0068      | 0.9743 ± 0.0000           | 0.7992 ± 0.0414              |
| Réel + GAN B | 0.4286 ± 0.0095 | 0.6618 ± 0.0084 | 0.8024 ± 0.0000   | 0.2045 ± 0.0080      | 0.9743 ± 0.0000           | 0.7355 ± 0.0074              |
| Réel + GAN C | 0.4238 ± 0.0048 | 0.6743 ± 0.0091 | 0.8024 ± 0.0000   | 0.2043 ± 0.0040      | 0.9743 ± 0.0000           | 0.7734 ± 0.0113              |

![classes rares](figures/04_classes_rares_rf.png)

### MLP

| Scénario     | Bot rappel      | Bot précision   | PortScan rappel   | PortScan précision   | DoS Slowhttptest rappel   | DoS Slowhttptest précision   |
|:-------------|:----------------|:----------------|:------------------|:---------------------|:--------------------------|:-----------------------------|
| Réel seul    | 0.3175 ± 0.5499 | 0.2469 ± 0.4277 | 0.6746 ± 0.0228   | 0.6210 ± 0.1392      | 0.9801 ± 0.0029           | 0.6809 ± 0.0217              |
| Réel + SMOTE | 1.0000 ± 0.0000 | 0.3352 ± 0.0863 | 0.7879 ± 0.0114   | 0.1553 ± 0.0433      | 0.9820 ± 0.0064           | 0.6863 ± 0.0334              |
| Réel + GAN A | 0.1841 ± 0.2048 | 0.2481 ± 0.2370 | 0.7009 ± 0.0760   | 0.7320 ± 0.3539      | 0.9749 ± 0.0061           | 0.5923 ± 0.2421              |
| Réel + GAN B | 0.8190 ± 0.3052 | 0.6635 ± 0.0805 | 0.6864 ± 0.0023   | 0.9477 ± 0.0234      | 0.9707 ± 0.0056           | 0.6752 ± 0.0016              |
| Réel + GAN C | 0.4429 ± 0.4405 | 0.3837 ± 0.3297 | 0.7233 ± 0.0616   | 0.5579 ± 0.3661      | 0.9749 ± 0.0023           | 0.6887 ± 0.0268              |

![classes rares](figures/04_classes_rares_mlp.png)

## 4. Différences avec le réel seul (appariées par graine, test)

Règle fixée avant les résultats : **gain net** = positif pour toutes les graines et > 2 écarts-types.

| clf   | scenario     | metric   |   delta_mean |   delta_std |   wins |   n_seeds | verdict                 |
|:------|:-------------|:---------|-------------:|------------:|-------:|----------:|:------------------------|
| mlp   | Réel + SMOTE | F1 macro |      -0.0141 |      0.0503 |      2 |         3 | pas de différence nette |
| mlp   | Réel + GAN A | F1 macro |      -0.0179 |      0.0087 |      0 |         3 | perte nette             |
| mlp   | Réel + GAN B | F1 macro |       0.0491 |      0.0298 |      3 |         3 | pas de différence nette |
| mlp   | Réel + GAN C | F1 macro |       0.001  |      0.0171 |      1 |         3 | pas de différence nette |
| rf    | Réel + poids | F1 macro |       0.004  |      0.0061 |      2 |         3 | pas de différence nette |
| rf    | Réel + SMOTE | F1 macro |       0.0052 |      0.0036 |      3 |         3 | pas de différence nette |
| rf    | Réel + GAN A | F1 macro |       0.0039 |      0.0017 |      3 |         3 | gain net                |
| rf    | Réel + GAN B | F1 macro |      -0.0022 |      0.0006 |      0 |         3 | perte nette             |
| rf    | Réel + GAN C | F1 macro |       0.0003 |      0.0017 |      1 |         3 | pas de différence nette |
| mlp   | Réel + SMOTE | F1 rares |      -0.0534 |      0.1867 |      2 |         3 | pas de différence nette |
| mlp   | Réel + GAN A | F1 rares |      -0.043  |      0.0769 |      1 |         3 | pas de différence nette |
| mlp   | Réel + GAN B | F1 rares |       0.1957 |      0.1574 |      3 |         3 | pas de différence nette |
| mlp   | Réel + GAN C | F1 rares |       0.0173 |      0.0261 |      2 |         3 | pas de différence nette |
| rf    | Réel + poids | F1 rares |       0.0249 |      0.0207 |      3 |         3 | pas de différence nette |
| rf    | Réel + SMOTE | F1 rares |       0.0159 |      0.0111 |      3 |         3 | pas de différence nette |
| rf    | Réel + GAN A | F1 rares |       0.0166 |      0.0068 |      3 |         3 | gain net                |
| rf    | Réel + GAN B | F1 rares |      -0.0005 |      0.005  |      1 |         3 | pas de différence nette |
| rf    | Réel + GAN C | F1 rares |       0.0075 |      0.0044 |      3 |         3 | pas de différence nette |

## 5. Validation (sert aux choix, pas au bilan)

### RF

| Scénario     | F1 macro        | F1 attaques     | F1 rares        |
|:-------------|:----------------|:----------------|:----------------|
| Réel seul    | 0.8196 ± 0.0029 | 0.8032 ± 0.0031 | 0.4035 ± 0.0098 |
| Réel + poids | 0.8244 ± 0.0015 | 0.8085 ± 0.0015 | 0.4267 ± 0.0030 |
| Réel + SMOTE | 0.8210 ± 0.0008 | 0.8048 ± 0.0010 | 0.4061 ± 0.0031 |
| Réel + GAN A | 0.8209 ± 0.0014 | 0.8048 ± 0.0015 | 0.4068 ± 0.0031 |
| Réel + GAN B | 0.8194 ± 0.0018 | 0.8031 ± 0.0020 | 0.4018 ± 0.0062 |
| Réel + GAN C | 0.8208 ± 0.0008 | 0.8047 ± 0.0009 | 0.4072 ± 0.0023 |

### MLP

| Scénario     | F1 macro        | F1 attaques     | F1 rares        |
|:-------------|:----------------|:----------------|:----------------|
| Réel seul    | 0.7828 ± 0.0241 | 0.7627 ± 0.0266 | 0.3138 ± 0.1071 |
| Réel + SMOTE | 0.8028 ± 0.0027 | 0.7848 ± 0.0031 | 0.3759 ± 0.0207 |
| Réel + GAN A | 0.7604 ± 0.0327 | 0.7383 ± 0.0356 | 0.2360 ± 0.1200 |
| Réel + GAN B | 0.8080 ± 0.0294 | 0.7901 ± 0.0320 | 0.3998 ± 0.0814 |
| Réel + GAN C | 0.7923 ± 0.0204 | 0.7732 ± 0.0225 | 0.3309 ± 0.0744 |

## 6. Qualité des données synthétiques

Référence : train réel (violations) et validation réelle (fidélité du même juge). Violations = lignes violant ≥ 1 contrainte fiable du schéma P1.

| variante              | modèle       | classe           |   violations_% |    n |   copies_exactes_% |   quasi_copies_% |   wasserstein_moy |   fidélité_% |
|:----------------------|:-------------|:-----------------|---------------:|-----:|-------------------:|-----------------:|------------------:|-------------:|
| principale            | réel (train) | Bot              |          0     |  nan |                nan |              nan |           nan     |       41.509 |
| principale            | réel (train) | PortScan         |          3.391 |  nan |                nan |              nan |           nan     |       95.619 |
| principale            | réel (train) | DoS Slowhttptest |          9.18  |  nan |                nan |              nan |           nan     |       69.565 |
| principale            | A            | Bot              |         85.78  | 5000 |                  0 |                0 |             0.023 |        2.18  |
| principale            | A            | PortScan         |         43.5   | 5000 |                  0 |                0 |             0.026 |       79.78  |
| principale            | A            | DoS Slowhttptest |         19.42  | 5000 |                  0 |                0 |             0.059 |       25.78  |
| principale            | B            | Bot              |         37.78  | 5000 |                  0 |                0 |             0.019 |        3.16  |
| principale            | B            | PortScan         |         41.3   | 5000 |                  0 |                0 |             0.047 |       72.66  |
| principale            | B            | DoS Slowhttptest |         18.42  | 5000 |                  0 |                0 |             0.059 |       11.98  |
| principale            | C            | Bot              |         89.04  | 5000 |                  0 |                0 |             0.017 |        4.8   |
| principale            | C            | PortScan         |         55.22  | 5000 |                  0 |                0 |             0.053 |       65.66  |
| principale            | C            | DoS Slowhttptest |         33.7   | 5000 |                  0 |                0 |             0.053 |       21.68  |
| ablation (non réparé) | A            | Bot              |        100     | 5000 |                  0 |                0 |             0.023 |        2.34  |
| ablation (non réparé) | A            | PortScan         |        100     | 5000 |                  0 |                0 |             0.025 |       82.04  |
| ablation (non réparé) | A            | DoS Slowhttptest |        100     | 5000 |                  0 |                0 |             0.057 |       26.16  |
| ablation (non réparé) | B            | Bot              |        100     | 5000 |                  0 |                0 |             0.019 |        3.32  |
| ablation (non réparé) | B            | PortScan         |        100     | 5000 |                  0 |                0 |             0.047 |       74.1   |
| ablation (non réparé) | B            | DoS Slowhttptest |        100     | 5000 |                  0 |                0 |             0.058 |       12.7   |
| ablation (non réparé) | C            | Bot              |        100     | 5000 |                  0 |                0 |             0.017 |        6.12  |
| ablation (non réparé) | C            | PortScan         |        100     | 5000 |                  0 |                0 |             0.052 |       67.46  |
| ablation (non réparé) | C            | DoS Slowhttptest |        100     | 5000 |                  0 |                0 |             0.052 |       22.2   |

![qualité](figures/01_qualite_synthetique.png)

## 7. Ablation : synthétique non réparé (RF, test)

Même protocole avec la sortie brute du GAN ; à comparer aux lignes `Réel + GAN` du RF (section 2).

| scenario   |   ('macro_f1', 'mean') |   ('macro_f1', 'std') |   ('macro_f1_targets', 'mean') |   ('macro_f1_targets', 'std') |
|:-----------|-----------------------:|----------------------:|-------------------------------:|------------------------------:|
| gan_A      |                 0.8188 |                0.0003 |                         0.5715 |                        0.0034 |
| gan_B      |                 0.8168 |                0.0019 |                         0.5636 |                        0.0082 |
| gan_C      |                 0.8176 |                0.0009 |                         0.568  |                        0.0039 |

## 8. Analyse des échecs (RF, test)

Scénario d'augmentation choisi sur la **validation** : Réel + GAN C.

![confusions](figures/05_confusions_rf.png)

### Erreurs principales par classe rare

| scénario     | classe           |   manqués_total | manqués_vers   |   n_manqués_vers |   fausses_alertes_total | fausses_alertes_depuis   |   n_fausses_alertes_depuis |
|:-------------|:-----------------|----------------:|:---------------|-----------------:|------------------------:|:-------------------------|---------------------------:|
| Réel seul    | Bot              |           125   | BENIGN         |            125   |                    43.7 | BENIGN                   |                       43.7 |
| Réel seul    | PortScan         |            50   | BENIGN         |             47   |                   847.3 | DoS Hulk                 |                      845.3 |
| Réel seul    | DoS Slowhttptest |            28   | BENIGN         |             19   |                   283.3 | DoS slowloris            |                      247   |
| Réel + poids | Bot              |            11   | BENIGN         |             11   |                   201   | BENIGN                   |                      201   |
| Réel + poids | PortScan         |            50   | BENIGN         |             47   |                  1429   | DoS Hulk                 |                     1421.3 |
| Réel + poids | DoS Slowhttptest |            28   | BENIGN         |             18.3 |                   232.3 | DoS slowloris            |                      187.3 |
| Réel + SMOTE | Bot              |           124   | BENIGN         |            124   |                    42.7 | BENIGN                   |                       42.7 |
| Réel + SMOTE | PortScan         |            50   | BENIGN         |             47   |                   941.7 | DoS Hulk                 |                      938.3 |
| Réel + SMOTE | DoS Slowhttptest |            28   | BENIGN         |             19   |                   120   | DoS slowloris            |                       83.3 |
| Réel + GAN A | Bot              |           122.3 | BENIGN         |            122.3 |                    44.3 | BENIGN                   |                       44.3 |
| Réel + GAN A | PortScan         |            50.3 | BENIGN         |             47   |                   719   | DoS Hulk                 |                      715.3 |
| Réel + GAN A | DoS Slowhttptest |            28   | BENIGN         |             19   |                   269.3 | DoS slowloris            |                      233   |
| Réel + GAN B | Bot              |           120   | BENIGN         |            120   |                    46   | BENIGN                   |                       46   |
| Réel + GAN B | PortScan         |            50   | BENIGN         |             47   |                   790.7 | DoS Hulk                 |                      786.3 |
| Réel + GAN B | DoS Slowhttptest |            28   | BENIGN         |             19   |                   382.3 | DoS slowloris            |                      345.3 |
| Réel + GAN C | Bot              |           121   | BENIGN         |            121   |                    43   | BENIGN                   |                       43   |
| Réel + GAN C | PortScan         |            50   | BENIGN         |             47   |                   790.7 | DoS Hulk                 |                      785.7 |
| Réel + GAN C | DoS Slowhttptest |            28   | BENIGN         |             19   |                   311.7 | DoS slowloris            |                      276   |

### Variation du F1 par classe

|                  |   real_cw |   smote |   gan_A |   gan_B |   gan_C |
|:-----------------|----------:|--------:|--------:|--------:|--------:|
| BENIGN           |    0.0028 |  0.0002 |  0.0002 |  0.0008 |  0      |
| Bot              |    0.1505 |  0.0059 |  0.0107 |  0.0183 |  0.0186 |
| DDoS             |    0.0212 |  0.0021 |  0.0025 |  0.0058 |  0.0008 |
| DoS GoldenEye    |   -0.0058 |  0.0072 | -0.0025 | -0.0027 | -0.0011 |
| DoS Hulk         |   -0.0012 |  0.0004 |  0.0024 |  0.0021 |  0.0008 |
| DoS Slowhttptest |    0.0199 |  0.0628 |  0.0055 | -0.034  | -0.01   |
| DoS slowloris    |   -0.0033 |  0      | -0.0035 | -0.0205 | -0.0161 |
| FTP-Patator      |   -0.0032 |  0      | -0.0009 | -0.0004 | -0.0006 |
| PortScan         |   -0.0958 | -0.021  |  0.0335 |  0.0141 |  0.014  |
| SSH-Patator      |    0.0017 | -0      | -0.0029 | -0.0015 | -0.0008 |
| Web Attack       |   -0.0433 | -0.0003 | -0.0019 | -0.0065 | -0.0024 |

![delta](figures/06_delta_f1_par_classe_rf.png)

## 9. Synthèse

- **RF** : F1 macro réel seul = 0.8166 ; meilleur F1 rares : Réel + poids (0.5868 contre 0.5620).
  - Réel + poids : Δ F1 rares = +0.0249 ± 0.0207 → **pas de différence nette**.
  - Réel + SMOTE : Δ F1 rares = +0.0159 ± 0.0111 → **pas de différence nette**.
  - Réel + GAN A : Δ F1 rares = +0.0166 ± 0.0068 → **gain net**.
  - Réel + GAN B : Δ F1 rares = -0.0005 ± 0.0050 → **pas de différence nette**.
  - Réel + GAN C : Δ F1 rares = +0.0075 ± 0.0044 → **pas de différence nette**.
- **MLP** : F1 macro réel seul = 0.8095 ; meilleur F1 rares : Réel + GAN B (0.7700 contre 0.5743).
  - Réel + SMOTE : Δ F1 rares = -0.0534 ± 0.1867 → **pas de différence nette**.
  - Réel + GAN A : Δ F1 rares = -0.0430 ± 0.0769 → **pas de différence nette**.
  - Réel + GAN B : Δ F1 rares = +0.1957 ± 0.1574 → **pas de différence nette**.
  - Réel + GAN C : Δ F1 rares = +0.0173 ± 0.0261 → **pas de différence nette**.
- MLP : le meilleur GAN (Réel + GAN B) est au-dessus de SMOTE (+0.1957 contre -0.0534).
- RF : le meilleur GAN (Réel + GAN A) est au-dessus de SMOTE (+0.0166 contre +0.0159).
- Phrases générées à partir des chiffres : à relire et compléter avec l'analyse des échecs.

## 10. Limites

- GAN entraînés sur le train **complet** : pas d'évaluation valide en régime réduit sans les réentraîner.
- Un seul entraînement par GAN : la variabilité mesurée vient des classifieurs, pas des générateurs.
- « Réparé » ≠ entièrement conforme : la réparation P3 ne couvre pas 2 contraintes de durée jugées fiables par P1.
- Seuils de quasi-copie quasi nuls pour DoS slowloris et DoS Slowhttptest : seules les copies exactes y sont détectées.
- Une seule capture (CIC-IDS2017, 5 jours simulés) : pas de validation sur un autre réseau.
- Effectifs de test faibles pour les classes rares (Bot : 210, PortScan : 253, DoS Slowhttptest : 1091) : prudence sur les petits écarts.
- Grosses classes plafonnées dans le train (mémoire), identiquement pour tous les scénarios.