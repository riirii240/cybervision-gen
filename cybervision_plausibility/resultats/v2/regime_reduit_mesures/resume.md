# Régime réduit — copies et DCR (généré par `mesures_regime_reduit.py`)

Modèles : A et variante retenue (B_recon), seed 42 (seed unique : non définitif), `latest.pt`, génération graine 4242. DCR et quasi-copies mesurées contre le train RÉDUIT de la fraction ; fidélité RF = forêt du train complet ; colonnes « flux réels de validation » = repère d'un exemple non mémorisé.

## Mise en avant : fraction 1 % (20 flux Bot, 20 PortScan dans le train réduit)

| classe           | modele   |   flux_train |   DCR médiane (avant réparation) |   DCR médiane (après réparation) |   DCR médiane flux réels de validation |   copies exactes |   quasi-copies |   quasi-copies, flux réels de validation |   fidélité RF (avant) |   diversité (avant) |
|:-----------------|:---------|-------------:|---------------------------------:|---------------------------------:|---------------------------------------:|-----------------:|---------------:|-----------------------------------------:|----------------------:|--------------------:|
| Bot              | A        |           20 |                            1.518 |                            1.443 |                                 0.1279 |                0 |              0 |                                        0 |                0.0002 |              0.9814 |
| Bot              | B_recon  |           20 |                            1.481 |                            1.401 |                                 0.1279 |                0 |              0 |                                        0 |                0.0008 |              0.9529 |
| PortScan         | A        |           20 |                            1.26  |                            1.276 |                                 0.1395 |                0 |              0 |                                        0 |                0.7694 |              0.6467 |
| PortScan         | B_recon  |           20 |                            1.282 |                            1.28  |                                 0.1395 |                0 |              0 |                                        0 |                0.7466 |              0.686  |
| DoS Slowhttptest | A        |           40 |                            2.159 |                            2.149 |                                 0.6216 |                0 |              0 |                                        0 |                0.034  |              0.7148 |
| DoS Slowhttptest | B_recon  |           40 |                            2.128 |                            2.125 |                                 0.6216 |                0 |              0 |                                        0 |                0.0546 |              0.7201 |

Lecture : une DCR médiane des flux générés très inférieure à celle des flux réels de validation, ou un taux de quasi-copies élevé, indique une mémorisation des quelques flux d'entraînement.

## Fraction : plein

| classe           | modele   |   flux_train |   DCR médiane (avant réparation) |   DCR médiane (après réparation) |   DCR médiane flux réels de validation |   copies exactes |   quasi-copies |   quasi-copies, flux réels de validation |   fidélité RF (avant) |   diversité (avant) |
|:-----------------|:---------|-------------:|---------------------------------:|---------------------------------:|---------------------------------------:|-----------------:|---------------:|-----------------------------------------:|----------------------:|--------------------:|
| Bot              | A        |          991 |                            1.031 |                            1.011 |                              0.01636   |                0 |              0 |                                  0.01415 |                0.004  |              0.7973 |
| Bot              | B_recon  |          991 |                            1.065 |                            1.053 |                              0.01636   |                0 |              0 |                                  0.01415 |                0.0034 |              0.8326 |
| PortScan         | A        |         1209 |                            1.289 |                            1.281 |                              0.01164   |                0 |              0 |                                  0.01031 |                0.7324 |              0.5799 |
| PortScan         | B_recon  |         1209 |                            1.284 |                            1.272 |                              0.01164   |                0 |              0 |                                  0.01031 |                0.7314 |              0.5791 |
| DoS Slowhttptest | A        |         3976 |                            1.399 |                            1.356 |                              0.0006789 |                0 |              0 |                                  0.03727 |                0.2602 |              0.5684 |
| DoS Slowhttptest | B_recon  |         3976 |                            1.41  |                            1.36  |                              0.0006789 |                0 |              0 |                                  0.03727 |                0.1942 |              0.583  |

## Fraction : frac0p1

| classe           | modele   |   flux_train |   DCR médiane (avant réparation) |   DCR médiane (après réparation) |   DCR médiane flux réels de validation |   copies exactes |   quasi-copies |   quasi-copies, flux réels de validation |   fidélité RF (avant) |   diversité (avant) |
|:-----------------|:---------|-------------:|---------------------------------:|---------------------------------:|---------------------------------------:|-----------------:|---------------:|-----------------------------------------:|----------------------:|--------------------:|
| Bot              | A        |           99 |                            1.207 |                            1.164 |                                0.07014 |                0 |              0 |                                        0 |                0.0002 |              1.071  |
| Bot              | B_recon  |           99 |                            1.228 |                            1.183 |                                0.07014 |                0 |              0 |                                        0 |                0      |              1.059  |
| PortScan         | A        |          121 |                            1.37  |                            1.358 |                                0.04696 |                0 |              0 |                                        0 |                0.664  |              0.6485 |
| PortScan         | B_recon  |          121 |                            1.376 |                            1.356 |                                0.04696 |                0 |              0 |                                        0 |                0.6532 |              0.6568 |
| DoS Slowhttptest | A        |          398 |                            1.392 |                            1.349 |                                0.4461  |                0 |              0 |                                        0 |                0.157  |              0.5983 |
| DoS Slowhttptest | B_recon  |          398 |                            1.35  |                            1.309 |                                0.4461  |                0 |              0 |                                        0 |                0.1784 |              0.6049 |

## Fraction : frac0p05

| classe           | modele   |   flux_train |   DCR médiane (avant réparation) |   DCR médiane (après réparation) |   DCR médiane flux réels de validation |   copies exactes |   quasi-copies |   quasi-copies, flux réels de validation |   fidélité RF (avant) |   diversité (avant) |
|:-----------------|:---------|-------------:|---------------------------------:|---------------------------------:|---------------------------------------:|-----------------:|---------------:|-----------------------------------------:|----------------------:|--------------------:|
| Bot              | A        |           50 |                            1.269 |                            1.198 |                                 0.1279 |                0 |              0 |                                        0 |                0.0004 |              1.033  |
| Bot              | B_recon  |           50 |                            1.272 |                            1.191 |                                 0.1279 |                0 |              0 |                                        0 |                0      |              1.026  |
| PortScan         | A        |           60 |                            1.219 |                            1.227 |                                 0.0976 |                0 |              0 |                                        0 |                0.7156 |              0.5982 |
| PortScan         | B_recon  |           60 |                            1.185 |                            1.183 |                                 0.0976 |                0 |              0 |                                        0 |                0.718  |              0.6105 |
| DoS Slowhttptest | A        |          199 |                            1.38  |                            1.377 |                                 0.4461 |                0 |              0 |                                        0 |                0.0996 |              0.6007 |
| DoS Slowhttptest | B_recon  |          199 |                            1.347 |                            1.333 |                                 0.4461 |                0 |              0 |                                        0 |                0.1252 |              0.6041 |
