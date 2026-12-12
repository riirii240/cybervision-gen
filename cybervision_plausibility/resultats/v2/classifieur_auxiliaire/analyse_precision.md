# Précision du classifieur auxiliaire et fidélité RF des runs C_aux (généré par `outils/analyse_precision_aux.py`)

## Classifieur auxiliaire gelé, validation réelle (jamais le test)

| classe           |   vrais_flux_validation |   predits_comme_classe |   vrais_positifs |   BENIGN_predits_comme_classe |   part_des_faux_positifs_venant_de_BENIGN |   rappel |   precision |   benign_predits_par_vrai_flux |
|:-----------------|------------------------:|-----------------------:|-----------------:|------------------------------:|------------------------------------------:|---------:|------------:|-------------------------------:|
| Bot              |                     212 |                   5693 |              211 |                          5472 |                                    0.9982 |   0.9953 |     0.03706 |                         25.81  |
| PortScan         |                     388 |                   6040 |              376 |                          5650 |                                    0.9975 |   0.9691 |     0.06225 |                         14.56  |
| DoS Slowhttptest |                     161 |                   1485 |              159 |                          1322 |                                    0.997  |   0.9876 |     0.1071  |                          8.211 |

## Runs avec perte auxiliaire : le classifieur est satisfait, la forêt de fidélité non

| run                     |   rf_Bot |   rf_PortScan |   rf_DoS Slowhttptest |   rf_moyenne_rares |   exactitude_classifieur_sur_flux_generes_fin_entrainement |   perte_cls_fin_entrainement |
|:------------------------|---------:|--------------:|----------------------:|-------------------:|-----------------------------------------------------------:|-----------------------------:|
| B_cls_c2_lcls0p1_seed42 |   0.011  |        0.7412 |                0.0952 |             0.2825 |                                                     0.8923 |                       0.3961 |
| B_cls_c2_lcls0p5_seed42 |   0.0008 |        0.8178 |                0.1768 |             0.3318 |                                                     0.951  |                       0.1387 |
| B_cls_c2_lcls1p0_seed42 |   0.0046 |        0.7876 |                0.2334 |             0.3419 |                                                     0.9535 |                       0.1321 |

`exactitude_classifieur_sur_flux_generes…` = part des flux générés (étiquettes tirées sur les 11 classes) que le classifieur gelé classe dans la classe demandée, dernier point de la courbe d'entraînement. Les colonnes `rf_*` sont mesurées sur 5 000 flux par classe rare avec la forêt de fidélité (indépendante du classifieur).

**Hypothèse (non démontrée).** Le classifieur reconnaît presque tous les vrais flux rares (rappel ≥ 0,96) mais classe aussi en classe rare une part non négligeable des vrais BENIGN (précision 3,7 % / 6,2 % / 10,7 %) : sa région « Bot » (« PortScan », « DoS Slowhttptest ») est donc beaucoup plus large que la classe réelle. Un générateur peut atteindre une exactitude de 89 à 95 % face à ce classifieur en produisant des flux dans cette région large, sans ressembler aux vrais flux rares tels que la forêt les voit. Cela expliquerait que la perte auxiliaire fasse peu monter la fidélité RF. Un test de cette hypothèse (par ex. classifieur plus précis, ou mesure de la part des flux générés aussi classés rares par un second classifieur) n'a PAS été fait.
