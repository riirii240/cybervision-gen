## 12. Compléments de vérification (P1, demande du professeur)

### 12.1 Audit du split, des doublons et des fuites
Script : `scripts/audit_fuites.py` → `reports/audit_fuites.json`.

| Vérification | Résultat |
|:--|:--|
| Colonnes identifiantes (IP, ports, Flow ID, timestamp brut) dans les fichiers | aucune |
| Horodatages illisibles | 0 (train, val, test) |
| Ordre strict train < val < test dans chaque fenêtre (jour, label original) | **16 / 17** fenêtres |
| Doublons exacts (63 variables) à l'intérieur de chaque split | 0 |
| Doublons exacts entre splits (train∩val, train∩test, val∩test) | 0 |

- **Unité de partition.** La coupe 70/15/15 est faite dans chaque fenêtre (jour, label original), et non par fichier. À l'échelle d'un fichier, des flux de test d'une attaque peuvent donc précéder des flux de train BENIGN (par ex. jeudi matin). Ce n'est pas une fuite : `ts` n'est pas une variable du modèle, et l'ordre est respecté à l'intérieur de chaque classe.
- **Exception : Web Attack – Sql Injection** (21 flux : 15/3/3). Les flux tiennent sur 3 minutes (10:40–10:42) avec un horodatage à la minute, donc les splits partagent les minutes 10:41 et 10:42. Une coupe stricte est impossible. L'effet est négligeable, car la sous-classe pèse 1,4 % de la classe fusionnée « Web Attack ».
- **Ordre des lignes ≠ ordre du temps.** Dans les CSV d'origine, la corrélation entre le numéro de ligne et l'horodatage est faible (lundi 0,45, mardi 0,44, mercredi 0,65). Le split trie donc explicitement selon `ts` (puis `row_uid`), et jamais selon l'ordre des lignes.

### 12.2 Ajustements sur le train uniquement
Script : `scripts/verif_train_only.py` → `reports/verif_train_only.json`.

| Test | Résultat |
|:--|:--|
| Scaler réajusté sur le train seul vs `artifacts/scaler.json` | écart max **0,0** (identique) |
| Scaler réajusté sur train+val+test vs `artifacts/scaler.json` | écart max 0,30, 10 variables différentes |
| Train après normalisation | exactement dans [-1, 1] |
| Val / test après normalisation | val ∈ [-1,013 ; 1,094], test ∈ [-1 ; 1] (non écrêtés) |
| Sélection des variables (constantes, identiques, corrélation) | calculée sur le train seul (`features.select_features(train, …)`) ; aucune des 63 n'est constante sur le train |

La normalisation et la sélection n'utilisent donc ni la validation ni le test.

### 12.3 Classes par période
Voir le tableau de la section 4 (une ligne par fenêtre jour × attaque, avec les heures de coupe). En résumé, par jour :

| Jour | Classes présentes |
|:--|:--|
| Lundi 3/7 | BENIGN uniquement |
| Mardi 4/7 | BENIGN, FTP-Patator (9:17–10:30), SSH-Patator (14:09–15:11) |
| Mercredi 5/7 | BENIGN, DoS slowloris, DoS Slowhttptest, DoS Hulk, DoS GoldenEye (9:01–11:19) |
| Jeudi 6/7 (matin) | BENIGN, Web Attack : Brute Force, XSS, Sql Injection (9:15–10:42) |
| Vendredi 7/7 | BENIGN, Bot (9:34–12:59), PortScan (13:05–15:23), DDoS (15:56–16:16) |

**Point d'attention pour P4 :** l'alignement des coupes à la minute déséquilibre DoS Slowhttptest (val 161 / test 1 091) et DoS GoldenEye (2 015 / 775). Toute sélection sur la validation reste donc bruitée pour Slowhttptest.

### 12.4 Les 63 variables
`log` = log1p signé appliqué avant le min-max (56 variables sur 63). « Cellule » = position (ligne, colonne) dans la matrice 8×8.

| # | Cellule | Variable | Famille | Type | Entier | log | min train | max train |
|--:|:--:|:--|:--|:--|:--:|:--:|--:|--:|
| 0 | (0,0) | `flow_duration` | Flux global | count | oui | oui | 1 | 1.2e+08 |
| 1 | (0,1) | `flow_bytes_s` | Flux global | continuous | non | oui | 0 | 2.071e+09 |
| 2 | (0,2) | `flow_packets_s` | Flux global | continuous | non | oui | 0.0167 | 3e+06 |
| 3 | (0,3) | `down_up_ratio` | Flux global | count | oui | oui | 0 | 124 |
| 4 | (0,4) | `average_packet_size` | Flux global | continuous | non | oui | 0 | 3893 |
| 5 | (0,5) | `total_fwd_packets` | Sens aller (fwd) | count | oui | oui | 1 | 1.121e+05 |
| 6 | (0,6) | `total_length_of_fwd_packets` | Sens aller (fwd) | count | oui | oui | 0 | 1.29e+07 |
| 7 | (0,7) | `fwd_packet_length_max` | Sens aller (fwd) | count | oui | oui | 0 | 2.482e+04 |
| 8 | (1,0) | `fwd_packet_length_min` | Sens aller (fwd) | count | oui | oui | 0 | 2325 |
| 9 | (1,1) | `fwd_packet_length_mean` | Sens aller (fwd) | continuous | non | oui | 0 | 5941 |
| 10 | (1,2) | `fwd_packet_length_std` | Sens aller (fwd) | continuous | non | oui | 0 | 7126 |
| 11 | (1,3) | `fwd_header_length` | Sens aller (fwd) | count | oui | oui | 0 | 2.29e+06 |
| 12 | (1,4) | `fwd_packets_s` | Sens aller (fwd) | continuous | non | oui | 0.008478 | 3e+06 |
| 13 | (1,5) | `avg_fwd_segment_size` | Sens aller (fwd) | continuous | non | oui | 0 | 5941 |
| 14 | (1,6) | `subflow_fwd_bytes` | Sens aller (fwd) | count | oui | oui | 0 | 1.287e+07 |
| 15 | (1,7) | `init_win_bytes_forward` | Sens aller (fwd) | count | oui | oui | -1 | 6.554e+04 |
| 16 | (2,0) | `act_data_pkt_fwd` | Sens aller (fwd) | count | oui | oui | 0 | 1.083e+05 |
| 17 | (2,1) | `min_seg_size_forward` | Sens aller (fwd) | count | oui | oui | 0 | 138 |
| 18 | (2,2) | `total_backward_packets` | Sens retour (bwd) | count | oui | oui | 0 | 1.574e+05 |
| 19 | (2,3) | `total_length_of_bwd_packets` | Sens retour (bwd) | count | oui | oui | 0 | 3.99e+08 |
| 20 | (2,4) | `bwd_packet_length_max` | Sens retour (bwd) | count | oui | oui | 0 | 1.953e+04 |
| 21 | (2,5) | `bwd_packet_length_min` | Sens retour (bwd) | count | oui | oui | 0 | 2146 |
| 22 | (2,6) | `bwd_packet_length_mean` | Sens retour (bwd) | continuous | non | oui | 0 | 5800 |
| 23 | (2,7) | `bwd_packet_length_std` | Sens retour (bwd) | continuous | non | oui | 0 | 8195 |
| 24 | (3,0) | `bwd_header_length` | Sens retour (bwd) | count | oui | oui | 0 | 3.148e+06 |
| 25 | (3,1) | `bwd_packets_s` | Sens retour (bwd) | continuous | non | oui | 0 | 2e+06 |
| 26 | (3,2) | `avg_bwd_segment_size` | Sens retour (bwd) | continuous | non | oui | 0 | 5800 |
| 27 | (3,3) | `subflow_bwd_bytes` | Sens retour (bwd) | count | oui | oui | 0 | 3.994e+08 |
| 28 | (3,4) | `init_win_bytes_backward` | Sens retour (bwd) | count | oui | oui | -1 | 6.554e+04 |
| 29 | (3,5) | `min_packet_length` | Longueurs de paquets | count | oui | oui | 0 | 1448 |
| 30 | (3,6) | `max_packet_length` | Longueurs de paquets | count | oui | oui | 0 | 2.482e+04 |
| 31 | (3,7) | `packet_length_mean` | Longueurs de paquets | continuous | non | oui | 0 | 3337 |
| 32 | (4,0) | `packet_length_std` | Longueurs de paquets | continuous | non | oui | 0 | 4732 |
| 33 | (4,1) | `packet_length_variance` | Longueurs de paquets | continuous | non | oui | 0 | 2.24e+07 |
| 34 | (4,2) | `flow_iat_mean` | Inter-arrivées (IAT) | continuous | non | oui | 0.5 | 1.2e+08 |
| 35 | (4,3) | `flow_iat_std` | Inter-arrivées (IAT) | continuous | non | oui | 0 | 8.48e+07 |
| 36 | (4,4) | `flow_iat_max` | Inter-arrivées (IAT) | count | oui | oui | 1 | 1.2e+08 |
| 37 | (4,5) | `flow_iat_min` | Inter-arrivées (IAT) | count | oui | oui | 0 | 1.2e+08 |
| 38 | (4,6) | `fwd_iat_total` | Inter-arrivées (IAT) | count | oui | oui | 0 | 1.2e+08 |
| 39 | (4,7) | `fwd_iat_mean` | Inter-arrivées (IAT) | continuous | non | oui | 0 | 1.2e+08 |
| 40 | (5,0) | `fwd_iat_std` | Inter-arrivées (IAT) | continuous | non | oui | 0 | 8.46e+07 |
| 41 | (5,1) | `fwd_iat_max` | Inter-arrivées (IAT) | count | oui | oui | 0 | 1.2e+08 |
| 42 | (5,2) | `fwd_iat_min` | Inter-arrivées (IAT) | count | oui | oui | 0 | 1.2e+08 |
| 43 | (5,3) | `bwd_iat_total` | Inter-arrivées (IAT) | count | oui | oui | 0 | 1.2e+08 |
| 44 | (5,4) | `bwd_iat_mean` | Inter-arrivées (IAT) | continuous | non | oui | 0 | 1.2e+08 |
| 45 | (5,5) | `bwd_iat_std` | Inter-arrivées (IAT) | continuous | non | oui | 0 | 8.442e+07 |
| 46 | (5,6) | `bwd_iat_max` | Inter-arrivées (IAT) | count | oui | oui | 0 | 1.2e+08 |
| 47 | (5,7) | `bwd_iat_min` | Inter-arrivées (IAT) | count | oui | oui | 0 | 1.2e+08 |
| 48 | (6,0) | `fwd_psh_flags` | Drapeaux TCP | binary | oui | non | 0 | 1 |
| 49 | (6,1) | `fwd_urg_flags` | Drapeaux TCP | binary | oui | non | 0 | 1 |
| 50 | (6,2) | `fin_flag_count` | Drapeaux TCP | binary | oui | non | 0 | 1 |
| 51 | (6,3) | `rst_flag_count` | Drapeaux TCP | binary | oui | non | 0 | 1 |
| 52 | (6,4) | `psh_flag_count` | Drapeaux TCP | binary | oui | non | 0 | 1 |
| 53 | (6,5) | `ack_flag_count` | Drapeaux TCP | binary | oui | non | 0 | 1 |
| 54 | (6,6) | `urg_flag_count` | Drapeaux TCP | binary | oui | non | 0 | 1 |
| 55 | (6,7) | `active_mean` | Activité / inactivité | continuous | non | oui | 0 | 1.07e+08 |
| 56 | (7,0) | `active_std` | Activité / inactivité | continuous | non | oui | 0 | 7e+07 |
| 57 | (7,1) | `active_max` | Activité / inactivité | count | oui | oui | 0 | 1.07e+08 |
| 58 | (7,2) | `active_min` | Activité / inactivité | count | oui | oui | 0 | 1.07e+08 |
| 59 | (7,3) | `idle_mean` | Activité / inactivité | continuous | non | oui | 0 | 1.2e+08 |
| 60 | (7,4) | `idle_std` | Activité / inactivité | continuous | non | oui | 0 | 7.69e+07 |
| 61 | (7,5) | `idle_max` | Activité / inactivité | count | oui | oui | 0 | 1.2e+08 |
| 62 | (7,6) | `idle_min` | Activité / inactivité | count | oui | oui | 0 | 1.2e+08 |

### 12.5 Remplissage (padding) 8×8
- 63 variables pour 64 cellules : **une seule cellule de remplissage, la cellule (7,7)**, la dernière.
- Valeur fixe `pad_value = 0.0` ; `mask[7][7] = 0` dans `artifacts/matrix_layout.json`.
- 0,0 étant le **milieu** de l'intervalle [-1, 1], la cellule n'est pas une valeur « extrême ». Elle n'a aucune signification et ne doit jamais être apprise :
  - générateur (P2) : la sortie est multipliée par le masque, puis la cellule est forcée à 0,0 (`cybervision_gan/evaluation/generate.py`) ;
  - pertes : la cellule (7,7) doit être exclue des pertes (à vérifier par P2, tâche « exclusion du padding ») ;
  - évaluation (P4) : seules les 63 variables sont utilisées (tabulaire).
- Ordre des cellules = ordre sémantique (flux global → aller → retour → longueurs → IAT → drapeaux → activité). La représentation 8×8 n'a **aucune** structure spatiale physique.

### 12.6 Contraintes harmonisées P1 ↔ P3
Script : `scripts/harmoniser_contraintes.py` → `artifacts/contraintes_harmonisees.json` (**fichier de référence commun**) et `reports/contraintes_harmonisees.md`.

- Règle commune (celle de P3) : **gardée** si ≤ 1 % de violations sur le train réel, au total ET dans chaque classe cible (Bot, PortScan, DoS Slowhttptest) ; **à surveiller** si ≤ 1 % au total mais > 1 % dans une classe cible ; **écartée** si > 1 % au total.
- Résultat : **144 gardées, 2 à surveiller, 1 écartée** ; 0 désaccord avec le catalogue de P3 ; la réparation de P3 couvre exactement les relations gardées.
- Les 2 règles « à surveiller » (`flow_iat_max <= flow_duration`, `bwd_iat_total <= flow_duration`) restent marquées « reliable » dans `feature_schema.json` (critère P1 uniquement global) : c'est `contraintes_harmonisees.json` qui fait foi.

### 12.7 Anomalies temporelles (IAT > durée du flux)

| Relation | Violations (train) | Taux | Excès médian | Excès ≤ 1 ms |
|:--|--:|--:|--:|--:|
| `flow_iat_max <= flow_duration` | 4 783 | 0,31 % | 0,105 s | 0 % |
| `bwd_iat_total <= flow_duration` | 15 438 | 0,99 % | 0,236 s | 0 % |
| `fwd_iat_total <= flow_duration` | 38 789 | 2,49 % | 0,269 s | 0 % |

Ce ne sont pas des arrondis (aucun excès ≤ 1 ms) : ce sont des incohérences de calcul de CICFlowMeter, déjà signalées dans la littérature (Engelen et al., 2021). **Décision** : on ne corrige pas les données réelles, car ce serait inventer des valeurs ; on n'impose pas ces règles au générateur ; on les mesure sur le réel et sur le synthétique. Un générateur fidèle doit les reproduire, en particulier pour DoS Slowhttptest (jusqu'à 14 % des flux).

### 12.8 Régime réduit
Script : `scripts/verif_regime_reduit.py` → `data/processed/reduced/train_frac{0.01,0.05,0.1}.parquet` (non versionnés) et `reports/regime_reduit.json`.
Empreintes SHA-256 conformes au `MANIFEST.json` ; emboîtement 1 % ⊂ 5 % ⊂ 10 % vérifié ; 0 ligne de val ou de test ; effectifs identiques à la section 4. Le même sous-ensemble sert au générateur ET au classifieur.
