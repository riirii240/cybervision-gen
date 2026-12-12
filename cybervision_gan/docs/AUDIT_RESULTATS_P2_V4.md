# Audit des résultats scientifiques P2 V4

Date de l'audit : 10 décembre 2026. Branche : `p2/ameliorations`.
Commit de référence : `3b46b921ebdf63411e54f7a705f2e5f692e1ed19`.

Cet audit est documentaire : aucun entraînement ni aucune génération n'a été
relancé, et le jeu de test réservé n'a pas été consulté. Les archives ont été
extraites dans un répertoire temporaire hors du dépôt. Les checkpoints, archives
et Parquet n'ont pas été ajoutés à Git.

## Pièces auditées et intégrité

| Pièce | Taille | SHA-256 |
|---|---:|---|
| `CyberVision_P2_Resultats_Complets_V4.zip` | 149 174 449 octets | `f1613762b3b89b84c89e3aae4d00f2dd2cd51fa810ed3a9bf8d186693088f825` |
| `CyberVision_P2_Livraison_P4.zip` | 49 282 690 octets | `e9e846340ff5fd6d6bf40bdf6966ee8d034628132895cc290975d8fd82b2716c` |
| `cybervision-gen-p2-v4.ipynb` | 521 421 octets | `4cc4e31277564a1d6cd71438f3441fe7a209182ffc31d006afdb48a00e0cc844` |
| `Remarques_CyberVision.pdf` | 483 283 octets | `385307e6fa1de41e77aace62061582c2c7af75764ce2beea8d03ed0c65ac6605` |

Les deux ZIP passent leur contrôle CRC intégral. L'archive complète contient 93
fichiers ; la livraison P4 en contient 30. Les 30 fichiers de la livraison sont
identiques octet pour octet à leurs homologues dans l'archive complète.

Deux empreintes antérieures, affichées lors d'une création initiale sur Kaggle, ont
été communiquées séparément :

| Archive | SHA-256 initial Kaggle communiqué | SHA-256 du fichier actuellement audité |
|---|---|---|
| Résultats complets | `8127072c09d721ec7939933db484399b2600f1f78e129ec80c5d94e195e94049` | `f1613762b3b89b84c89e3aae4d00f2dd2cd51fa810ed3a9bf8d186693088f825` |
| Livraison P4 | `b3508da588c4544c141d59b604e241f23497b02287462f0235c47e327e28bc02` | `e9e846340ff5fd6d6bf40bdf6966ee8d034628132895cc290975d8fd82b2716c` |

Les fichiers portant les empreintes initiales ne sont plus disponibles. Une
comparaison binaire historique et l'attribution d'une cause sont donc impossibles.
Les archives actuellement disponibles sont cohérentes entre elles, passent leur CRC
et contiennent les mesures, provenances et exports décrits ci-dessous. La différence
d'empreinte est conservée comme anomalie de traçabilité, sans hypothèse non prouvée.

## Inventaire réellement disponible

L'archive complète contient :

- trois smoke tests GPU de 100 updates C (C0/C1/C2), avec configurations,
  résumés, métriques, courbes et six checkpoints ;
- trois calibrations de 10 000 updates C pour la seed 42, avec 10 points de
  validation et 100 points de pertes par configuration ;
- un entraînement C2 de 10 000 updates C pour la seed 43 ;
- 14 checkpoints `.pt` au total (`best.pt` et `latest.pt`) et sept courbes
  individuelles d'entraînement ;
- la comparaison C0/C1/C2, la comparaison des seeds 42/43 et leurs figures ;
- six fichiers de provenance, pour deux seeds et trois ratios ;
- 18 Parquet, soit trois représentations par couple seed/ratio ;
- le code source V4 embarqué, dont le commentaire ZIP porte le commit de
  référence, et les trois configurations effectives adaptées à Kaggle.

## Protocole commun et configurations effectives

Les quatre runs scientifiques sont déclarés `completed`, sans reprise, sur Tesla
T4 avec Python 3.13.16, PyTorch 2.11.0+cu130 et CUDA 13.0. Ils utilisent train et
validation uniquement : 63 variables, 11 classes, latent 128, embedding 32, batch
512, `n_critic=5`, GP 10, Adam `(0.0, 0.9)`, sampling équilibré, 10 000 updates C
et 2 000 updates G.

La validation est déterministe et identique pour tous les runs : seed 20261209,
seed latente 20261210, 161 observations distinctes par classe, 1 771 au total,
évaluation toutes les 1 000 updates C. Son empreinte est
`82563aecd418b50a3a3cc3d971132e3fb4a7ef324d05282bfb079d08931ff3be`.

| ID | Facteur étudié | LR G/C | Couches G | Couches C | Paramètres G + C |
|---|---|---:|---|---|---:|
| C0 | référence | 1e-4 | 256, 512, 512 | 512, 512, 256 | 914 432 |
| C1 | LR seul réduit | 5e-5 | 256, 512, 512 | 512, 512, 256 | 914 432 |
| C2 | capacité seule réduite | 1e-4 | 128, 256, 256 | 256, 256, 128 | 260 992 |

## Résultats C0/C1/C2

| ID | Seed | Distance finale | Meilleure distance (update) | Temps | Débit (ex./s) | Pic CUDA alloué | Pic réservé |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0 | 42 | 0.1138250679 | 0.1138250679 (10 000) | 87.487 s | 70 227.31 | 49.324 MiB | 56 MiB |
| C1 | 42 | 0.1467321925 | 0.1467321925 (10 000) | 86.813 s | 70 772.64 | 49.324 MiB | 56 MiB |
| C2 | 42 | 0.1047741771 | 0.1047741771 (10 000) | 88.399 s | 69 503.19 | 31.324 MiB | 56 MiB |
| C2 | 43 | 0.1137582660 | 0.1106271278 (9 000) | 89.948 s | 68 306.13 | 31.324 MiB | 38 MiB |

Les valeurs C0, C1, C2 seed 42 et C2 seed 43 correspondent aux quatre mesures
historiques fournies, à l'arrondi à six décimales. Rien n'indique dans les pièces
une nouvelle exécution aux résultats divergents : les valeurs précises des CSV,
résumés et sorties du notebook concordent. Les mesures historiques ne sont donc pas
remplacées.

C2 seed 42 réduit la distance finale de 0.0090508908 par rapport à C0, soit 7.95 %,
et de 0.0419580154 par rapport à C1, soit 28.59 %. Il utilise 653 440 paramètres de
moins que C0/C1 et 18 MiB de moins au pic CUDA alloué. Ces éléments justifient la
sélection de la configuration C2 selon le critère fixé avant l'export : distance de
validation à la frontière finale de 10 000 updates. Cette sélection ne prouve pas
à elle seule la plausibilité ni l'utilité aval.

Pour C2, la moyenne des distances finales des deux seeds est 0.1092662215 et
l'écart-type échantillonnal 0.0063527102. La seed 43 est 0.0089840889 (8.57 %) au-dessus
de la seed 42 à la frontière finale ; son meilleur point est à 9 000 updates. Les
exports utilisent néanmoins `latest.pt` à 10 000 updates, conformément au critère
de sélection final, et non une substitution silencieuse par `best.pt`.

## Checkpoints et provenance

Les SHA-256 recalculés des checkpoints C2 utilisés pour les générations concordent
avec les six fichiers de provenance :

- seed 42, `latest.pt` :
  `652fabe6e4edf3f02bf6bdd5a2d66cb5aeace7e3772c0df007492893dd378a47` ;
- seed 43, `latest.pt` :
  `60082ca7e5f42eec1395bec8d644070be576673601a2f961f17cfd7bd76b8a5c`.

La seed de génération est 4242. Les seeds dérivées par classe sont 4243 pour Bot,
4250 pour PortScan et 4247 pour DoS Slowhttptest. Chaque provenance enregistre la
configuration, la seed d'entraînement, le checkpoint, son empreinte, son compteur,
la distance finale, le ratio, les effectifs, l'ordre des 63 variables et l'encodage
des 11 labels. Aucun padding 8×8 n'est exporté.

## Ratios et validation des exports

Les effectifs réels train consignés sont 991 Bot, 1 209 PortScan et 3 976 DoS
Slowhttptest. La règle d'arrondi est `floor(ratio × effectif_train + 0.5)`.

| Ratio synthétique/réel | Bot | PortScan | DoS Slowhttptest | Total par seed |
|---:|---:|---:|---:|---:|
| 0.5 | 496 | 605 | 1 988 | 3 089 |
| 1 | 991 | 1 209 | 3 976 | 6 176 |
| 2 | 1 982 | 2 418 | 7 952 | 12 352 |

Le CSV archivé déclare `OK` pour les 18 exports : deux seeds × trois ratios × trois
représentations (`scaled`, `raw_inverse`, `postprocessed`). Chaque fichier est reconnu
comme Apache Parquet et le notebook exécuté conserve les assertions réussies sur le
nombre de lignes, les 65 colonnes (63 variables + `label` + `label_index`), l'ordre,
les effectifs de classes, l'absence de valeurs manquantes ou infinies et la cohérence
des SHA-256 de checkpoints. Cet audit local n'a pas réexécuté ces assertions faute de
charger une pile Parquet ; il vérifie leur trace, les métadonnées déclarées et la
présence des 18 fichiers sans inventer un second résultat.

## Notebook Kaggle intégré

Le notebook `notebooks/cybervision-gen-p2-v4.ipynb` est une copie octet pour octet
de la pièce fournie. Il conserve ses 25 cellules de code, dont 24 exécutées, leurs
sorties et les empreintes finales des deux archives. Les chemins sont propres au
dataset Kaggle `safiatirar/cybervision-gen-p2-v4-final`; les noms `.zip.bin`,
`train_scaled (1).parquet` et `val_scaled (1).parquet` doivent être adaptés si le
dataset est republié autrement.

Les dépendances sont contrôlées dans le notebook et couvertes par
`cybervision_gan/requirements.txt`, sauf PyTorch fourni par Kaggle. Les versions
exactes ne sont pas verrouillées. Le notebook vérifie l'archive source par SHA-256,
son CRC, les artefacts P1, les dimensions train/validation, les tests RNG, les budgets,
les protocoles, les checkpoints et les exports.

Les dossiers de smoke, calibration, seconde seed, exports et archives finales sont
protégés contre l'écrasement par des assertions d'absence. Toutefois, un `Run all`
dans un espace `/kaggle/working` vierge lance effectivement les entraînements et les
générations : il n'existe pas de drapeau global désactivé par défaut. De plus,
`extractall(PROJECT_ROOT)` peut réécrire le projet extrait lors d'une relance partielle.
Pour toute reproduction future, exécuter d'abord les cellules de contrôle, utiliser
un nouvel espace de travail et ajouter une confirmation explicite avant les cellules
11, 14, 17 et 19. Aucun de ces runs n'a été relancé pendant la synchronisation.

## Passation P3 et P4

P3 doit mesurer sur train/validation la plausibilité avant et après réparation,
l'ampleur et le taux de violations par classe, la diversité et la fidélité, sans
modifier les checkpoints P2. La fiche du professeur demande notamment de documenter
l'ordre des 63 variables, l'absence de padding dans les pertes et les limites de la
grille 8×8 ; le modèle P2 est bien tabulaire et la grille n'est qu'une visualisation.

P4 doit traiter chaque seed et chaque ratio comme une expérience distincte. Il ne
doit ni mélanger les seeds, ni cumuler les trois représentations d'un même export,
ni utiliser `label`/`label_index` comme variables explicatives. Les comparaisons
attendues sont réel seul, pondération, SMOTE, GAN de référence et variante retenue,
avec F1 rare, rappels par attaque, faux positifs et PR-AUC lorsqu'elle est définie.
Le jeu de test réel reste intact jusqu'au gel du protocole ; calibration et sélection
se font sur validation.

## Validation ultérieure de la reprise GPU historique

Après cet audit scientifique, le notebook
`notebooks/cybervision-p2-gpu-checkpoint-resume.ipynb` et l'archive
`CyberVision_P2_Resume_GPU_Validated.zip` ont été inspectés. Le notebook authentifie
le checkpoint Colab initial par SHA-256
`59fa984ac81f717e59dcba41721fa5f3b8a3120d64cc3b24f46f66894dc88d32`
à 50 C / 10 G, restaure les RNG CPU/CUDA sur un Tesla T4 unique et retrouve la même
empreinte de validation.

La reprise Kaggle se termine avec le statut `completed`, code retour 0, à 300 C /
60 G. Elle conserve trois validations et quinze points de pertes. Temps de reprise :
4.154938305 s ; temps cumulé instrumenté : 5.545415251 s ; débit :
36 968.05794 exemples/s ; pics CUDA alloué/réservé : 55 396 352 / 62 914 560 octets.

| Updates C | Colab continu | Kaggle repris | Écart relatif |
|---:|---:|---:|---:|
| 100 | 0.2745698690 | 0.2772207931 | 0.9655 % |
| 200 | 0.2321177945 | 0.2295258678 | 1.1166 % |
| 300 | 0.1923010424 | 0.1962677017 | 2.0627 % |

La migration et la reprise fonctionnelles sont validées. L'égalité bit à bit ne l'est
pas : sampler, DataLoader, workers et différences d'environnement restent des sources
de divergence documentées.

## Limites et travaux non déclarés comme terminés

- La métrique P2 compare des moments statistiques ; ce n'est ni un F1, ni une preuve
  de plausibilité, de diversité, d'absence de mémorisation ou d'utilité aval.
- Deux seeds donnent une première mesure de sensibilité, pas une estimation robuste
  de la variance.
- Les expériences auxiliaires proposées par la fiche (perte de classification,
  poids de plausibilité 0.03/0.1/0.3, générateur tabulaire externe) n'ont pas été
  exécutées dans cette livraison et ne sont pas présentées comme telles.
- La conformité structurelle des 18 Parquet est tracée ; leur qualité scientifique
  reste à établir par P3/P4.
- Les limites du split temporel et les contrôles de doublons P1 restent ceux de la
  documentation P1 ; P2 n'a ni repartitionné ni modifié ces données.
- La migration et la reprise fonctionnelles Colab vers Kaggle sont validées, mais le
  checkpoint initial et les artefacts complets du run continu ne sont pas inclus dans
  le paquet final comme fichiers autonomes ; leur preuve est conservée dans le
  notebook exécuté et le CSV comparatif.
