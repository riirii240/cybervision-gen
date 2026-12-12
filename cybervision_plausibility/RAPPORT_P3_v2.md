# Partie 3 (v2) — Plausibilité physique et conditionnement renforcé

*CyberVision Gen — Personne 3. Version 2, après la fiche de remarques du professeur.*

Tous les chiffres de ce rapport sont lus dans les fichiers de `resultats/v2/` (source principale :
`resultats/v2/comparaison_finale_complete/`). Le script `outils/verifier_chiffres_rapport.py` contrôle que chacun
d'eux existe dans un fichier de résultats (section 15). Quand deux graines du générateur existent (42 et 43), on donne
la moyenne ± l'écart-type (ddof = 1) ; sinon, on écrit « seed unique ». Le jeu de test n'est jamais lu.

## 1. Objectif et changements depuis la v1

La v1 proposait deux modèles : B (A + pénalité de plausibilité) et C (B + critique à projection), entraînés une seule
fois, 100 époques, avec sélection du meilleur checkpoint. La fiche du professeur demande trois changements, que la v2
applique :

1. **Une seule contribution centrale** : le conditionnement renforcé par une **perte de classification auxiliaire**
   (classifieur entraîné sur le train réel, sélectionné sur une validation indépendante, poids 0,1 / 0,5 / 1), avec un
   contrôle de l'équilibre avec la plausibilité. Le critique à projection (ancien C) devient une variante de comparaison.
2. **Plausibilité** : poids calibré autour de 0,1 (0,03 / 0,1 / 0,3), puis génération des variables indépendantes et
   reconstruction des variables dépendantes, seulement pour les relations non ambiguës ; mesure du taux **et** de
   l'ampleur des violations avant réparation, puis de la diversité et de la fidélité par classe après réparation.
3. **Protocole commun** : même budget de mises à jour que la Personne 2 (P2), même validation, temps, mémoire GPU,
   paramètres et courbes notés pour chaque run, au moins deux graines pour le modèle retenu.

En pratique, la boucle d'entraînement de la v1 a été abandonnée : tous les modèles P3 passent par le *runner* de P2,
via deux points d'extension (une perte additionnelle du générateur et un critique alternatif). Avec un poids nul, le
run P3 est identique bit à bit au run P2 (poids, pertes et distance de validation ; test de non-régression dans
`test_entrainement.py`).

Le résultat principal est **négatif** : sur deux graines, la perte auxiliaire ne passe pas la règle de choix fixée
avant les runs. La variante retenue est **B_recon** (pénalité de plausibilité + reconstruction des variables
dépendantes), choisie pour sa plausibilité et non pour un gain de fidélité.

## 2. Protocole

### 2.1 Configuration commune C2 et budget

Tous les runs utilisent la configuration C2 de P2 (`cybervision_gan/configs/model_a_calibration_small.yaml`) :
générateur [128, 256, 256] (137 247 paramètres), critique [256, 256, 128] (123 745 paramètres ; 116 609 pour le
critique à projection), lr 1e-4, batch 512, latent 128, n_critic 5, pénalité de gradient 10, échantillonnage équilibré
des classes. Le budget est fixe : **10 000 mises à jour du critique et 2 000 du générateur**, et le checkpoint évalué est
toujours `latest.pt` (fin du budget), comme chez P2. Les configurations P3 héritent de C2 ; seules les clés propres à P3
(poids des pertes, reconstruction, critique) changent, et le code refuse toute modification de `training` ou
`validation`. Chaque comparaison ne change qu'un facteur à la fois.

Ce budget commun est environ **30 fois plus court** que celui de la v1 (100 époques de 3 048 batches, soit
304 800 mises à jour du critique, contre 10 000). Il faut le garder en tête pour lire la fidélité, faible pour tous
les modèles (section 8).

Les 20 runs ont été faits sur Colab (Tesla T4). D'après `resultats/v2/instrumentation_tous_les_runs.md`, un run dure de
127,2 à 173,7 s, avec un pic de mémoire GPU allouée de 30,3 à 30,8 Mio ; chaque run garde 100 points de courbe
(`resultats/v2/courbes/`).

### 2.2 Validation identique à P2

La validation est celle de P2 : un protocole déterministe (graine 20261209, 161 flux par classe, 1 771 lignes) dont
l'empreinte SHA-256 est enregistrée dans chaque run. Sur Colab, **les 20 runs ont l'empreinte de P2**
`82563aec…ff3be` (`resultats/v2/recapitulatif.md`, `resultats/v2/distances_runs/resume.md`).

Sous Windows, la même validation donne une autre empreinte (`91d9107b…`). La cause a été établie : les données, les
indices et les labels sont identiques, mais `torch.randn` (bruit latent de validation) diffère d'une ou deux unités
de dernier rang (ULP) sur environ 1 % des valeurs entre la compilation Windows et la compilation Linux de PyTorch.
En échangeant seulement ce bruit, on retrouve l'empreinte de l'autre plateforme (outil
`outils/diagnostic_empreinte.py`, journal). Les runs d'une plateforme ne sont donc jamais mélangés avec ceux de
l'autre ; tous les runs du rapport viennent de Linux.

### 2.3 Modèle A réentraîné : il reproduit P2

La référence A est le modèle A-C2 de P2, **réentraîné sur nos données P1** avec le runner et la configuration de P2
(seeds 42 et 43), pour que A, B et C voient exactement la même suite de batches. Il reproduit les distances publiées
par P2 :

| Seed | Distance de validation finale, notre A | Distance publiée par P2 | Écart relatif |
|---|---|---|---|
| 42 | 0,10416 | 0,10477 | −0,58 % |
| 43 | 0,11062 | 0,11376 | −2,76 % |

*Sources : `distances_runs/par_run.csv`, `plan_b_reference_A_C2_notre_protocole.json`.*

Le réentraînement n'est pas identique au bit près (GPU différent, opérations non déterministes). La validation de P2
est prouvée identique à la nôtre (même empreinte) ; son jeu d'entraînement (dataset Kaggle privé) ne peut pas être
vérifié. **Toutes les comparaisons de ce rapport se font donc contre notre A** ; la distance de P2 est donnée pour
information.

## 3. Contraintes harmonisées avec P1

P3 ne tient plus son propre catalogue : les pénalités, la réparation et les mesures lisent le fichier commun de P1
`cybervision_data/artifacts/contraintes_harmonisees.json`. Il contient 147 règles : 144 « gardées » (toutes imposées au
modèle B), 2 « à surveiller » et 1 « écartée ». Les 3 règles non gardées sont les relations IAT ≤ durée du flux. Un test
vérifie que les 144 règles imposées sont exactement celles du catalogue v1, et que les pénalités sont identiques à la v1.
Les 2 règles « à surveiller » ne sont pas imposées ; leurs violations sont **mesurées** à part (section 8).

## 4. Calibration de λ_plaus

Le modèle B ajoute à la perte du générateur λ_plaus × P(G(z, y)), où P mesure en relatif les violations des 144 règles
(comme en v1). Trois runs, seed 42, λ_cls = 0, seul λ_plaus change.

**Règle fixée avant les runs** (journal, tâche 3) : un λ est admissible si sa distance de validation est au plus
1,10 × celle de A ; parmi les admissibles qui réduisent la pénalité de A, on retient la pénalité de validation la plus
faible.

| λ_plaus | Distance finale | Écart à A | Pénalité de validation | Réduction vs A | Admissible |
|---|---|---|---|---|---|
| 0 (A) | 0,10416 | — | 0,20433 | — | — |
| 0,03 | 0,10615 | +1,91 % | 0,0982 | 51,9 % | oui |
| 0,1 | 0,10721 | +2,92 % | 0,06199 | 69,7 % | oui |
| **0,3** | 0,10702 | +2,75 % | **0,05722** | **72,0 %** | oui (retenu) |

*Source : `calibration_lambda/tableau.md`, `calibration_lambda/choix.json`. Seuil de distance : 0,11458.*

**λ_plaus = 0,3 est retenu.** En seed 43 (hors sélection), B garde une distance proche de A (0,10883 contre 0,11062)
et une pénalité réduite (0,06332 contre 0,21458). Sur les deux graines : B 0,10793 ± 0,00128 contre A
0,10739 ± 0,00457 en distance, et 0,06027 ± 0,00431 contre 0,20946 ± 0,00725 en pénalité.

Limite à souligner : **0,3 est la plus grande valeur de la grille**. La pénalité baisse encore entre 0,1 et 0,3 sans
coût visible en distance : l'optimum est peut-être au-delà de 0,3. La grille 0,03 / 0,1 / 0,3 est celle de la fiche ;
la prolonger (1, 3) est une perspective (section 13).

![Pénalité de plausibilité pendant l'entraînement, λ_plaus = 0,3](resultats/v2/courbes/B_c2_lambda0p3_seed42__p3_penalite.png)

## 5. Classification auxiliaire (contribution centrale)

### 5.1 Méthode

On ajoute au générateur une perte de classification : L(G) = −E[C(G(z, y), y)] + λ_plaus · P + λ_cls · CE(f(G(z, y)), y),
où f est un **classifieur gelé**, entraîné à part sur le train réel. Ce n'est pas un AC-GAN : le critique n'est pas
modifié et f ne s'entraîne pas pendant le GAN. L'idée est de pousser le générateur à produire des flux que f range
dans la classe demandée.

### 5.2 Le classifieur gelé

f est un MLP 63 → 256 → 256 → 128 → 11 (116 491 paramètres), entraîné sur les 1 560 917 flux du train réel avec un
tirage équilibré des classes (graine 20261212, 6 000 pas), **sélectionné sur la validation** (rappel moyen par classe,
pas retenu 3 000), puis gelé (`requires_grad = False`, mode `eval()`, test dédié) ; son SHA-256 (`0d172723…1081`) est
vérifié à chaque chargement. Il est volontairement **différent de la forêt aléatoire de fidélité** (autre famille, autre
code, autre graine), pour que l'évaluation ne soit pas circulaire.

Sur la validation, son rappel moyen est de 0,985 ; pour les classes rares : Bot 0,995, PortScan 0,969,
DoS Slowhttptest 0,988. Mais sa **précision est très faible** pour ces classes : 0,037 / 0,062 / 0,107, car il range
5 472, 5 650 et 1 322 flux BENIGN réels dans ces trois classes (contre 212, 388 et 161 vrais flux)
(`classifieur_auxiliaire/analyse_precision.md`).

### 5.3 Règle de choix, écrite avant les runs

Trois runs, seed 42, au λ_plaus retenu (0,3), λ_cls ∈ {0,1 ; 0,5 ; 1}. Un λ_cls est retenu s'il respecte **les trois
conditions** : distance ≤ 1,10 × A (0,11458), pénalité ≤ 1,10 × B retenu (0,062947, contrôle de l'équilibre avec la
plausibilité) et diversité des classes rares ≥ 0,90 × A (0,5837) ; parmi les candidats, meilleur rappel RF moyen des
classes rares ; aucun candidat → λ_cls = 0. Cette règle a été écrite et commitée avant le premier run.

Deux risques ont aussi été écrits **avant** les runs (journal, tâche 4) :
- **(a) classifieur trop permissif** : s'il range des flux proches du trafic normal dans une classe rare, la perte peut
  être satisfaite par des flux qui ne sont pas vraiment de cette classe ;
- **(b) classifieur trompé** : le générateur peut trouver des flux irréalistes que ce réseau fixe classe avec confiance ;
  la baisse de la perte auxiliaire ne prouverait alors ni la fidélité ni le réalisme.

Le garde-fou prévu était la fidélité mesurée par la forêt indépendante, plus la plausibilité.

### 5.4 Résultats : aucun λ_cls n'est retenu

| λ_cls (seed 42) | Distance (/A) | Pénalité (/B) | Diversité rares | Fidélité RF rares | Critère non respecté |
|---|---|---|---|---|---|
| 0,1 | 0,11547 (×1,1085) | 0,05995 (×1,048) | 0,6453 | 28,25 % | distance (de peu) |
| 0,5 | 0,14889 (×1,4294) | 0,07664 (×1,339) | 0,6256 | 33,18 % | distance et pénalité |
| 1 | 0,17837 (×1,7125) | 0,08735 (×1,526) | 0,6404 | 34,19 % | distance et pénalité |

*Fidélité RF équilibrée (moyenne des 3 classes rares) et diversité mesurées **avant réparation** (sorties brutes du
générateur, forêt calculée sur Colab), comme dans la règle de la tâche 5. Source : `calibration_cls/tableau.md`,
`calibration_cls/choix.json` (λ_cls retenu = 0).*

La perte auxiliaire dégrade nettement la distance de validation dès λ_cls = 0,5 et fait remonter la pénalité de
plausibilité : **l'équilibre avec la plausibilité n'est pas tenu**. À λ_cls = 0,1, le rejet est à la marge (distance
juste au-dessus du seuil), et il n'y a aucun gain de fidélité (28,25 %, contre 30,26 % pour B avec la même mesure
avant réparation, seed 42, `complement_seed43/tableau.md`).

### 5.5 Confirmation sur la seed 43 (hors règle de sélection)

Les runs C_aux λ_cls = 0,1 et 1, ainsi que B, ont été refaits en seed 43, sans nouvelle sélection (les fichiers de
choix sont restés identiques, SHA-256 relevés avant et après dans `complement_seed43/fichiers_figes.json`).
λ_cls = 1 est de nouveau hors seuil (distance 0,1747, pénalité 0,10428). λ_cls = 0,1 passe les seuils indicatifs en
seed 43 (distance ×1,0841, pénalité ×1,0152), mais sa fidélité RF moyenne des classes rares avant réparation
(26,53 %) n'est pas meilleure que celle de B (26,88 %).

| Moyenne sur 2 seeds (après réparation) | A | B | C_aux λ_cls = 0,1 | C_aux λ_cls = 1 |
|---|---|---|---|---|
| Distance de validation finale | 0,10739 ± 0,00457 | 0,10793 ± 0,00128 | 0,11770 ± 0,00315 | 0,17654 ± 0,00260 |
| Fidélité RF, moyenne des 3 classes rares | 32,36 ± 1,64 % | 28,75 ± 2,56 % | 27,53 ± 1,42 % | 32,07 ± 3,64 % |
| Fidélité RF, Bot | 0,93 ± 0,61 % | 0,36 ± 0,17 % | 1,29 ± 0,10 % | 0,36 ± 0,37 % |
| Fidélité RF, PortScan | 74,20 ± 1,36 % | 71,22 ± 0,99 % | 74,01 ± 0,07 % | 80,65 ± 2,16 % |
| Diversité, moyenne des classes rares | 0,68 ± 0,03 | 0,70 ± 0,00 | 0,66 ± 0,01 | 0,67 ± 0,04 |

*Fidélité RF équilibrée et diversité mesurées **après réparation** (forêt calculée sur Colab). Sources :
`comparaison_finale_complete/resume.md`, `distances_runs/par_modele.csv`.*

**Conclusion : résultat négatif sur deux graines.** La classification auxiliaire n'améliore pas la fidélité à la
classe à coût acceptable. Le seul gain visible (λ_cls = 1 sur PortScan) s'accompagne d'une distance supérieure de
plus de 50 % à celle de A, d'une pénalité plus forte et d'un DCR médian plus élevé (1,83 ± 0,24 contre 1,29 ± 0,07
pour A, avant réparation), c'est-à-dire de flux plus éloignés des flux réels. Pour Bot, la fidélité moyenne après réparation
reste au plus de 1,29 % pour tous les modèles ; les écarts entre modèles sont de l'ordre de l'écart-type entre graines et ne sont pas
interprétables.

### 5.6 Pourquoi l'effet est faible : deux hypothèses

Pendant l'entraînement des runs C_aux, le classifieur gelé range dans la bonne classe 89 % (λ_cls = 0,1) à 95 %
(λ_cls = 0,5 et 1) des flux générés (exactitude 0,8923 / 0,951 / 0,9535), alors que la forêt de fidélité ne reconnaît
que 1,1 % / 0,08 % / 0,46 % des Bot générés, avant réparation (`classifieur_auxiliaire/analyse_precision.md`). La perte auxiliaire est
donc satisfaite sans que la fidélité mesurée par la forêt suive. **Cela correspond au risque (b) prévu avant les runs.**
Le risque (a) est aussi cohérent avec l'observation : la région « Bot » du classifieur est très large (précision
0,037, 99,8 % de ses faux positifs sont des BENIGN), et un générateur peut l'atteindre sans ressembler aux vrais Bot.

Ces deux explications restent des **hypothèses** : les mesures ne permettent pas de les départager, et aucun test
dédié (classifieur plus précis, second classifieur indépendant) n'a été fait.

## 6. Reconstruction des variables dépendantes (B_recon) et variante retenue

### 6.1 Méthode

B_recon = B (λ_plaus = 0,3) + une couche **sans paramètre** placée après le générateur. Elle ramène la sortie en
unités réelles, recalcule les variables dépendantes à partir des indépendantes, puis les remet à l'échelle et les
borne dans [−1, 1]. Elle ne traite que les relations gardées qui sont des **égalités non ambiguës** :

- `total_length_of_fwd_packets` = `total_fwd_packets` × `fwd_packet_length_mean` ;
- `total_length_of_bwd_packets` = `total_backward_packets` × `bwd_packet_length_mean` ;
- `packet_length_variance` = `packet_length_std`².

Les 7 autres relations gardées sont des inégalités (par exemple max ≤ total) : on ne peut pas fixer une valeur sans
choisir arbitrairement laquelle des deux variables corriger. Elles restent sous la pénalité et la réparation. Les
tests vérifient les égalités exactes en sortie, un gradient non nul vers les variables indépendantes et des valeurs
dans [−1, 1].

B_recon produit encore 63 variables, mais les 3 variables dépendantes sont recalculées à partir des indépendantes : en
pratique, **seules les variables indépendantes sont générées**, comme le demande la fiche.

### 6.2 Résultats

| Mesure (classes rares) | B | B_recon |
|---|---|---|
| Distance de validation, seed 42 | 0,10702 | 0,10347 |
| Distance de validation, 2 seeds | 0,10793 ± 0,00128 | 0,10890 ± 0,00768 |
| Pénalité de validation, seed 42 | 0,05722 | 0,01945 |
| Pénalité de validation, 2 seeds | 0,06027 ± 0,00431 | 0,02112 ± 0,00237 |
| Égalités imposées : connexions avec une erreur > 10 % | 95,66 ± 0,42 % | 0,00 ± 0,00 % |
| Inégalités imposées : connexions avec une erreur > 10 % | 93,25 ± 2,09 % | 94,23 ± 2,07 % |
| Fidélité RF moyenne, seed 42 (règle de choix) | 30,55 % | 31,26 % |
| Fidélité RF moyenne, 2 seeds | 28,75 ± 2,56 % | 31,30 ± 0,06 % |
| Diversité moyenne, 2 seeds | 0,70 ± 0,00 | 0,68 ± 0,01 |

*Fidélité RF équilibrée et diversité mesurées **après réparation** (forêt calculée sur Colab) ; les violations sont
mesurées sur les sorties brutes, avant réparation (après réparation, elles valent 0 par construction). Sources :
`choix_variante.md`, `distances_runs/par_modele.csv`, `comparaison_finale_complete/resume.md` et
`synthese_moyenne_ecart_type.csv`.* La part de valeurs bornées (égalité inexacte) est de 0,00 % pour les trois classes
rares.

### 6.3 Choix de la variante retenue

La règle (écrite avant les runs) retient, parmi les variantes admissibles (distance, pénalité, diversité, copies), la
meilleure fidélité RF moyenne des classes rares en seed 42 (`choix_variante.md`). Deux variantes sont admissibles,
B et B_recon ; **B_recon est désigné** avec 31,26 % contre 30,55 % (après réparation). Avant réparation, les deux valeurs
sont plus basses (voir section 8.2) ; la règle utilise la mesure après réparation.

Cet écart de **0,7 point est dans le bruit de la forêt** : en réentraînant seulement la forêt (mêmes checkpoints, même
génération, Colab contre Windows), la fidélité moyenne des classes rares varie de −0,36 à +1,29 point, et jusqu'à
3,58 points sur une classe (`bruit_rf/resume.json`). On considère donc qu'un écart de fidélité inférieur à environ
1,5 point n'est pas interprétable. B et B_recon sont **équivalents en fidélité**. B_recon est retenu pour sa
**plausibilité** : égalités exactes par construction et pénalité divisée par environ 3, à distance comparable en seed 42.
En seed 43, sa distance (0,11433) est un peu plus élevée que celle de A (0,11062) mais reste sous le seuil de +10 %.

## 7. Critique à projection (ancien C)

L'ancien modèle C (B + critique à projection) a été réentraîné en configuration C2, seed 42, au même λ_plaus, comme
**variante de comparaison** et non comme contribution. Sa distance (0,11568) dépasse le seuil de 0,11458 : il n'est pas
admissible. Sa fidélité moyenne après réparation est de 32,83 % (seed unique), avec 0,00 % pour Bot et 28,40 % pour
DoS Slowhttptest.
Ce résultat n'a qu'une seed (pas de seed 43 : non prévu dans le plan, priorité à la comparaison centrale,
conformément à la fiche) : il n'est pas définitif. L'avantage de la v1 sur Bot ne se retrouve pas avec le budget C2.

## 8. Mesures avant et après réparation, copies et DCR

Les mesures portent sur 5 000 flux générés par classe rare (graine 4242, `latest.pt`), comparés au train réel. Le test
n'est jamais utilisé. La réparation est celle de la v1 (arrondi, total = nombre × moyenne, ordre min ≤ moyenne ≤ max,
partie ≤ tout, variance = écart-type²), limitée aux règles imposées.

### 8.1 Violations avant réparation : taux et ampleur

Le taux « au moins une des 144 règles violée » vaut 100 % pour tous les modèles avant réparation (sorties continues,
alors que les flux réels contiennent beaucoup d'égalités exactes) et 0 % après réparation. L'ampleur est donc la mesure
utile :

| Moyenne des 3 classes rares | A | B | B_recon | C_aux 0,1 | C_aux 0,5 | C_aux 1 | C_proj |
|---|---|---|---|---|---|---|---|
| Égalités imposées (3), erreur > 10 % | 96,44 ± 3,56 % | 95,66 ± 0,42 % | 0,00 ± 0,00 % | 93,39 ± 1,77 % | 94,00 % (s.u.) | 98,41 ± 1,08 % | 95,15 % (s.u.) |
| Excès relatif médian, égalités | 0,604 ± 0,005 | 0,396 ± 0,039 | 0,000 ± 0,000 | 0,353 ± 0,019 | 0,395 (s.u.) | 0,411 ± 0,021 | 0,393 (s.u.) |
| Inégalités imposées (31), erreur > 10 % | 96,22 ± 0,96 % | 93,25 ± 2,09 % | 94,23 ± 2,07 % | 95,62 ± 0,43 % | 96,94 % (s.u.) | 98,84 ± 1,02 % | 92,83 % (s.u.) |
| Règles « à surveiller » (2), erreur > 10 % | 54,30 ± 4,38 % | 51,93 ± 0,71 % | 47,17 ± 5,75 % | 58,71 ± 8,82 % | 62,83 % (s.u.) | 55,53 ± 1,57 % | 39,27 % (s.u.) |
| Anomalies IAT > durée (information) | 69,66 ± 1,22 % | 66,77 ± 1,74 % | 68,98 ± 4,53 % | 70,23 ± 1,50 % | 71,35 % (s.u.) | 66,79 ± 4,80 % | 60,71 % (s.u.) |

*s.u. = seed unique. Source : `comparaison_finale_complete/resume.md`, `synthese_moyenne_ecart_type.csv` ; détail par
règle dans `violations_par_regle.csv`.*

La pénalité ne supprime pas les grandes erreurs sur les égalités, mais elle réduit leur ampleur (excès médian 0,604
→ 0,396). Seule la reconstruction les annule. Les inégalités restent violées par tous les modèles. Les anomalies
IAT > durée sont fréquentes dans les flux générés, alors qu'elles touchent 0 % des Bot, 3,39 % des PortScan et 14,44 %
des DoS Slowhttptest réels (`reference_reelle_iat.json`) ; elles ne sont pas imposées.

![Violations avant réparation](resultats/v2/comparaison_finale_complete/figures/02_violations_ampleur.png)

### 8.2 Fidélité par classe, avant et après réparation

| Fidélité RF, après réparation | A | B | B_recon | C_aux 0,1 | C_aux 0,5 | C_aux 1 | C_proj |
|---|---|---|---|---|---|---|---|
| Bot | 0,93 ± 0,61 % | 0,36 ± 0,17 % | 0,74 ± 0,54 % | 1,29 ± 0,10 % | 0,22 % (s.u.) | 0,36 ± 0,37 % | 0,00 % (s.u.) |
| PortScan | 74,20 ± 1,36 % | 71,22 ± 0,99 % | 73,78 ± 1,13 % | 74,01 ± 0,07 % | 81,82 % (s.u.) | 80,65 ± 2,16 % | 70,10 % (s.u.) |
| DoS Slowhttptest | 21,94 ± 6,87 % | 14,66 ± 8,82 % | 19,39 ± 1,48 % | 7,29 ± 4,29 % | 18,38 % (s.u.) | 15,21 ± 12,71 % | 28,40 % (s.u.) |
| Moyenne des 3 classes rares | 32,36 ± 1,64 % | 28,75 ± 2,56 % | 31,30 ± 0,06 % | 27,53 ± 1,42 % | 33,47 % (s.u.) | 32,07 ± 3,64 % | 32,83 % (s.u.) |
| RF « distribution naturelle », moyenne des 3 classes rares | 1,99 ± 0,70 % | 1,18 ± 0,22 % | 2,12 ± 0,30 % | 1,08 ± 0,44 % | 0,51 % (s.u.) | 0,08 ± 0,07 % | 1,80 % (s.u.) |

*Forêt équilibrée (règle de choix) sauf la dernière ligne ; toutes les valeurs **après réparation**, forêt calculée sur
Colab. Source : `comparaison_finale_complete/resume.md`.*

| Fidélité RF équilibrée, avant réparation | A | B | B_recon | C_aux 0,1 | C_aux 0,5 | C_aux 1 | C_proj |
|---|---|---|---|---|---|---|---|
| Moyenne des 3 classes rares | 32,08 ± 1,61 % | 28,57 ± 2,39 % | 30,96 ± 0,00 % | 27,39 ± 1,22 % | 33,18 % (s.u.) | 31,70 ± 3,51 % | 32,29 % (s.u.) |

*Mêmes runs et même forêt (Colab), sorties brutes **avant réparation**. Source : `comparaison_finale_complete/resume.md`.*

La réparation change peu la fidélité (moins d'un point sur la moyenne). La fidélité est **faible pour tous les
modèles**, et surtout pour Bot (autour de 1 % avec la forêt équilibrée, 0,00 % avec la forêt entraînée sur la
distribution naturelle, dans l'esprit de la forêt de P4, non vérifié). Cela rejoint le constat de la fiche (2 à 5 % des Bot synthétiques
reconnus). Une cause probable est le budget commun, environ 30 fois plus court qu'en v1 (section 2.1). DoS
Slowhttptest a de grands écarts-types entre graines (par exemple 14,66 ± 8,82 % pour B) ; sa validation ne compte que
161 flux.

![Fidélité avant et après réparation](resultats/v2/comparaison_finale_complete/figures/01_fidelite_avant_apres.png)

### 8.3 Diversité, copies et DCR

| Moyenne des 3 classes rares, avant réparation | A | B | B_recon | C_aux 0,1 | C_aux 0,5 | C_aux 1 | C_proj |
|---|---|---|---|---|---|---|---|
| Diversité (σ généré / σ réel) | 0,67 ± 0,04 | 0,69 ± 0,00 | 0,67 ± 0,01 | 0,64 ± 0,00 | 0,63 (s.u.) | 0,67 ± 0,04 | 0,65 (s.u.) |
| Quasi-copies | 0,00 ± 0,00 % | 0,00 ± 0,00 % | 0,00 ± 0,00 % | 0,00 ± 0,00 % | 0,00 % (s.u.) | 0,00 ± 0,00 % | 0,00 % (s.u.) |
| DCR médiane (distance au plus proche flux du train) | 1,29 ± 0,07 | 1,31 ± 0,04 | 1,29 ± 0,05 | 1,35 ± 0,07 | 1,50 (s.u.) | 1,83 ± 0,24 | 1,26 (s.u.) |

*Toutes les valeurs **avant réparation**, sorties brutes (Colab). Source : `comparaison_finale_complete/resume.md`.*

Aucun modèle ne copie le train : 0 copie exacte et 0 quasi-copie (seuil par classe de P1), avant comme après
réparation. La diversité reste en dessous de 1 pour tous les modèles (dispersion plus faible que le réel), sans
effondrement marqué ; le rapport σ par variable est dans `sigma_par_variable.csv` (figure 04).

![Diversité et copies](resultats/v2/comparaison_finale_complete/figures/03_diversite_copies.png)

## 9. Régime réduit

A et B_recon ont été entraînés sur les fractions 1 %, 5 % et 10 % du train de P1 (seed 42, même budget, même
validation). Le classifieur auxiliaire a été réentraîné **sur la même fraction** (`regime_reduit/classifieur_frac*.json`),
pour ne pas apporter d'information que le GAN n'a pas vue ; il n'a finalement pas servi, puisque λ_cls = 0. Les
fractions ne s'appliquent qu'aux classes d'attaque : BENIGN reste à 200 000 flux. À 1 %, le train ne contient que
20 Bot, 20 PortScan et 40 DoS Slowhttptest.

| Fraction | Distance A | Distance B_recon | Pénalité A | Pénalité B_recon | DCR médiane Bot, A / B_recon | DCR médiane Bot, flux réels de validation | Quasi-copies |
|---|---|---|---|---|---|---|---|
| 1 % | 0,11994 | 0,11820 | 0,21396 | 0,01861 | 1,518 / 1,481 | 0,1279 | 0 |
| 5 % | 0,11194 | 0,11405 | 0,18692 | 0,01757 | 1,269 / 1,272 | 0,1279 | 0 |
| 10 % | 0,10510 | 0,10271 | 0,19845 | 0,01660 | 1,207 / 1,228 | 0,07014 | 0 |

*DCR médiane et quasi-copies mesurées **avant réparation** (sorties brutes), contre le train réduit de la fraction.
Sources : `distances_runs/par_run.csv`, `regime_reduit_mesures/resume.md`. Seed unique.*

Le risque principal en régime réduit était la mémorisation des quelques flux rares. Il n'est pas observé : aucune
copie, et les flux générés restent bien plus loin du train que des flux réels non vus (à 1 %, DCR médiane des Bot générés
de 1,518 pour A et 1,481 pour B_recon, contre 0,1279 pour les vrais Bot de validation). La fidélité Bot avant
réparation est quasi nulle (0,02 % pour A et 0,08 % pour B_recon à 1 %). B_recon garde sa pénalité basse dans les trois fractions.

## 10. Limites

- **Budget court** : le budget commun C2 est environ 30 fois plus court que celui de la v1 ; la fidélité est faible pour
  tous les modèles (Bot autour de 1 %). Les conclusions portent sur ce budget.
- **Deux graines seulement** (42 et 43) pour A, B, B_recon et C_aux λ_cls = 0,1 et 1 ; **seed unique** pour C_proj,
  C_aux λ_cls = 0,5 et le régime réduit. Aucun résultat n'est définitif.
- **Bruit de la forêt de fidélité** : environ 1,5 point sur la moyenne des classes rares (section 6.3) ; le choix de
  B_recon par la fidélité n'est donc pas un gain démontré.
- **DoS Slowhttptest** : 161 flux en validation, résultats très variables entre graines ; à ne pas sur-interpréter.
- **λ_plaus = 0,3** est la borne haute de la grille : l'optimum peut être au-delà.
- **Train de P2 invérifiable** (dataset Kaggle privé) : seule la validation est prouvée identique ; d'où le
  réentraînement de A.
- **Hypothèses non testées** sur l'échec de la perte auxiliaire (section 5.6).
- **Exports P4 générés sous Windows** (CPU) à partir des checkpoints Linux : le bruit latent peut différer d'environ
  1 ULP de celui qu'on obtiendrait sous Linux (section 2.2).
- Les relations temporelles (IAT ≤ durée) restent le point faible de tous les modèles.

## 11. Justifications

**Perte contrastive.** La fiche la présente comme une extension, à faire *seulement si* la classification auxiliaire
est validée. Elle ne l'est pas (section 5) : la perte contrastive n'a donc pas été implémentée. Ce n'est pas un oubli
mais l'application de la consigne.

**AMP (précision mixte).** Non utilisée. (1) Le runner de P2 n'a pas d'AMP, et tout run P3 doit rester identique bit à
bit au runner de P2 quand les poids P3 sont nuls ; ajouter l'AMP aurait changé la référence A. (2) La pénalité de
gradient du WGAN-GP demande des dérivées secondes, sensibles en demi-précision. (3) Le gain serait faible : un run dure
de 127,2 à 173,7 s et utilise environ 30 Mio de mémoire GPU (section 2.1).

## 12. Réponse aux points de la fiche du professeur

| Point de la fiche (partie P3) | Statut | Preuve |
|---|---|---|
| Une seule contribution centrale : classification auxiliaire, classifieur entraîné sur le train réel, validation indépendante | Fait | `classifieur_auxiliaire.py`, `resultats/v2/classifieur_auxiliaire/classifieur_auxiliaire.json` |
| Calibrer son poids 0,1 / 0,5 / 1 | Fait (3 runs seed 42 + 2 runs seed 43) | `resultats/v2/calibration_cls/tableau.md`, `complement_seed43/tableau.md` |
| Contrôler l'équilibre avec la plausibilité | Fait : condition de pénalité dans la règle ; équilibre non tenu | `calibration_cls/choix.json` |
| Perte contrastive seulement si la première approche est validée | Justifié (non validée, donc non faite) | section 11 |
| Calibrer λ_plaus 0,03 / 0,1 / 0,3 | Fait | `resultats/v2/calibration_lambda/tableau.md` |
| Générer les indépendantes, reconstruire les dépendantes si non ambiguës | Fait pour les 3 égalités ; 7 inégalités justifiées | `reconstruction.py`, `test_reconstruction.py` |
| Taux et ampleur des violations avant réparation | Fait | `comparaison_finale_complete/violations_par_regle.csv`, `resume.md` |
| Diversité et fidélité par classe après réparation | Fait (avant et après) | `comparaison_finale_complete/resume.md` |
| 2 à 3 configurations sur validation ; temps, mémoire GPU, paramètres, courbes | Fait (20 runs) | `instrumentation_tous_les_runs.md`, `courbes/` |
| Même budget, checkpoints reprenables | Fait (runner P2, 10 000 / 2 000, reprise testée) | `recapitulatif.md`, `distances_runs/resume.md` |
| AMP si stable | Justifié (non utilisée) | section 11 |
| Changer un facteur à la fois, garder une référence, documenter les échecs | Fait | `docs/journal_P3.md`, configs héritées de C2 |
| Sélectionner sur validation, ne pas toucher au test | Fait | `choix_variante.md` ; aucun accès au test dans le code P3 |
| Si le calcul manque, privilégier la comparaison centrale | Appliqué (C_proj en seed unique, pas de C_proj + aux) | section 7 |
| Au moins deux graines du générateur retenu | Fait (B_recon seeds 42 et 43) | `comparaison_finale_complete/` |
| Analyser Bot / DoS / PortScan | Fait (par classe) | sections 8 et 9 |

## 13. Perspectives

- Prolonger la grille de λ_plaus au-delà de 0,3 (par exemple 1 et 3), avec la même règle, puisque 0,3 est la borne haute.
- Tester les hypothèses (a) et (b) : classifieur auxiliaire plus précis (calibré sur la distribution naturelle, ou
  pénalisant les faux positifs BENIGN), ou contrôle par un second classifieur indépendant.
- Refaire la comparaison avec un budget plus long, puisque la faible fidélité de tous les modèles semble liée au budget.
- Ajouter une seed 43 pour C_proj, et une troisième graine pour la variante retenue.
- Adapter les contraintes temporelles à chaque classe d'attaque.

## 14. Livraison pour P4

Les données de B_recon (seeds 42 et 43) sont livrées à P4 au contrat d'export de P2 : ratios 0,5 / 1 / 2 par classe
rare, effectif = floor(ratio × effectif du train + 0,5), soit 3 089 / 6 176 / 12 352 flux au total, graine de génération
4242, trois représentations (`synthetic_scaled`, `synthetic_raw`, `synthetic_postprocessed`), un `provenance.json`
avec les SHA-256. Seule différence avec P2 : `synthetic_postprocessed` = arrondi de P1 **+ réparation P3**. Le script
`verifier_exports_p4.py` fait 174 contrôles (formes, 63 variables dans l'ordre, labels, absence de NaN, valeurs dans
[−1, 1], effectifs identiques à ceux de P2, 0 violation des règles imposées après réparation) : 0 échec
(`resultats/v2/exports_p4/verification_exports.csv`). Les fichiers de données eux-mêmes ne sont pas dans Git.

## 15. Traçabilité des chiffres

```bash
python cybervision_plausibility/outils/distances_runs.py          # distances et pénalités de tous les runs
python cybervision_plausibility/outils/bruit_rf_plateformes.py    # bruit de la forêt de fidélité
python cybervision_plausibility/outils/verifier_chiffres_rapport.py  # chaque chiffre du rapport -> un fichier
```

Le dernier script extrait chaque nombre de ce rapport et le cherche dans les fichiers de `resultats/` (au même arrondi).
Les seules exceptions sont des constantes du protocole (configuration C2, grilles de poids, graines) et quelques
valeurs calculées (écarts relatifs, rapport de budget), recalculées par le script à partir des fichiers.
