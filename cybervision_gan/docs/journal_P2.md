# Journal P2 — Modèle A et sécurisation Colab

Vérification locale initiale : 9 décembre 2026. Synchronisation Kaggle V4 :
10 décembre 2026. Branche : `p2/ameliorations`.

Ce journal distingue trois niveaux de preuve :

- **vérification actuelle** : code ou test relu/exécuté dans la branche courante ;
- **résultat historique** : sortie conservée dans le notebook Colab historique non suivi ;
- **expérience future** : travail prévu mais non exécuté.

## 1. Constats d'audit vérifiés actuellement

Le modèle A est un WGAN-GP conditionnel **MLP tabulaire**. Ce n'est pas un CNN. Il apprend directement 63 variables normalisées et utilise un embedding de classe pour les 11 classes.

Le générateur reçoit un bruit de dimension 128 et un embedding de dimension 32, puis applique les dimensions cachées 256, 512 et 512 avant une sortie `tanh` de dimension 63. Le critique concatène les 63 variables à un embedding de dimension 32, puis applique les dimensions 512, 512 et 256 avant un score scalaire sans sigmoid.

Comptage vérifié sur les classes Python actuelles :

- générateur : 470 687 paramètres ;
- critique : 443 745 paramètres ;
- total : 914 432 paramètres.

Les pertes sont celles du WGAN-GP : perte critique `mean(C(fake)) - mean(C(real)) + 10 × GP`, perte générateur `-mean(C(fake))`, avec une mise à jour du générateur toutes les cinq mises à jour du critique.

## 2. Padding exclu par construction

Le générateur produit `(N, 63)`, le critique reçoit `(N, 63)` et la gradient penalty dérive par rapport à `(N, 63)`. La cellule de padding `(7, 7)` n'intervient donc dans aucune perte et aucun gradient.

La représentation `(N, 1, 8, 8)` est construite seulement après génération. `vectors_to_matrices` place alors les 63 variables selon `matrix_layout.json` et force la cellule masquée à `0.0`. Aucun masque supplémentaire ne doit être ajouté au MLP actuel.

## 3. Corrections de reproductibilité du notebook

Vérifications et corrections actuelles :

- `RUN_FULL_TRAINING=False` par défaut ;
- l'unique appel d'entraînement complet reste protégé par ce drapeau ;
- la reprise dépend explicitement de `RESUME_EXISTING_RUN` ;
- suppression de l'affectation manuelle `best_epoch=50` ;
- lecture de l'époque depuis `best.pt` et calcul indépendant depuis `metrics.json` ;
- erreur explicite si les deux sources donnent des époques différentes ;
- message explicite si les checkpoints ou métriques sont absents ;
- remplacement du nom de ZIP historique codé en dur par `PROJECT_ZIP_NAME`/`CYBERVISION_PROJECT_ZIP` ;
- extraction dans un répertoire dédié, sans réutilisation implicite d'un contenu existant ;
- suppression de la seconde recherche redondante de la racine du dépôt ;
- centralisation des chemins Drive, données, artefacts et résultats ;
- résultats enregistrés dans `CyberVision_GAN_Results/model_a/runs/<RUN_NAME>` ;
- refus d'utiliser silencieusement un dossier de run non vide ;
- installation depuis `cybervision_gan/requirements.txt`, sans réinstallation de PyTorch ;
- affichage au démarrage des versions Python, PyTorch, CUDA, NumPy, pandas, PyYAML, pyarrow, matplotlib, seaborn, SciPy et scikit-learn.

Le smoke test reste une étape technique volontaire. Il ne constitue pas un résultat expérimental et n'est pas un entraînement complet.

## 4. Hyperparamètres historiques

Les valeurs ci-dessous proviennent de `configs/model_a.yaml` et correspondent au run historique rapporté :

| Paramètre | Valeur |
|:--|--:|
| Seed | 42 |
| Époques | 100 |
| Batch size | 512 |
| Dimension latente | 128 |
| Dimension embedding | 32 |
| `n_critic` | 5 |
| Poids gradient penalty | 10.0 |
| Learning rate G/C | 0.0001 / 0.0001 |
| Adam betas | 0.0 / 0.9 |
| Sampling équilibré | oui |

Ces hyperparamètres n'ont pas été modifiés pendant la sécurisation du notebook.

## 5. Résultats historiques et provenance

Les résultats suivants ne sont **pas reproduits lors de la vérification actuelle**. Ils proviennent des sorties incorporées dans le notebook historique non suivi `02_CyberVision_WGAN_GP_Modele_A (1).ipynb`, exécuté sur Colab GPU et daté antérieurement à cette branche :

- 100 époques terminées ;
- meilleur checkpoint annoncé à l'époque 50 ;
- distance de validation minimale annoncée : 0.07182100154459477 ;
- 23 000 exemples synthétiques exportés sur 11 classes ;
- zéro doublon exact et zéro quasi-doublon signalé pour les trois classes prioritaires ;
- 100 % des lignes synthétiques brutes et post-traitées comportaient au moins une violation parmi les contraintes alors considérées fiables.

Le notebook historique indique aussi des checkpoints d'environ 10.51 Mo enregistrés sur Google Drive. Ces checkpoints, `metrics.json`, Parquet synthétiques et figures ne sont pas présents dans le dépôt local ; les résultats ne peuvent donc pas être recalculés ici.

## 6. Vérifications actuelles

Environnement CPU utilisé pour les tests actuels : Python 3.11.13, PyTorch 2.2.2 sans CUDA, NumPy 1.26.4, pandas 2.3.3, PyYAML 6.0.3, matplotlib 3.11.2, pyarrow 16.1.0, SciPy 1.17.1, scikit-learn 1.9.1 et pytest 9.2.0.

Seaborn n'était pas installé dans l'environnement local. Il reste nécessaire aux heatmaps du notebook ; sa version devra être affichée et enregistrée lors du prochain lancement Colab. Aucune version Seaborn n'est présentée comme validée actuellement.

Les tests actuels couvrent les formes et gradients du générateur, le score du critique, la gradient penalty, la génération conditionnelle et le padding. Résultat réel de cette étape : **5 tests réussis sur 5 en 3,25 s** sur CPU. Aucun entraînement complet, aucune cellule GPU et aucune lecture des Parquet privés n'ont été exécutés pendant cette étape.

### 6.1 Validation fonctionnelle Colab transmise par l'utilisateur

Ces résultats ont été observés par l'utilisateur sur Google Colab le 9 décembre 2026. Ils n'ont pas été reproduits localement par P2 :

- Python 3.13.18 ; PyTorch 2.14.1+cu130 ; CUDA runtime 13.0 ; CUDA disponible ; device `cuda` ;
- NumPy 2.4.6, pandas 2.2.3, PyYAML 6.0.4, pyarrow 23.0.1 ;
- matplotlib 3.10.0, seaborn 0.13.2, SciPy 1.16.3, scikit-learn 1.6.1 ;
- téléversement/extraction du ZIP et montage Drive réussis ;
- train `(1560917, 65)` dans `[-1, 1]` ; validation `(336496, 65)` dans `[-1.0129449367523193, 1.0944148302078247]` ;
- 11 classes ; sortie générateur `(4, 63)`, minimum `-0.9892670512199402`, maximum `0.9941580295562744` ;
- sortie critique `(4,)` ; gradient penalty finie `0.5356815457344055` ;
- nouveau dossier de run isolé ; absence de checkpoint/métriques signalée explicitement comme attendu.

Le `UserWarning` lié à la conversion de tenseurs avec gradients a ensuite été corrigé dans la démonstration avec `demo.detach().min().item()` et `demo.detach().max().item()`.

### 6.2 Premier smoke test instrumenté GPU transmis par l'utilisateur

Les valeurs ci-dessous proviennent de l'exécution manuelle du runner par
l'utilisateur sur Google Colab, avec une Tesla T4. Elles valident techniquement le
budget, l'instrumentation et la production des artefacts. Elles ne constituent ni
une mesure de convergence, ni un résultat de performance finale du modèle A :

- statut `completed`, erreur `null`, seed 42 ;
- 100 updates critique et 20 updates générateur ;
- 51 200 exemples traités par C et 10 240 par G ;
- temps mesuré : 2.4603241199999957 s ;
- débit mesuré : 24 972.31950073314 exemples/s ;
- pic CUDA alloué : 50 671 104 octets ; pic réservé : 58 720 256 octets ;
- générateur : 470 687 paramètres ; critique : 443 745 paramètres ;
- critic loss : -1.9096281921863556 ;
- generator loss : -0.8875502476235851 ;
- gradient penalty : 0.055548903667368 ;
- distance de validation : 0.2679990977048874 ;
- tous les artefacts attendus présents.

Le fichier `checkpoints/metrics.json` transmis contient exactement une observation,
à `epoch=0.0`, `critic_updates=100` et `generator_updates=20`. Les quatre métriques
sont présentes et finies.

Les quatre panneaux de `training_curves.png` paraissaient vides parce que la fonction
appelait `plot` sans marqueur : avec une seule observation, aucun segment de ligne
n'existe. La correction ajoute un marqueur visible, utilise les updates critique en
abscisse pour un budget fixe et sépare désormais :

- `training_metrics.json`, pertes C/G/GP agrégées à
  `loss_log_interval_updates` updates critique ;
- `metrics.json`, évaluations de validation aux frontières déjà prévues.

La fréquence de validation n'a pas été augmentée. Les intervalles incomplets gardent
uniquement leurs observations réelles ; une perte G absente reste `null`. Les anciens
historiques sans `training_metrics.json` ou sans compteur d'updates restent pris en
charge.

## 7. Limites constatées avant l'exécution Kaggle V4

- Les Parquet train/validation/test privés sont absents localement.
- Les checkpoints et métriques historiques sont absents localement.
- Le premier smoke test instrumenté a été confirmé sur Colab par l'utilisateur ; un
  entraînement expérimental complet reste non réalisé à cette étape.
- Le smoke test réalise quelques mises à jour WGAN-GP lorsqu'il est exécuté ; ses métriques ne doivent jamais être publiées comme expérience.
- La validation historique repose sur un sampler équilibré avec remplacement et reste bruitée pour les classes rares, notamment DoS Slowhttptest.

### 7.1 Instrumentation et runner ajoutés

La boucle accepte désormais un budget optionnel `critic_updates_budget`. `null`
conserve strictement le mode historique par époques. En mode fixe, l'arrêt a lieu
exactement après le nombre demandé d'updates critique ; G est mis à jour lorsque le
compteur critique global est divisible par `n_critic`. Un reste ne déclenche pas de
mise à jour G supplémentaire.

Le calcul historique a été revérifié à partir de la logique réelle :
`floor(1560917 / 512) = 3048` batches par époque, donc 304 800 updates critique sur
100 époques et 60 960 updates générateur avec `n_critic=5`. Ces valeurs ne sont pas
activées par défaut.

Le runner YAML et l'instrumentation enregistrent configuration effective, seed,
architecture, paramètres, compteurs, exemples, temps, débit, environnement,
métriques, statut et erreur. Sur CPU, le nom GPU et les pics mémoire CUDA restent
explicitement `null`.

Vérification actuelle sur données artificielles : **11 tests réussis** au total,
dont six nouveaux tests d'instrumentation. Un dry-run réel de `model_a.yaml` a créé
uniquement `config_effective.yaml` et `run_summary.json`, avec zéro update et sans
charger les Parquet.

La reprise au batch exact n'est pas garantie : `latest.pt` restaure réseaux,
optimiseurs, RNG, compteurs et budget à la dernière frontière de checkpoint, mais la
position interne du sampler/DataLoader dans une époque n'est pas sérialisée.

La correction de visualisation ajoute des tests dédiés aux historiques de zéro, un
et plusieurs points. Ils vérifient l'absence de séries inventées, le marqueur du point
unique, l'abscisse en updates pour un budget fixe et le repli sur l'époque pour les
historiques anciens. Les tests d'entraînement vérifient aussi que le dernier intervalle
partiel conserve ses nombres réels d'observations C/G.

Suite CPU complète réellement relancée après cette correction : **14 tests réussis
en 27,48 s**. Aucun entraînement CIC-IDS2017 n'a été exécuté.

Le passage de 11 à 14 correspond exactement à **trois** tests supplémentaires de
visualisation (zéro, un et plusieurs points), et non quatre.

### 7.2 Audit et protocole de validation comparable

Audit de l'ancien comportement, réalisé avant modification :

- le DataLoader de validation utilisait `WeightedRandomSampler` avec remplacement,
  `num_samples=len(validation)` et des poids inverses aux effectifs ;
- seules les premières `validation_batches × batch_size` sorties étaient consommées ;
- les classes étaient équilibrées en espérance, sans quota exact par évaluation ;
- le RNG du sampler, initialisé à `project.seed + 1`, avançait entre les validations :
  les lignes réelles changeaient donc entre checkpoints ;
- `torch.randn` utilisait le RNG global du device : le bruit dépendait de l'historique
  d'entraînement et la validation modifiait l'état RNG utilisé ensuite ;
- le batch de validation était celui de l'entraînement, influençant le nombre de
  lignes, la composition des batches et le score ;
- le score calculait, par batch, `mean(abs(mean(real)-mean(fake))) +
  mean(abs(std(real)-std(fake)))`, puis la moyenne des batches ;
- `best.pt` était remplacé uniquement pour une distance strictement inférieure.

Les Parquet privés sont absents localement, donc leurs effectifs actuels par classe
n'ont pas été recalculés. L'effectif de 161 pour DoS Slowhttptest est une information
historique fournie ; il n'est pas présenté comme une mesure locale actuelle.

Le nouveau mode configurable fixe un quota par classe, les observations réelles, les
labels et le bruit latent avec une seed indépendante de celle de l'entraînement. Les
RNG NumPy et PyTorch utilisés sont locaux. Une classe sous le quota inclut d'abord
toutes ses lignes, puis complète avec remplacement ; l'artefact distingue
explicitement `selected`, `distinct` et `repeated`.

La configuration proposée, sans calibration, est : seed 20261209, 161 observations
par classe, batch de validation 512 et intervalle de 1 000 updates critique en mode
budget. Cela représente 1 771 exemples par validation pour 11 classes. Le batch
d'entraînement n'intervient pas dans ce budget.

`validation_protocol.json` contient les effectifs par classe et une empreinte SHA-256
des entrées fixes et de la configuration. `metrics.json` conserve les évaluations de
validation ; `training_metrics.json` conserve les pertes périodiques.

En mode budget, les validations ont lieu aux multiples de l'intervalle et au budget
final, sans doublon si les deux coïncident. Les configurations anciennes sans ce mode
gardent les validations de fin d'époque et les anciens checkpoints restent lisibles.

Les garanties testées concernent le CPU. Les entrées sont identiques sur GPU, mais une
égalité bit-à-bit inter-GPU ou CPU/GPU n'est pas garantie sans validation spécifique
des kernels, versions CUDA et matériels.

Tests CPU finaux après intégration : **21 tests réussis en 29,80 s**. Les sept cas ajoutés à
la base de 14 couvrent le protocole, les classes rares, les RNG, l'indépendance du
batch d'entraînement, les frontières régulières/finales et la traçabilité jusque dans
`latest.pt`. Aucun entraînement CIC-IDS2017 n'a été lancé.

### 7.3 Audit des checkpoints et fiabilisation de la reprise

Avant correction, `latest.pt` était écrit uniquement après une validation. Une
interruption entre deux validations perdait donc toutes les updates depuis la dernière
frontière. `torch.save` écrivait directement sur la destination. Les historiques JSON
pouvaient être en avance ou en retard sur le checkpoint, et aucune comparaison de
l'empreinte de validation n'était réalisée à la reprise.

Les checkpoints contenaient déjà réseaux, optimiseurs, RNG Python/NumPy/PyTorch/CUDA,
compteurs C/G, exemples, historiques, accumulateur de pertes, temps, budget et meilleur
score. En revanche, l'état du sampler, la position dans le DataLoader, les files de
workers et les batches préchargés n'étaient pas sérialisés. Cette limite subsiste : une
reprise restaure le dernier état logique sauvegardé, mais ne garantit pas les mêmes
poids qu'un run continu.

La nouvelle option `checkpoint_interval_updates: 1000` écrit `latest.pt` aux multiples
globaux de 1 000 updates critique sans déclencher de validation. La sauvegarde finale
reste obligatoire. Les frontières coïncidentes sont dédupliquées et `best.pt` reste
strictement réservé aux améliorations de validation.

Les checkpoints et historiques JSON utilisent désormais un fichier temporaire puis
un remplacement. À la reprise, le checkpoint réécrit les JSON et devient la source de
vérité. Seed, architecture, hyperparamètres, budget, configuration et empreinte de
validation sont contrôlés. Une empreinte différente bloque la reprise explicitement.

Pour un ancien checkpoint sans empreinte, la lecture reste possible. Si un protocole
déterministe courant est fourni, l'ancienne meilleure distance est réinitialisée avec
un avertissement afin de ne pas comparer silencieusement deux protocoles.

Une interruption volontaire conserve le dernier checkpoint périodique et produit le
statut `interrupted`; une erreur produit `failed`. Une déconnexion brutale ou un arrêt
forcé de Colab ne permet pas de garantir l'exécution du gestionnaire ni une sauvegarde
supplémentaire. Sur Google Drive, le remplacement est une protection locale utile mais
la réplication distante immédiate n'est pas garantie.

Suite CPU complète après cette étape : **25 tests réussis en 32,08 s**. Les contrôles
de reprise utilisent uniquement de petits tenseurs artificiels et ne démontrent aucune
égalité numérique CPU/GPU.

### 7.4 Correction ciblée de la restauration RNG GPU

La reprise Colab du checkpoint interrompu à 50 updates C / 10 updates G a révélé une
erreur avant toute nouvelle update : avec `map_location="cuda"`, le ByteTensor stocké
dans `rng_state["torch"]` était chargé sur `cuda:0`, alors que
`torch.set_rng_state` attend un ByteTensor CPU. Les états de `rng_state["cuda"]`
étaient déplacés de la même façon et présentaient le même risque avec
`torch.cuda.set_rng_state_all`.

La correction est limitée à `_restore_rng_state` : l'état CPU et chaque état CUDA
sont convertis vers CPU au moment de la restauration. Cette conversion ne change ni
le dtype `torch.uint8`, ni les octets, ni le format des checkpoints existants.

Les tests locaux reproduisent les séquences Python, NumPy et PyTorch CPU après
sauvegarde/restauration et vérifient la compatibilité du dictionnaire RNG existant.
Les deux scénarios nécessitant CUDA sont explicitement ignorés localement : leur
validation réelle reste à effectuer sur Colab GPU.

Résultat local après correction : **28 tests réussis, 0 échec, 2 ignorés en 30,02 s**.
Les deux tests ignorés sont uniquement les scénarios CUDA.

Cette correction ne change pas la limite déjà documentée : l'état du DataLoader, du
`WeightedRandomSampler`, des workers et la position exacte dans l'époque ne sont pas
sérialisés. Une reprise ne garantit donc toujours pas la trajectoire numérique exacte
d'un run continu.

## 8. Préparation de la calibration et des exports P4 — 10 décembre 2026

Trois configurations dédiées ont été ajoutées sans modifier `model_a.yaml`. C0 reprend
le MLP de référence et les LR `1e-4`; C1 ne change que le LR commun G/C à `5e-5`; C2
ne change que les largeurs G `[128,256,256]` et C `[256,256,128]`. Toutes utilisent
un budget de 10 000 updates C, seed 42, batch 512, `n_critic=5`, GP 10, pertes toutes
les 100 updates, et validation/checkpoint toutes les 1 000. C0/C2 est une ablation de
capacité MLP, pas une comparaison MLP/CNN.

Les paramètres mesurés à l'instanciation sont 470 687 G / 443 745 C pour C0 et C1,
et 137 247 G / 123 745 C pour C2. Les trois dry-runs CPU ont réellement réussi. Aucun
résultat de convergence ne peut en être déduit.

La génération expérimentale calcule désormais les effectifs des classes `Bot`,
`PortScan` et `DoS Slowhttptest` depuis le train uniquement, pour les ratios 0,5/1/2.
La règle est `floor(ratio × effectif_train + 0.5)`. Une seed PyTorch locale rend la
génération reproductible sans consommer le RNG global. Les anciens volumes 5 000/1 000
du notebook restent disponibles uniquement pour reproduire le protocole historique.

Chaque ratio écrit dans un nouveau dossier les versions normalisée, inverse brute et
post-traitée, plus une provenance contenant configuration, seeds, checkpoint et son
SHA-256, effectifs, règle d'arrondi, 63 variables et encodage. Aucun padding 8×8
n'entre dans les Parquet. Un dossier existant provoque une erreur au lieu d'être
écrasé.

L'automatisation reste volontairement légère : le runner existant exécute C0/C1/C2,
puis un collecteur produit CSV et courbes comparatives. Seuls les runs `completed`
ayant atteint leur budget et possédant une validation finale sont sélectionnables.
Le critère primaire est la distance au budget final ; la meilleure distance historique
est enregistrée séparément.

Tests locaux finaux avant exécution Kaggle : **46 réussis, 0 échec, 2 ignorés en
39,69 s**. Les deux scénarios
ignorés exigent CUDA. Trois smoke tests d'une update C par configuration utilisent
uniquement des données artificielles contrôlées ; ils ne sont pas des résultats
CIC-IDS2017. Les Parquet réels train/validation étant absents, aucun essai réel de 100
updates et aucune calibration de 10 000 updates n'avaient alors été lancés localement.

Avant livraison V4, deux ambiguïtés ont été fermées. Le collecteur refuse maintenant
de mélanger des budgets ou protocoles de validation différents. La configuration est
sélectionnée sur la distance au budget final et ses exports utilisent le `latest.pt`
de cette même frontière. `best.pt` reste le meilleur point historique mais n'est plus
proposé comme substitut silencieux. L'outil d'export contrôle configuration, seed,
budget, compteur et présence de la distance finale avant toute génération.

## 9. Synchronisation des résultats Kaggle V4 — 10 décembre 2026

Le notebook Kaggle exécuté et les deux archives de résultats ont été audités sans
relancer d'entraînement. Les quatre distances finales concordent avec les mesures
historiques communiquées : C0 `0.1138250679`, C1 `0.1467321925`, C2 seed 42
`0.1047741771` et C2 seed 43 `0.1137582660`. Aucun résultat divergent n'a remplacé
silencieusement ces mesures.

C2 est retenue sur la distance finale à 10 000 updates C : amélioration de 7.95 %
face à C0 et de 28.59 % face à C1, avec 260 992 paramètres et 31.324 MiB au pic CUDA
alloué. La seconde seed donne un minimum de `0.1106271278` à 9 000 updates, mais son
export utilise bien `latest.pt` à 10 000 selon le critère fixé. La moyenne finale des
deux seeds est `0.1092662215`, écart-type échantillonnal `0.0063527102`.

Les six couples seed/ratio ont produit 18 Parquet validés dans le notebook : ratios
0,5/1/2, trois représentations, 63 variables puis `label` et `label_index`. Les
effectifs par seed sont respectivement 3 089, 6 176 et 12 352 lignes. Les six
provenances concordent avec les SHA-256 recalculés des checkpoints C2.

Le notebook est intégré sous `notebooks/cybervision-gen-p2-v4.ipynb` sans supprimer
les notebooks existants. Son audit de reproductibilité montre des chemins Kaggle et
noms de fichiers spécifiques, des dépendances non figées exactement et l'absence
d'un drapeau global empêchant un premier « Run all ». Les assertions empêchent en
revanche l'écrasement des dossiers de résultats existants. Le détail complet, les
empreintes des pièces et la passation P3/P4 figurent dans
`docs/AUDIT_RESULTATS_P2_V4.md`.

## 10. Validation finale de la reprise GPU — 10 décembre 2026

Le checkpoint historique Colab, SHA-256
`59fa984ac81f717e59dcba41721fa5f3b8a3120d64cc3b24f46f66894dc88d32`,
a été retrouvé à 50 C / 10 G. Son contenu, ses RNG CPU/CUDA et son protocole de
validation ont été inspectés avant reprise. Seuls les chemins de données et d'artefacts
ont été adaptés à Kaggle ; architecture, hyperparamètres et budget sont inchangés.

La reprise atteint 300 C / 60 G avec le statut `completed` et le code retour 0. Les
trois validations et quinze points de pertes sont finis et sans doublon. La distance
finale est `0.19626770168542862`, contre `0.19230104237794876` pour le run continu,
soit 2.0627 % d'écart relatif. La migration fonctionnelle est donc validée, sans
revendiquer une reproductibilité bit à bit.

## 11. Extensions restant reportées

AMP, CNN, CTGAN, perte auxiliaire de classification, calibration du poids de
plausibilité, perte contrastive et générateur tabulaire externe n'ont pas été exécutés
dans cette livraison. La qualité par classe, la plausibilité physique, la diversité,
la fidélité et l'utilité applicative doivent être confirmées avec P3/P4. Le jeu de
test réel reste réservé jusqu'au gel du protocole.
