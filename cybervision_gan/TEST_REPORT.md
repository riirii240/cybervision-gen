# Rapport de vérification — Modèle A

## Audit des sorties Kaggle V4 — 10 décembre 2026

Les sorties GPU fournies après les tests locaux ci-dessous ont été auditées sans
relance. Les archives passent leur CRC, les quatre runs scientifiques sont complets
à 10 000 updates C / 2 000 updates G, les métriques concordent avec le notebook et
les 18 Parquet sont présents avec six provenances. Les SHA-256 des deux checkpoints
C2 utilisés concordent avec ces provenances. Le rapport détaillé est
`docs/AUDIT_RESULTATS_P2_V4.md`.

Les paragraphes historiques ci-dessous restent datés de leur vérification locale :
leurs mentions « non exécuté localement » ne contredisent pas l'exécution Kaggle
ultérieure.

## Validation de la reprise GPU historique — 10 décembre 2026

Le notebook Kaggle de reprise authentifie le checkpoint Colab à 50 C / 10 G, vérifie
ses RNG CPU/CUDA et l'empreinte du protocole, puis reprend le run sur un Tesla T4
jusqu'à 300 C / 60 G. Statut `completed`, code retour 0, trois points de validation,
quinze points de pertes, distance finale `0.19626770168542862`.

La comparaison au run continu (`0.19230104237794876`) donne 2.0627 % d'écart relatif.
La reprise fonctionnelle est validée ; aucune égalité bit à bit n'est revendiquée.

## Calibration et exports par ratios — 10 décembre 2026

Trois configurations de calibration ont été validées : C0 référence, C1 avec le seul
facteur LR G/C à `5e-5`, et C2 avec le seul facteur capacité MLP réduit. Les tests
contrôlent les différences YAML exactes, les formes 63D, les paramètres, les
checkpoints, le protocole déterministe et les dry-runs du runner.

Les tests d'export couvrent les ratios 0,5/1/2 calculés depuis des labels train
artificiels, l'arrondi half-up, la reproductibilité par seed locale, les trois niveaux
d'export, l'inverse scaling, la provenance SHA-256, l'absence de padding tabulaire et
le refus d'écrasement. La collecte comparative est testée avec des artefacts contrôlés
et ne sélectionne que les runs terminés à leur budget final.

Trois smoke tests CPU contrôlés ont parcouru le runner complet avec une update critique
par configuration, 11 classes et 63 variables artificielles. Aucun fichier test réel
n'existait dans ces scénarios. Ces sorties ne sont pas des résultats CIC-IDS2017.

Commande complète réellement exécutée :

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider cybervision_gan/tests
```

Résultat réel final V4 : **46 tests réussis, 0 échec, 2 ignorés en 39,69 s**. Les deux tests
ignorés sont les contrôles RNG nécessitant CUDA, indisponible localement.

Les trois dry-runs CPU dédiés ont aussi réussi sans données ni entraînement : C0/C1
rapportent 470 687 paramètres G et 443 745 C ; C2 rapporte 137 247 G et 123 745 C.
Le budget effectif enregistré est 10 000 pour les trois configurations.

Le test supplémentaire utilise le véritable `FlowScaler` et le `scaler.json` P1 pour
vérifier l'ordre des 63 variables et un aller-retour inverse/transform à tolérance
numérique, sans lire de Parquet réel.

Les contrôles V4 refusent désormais une comparaison lorsque les budgets critique ou
les protocoles de validation diffèrent. L'export refuse un checkpoint dont les
sections modèle/entraînement/validation, la seed, le budget final ou la métrique de
validation finale ne correspondent pas à la configuration sélectionnée. La sélection
sur distance finale utilise `latest.pt` au budget final ; `best.pt` reste une métrique
historique distincte.

Les Parquet réels train/validation sont absents localement. Aucun smoke réel de 100
updates ni calibration de 10 000 updates n'a été lancé. Le split test réservé n'a pas
été consulté.

## Correction de restauration RNG multi-device — 10 décembre 2026

Le checkpoint GPU restait lisible, mais son chargement avec `map_location="cuda"`
déplaçait aussi les ByteTensor d'état RNG sur CUDA. `torch.set_rng_state` exige un
ByteTensor CPU, ce qui provoquait `TypeError: RNG state must be a torch.ByteTensor`.

La restauration normalise désormais l'état PyTorch CPU et chaque état RNG CUDA avec
`.cpu()` avant d'appeler les API PyTorch. Le format du checkpoint, le dtype `uint8` et
le contenu des états ne changent pas.

Tests ciblés locaux : **3 réussis, 2 ignorés**. Les tests ignorés couvrent le chargement
avec `map_location="cuda"` et la restauration des RNG CUDA ; ils sont marqués
explicitement `CUDA indisponible` et ne sont pas présentés comme réussis.

Suite CPU complète : **28 tests réussis, 0 échec, 2 ignorés en 30,02 s**.

## Audit final avant validation GPU groupée — 9 décembre 2026

Commande réellement relancée :

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider cybervision_gan/tests
```

Résultat réel : **25 tests réussis en 30,79 s**. Aucun entraînement CIC-IDS2017
local, aucune donnée privée et aucun split test n'ont été utilisés.

## Mise à jour visualisation et métriques périodiques — 9 décembre 2026

La cause des courbes vides du smoke test Colab est vérifiée : les quatre séries ne
contenaient qu'un point et `plot` n'utilisait aucun marqueur. La correction couvre :

- zéro point, sans création de série artificielle ;
- un point, rendu visible par un marqueur ;
- plusieurs points ;
- l'abscisse `critic_updates` en budget fixe ;
- le repli sur `epoch` pour les historiques anciens ;
- la séparation entre pertes périodiques (`training_metrics.json`) et validations
  (`metrics.json`) ;
- un dernier intervalle partiel sans invention d'une perte générateur absente.

Les tests utilisent uniquement des données artificielles CPU. Aucun Parquet privé et
aucun entraînement CIC-IDS2017 n'ont été chargés.

Commande réellement exécutée :

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider cybervision_gan/tests
```

Résultat réel : **14 tests réussis en 27,48 s**.

Le passage précédent de 11 à 14 correspond à **trois** nouveaux tests de courbes :
zéro, un et plusieurs points.

## Validation déterministe et comparable — 9 décembre 2026

Les nouveaux tests CPU artificiels couvrent : sélection et bruit reproductibles,
empreinte stable, même score pour le même modèle, absence d'effet sur les RNG globaux,
quotas exacts par classe, comptage distinct/répété pour une classe rare, indépendance
du batch d'entraînement, frontières fixes, évaluation finale sans doublon et
compatibilité des modes/checkpoints existants.

Aucun test réel, Parquet privé ou entraînement CIC-IDS2017 n'est utilisé. La
reproductibilité bit-à-bit GPU n'est pas revendiquée.

Commande complète réellement exécutée :

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider cybervision_gan/tests
```

Résultat final après ajout du protocole : **21 tests réussis en 29,80 s**. Le passage de
14 à 21 correspond à sept cas supplémentaires, dont deux cas paramétrés de frontières
de validation.

## Checkpoints périodiques et reprise cohérente — 9 décembre 2026

Les tests artificiels CPU vérifient : sauvegardes périodiques sans validation ajoutée,
sauvegarde finale, absence de doublons, restauration du budget et des historiques,
réconciliation des JSON depuis le checkpoint, interruption volontaire, compatibilité
d'un checkpoint ancien, refus d'une empreinte différente et préservation du précédent
`latest.pt` lorsqu'une écriture échoue avant remplacement.

La comparaison run continu/reprise porte sur les compteurs, le budget et les frontières
de métriques. Elle ne prétend pas établir l'égalité numérique exacte des poids, puisque
la position du sampler et du DataLoader n'est pas sérialisée.

Commande complète réellement exécutée après cette étape :

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider cybervision_gan/tests
```

Résultat final : **25 tests réussis en 32,08 s**.

## Mise à jour P2 — 9 décembre 2026

Commande :

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider cybervision_gan/tests
```

Résultat actuel : **11 tests réussis**. Aux cinq tests historiques s'ajoutent six
tests CPU artificiels couvrant le budget fixe, le ratio G/C, le mode historique,
les compteurs et checkpoints, la reprise, l'instrumentation CPU, les artefacts, le
dry-run, la protection contre l'écrasement et l'enregistrement d'un échec réel.

Le dry-run du runner avec `model_a.yaml` a également été exécuté localement sur CPU :
il a créé uniquement `config_effective.yaml` et `run_summary.json`, sans données ni
entraînement. Aucun entraînement CIC-IDS2017 n'a été lancé.

Date : 14 novembre 2026. Environnement local CPU macOS, Python 3.11,
PyTorch 2.2.2, NumPy 1.26.4 et pytest 9.2.0.

## Vérifications réellement exécutées

Commande :

```bash
.venv/bin/python -m pytest -q cybervision_gan/tests
```

Résultat : **5 tests réussis**.

- forme, plage `tanh` et gradients du générateur ;
- forme et absence de sigmoid du critique ;
- gradient penalty scalaire, finie, positive et différentiable ;
- génération par mini-batches en forme `(N,63)` ;
- conversion `(N,1,8,8)`, padding `(7,7)=0` et rejet des dimensions invalides.

Le notebook a aussi été parsé comme JSON, puis chaque cellule Python a été compilée
individuellement. Un smoke test d'intégration CPU sur 44 lignes artificielles
équilibrées (11 classes) a réellement exécuté une mise à jour WGAN-GP, calculé les
métriques, écrit `best.pt`/`latest.pt`, puis rechargé le checkpoint avec sa
configuration. Les nombres affichés par ce smoke test ne sont pas des résultats du
projet et ne doivent pas être publiés.

## Points non vérifiables dans ce dépôt

- Les Parquet privés `train_scaled.parquet` et `val_scaled.parquet` ne sont pas
  versionnés : le chargement complet et les effectifs réels n'ont pas été rejoués.
- Aucun entraînement complet GPU Colab n'a été lancé ; convergence, durée, mémoire
  et qualité statistique finale restent à mesurer.
- Les violations physiques du synthétique réel ne peuvent être rapportées avant un
  entraînement complet. Le notebook conserve bien l'export inverse non post-traité.
- Le split test n'a volontairement pas été chargé ou évalué.
- Trois corrélations rang/temps du rapport de la personne 1 sont sous 0,9 ; les
  résultats demeurent provisoires jusqu'à résolution ou validation de ce point.
