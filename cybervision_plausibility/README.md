# cybervision_plausibility — Personne 3 : plausibilité et conditionnement renforcé

Ce dossier contient les modèles **B** (contraintes de plausibilité) et **C** (conditionnement
renforcé), ainsi que leur évaluation par rapport au modèle de référence **A**.
Il s'appuie sur `cybervision_data/` (Personne 1) et `cybervision_gan/` (Personne 2)
**sans les modifier**. Le jeu de test n'est jamais utilisé.

## Modèles

| Modèle | Description |
|---|---|
| **A** | WGAN-GP conditionnel de référence (Personne 2), réentraîné avec le même code |
| **B** | A + pénalité de plausibilité différentiable (λ choisi sur la validation) |
| **C** | B + critique à projection (renforce le conditionnement par classe) ; échantillonnage équilibré conservé |

Les trois modèles partagent la même architecture de générateur, la même graine, le même nombre
d'époques et le même critère de sélection du checkpoint.

## Contenu

| Fichier | Rôle |
|---|---|
| `catalogue_contraintes.py` | Vérifie chaque contrainte sur les données réelles et décide lesquelles imposer (v1) |
| `contraintes.py` | v2 : lit le fichier commun P1/P3 `contraintes_harmonisees.json` (règles imposées = `gardee` ET `imposee_modele_B`) |
| `penalites.py` | Pénalités de plausibilité différentiables (PyTorch) |
| `critique_projection.py` | Critique à projection du modèle C |
| `entrainement.py` | v2 : variantes P3 entraînées avec le runner de P2 (budget fixe, validation déterministe), via ses points d'extension |
| `configs/` | Configurations P3 héritées de la config commune C2 de P2 |
| `calibration_lambda.py` | Tâche 3 : runs A-C2 (seeds 42, 43) et B (λ_plaus 0,03 / 0,1 / 0,3), sélection de λ |
| `outils/` | Empreintes des données, plan B (contrôle des checkpoints de P2) |
| `docs/` | Journal P3 et plan GPU |
| `reparation.py` | Post-traitement de cohérence (réparation déterministe) |
| `comparaison.py` | Génération, mesures, figures et export des données synthétiques |
| `creer_zip_colab.py` | Prépare le code pour l'exécution sur Google Colab |
| `notebooks/` | Notebook Colab pour les entraînements sur GPU |
| `resultats/` | Catalogue des contraintes, tableaux et figures de la comparaison |
| `test_*.py` | Tests automatiques |

## Reproduire

Depuis la racine du dépôt, avec les données privées placées dans `cybervision_data/data/processed/` :

```bash
python -m pytest -q cybervision_plausibility                    # tests
python cybervision_plausibility/catalogue_contraintes.py         # 1. catalogue des contraintes
# 2. entraînements v2 (GPU recommandé ; ~90 s par run) — A-C2 = config C2 de P2
python cybervision_plausibility/entrainement.py --config cybervision_plausibility/configs/B_c2.yaml --lambda 0.1
python cybervision_plausibility/entrainement.py --config cybervision_plausibility/configs/C_proj_c2.yaml
#    (--smoke : 5 updates critique ; --seed 43 ; --resume-run <dossier du run>)
python cybervision_plausibility/comparaison.py                   # 3. comparaison
```

Les runs v2 sont écrits dans `sorties/runs/` (exclu de Git) ; chacun contient, en plus des sorties de P2,
`p3_validation.json` (empreinte du protocole de validation, distance de validation et pénalité sur
`latest.pt`). La boucle v1 (100 époques) reste dans l'historique Git (commit e16d089).
Les checkpoints v1 sont dans `sorties/` (exclu de Git). Les entraînements ont été réalisés
sur Google Colab (GPU T4) avec le notebook fourni.

## Principaux résultats

- **Catalogue** : 144 contraintes imposées sur 147 ; les contraintes temporelles non fiables sur
  les données réelles ne sont pas imposées.
- **Plausibilité** : le taux « au moins une contrainte violée » sature à 100 % pour tout générateur
  continu, car les données réelles contiennent de nombreuses égalités exactes. Mesurées par leur
  ampleur, les erreurs importantes diminuent nettement avec B et C par rapport à A.
- **Réparation** : après post-traitement, les données synthétiques respectent toutes les contraintes
  imposées ; les données réelles ne sont jamais modifiées ; C nécessite le moins de corrections.
- **Ressemblance et diversité** : comparables entre les trois modèles ; aucune copie des données
  d'entraînement.
- **Fidélité à la classe** : améliorée pour certaines classes rares seulement ; résultat mitigé pour C.

Le détail est dans `resultats/v1/comparaison/resume.md` (résultats v1 conservés ; la v2 est dans `resultats/v2/`).

## Limites

- Un seul entraînement par modèle : les petits écarts entre B et C sont à interpréter avec prudence.
- Les relations temporelles restent le point faible des trois modèles.
- Les résultats restent provisoires tant que l'audit temporel des données n'est pas finalisé.

## Données pour la Personne 4

`comparaison.py` exporte, pour chaque modèle, dans `sorties/<modèle>/generated/` : les données
non post-traitées, arrondies, et réparées (`synthetic_repaired.parquet`, recommandé).
