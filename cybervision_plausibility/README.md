# cybervision_plausibility — Personne 3 : plausibilité et conditionnement renforcé (v2)

Ce dossier contient la partie P3 de CyberVision Gen : pénalité de plausibilité, classification auxiliaire
(contribution centrale demandée par le professeur), reconstruction des variables dépendantes, critique à projection
(variante de comparaison), mesures avant/après réparation et exports pour P4.
Il s'appuie sur `cybervision_data/` (P1) et sur le runner de `cybervision_gan/` (P2) ; le jeu de test n'est jamais lu.

**Rapport v2 : [`RAPPORT_P3_v2.md`](RAPPORT_P3_v2.md).** Journal complet (tous les essais, échecs compris) :
[`docs/journal_P3.md`](docs/journal_P3.md).

## Modèles v2 (tous en configuration C2 de P2, budget 10 000 C / 2 000 G, `latest.pt`)

| Modèle | Description | Statut |
|---|---|---|
| **A** | A-C2 de P2 réentraîné sur les données P1 (runner et config de P2) | référence |
| **B** | A + pénalité de plausibilité, λ_plaus = 0,3 (calibré sur 0,03 / 0,1 / 0,3) | comparé |
| **C_aux** | B + perte de classification auxiliaire (classifieur MLP gelé), λ_cls ∈ {0,1 ; 0,5 ; 1} | contribution centrale, **non retenue** (λ_cls = 0) |
| **B_recon** | B + reconstruction des 3 variables dépendantes (égalités non ambiguës) | **variante retenue** |
| **C_proj** | B + critique à projection (ancien C de la v1) | variante de comparaison |

## Contenu

| Fichier | Rôle |
|---|---|
| `contraintes.py` | Lit le fichier commun P1/P3 `contraintes_harmonisees.json` (règles imposées = `gardee` ET `imposee_modele_B`) |
| `penalites.py`, `reparation.py` | Pénalité de plausibilité différentiable ; réparation déterministe après génération |
| `entrainement.py` | Lance les variantes P3 avec le runner de P2 (points d'extension ; λ = 0 ⇒ identique bit à bit à P2) |
| `classifieur_auxiliaire.py` | Classifieur auxiliaire gelé (train réel, sélection sur validation, SHA-256) et perte du générateur |
| `reconstruction.py` | Couche sans paramètre de B_recon (égalités exactes par construction) |
| `critique_projection.py` | Critique à projection (C_proj) |
| `calibration_lambda.py`, `calibration_cls.py` | Tâches 3 et 5 : runs et règles de choix de λ_plaus et λ_cls (écrites avant les runs) |
| `variantes.py`, `choix_variante.py` | Runs C_proj / B_recon ; règle de choix de la variante retenue |
| `mesures_generation.py`, `comparaison_finale.py` | Fidélité RF, diversité, violations, copies/DCR, avant et après réparation |
| `complement_seed43.py` | Seed 43 de B et C_aux (complément de confirmation, hors règle de sélection) |
| `regime_reduit.py`, `mesures_regime_reduit.py` | Fractions 1 / 5 / 10 % du train ; copies et DCR |
| `exports_p4.py`, `verifier_exports_p4.py` | Exports au contrat de P2 pour P4 et leur vérification |
| `pipeline_colab.py`, `donnees_colab.py`, `chemins.py`, `creer_zip_colab.py`, `notebooks/04_P3_v2_complet.ipynb` | Pipeline Colab complet et reprenable |
| `outils/` | Empreintes des données, diagnostic d'empreinte Windows/Linux, contrôle des checkpoints de P2, instrumentation, analyse de précision, distances des runs, bruit de la RF, vérification des chiffres du rapport |
| `catalogue_contraintes.py`, `comparaison.py`, `notebooks/03_P3_entrainement_A_B.ipynb` | Code v1 (conservé pour les résultats v1) |
| `configs/` | Configurations P3 héritées de C2 (seules les clés P3 changent) |
| `test_*.py` | Tests automatiques |

## Résultats (`resultats/`)

| Dossier | Contenu |
|---|---|
| `v1/` | Résultats v1 (100 époques, une graine), conservés tels quels |
| `v2/comparaison_finale_complete/` | **Source unique des chiffres du rapport** : tous les modèles, seeds 42 et 43, calculée sur Colab |
| `v2/comparaison_finale/` | Même comparaison recalculée sous Windows sur les mêmes checkpoints ; gardée **uniquement** pour mesurer le bruit de la forêt de fidélité (`v2/bruit_rf/`) |
| `v2/calibration_lambda/`, `v2/calibration_cls/`, `v2/choix_variante.md`, `v2/variante_retenue.json` | Tableaux et fichiers de choix |
| `v2/complement_seed43/` | Seed 43, hors règle de sélection (fichiers de choix figés, SHA-256) |
| `v2/classifieur_auxiliaire/` | Métadonnées, SHA-256, matrice de confusion, analyse de précision |
| `v2/distances_runs/` | Distance de validation et pénalité des 20 runs (lues dans les runs) |
| `v2/regime_reduit/`, `v2/regime_reduit_mesures/` | Fractions vérifiées, classifieurs réduits, copies et DCR |
| `v2/exports_p4/` | Contrôles des exports livrés à P4 (174 contrôles) |
| `v2/courbes/`, `v2/instrumentation_tous_les_runs.md` | Courbes, temps, mémoire GPU, paramètres de chaque run |

Les dossiers `comparaison_finale_colab/` et `comparaison_finale_seed42/` (étapes intermédiaires du pipeline Colab) ont
été retirés du dépôt : toutes leurs valeurs sont identiques (écart 0) aux lignes correspondantes de
`comparaison_finale_complete/`, et le choix de variante qui en dépendait est tracé dans `choix_variante.md` et
`variante_retenue.json`.

## Reproduire (v2)

Depuis la racine du dépôt, données privées P1 dans `cybervision_data/data/processed/` (hors Git). Les entraînements ont
été faits sur Colab (Linux, Tesla T4) : l'empreinte de validation attendue y est celle de P2, `82563aec…` ; sous Windows,
la même validation donne `91d9107b…` (bruit `torch.randn` différent d'1 à 2 ULP ; voir le journal). Ne pas mélanger les
runs des deux plateformes.

```bash
python -m pytest -q cybervision_gan cybervision_plausibility     # tests
# Pipeline complet sur GPU (Colab) : notebooks/04_P3_v2_complet.ipynb (étapes reprenables), ou étape par étape :
python cybervision_plausibility/calibration_lambda.py lancer --device cuda && python cybervision_plausibility/calibration_lambda.py selectionner
python cybervision_plausibility/calibration_cls.py lancer --device cuda && python cybervision_plausibility/calibration_cls.py mesurer && python cybervision_plausibility/calibration_cls.py selectionner
python cybervision_plausibility/variantes.py lancer --device cuda
python cybervision_plausibility/comparaison_finale.py            # mesures (tâche 8)
python cybervision_plausibility/choix_variante.py                # variante retenue
python cybervision_plausibility/regime_reduit.py lancer --tache 9 --device cuda
python cybervision_plausibility/regime_reduit.py lancer --tache 10 --device cuda
python cybervision_plausibility/complement_seed43.py lancer --device cuda && python cybervision_plausibility/complement_seed43.py tableau
# Exports P4 et vérification (dossier de livraison hors Git)
python cybervision_plausibility/exports_p4.py --sortie <dossier de livraison>
python cybervision_plausibility/verifier_exports_p4.py --livraison <dossier de livraison> --p2 <exports P2> --copie-resultats cybervision_plausibility/resultats/v2/exports_p4
# Fichiers de synthèse du rapport et contrôle des chiffres
python cybervision_plausibility/outils/distances_runs.py
python cybervision_plausibility/outils/bruit_rf_plateformes.py
python cybervision_plausibility/outils/verifier_chiffres_rapport.py --git
```

Les runs sont écrits dans `sorties/runs/v2/` et les checkpoints restent hors Git (`sorties/`, `*.pt`, `*.parquet`).

## Principaux résultats (détail et sources dans le rapport)

- **λ_plaus = 0,3** retenu (règle fixée avant les runs) : pénalité de validation réduite de 72,0 % par rapport à A, distance
  +2,75 %. C'est la borne haute de la grille : l'optimum peut être au-delà.
- **Classification auxiliaire : résultat négatif sur 2 seeds.** Aucun λ_cls ne respecte à la fois la distance, la
  pénalité et la diversité ; λ_cls = 0,5 et 1 dégradent la distance de plus de 40 % et la plausibilité. Le classifieur gelé
  est « satisfait » (89 à 95 % des flux générés bien classés) alors que la forêt de fidélité ne suit pas : hypothèses (a)
  classifieur trop permissif, (b) classifieur trompé, non démontrées.
- **B_recon retenu** pour sa plausibilité : égalités imposées exactes (0,00 % d'erreurs > 10 % contre 95,66 % pour B),
  pénalité divisée par environ 3. Son avance en fidélité sur B (0,7 point en seed 42) est dans le bruit de la forêt.
- **Fidélité faible pour tous les modèles** (Bot autour de 1 %), avec un budget commun environ 30 fois plus court que celui
  de la v1 ; ce constat rejoint la fiche du professeur.
- **Aucune copie** du train (0 % de quasi-copies), y compris en régime réduit à 1 % (20 Bot dans le train).

## Limites

Deux graines seulement (seed unique pour C_proj, C_aux λ_cls = 0,5 et le régime réduit) ; bruit de la forêt de fidélité
d'environ 1,5 point ; validation de DoS Slowhttptest bruitée (161 flux) ; train de P2 invérifiable (A réentraîné) ;
exports P4 générés sous Windows (écart d'environ 1 ULP sur le bruit latent). Voir la section 10 du rapport.

## Données pour la Personne 4

B_recon, seeds 42 et 43, ratios 0,5 / 1 / 2, au contrat d'export de P2 (`scaled`, `raw`, `postprocessed` = arrondi P1 +
réparation P3, `provenance.json` avec SHA-256), graine de génération 4242. Les fichiers sont livrés hors Git ; leurs
contrôles sont dans `resultats/v2/exports_p4/verification_exports.csv`.
