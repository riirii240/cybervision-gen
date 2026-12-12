> Document de planification (historique) ; les résultats réels sont dans `resultats/v2/`.

# Plan GPU P3 (v2)

Notebook unique prévu : `04_P3_v2_calibration.ipynb` (Colab/Kaggle). Environ 90 s par run C2 sur T4.
Tous les runs : config C2 de P2 (budget 10 000 C / 2 000 G), `latest.pt` au budget final, données P1.

## 0. Avant tout run : données de référence (règle n°3 des règles de travail P3)

```bash
python cybervision_plausibility/outils/empreinte_donnees.py \
    cybervision_data/data/processed/val_scaled.parquet cybervision_data/data/processed/train_scaled.parquet
```
Attendu : `val_scaled.parquet` = `f854703b4e391da6…`, `train_scaled.parquet` = `e2973dafd3f2fc99…`.
Chaque run doit avoir l'empreinte de validation
`82563aecd418b50a3a3cc3d971132e3fb4a7ef324d05282bfb079d08931ff3be` sur Linux/Colab (celle de P2 ; `91d9107b…` sous Windows : voir journal, « Cause exacte de l'écart d'empreinte »).

## 1. Référence A-C2 réentraînée sur les données P1 (runner de P2, config C2 exacte)

| Run | Seed | Commande |
|---|---|---|
| `A_c2_seed42` | 42 | `python -m cybervision_gan.experiments.runner --config cybervision_gan/configs/model_a_calibration_small.yaml --seed 42 --run-root cybervision_plausibility/sorties/runs/v2 --run-name A_c2_seed42 --device cuda` |
| `A_c2_seed43` | 43 | idem avec `--seed 43 --run-name A_c2_seed43` |

Contrôle (CPU suffit, local) : réévaluer les `latest.pt` de P2 avec notre protocole et rapporter
l'écart avec nos distances A (P2 : 0,10477 seed 42 ; 0,11376 seed 43) :
```bash
python cybervision_plausibility/outils/reevaluer_reference_p2.py --sans-condition
```

Commande unique pour §1 et la tâche 3 (reprend un run interrompu, saute un run terminé) :
```bash
python cybervision_plausibility/calibration_lambda.py lancer --device cuda
python cybervision_plausibility/calibration_lambda.py selectionner     # CPU, après les runs
```

## 2. Runs suivants (brief §3)

| Tâche | Runs | Seed |
|---|---|---|
| 3 — λ_plaus | B λ ∈ {0,03 ; 0,1 ; 0,3}, λ_cls = 0 | 42 |
| 5 — λ_cls (contribution centrale) | 3 runs λ_cls ∈ {0,1 ; 0,5 ; 1} au λ_plaus retenu | 42 |
| 6 — C_proj | 1 run | 42 |
| 7 — B_recon | 1 run | 42 |
| 9 — variante retenue | 1 run (A-C2 seed 43 déjà en §1) | 43 |
| 10 — régime réduit | A-C2 et variante retenue × frac 0,01 / 0,05 / 0,1 | 42 |

Total ≈ 19 runs (2 A + 3 + 3 + 1 + 1 + 1 + 6) ≈ 30 min de GPU.
