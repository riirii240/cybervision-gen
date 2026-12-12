# Distance de validation finale et pénalité, tous les runs v2 (généré par `outils/distances_runs.py`)

Runs : 20 ; empreinte(s) de validation : 82563aecd418b50a… ; budget : 10000 mises à jour du critique, 2000 du générateur.
Checkpoint `latest.pt` ; moyenne ± écart-type (ddof = 1) sur les seeds disponibles.

## Par modèle

| modèle | seeds | distance finale | pénalité de validation |
|---|---|---|---|
| A_c2_frac0p01 | 42 | 0.11994 (seed unique) | 0.21396 (seed unique) |
| A_c2_frac0p05 | 42 | 0.11194 (seed unique) | 0.18692 (seed unique) |
| A_c2_frac0p1 | 42 | 0.10510 (seed unique) | 0.19845 (seed unique) |
| A | 42 43 | 0.10739 ± 0.00457 | 0.20946 ± 0.00725 |
| B_c2_lambda0p03 | 42 | 0.10615 (seed unique) | 0.09820 (seed unique) |
| B_c2_lambda0p1 | 42 | 0.10721 (seed unique) | 0.06199 (seed unique) |
| B | 42 43 | 0.10793 ± 0.00128 | 0.06027 ± 0.00431 |
| C_aux_l0p1 | 42 43 | 0.11770 ± 0.00315 | 0.06212 ± 0.00306 |
| C_aux_l0p5 | 42 | 0.14889 (seed unique) | 0.07664 (seed unique) |
| C_aux_l1p0 | 42 43 | 0.17654 ± 0.00260 | 0.09582 ± 0.01198 |
| B_recon_c2_frac0p01 | 42 | 0.11820 (seed unique) | 0.01861 (seed unique) |
| B_recon_c2_frac0p05 | 42 | 0.11405 (seed unique) | 0.01757 (seed unique) |
| B_recon_c2_frac0p1 | 42 | 0.10271 (seed unique) | 0.01660 (seed unique) |
| B_recon | 42 43 | 0.10890 ± 0.00768 | 0.02112 ± 0.00237 |
| C_proj | 42 | 0.11568 (seed unique) | 0.05896 (seed unique) |

## Par run

| run | seed | distance finale | pénalité |
|---|---|---|---|
| A_c2_frac0p01_seed42 | 42 | 0.11994 | 0.21396 |
| A_c2_frac0p05_seed42 | 42 | 0.11194 | 0.18692 |
| A_c2_frac0p1_seed42 | 42 | 0.10510 | 0.19845 |
| A_c2_seed42 | 42 | 0.10416 | 0.20433 |
| A_c2_seed43 | 43 | 0.11062 | 0.21458 |
| B_c2_lambda0p03_seed42 | 42 | 0.10615 | 0.09820 |
| B_c2_lambda0p1_seed42 | 42 | 0.10721 | 0.06199 |
| B_c2_lambda0p3_seed42 | 42 | 0.10702 | 0.05722 |
| B_c2_lambda0p3_seed43 | 43 | 0.10883 | 0.06332 |
| B_cls_c2_lcls0p1_seed42 | 42 | 0.11547 | 0.05995 |
| B_cls_c2_lcls0p1_seed43 | 43 | 0.11993 | 0.06428 |
| B_cls_c2_lcls0p5_seed42 | 42 | 0.14889 | 0.07664 |
| B_cls_c2_lcls1p0_seed42 | 42 | 0.17837 | 0.08735 |
| B_cls_c2_lcls1p0_seed43 | 43 | 0.17470 | 0.10428 |
| B_recon_c2_frac0p01_seed42 | 42 | 0.11820 | 0.01861 |
| B_recon_c2_frac0p05_seed42 | 42 | 0.11405 | 0.01757 |
| B_recon_c2_frac0p1_seed42 | 42 | 0.10271 | 0.01660 |
| B_recon_c2_seed42 | 42 | 0.10347 | 0.01945 |
| B_recon_c2_seed43 | 43 | 0.11433 | 0.02280 |
| C_proj_c2_seed42 | 42 | 0.11568 | 0.05896 |
