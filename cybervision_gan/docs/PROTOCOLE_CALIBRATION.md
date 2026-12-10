# Protocole et résultats de calibration scientifique du modèle A

Date de préparation et de synchronisation : 10 décembre 2026. Le protocole ci-dessous
a été exécuté sur Kaggle pour la V4. Les résultats synchronisés proviennent des
archives et du notebook fournis ; aucun entraînement n'a été relancé localement.

## Objectif et hypothèses

Le modèle A est déjà un WGAN-GP conditionnel MLP tabulaire qui apprend directement
63 variables. La calibration compare trois variantes avec un seul facteur modifié :

| ID | Hypothèse | LR G/C | Couches G | Couches C | Paramètres G/C |
|---|---|---:|---|---|---:|
| C0 | référence historique | 1e-4 | 256, 512, 512 | 512, 512, 256 | 470 687 / 443 745 |
| C1 | un LR plus faible améliore la stabilité | 5e-5 | 256, 512, 512 | 512, 512, 256 | 470 687 / 443 745 |
| C2 | une capacité réduite suffit | 1e-4 | 128, 256, 256 | 256, 256, 128 | 137 247 / 123 745 |

C0/C2 est une ablation de capacité entre deux MLP, pas une comparaison entre familles
MLP et CNN. Aucun CNN, CTGAN, AMP ou nouvelle perte n'intervient ici.

## Paramètres et règles d'équité

Les trois runs utilisent les mêmes partitions train/validation, les 11 mêmes classes,
63 variables, latent 128, embedding 32, seed d'entraînement 42, batch 512, `n_critic=5`,
GP 10, Adam `(0.0, 0.9)`, balanced sampling et FP32. Leur budget est exactement
10 000 updates critique, soit 2 000 updates générateur attendues. Les pertes sont
agrégées toutes les 100 updates ; validation et checkpoint ont lieu toutes les 1 000.

La validation déterministe utilise la seed 20261209, 161 observations par classe et
un batch indépendant de 512. Aucun choix ne consulte le split test. Les dossiers de
runs doivent être nouveaux ; le runner refuse un écrasement implicite.

## Lancement

Depuis la racine du projet, pour lancer les trois calibrations séquentiellement :

```bash
python -m cybervision_gan.experiments.calibration run \
  --run-root /content/drive/MyDrive/CyberVision_P2/calibration_10k \
  --device cuda
```

Pour un smoke contrôlé dans un dossier distinct, la surcharge de budget reste
explicite :

```bash
python -m cybervision_gan.experiments.calibration run \
  --run-root /content/drive/MyDrive/CyberVision_P2/smoke_100c \
  --device cuda \
  --critic-updates 100
```

Cette seconde commande n'est pas une calibration scientifique.

## Collecte et sélection

```bash
python -m cybervision_gan.experiments.calibration collect \
  --run-root /content/drive/MyDrive/CyberVision_P2/calibration_10k \
  --output /content/drive/MyDrive/CyberVision_P2/calibration_10k/comparison.csv
```

La collecte produit `comparison.csv` et `calibration_curves.png`. Elle refuse de
comparer des configurations effectives dont le budget critique ou le protocole de
validation diffère. Un run n'est
sélectionnable que si son statut est `completed`, si son compteur atteint son budget
effectif et si une validation existe à cette update. Le critère principal est la
distance déterministe au budget final ; la meilleure distance observée et son update
sont aussi conservées.

La configuration est sélectionnée sur la distance finale. L'export utilise donc son
`checkpoints/latest.pt` au budget final, et non `best.pt`. `best.pt` reste documenté
comme le minimum de validation historique, mais n'est pas silencieusement substitué
au checkpoint correspondant au critère de screening. La commande d'export vérifie la
seed, les sections modèle/entraînement/validation, le budget atteint et la présence de
la distance finale dans le checkpoint.

Sont également comparés : pertes C/G/GP, temps, débit, pics CUDA alloué/réservé,
paramètres et stabilité visuelle des courbes. La distance actuelle additionne des
écarts de moyennes et d'écarts-types par batch. Elle ne démontre à elle seule ni la
qualité par classe, ni la plausibilité physique, ni l'absence de mémorisation, ni
l'utilité pour un classifieur. P3/P4 devront confirmer ces dimensions avant toute
conclusion scientifique finale.

## Résultats Kaggle V4

| ID | Statut | Distance finale | Meilleure distance (update) | Temps | Débit | Pic CUDA alloué | Observation |
|---|---|---:|---:|---:|---:|---:|---|
| C0 | terminé | 0.1138250679 | 0.1138250679 (10 000) | 87.487 s | 70 227.31 ex./s | 49.324 MiB | référence |
| C1 | terminé | 0.1467321925 | 0.1467321925 (10 000) | 86.813 s | 70 772.64 ex./s | 49.324 MiB | LR réduit moins favorable |
| C2 | terminé, retenu | 0.1047741771 | 0.1047741771 (10 000) | 88.399 s | 69 503.19 ex./s | 31.324 MiB | meilleure distance finale, capacité réduite |

C2 réduit la distance finale de 7.95 % par rapport à C0 et de 28.59 % par rapport
à C1, avec 260 992 paramètres contre 914 432. Une seconde exécution C2, seed 43,
donne 0.1137582660 à 10 000 updates et un minimum de 0.1106271278 à 9 000. La moyenne
des deux distances finales est 0.1092662215, avec un écart-type échantillonnal de
0.0063527102. Conformément au protocole, les exports utilisent `latest.pt` à la
frontière finale. Voir `AUDIT_RESULTATS_P2_V4.md` pour les empreintes et l'inventaire.

## Génération des ratios après sélection explicite

Les ratios ne sont lancés qu'après lecture de `comparison.csv` et sélection humaine
du checkpoint. Commande correspondant à la configuration C2 retenue :

```bash
python -m cybervision_gan.experiments.generate_ratios \
  --config cybervision_gan/configs/model_a_calibration_small.yaml \
  --checkpoint /content/drive/MyDrive/CyberVision_P2/calibration_10k/calibration_c2/checkpoints/latest.pt \
  --output-root /content/drive/MyDrive/CyberVision_P2/exports_p4 \
  --ratios 0.5 1 2 \
  --rare-classes Bot PortScan "DoS Slowhttptest" \
  --generation-seed 4242 \
  --device cuda
```

Les effectifs réels viennent exclusivement de `train_scaled.parquet`. Pour chaque
classe, le nombre synthétique est :

```text
floor(ratio × effectif_train + 0.5)
```

Il s'agit d'un arrondi half-up explicite. Les graines par classe sont dérivées de la
seed de génération et de l'indice de classe. Les ratios utilisent ainsi des préfixes
de bruit reproductibles. Le notebook historique peut conserver ses quantités
5 000/1 000 pour reproduire les anciens essais ; le nouveau protocole n'en dépend pas.

## Contrat d'export proposé à P4

```text
exports_p4/
└── <nom-configuration>/
    └── seed_42/
        ├── ratio_0p5/
        ├── ratio_1/
        └── ratio_2/
            ├── synthetic_scaled.parquet
            ├── synthetic_raw.parquet
            ├── synthetic_postprocessed.parquet
            └── provenance.json
```

Les Parquet contiennent exactement les 63 variables dans l'ordre P1, puis `label` et
`label_index`. Aucun padding 8×8 n'est exporté. Le fichier brut applique seulement
l'inverse du scaler ; le fichier post-traité applique en plus les règles du schéma et
doit rester clairement distingué.

La provenance enregistre configuration, seed d'entraînement, seed de génération,
checkpoint absolu et SHA-256, ratio, classes, effectifs train/synthétiques, règle
d'arrondi, ordre des variables, encodage des labels et noms des trois exports.

## Procédure Colab, entraînements désactivés par défaut

Cette section est la procédure Colab officielle V4. Les valeurs `EXPECTED_SHA256` et
les chemins Drive doivent être copiés depuis le rapport de livraison et l'organisation
réelle du Drive.

### 0. Monter Drive, vérifier et extraire V4

```python
from google.colab import drive
drive.mount("/content/drive")

from pathlib import Path
import hashlib, shutil, zipfile

ZIP_PATH = Path("/content/drive/MyDrive/CyberVision_Gen_P2_Experiments_V4_Final.zip")
EXPECTED_SHA256 = "COPIER_LE_SHA256_DU_RAPPORT_V4"
PROJECT_ROOT = Path("/content/CyberVision_Gen_P2_V4")

digest = hashlib.sha256(ZIP_PATH.read_bytes()).hexdigest()
assert digest == EXPECTED_SHA256, (digest, EXPECTED_SHA256)
with zipfile.ZipFile(ZIP_PATH) as archive:
    bad = archive.testzip()
    assert bad is None, bad
assert not PROJECT_ROOT.exists(), f"Dossier déjà présent : {PROJECT_ROOT}"
shutil.unpack_archive(ZIP_PATH, PROJECT_ROOT)
print("Archive V4 vérifiée et extraite :", PROJECT_ROOT)
```

### 1. Environnement

```python
import platform, torch, numpy, pandas, yaml
print("Python", platform.python_version())
print("PyTorch", torch.__version__)
print("CUDA runtime", torch.version.cuda)
print("CUDA disponible", torch.cuda.is_available())
print("GPU", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
print("NumPy", numpy.__version__, "pandas", pandas.__version__, "PyYAML", yaml.__version__)
```

### 2. Données autorisées et artefacts

```python
from pathlib import Path
ROOT = PROJECT_ROOT
required = [
    ROOT / "cybervision_data/data/processed/train_scaled.parquet",
    ROOT / "cybervision_data/data/processed/val_scaled.parquet",
    ROOT / "cybervision_data/artifacts/matrix_layout.json",
    ROOT / "cybervision_data/artifacts/label_encoding.json",
    ROOT / "cybervision_data/artifacts/scaler.json",
    ROOT / "cybervision_data/artifacts/feature_schema.json",
]
assert all(path.is_file() for path in required), [str(p) for p in required if not p.is_file()]
assert not any("test" in path.name for path in required)
```

Si les Parquet P1 sont ailleurs sur Drive, leurs chemins peuvent être fournis dans la
copie Colab des YAML, sans modifier le dépôt ni P1 :

```python
from pathlib import Path
import yaml

P1_PROCESSED_DIR = Path("/content/drive/MyDrive/CyberVision_P1/processed")
P1_ARTIFACTS_DIR = Path("/content/cybervision-gen/cybervision_data/artifacts")
CONFIGS = [
    "model_a_calibration_reference.yaml",
    "model_a_calibration_lr_5e5.yaml",
    "model_a_calibration_small.yaml",
]
for filename in CONFIGS:
    path = ROOT / "cybervision_gan/configs" / filename
    config = yaml.safe_load(path.read_text())
    config["paths"]["processed_dir"] = str(P1_PROCESSED_DIR)
    config["paths"]["artifacts_dir"] = str(P1_ARTIFACTS_DIR)
    path.write_text(yaml.safe_dump(config, sort_keys=False))

# Compatibilité avec la configuration relative du run V3 existant.
historical_processed = PROJECT_ROOT / "cybervision_data/data/processed"
historical_processed.mkdir(parents=True, exist_ok=True)
for filename in ("train_scaled.parquet", "val_scaled.parquet"):
    destination = historical_processed / filename
    source = P1_PROCESSED_DIR / filename
    assert source.is_file(), source
    if not destination.exists():
        destination.symlink_to(source)
```

Le runner enregistre ces chemins dans chaque `config_effective.yaml`. Pour reprendre
un ancien run dont la configuration contient les chemins relatifs historiques, placer
uniquement des liens vers `train_scaled.parquet` et `val_scaled.parquet` aux chemins
attendus dans le projet extrait ; ne jamais lier ni charger le test.

### 3. Validation RNG CUDA V3, séparée

```python
!python -m pytest -v -rs cybervision_gan/tests/test_rng_restore.py
```

Les deux tests CUDA doivent être exécutés, et non ignorés, lorsque CUDA est disponible.

### 3 bis. Reproduire la reprise GPU historique validée

```python
import subprocess
V3_RUN_DIR = Path("/content/drive/MyDrive/CyberVision_P2/p2_gpu_v2_resume_300c")
assert (V3_RUN_DIR / "checkpoints/latest.pt").is_file()
RUN_RESUME_V3 = False
if RUN_RESUME_V3:
    subprocess.run([
        "python", "-m", "cybervision_gan.experiments.runner",
        "--resume-run", str(V3_RUN_DIR), "--device", "cuda",
    ], cwd=PROJECT_ROOT, check=True)
else:
    print("Reprise V3 désactivée. Vérifier d'abord le SHA-256 du latest.pt.")
```

La reprise conserve le dossier et sa configuration effective. Elle ne doit pas être
mélangée avec les nouveaux dossiers de smoke ou de calibration. Cette procédure a
été exécutée sur Kaggle : checkpoint initial 50 C / 10 G, statut final `completed`
à 300 C / 60 G, restauration RNG CPU/CUDA et empreinte de validation vérifiées.

### 3 ter. Smoke réel des trois configurations

```python
RUN_SMOKE_100C = False
SMOKE_ROOT = Path("/content/drive/MyDrive/CyberVision_P2/smoke_v4_100c")
if RUN_SMOKE_100C:
    subprocess.run([
        "python", "-m", "cybervision_gan.experiments.calibration", "run",
        "--run-root", str(SMOKE_ROOT), "--device", "cuda",
        "--critic-updates", "100",
    ], cwd=PROJECT_ROOT, check=True)
else:
    print("Smoke 100 C désactivé.")
```

### 4. Calibration protégée

```python
RUN_CALIBRATION = False
if RUN_CALIBRATION:
    !python -m cybervision_gan.experiments.calibration run --run-root /content/drive/MyDrive/CyberVision_P2/calibration_10k --device cuda
else:
    print("Calibration 10k désactivée. Mettre RUN_CALIBRATION=True après vérifications.")
```

### 5. Comparaison

```python
!python -m cybervision_gan.experiments.calibration collect --run-root /content/drive/MyDrive/CyberVision_P2/calibration_10k --output /content/drive/MyDrive/CyberVision_P2/calibration_10k/comparison.csv
```

### 6. Génération protégée

```python
import pandas as pd
comparison = pd.read_csv(
    "/content/drive/MyDrive/CyberVision_P2/calibration_10k/comparison.csv"
)
display(comparison)
selected = comparison.loc[comparison["selected_by_final_validation"] == True]
assert len(selected) == 1, selected

CONFIG_BY_ID = {
    "C0": PROJECT_ROOT / "cybervision_gan/configs/model_a_calibration_reference.yaml",
    "C1": PROJECT_ROOT / "cybervision_gan/configs/model_a_calibration_lr_5e5.yaml",
    "C2": PROJECT_ROOT / "cybervision_gan/configs/model_a_calibration_small.yaml",
}
SELECTED_ID = selected.iloc[0]["configuration"]
SELECTED_CONFIG = CONFIG_BY_ID[SELECTED_ID]
SELECTED_RUN = Path(selected.iloc[0]["run_directory"])
SELECTED_CHECKPOINT = SELECTED_RUN / "checkpoints/latest.pt"
assert SELECTED_CHECKPOINT.is_file()
print(SELECTED_ID, SELECTED_CONFIG, SELECTED_CHECKPOINT)

RUN_EXPORTS = False
if RUN_EXPORTS:
    subprocess.run([
        "python", "-m", "cybervision_gan.experiments.generate_ratios",
        "--config", str(SELECTED_CONFIG),
        "--checkpoint", str(SELECTED_CHECKPOINT),
        "--output-root", "/content/drive/MyDrive/CyberVision_P2/exports_p4_v4",
        "--ratios", "0.5", "1", "2",
        "--rare-classes", "Bot", "PortScan", "DoS Slowhttptest",
        "--generation-seed", "4242", "--device", "cuda",
    ], cwd=PROJECT_ROOT, check=True)
else:
    print("Exports désactivés jusqu'à confirmation explicite de la sélection.")
```

### 7. Vérifier les livrables P4

```python
import json
EXPORT_ROOT = Path("/content/drive/MyDrive/CyberVision_P2/exports_p4_v4")
for provenance_path in sorted(EXPORT_ROOT.rglob("provenance.json")):
    provenance = json.loads(provenance_path.read_text())
    folder = provenance_path.parent
    assert provenance["padding_in_tabular_exports"] is False
    assert provenance["checkpoint_critic_updates"] == 10000
    for filename in provenance["exports"].values():
        assert (folder / filename).is_file(), folder / filename
    print(folder, provenance["ratio_synthetic_to_real"], provenance["synthetic_counts"])
```

### 8. Variante CPU courte sur données réelles

Utiliser un nouveau dossier, un budget explicite court et les mêmes données
train/validation. Ce run technique ne remplace pas la calibration GPU :

```python
RUN_CPU_SHORT = False
if RUN_CPU_SHORT:
    subprocess.run([
        "python", "-m", "cybervision_gan.experiments.calibration", "run",
        "--run-root", "/content/drive/MyDrive/CyberVision_P2/cpu_short_v4_100c",
        "--device", "cpu", "--critic-updates", "100",
    ], cwd=PROJECT_ROOT, check=True)
```

## Limites actuelles

Les runs Kaggle V4 sont archivés mais n'ont pas été reproduits dans le workspace
local. Leur métrique de moments ne remplace pas les évaluations de plausibilité et
d'utilité P3/P4. Le test réservé n'a pas été consulté. La reprise historique est
validée fonctionnellement, sans garantie d'égalité numérique bit à bit avec le run
continu Colab.
