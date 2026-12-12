# CyberVision Gen

WGAN-GP conditionnel pour le trafic réseau minoritaire (CIC-IDS2017) — IA Générative Visuelle.
Équipe : TIRAR Safia · CHENNANI Soukaina · ZITOUNI Rihab · HAKIM Taha

| Dossier | Responsable | Contenu |
|---|---|---|
| `cybervision_data/` | Personne 1 (Rihab) | données : nettoyage, partitions figées, scaler, 8×8, audit, data card |
| `cybervision_gan/` | Personne 2 (Safia) | GAN A : WGAN-GP conditionnel, calibration C0/C1/C2, génération et reprise GPU |
| `cybervision_plausibility/` | Personne 3 | modèles B/C, contraintes, réparation et plausibilité |
| `cybervision_eval/` | Personne 4 | scénarios d'augmentation et évaluation aval |

## Installation
```bash
git clone https://github.com/<proprietaire>/cybervision-gen.git
cd cybervision-gen
python -m venv .venv
# Windows : .venv\Scripts\activate   |   Mac/Linux : source .venv/bin/activate
pip install -r cybervision_data/requirements.txt
pip install -r cybervision_gan/requirements.txt
pytest -q cybervision_data/tests
pytest -q cybervision_gan/tests
```

Les données (CSV, .parquet) ne sont pas dans Git : elles sont sur le Drive partagé `CyberVision/`.
Règles de travail : [CONTRIBUTING.md](CONTRIBUTING.md).

## Contribution P2

Le dossier [`cybervision_gan/`](cybervision_gan/) contient le modèle A tabulaire,
ses configurations, les runners d'expériences, les exports et les tests. La
configuration scientifique retenue est C2, avec 260 992 paramètres, un budget de
10 000 updates critique / 2 000 updates générateur et deux seeds d'entraînement.

Les checkpoints, Parquet et archives expérimentales restent hors Git. Les notebooks
Kaggle avec sorties sont conservés comme preuves ; leur rôle et leurs précautions
d'utilisation sont décrits dans
[`cybervision_gan/notebooks/README.md`](cybervision_gan/notebooks/README.md).
