# Notebooks P2

## Ordre et rôle

1. `02_CyberVision_WGAN_GP_Modele_A.ipynb` — notebook principal pédagogique et
   reproductible. Il explique le WGAN-GP conditionnel, utilise des chemins
   configurables et conserve `RUN_FULL_TRAINING=False` par défaut.
2. `cybervision-gen-p2-v4.ipynb` — preuve Kaggle originale de la calibration
   C0/C1/C2, des seeds 42/43 et des 18 exports. Les sorties sont conservées.
3. `cybervision-p2-gpu-checkpoint-resume.ipynb` — preuve Kaggle originale de la
   migration et de la reprise du checkpoint historique Colab. Les sorties sont
   conservées.

Les deux notebooks Kaggle sont liés à l'organisation de dataset utilisée lors des
runs et lancent des calculs coûteux avec « Run all » dans un espace vierge. Ne pas les
utiliser comme point de départ d'une reproduction. Ils possèdent des assertions
anti-écrasement, mais pas de drapeau global désactivé par défaut.

Les versions historiques intermédiaires ont été archivées hors du dépôt dans les
livrables P2. Elles ne doivent pas être ajoutées au prochain commit : la version avec
suffixe `(1)` active notamment `RUN_FULL_TRAINING=True`.
