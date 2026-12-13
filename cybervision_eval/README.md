cybervision_eval — Personne 4 : évaluation aval

Ce module mesure si les flux synthétiques des GAN (P2, P3) aident un classifieur à détecter les attaques rares Bot, PortScan et DoS Slowhttptest de CIC-IDS2017. Il compare toujours aux mêmes références : réel seul, réel + poids de classes, SMOTE.

Résultat principal (v2) : aucun GAN n'apporte de gain net. Avec le Random Forest, A et B_recon font un peu moins bien que le réel seul (environ −0,01 de F1 sur les classes rares). Le seul gain net de l'étude est SMOTE au ratio 0,5 avec le MLP. Cause mesurée : moins de 3 % des flux GAN sont reconnus comme de leur classe par une forêt entraînée sur le réel.

Règles du protocole
Données réelles de P1, partitions figées ; le test n'est jamais utilisé pour choisir (choix sur la validation).
Toutes les décisions sont écrites dans config.yaml (v1) et config_v2.yaml (v2) avant les résultats.
Mêmes lignes réelles pour tous les scénarios ; seule l'augmentation change.
Graines du GAN et graines du classifieur séparées ; chaque gain est apparié au réel seul (même graine de classifieur).
Gain net = positif pour toutes les paires de graines et supérieur à 2 écarts-types.
Contenu
Fichier	Rôle
cvgen_eval/data.py, models.py, metrics.py, scenarios.py, quality.py	briques communes (chargement, RF / MLP, métriques, scénarios, qualité)
cvgen_eval/runner.py + config.yaml	v1 : +5 000 exemples par classe rare, une graine de GAN, modèles A / B / C v1
cvgen_eval/runner_v2.py + config_v2.yaml	v2 : ratios 0,5 / 1 / 2, graines GAN 42 et 43, PR-AUC, régime réduit (--fraction), reprise automatique
cvgen_eval/quality_v2.py	qualité des générations v2 : contraintes, copies, Wasserstein, corrélations, fidélité, comparées à SMOTE
cvgen_eval/figures_v2.py	figures v2
cvgen_eval/report.py, figures.py, visuals.py	rapport et figures v1
results/	résultats v1 (RESULTS.md, 13 figures)
results_v2/	résultats v2 (CSV, qualite_v2.csv, figures/)
Reproduire (v2)

Données hors Git : ../cybervision_data/data/processed/{train,val,test}_raw.parquet (P1) et les exports des GAN dans data/synthetic_v4/ (model-a-calibration-c2-small/ de P2, p3-B-recon-c2/ de P3).

bash
cd cybervision_eval
python -m cvgen_eval.runner_v2 --config config_v2.yaml --quick         # essai : 1 graine, ratio 1, petit train
python -m cvgen_eval.runner_v2 --config config_v2.yaml --only rf       # 87 entraînements (~1 min chacun)
python -m cvgen_eval.runner_v2 --config config_v2.yaml --only mlp      # 48 entraînements (~2 min chacun)
python -m cvgen_eval.runner_v2 --config config_v2.yaml --analyse       # tableaux seuls
python -m cvgen_eval.quality_v2 --config config_v2.yaml                # qualité des générations
python -m cvgen_eval.figures_v2 --config config_v2.yaml                # figures
python -m cvgen_eval.runner_v2 --config config_v2.yaml --fraction 0.01 # régime réduit (0.01 / 0.05 / 0.1)

Chaque entraînement est écrit dans results_v2/runs.jsonl dès qu'il se termine : relancer la même commande reprend là où le calcul s'est arrêté. Le RF et le MLP peuvent tourner sur deux machines ; on concatène ensuite les deux runs.jsonl et on lance --analyse. La v2 a été exécutée sur Kaggle (CPU, deux notebooks en parallèle, 1 h 39 et 1 h 33).

Résultats v2 (test réel)

F1 moyen des 3 classes rares, moyenne ± écart-type :

Scénario	Random Forest	MLP
Réel seul	0,574 ± 0,014	0,473 ± 0,078
Réel + poids	0,570 ± 0,004	—
SMOTE ×0,5 / ×1 / ×2	0,591 / 0,578 / 0,588	0,720 / 0,599 / 0,594
GAN A ×0,5 / ×1 / ×2	0,564 / 0,565 / 0,563	0,627 / 0,584 / 0,554
GAN B_recon ×0,5 / ×1 / ×2	0,567 / 0,561 / 0,564	0,600 / 0,520 / 0,533

F1 des classes rares Gain apparié par rapport au réel seul F1 par classe rare PR-AUC des classes rares Variance : graine du GAN contre graine du classifieur

Qualité des générations (ratio 1, moyenne des graines) :

Source	Fidélité Bot / PortScan / Slowhttptest	Quasi-copies	Wasserstein	Flux violant ≥ 1 contrainte
Vrais flux de validation	41,5 / 95,6 / 69,6 %	—	—	0 à 9 % (train)
GAN A	0,0 / 1,0 / 2,5 %	0 %	0,13	100 %
GAN B_recon	0,0 / 0,8 / 2,7 %	0 %	0,13	56 %
SMOTE	93,6 / 99,7 / 99,4 %	3 à 41 %	0,008	39 à 99 %
Régime réduit (test réel, F1 des 3 classes rares)

Train réel limité à 1 %, 5 % ou 10 % (sous-ensembles emboîtés de P1, graine 42), même test qu'à 100 %. Lancement : python -m cvgen_eval.runner_v2 --config config_v2.yaml --fraction 0.05 (puis --analyse) ; résultats dans results_v2_frac{f}/, figure results_v2/figures/v2_06_regime_reduit.png.

Train	RF réel	RF + poids	RF meilleur SMOTE	MLP réel	MLP meilleur SMOTE
1 %	0,394	0,548 (net +0,154)	0,401	0,316	0,330
5 %	0,514	0,572 (net +0,058)	0,519	0,439	0,503
10 %	0,566	0,642 (net +0,076)	0,566	0,499	0,505
100 %	0,574	0,570	0,591	0,473	0,720 (net +0,246)
Avec peu de données, la pondération des classes est la seule méthode qui donne un gain net au RF, au prix de plus de fausses alertes (0,004 → 0,025 à 10 %).
SMOTE n'apporte presque rien en régime réduit (un seul gain net, +0,006 à 1 %, ratio 2).
Les GAN ne sont pas encore mesurés ici : c'est pourtant le cas où l'augmentation devrait servir le plus.
Limites
La validation représente mal le test (environ 5 000 BENIGN classés PortScan en validation) : le choix d'un ratio sur la validation est peu fiable. DoS Slowhttptest n'a que 161 flux en validation.
Le MLP est instable (écart-type ≈ 0,1) ; le Random Forest sert de référence pour les conclusions.
Les contraintes sont mesurées avec le schéma de P1, qui inclut les 2 règles de durée « à surveiller » non réparées par P3.
v1 (+5 000 exemples) et v2 (ratio × effectif réel) ne se comparent pas chiffre à chiffre.
Régime réduit : les GAN n'y sont pas encore évalués ; ils le seront dès que P2 / P3 livrent des générations entraînées sur chaque fraction (dossiers déclarés dans gan_models_reduit de config_v2.yaml).