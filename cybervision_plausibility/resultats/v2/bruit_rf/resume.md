# Bruit de la forêt de fidélité (généré par `outils/bruit_rf_plateformes.py`)

Mêmes checkpoints, même génération (graine 4242) ; seule la forêt aléatoire est réentraînée (Colab/Linux contre Windows, versions de scikit-learn différentes).

- paires (modèle, seed, classe, mesure) comparées : 1364
- écart max de fidélité RF sur une classe : 3.58 points
- écart sur la moyenne des 3 classes rares : de -0.36 à 1.29 points
- écart max hors fidélité RF (diversité, violations, DCR...) : 0.0002

Lecture : un écart de fidélité entre deux modèles plus petit que ~1,5 point n'est pas interprétable.
