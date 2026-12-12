# Limites de reprise du modèle A

Date de vérification : 9 décembre 2026. Branche : `p2/ameliorations`.

## Garanties vérifiées sur CPU

Une reprise depuis `latest.pt` restaure les réseaux, les optimiseurs, les états RNG
Python/NumPy/PyTorch, les compteurs C/G, les compteurs d'exemples, le budget, les
historiques, les accumulateurs de pertes, le temps sauvegardé et la meilleure distance
de validation. Le checkpoint réconcilie `metrics.json` et `training_metrics.json`.

Les checkpoints périodiques sont indépendants de la validation. Une écriture passe par
un fichier temporaire puis un remplacement ; un échec simulé préserve le précédent
`latest.pt`. L'empreinte du protocole de validation est vérifiée avant restauration.

## Limites connues

- L'état interne du sampler et sa position dans l'époque ne sont pas sérialisés.
- Les lots préchargés, les files et les RNG des workers ne sont pas sérialisés.
- Une reprise d'un checkpoint pris au milieu d'une époque repart à l'époque suivante.
- Le budget et les compteurs finaux sont respectés, mais l'ordre des données peut
  différer d'un run continu.
- L'égalité numérique exacte des poids entre run continu et run repris n'est pas
  garantie.
- Le travail et le temps postérieurs au dernier checkpoint valide sont perdus.
- Une interruption Python volontaire peut produire `status=interrupted`; une
  déconnexion brutale, un kill ou une panne du runtime peut empêcher cette écriture.
- Le remplacement est atomique sur un système local qui le garantit. Le montage
  Google Drive peut ajouter cache, latence et synchronisation distante différée.

## Restauration RNG selon le device

Les checkpoints existants conservent leurs états RNG sous forme de ByteTensor
`torch.uint8`. Lors d'un chargement avec `map_location="cuda"`, ces tenseurs peuvent
être déplacés sur CUDA. La restauration les normalise désormais vers CPU avant les
appels `torch.set_rng_state` et `torch.cuda.set_rng_state_all`, sans modifier le
format sauvegardé.

La séquence CPU est vérifiée localement. Les scénarios de chargement CUDA sont présents
dans la suite mais explicitement ignorés quand CUDA est indisponible ; une validation
GPU réelle demeure nécessaire.

## Validation GPU réalisée sur Kaggle

Le checkpoint historique Colab a été authentifié à 50 updates C / 10 updates G, puis
copié sans modification et repris sur Kaggle jusqu'au budget 300 C / 60 G. Le run est
`completed`, les compteurs et historiques sont cohérents, la restauration RNG CPU/CUDA
réussit et l'empreinte du protocole reste identique.

À 300 C, la distance continue documentée est `0.19230104237794876` et la distance
reprise `0.19626770168542862`, soit 2.0627 % d'écart relatif. Cette validation prouve
la compatibilité fonctionnelle de la migration, pas une égalité bit à bit. Les limites
du sampler, du DataLoader, des workers et des environnements décrites ci-dessus restent
applicables.
