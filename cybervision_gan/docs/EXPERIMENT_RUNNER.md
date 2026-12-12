# Runner d'expériences du modèle A

Le runner charge un YAML, applique uniquement les surcharges explicites de seed,
budget et device, crée un dossier exclusif puis réutilise `train_wgan_gp`. Son import
ne lance aucune opération.

## Budget fixe

`training.critic_updates_budget: null` conserve le comportement historique basé sur
`training.epochs`. Une valeur entière positive active le budget fixe :

- une unité de budget correspond à un appel effectif de `opt_c.step()` ;
- le compteur n'est jamais remis à zéro entre deux époques ;
- G est mis à jour lorsque `critic_updates % n_critic == 0` ;
- pour un budget `B`, un run démarré à zéro effectue donc
  `floor(B / n_critic)` mises à jour G ;
- si `B` n'est pas divisible par `n_critic`, le reste ne déclenche pas une mise à
  jour G incomplète ;
- l'arrêt intervient exactement après la B-ième mise à jour critique, même au milieu
  d'un passage du DataLoader.

Avec 1 560 917 lignes, `batch_size=512`, `drop_last=True` et 100 époques, le
DataLoader historique contient `floor(1560917/512)=3048` batches par époque :
`3048×100=304800` updates critique, puis `304800/5=60960` updates générateur.
Ces nombres sont documentés, mais le budget reste désactivé par défaut.

Le budget compte des mises à jour, pas des exemples. Le résumé distingue :

- exemples vus par C : somme des tailles de batch pour chaque update C ;
- exemples vus par G : somme des tailles de batch pour chaque update G ;
- total traité : somme des deux, qui peut donc dépasser le nombre de lignes uniques.

## Journalisation et validation

Les fréquences ont des responsabilités distinctes :

- `loss_log_interval_updates` agrège les pertes C, G et la gradient penalty sur les
  observations réellement calculées, puis les écrit dans `training_metrics.json` ;
- `log_interval_updates` pilote les mesures opérationnelles de débit et de compteurs
  dans `run_summary.json` ;
- `validation.interval_critic_updates` fixe les frontières comparables en mode budget ;
- `validation_batches` reste utilisé uniquement par l'ancien mode stochastique.

La journalisation des pertes ne déclenche donc aucune validation supplémentaire. Le
dernier intervalle incomplet est enregistré avec son nombre réel d'observations. Si
aucune mise à jour G n'a eu lieu dans cet intervalle, `generator_loss` vaut `null` :
elle n'est ni interpolée ni recopiée depuis un intervalle précédent.

## Protocole de validation déterministe

Lorsque `validation.deterministic: true`, le runner construit une fois, uniquement à
partir de la partition validation, un protocole `balanced_fixed_per_class` :

- quota exact `samples_per_class` pour chaque classe ;
- sélection sans remplacement si la classe contient assez de lignes ;
- inclusion de toutes les lignes disponibles avant complément avec remplacement pour
  une classe rare ;
- observations, labels et bruit latent figés par `validation.seed` et des RNG locaux ;
- batch de validation fixé par `validation.batch_size`, indépendamment du batch
  d'entraînement ;
- empreinte SHA-256 des observations, labels, bruits, indices et paramètres.

`validation_protocol.json` enregistre par classe les nombres disponibles,
sélectionnés, distincts et répétés. Une répétition n'est jamais présentée comme une
nouvelle observation indépendante. La valeur historique disponible pour DoS
Slowhttptest est 161 lignes ; elle devra être confrontée aux métadonnées du prochain
run, car les Parquet ne sont pas présents localement.

La formule du score n'est pas modifiée : pour chaque batch fixe, elle additionne la
moyenne des écarts absolus de moyenne et celle des écarts absolus d'écart-type sur les
variables, puis moyenne les scores des batches.

En budget fixe, la validation a lieu aux multiples de
`interval_critic_updates` et au budget final. Une même update n'est jamais évaluée
deux fois. Sans intervalle, ou en mode historique par époques, les frontières de fin
d'époque sont conservées.

## Commandes

Validation sans données ni entraînement :

```bash
python -m cybervision_gan.experiments.runner \
  --config cybervision_gan/configs/model_a.yaml \
  --run-root cybervision_gan/outputs/model_a/runs \
  --run-name verification_config \
  --device cpu \
  --dry-run
```

Nouveau run à budget fixe (exemple volontairement court, à lancer seulement après
validation explicite) :

```bash
python -m cybervision_gan.experiments.runner \
  --config cybervision_gan/configs/model_a.yaml \
  --run-root cybervision_gan/outputs/model_a/runs \
  --run-name mlp_budget_1000 \
  --critic-updates 1000 \
  --device cuda
```

Reprise explicite :

```bash
python -m cybervision_gan.experiments.runner \
  --resume-run cybervision_gan/outputs/model_a/runs/mlp_budget_1000 \
  --device cuda
```

La seed et le budget sont restaurés depuis `config_effective.yaml` et ne peuvent pas
être modifiés pendant une reprise.

## Artefacts

```text
<run>/
├── config_effective.yaml
├── run_summary.json
├── validation_protocol.json
├── checkpoints/
│   ├── best.pt
│   ├── latest.pt
│   ├── epoch_XXXX.pt       # selon checkpoint_every
│   ├── metrics.json         # évaluations aux frontières de validation
│   └── training_metrics.json # pertes périodiques C/G/GP
└── figures/
    └── training_curves.png
```

`metrics.json` reste à son emplacement historique dans `checkpoints/`; il n'est pas
dupliqué. Le notebook peut donc continuer à lire les checkpoints et l'historique.

Les figures utilisent `training_metrics.json` pour les pertes lorsqu'il existe, et
retombent sur `metrics.json` pour les anciens runs. Un marqueur rend visible une
série à un seul point. En budget fixe, l'abscisse est `critic_updates` lorsqu'elle
est disponible ; les historiques anciens sans compteur conservent l'abscisse époque.
Une série vide est signalée comme indisponible, sans métrique fabriquée.

`run_summary.json` contient le statut, l'erreur éventuelle, la configuration,
l'architecture, les paramètres entraînables, les compteurs, le débit, les intervalles
de journalisation, l'environnement et, uniquement sur CUDA, les pics de mémoire
allouée et réservée.

Le coût d'une validation déterministe est proportionnel à
`n_classes × samples_per_class`, indépendamment du batch d'entraînement. Avec la
configuration proposée (11 × 161), 1 771 exemples sont générés à chaque frontière,
en quatre passes au maximum avec un batch de validation de 512. Ce coût n'a pas été
calibré sur GPU.

## Sauvegardes périodiques et reprise

`training.checkpoint_interval_updates` contrôle `latest.pt` indépendamment de la
validation. Une valeur entière positive sauvegarde aux multiples globaux du compteur
critique ; `null` ou l'absence de la clé conserve le comportement historique.

Les sauvegardes ont lieu :

- aux frontières périodiques configurées, sans validation ;
- aux frontières de validation ;
- au terme exact du budget ;
- aux frontières historiques d'époque lorsque le mode par époques est utilisé.

Une frontière déjà sauvegardée n'est pas réécrite. `best.pt` n'est écrit que lorsque
la distance de validation améliore strictement le meilleur score. Les checkpoints et
les JSON sont d'abord écrits dans un fichier temporaire voisin, puis remplacent la
destination. Un échec avant le remplacement laisse le fichier précédent intact.

À la reprise, le checkpoint est la source de vérité : `metrics.json` et
`training_metrics.json` sont réécrits depuis ses historiques avant de continuer. La
seed, le modèle, les hyperparamètres, le budget et la configuration de validation sont
comparés et ne peuvent pas changer silencieusement. L'empreinte du protocole courant
doit correspondre à celle du checkpoint.

Un checkpoint ancien sans empreinte reste lisible. S'il est explicitement repris avec
le nouveau protocole, l'ancienne meilleure distance n'est pas comparée : le seuil est
réinitialisé et un avertissement est affiché. Un ancien run sans protocole déterministe
conserve son ancien comportement.

Le remplacement est atomique sur les systèmes de fichiers locaux qui offrent cette
garantie. Google Drive monté dans Colab peut ajouter cache, latence et sémantique de
synchronisation distante ; le fichier temporaire protège le dernier fichier visible,
mais ne garantit pas sa réplication distante instantanée.

## Reprise et limites

Les nouveaux checkpoints conservent réseaux, optimiseurs, RNG, compteurs C/G,
exemples, temps cumulé et état du budget. Les anciens checkpoints restent lisibles :
`global_step` sert alors de compteur critique et le compteur G est déduit. Leur nombre
historique exact d'exemples n'est pas reconstructible et reste déclaré indisponible.

Les checkpoints sont écrits aux frontières de validation (fin d'époque, intervalle
d'updates ou arrêt au budget). Une interruption entre deux checkpoints reprend depuis `latest.pt`, pas au
batch exact interrompu. L'état interne du sampler/DataLoader et sa position dans
l'époque ne sont pas sérialisés ; une reprise bit-à-bit au milieu d'une époque n'est
donc pas garantie.

Sur CPU, les tests confirment la stabilité de la sélection, du bruit et du score pour
un modèle inchangé. Sur GPU, les mêmes entrées sont fournies, mais aucune garantie
bit-à-bit n'est revendiquée : kernels CUDA, versions logicielles et matériel peuvent
produire de faibles différences numériques.

Les états des réseaux, optimiseurs, RNG globaux, compteurs, historiques, accumulateurs,
temps et meilleur score sont restaurés. L'état interne du sampler, la position exacte
du DataLoader, les lots préchargés et les RNG des workers ne le sont pas. Une reprise
respecte donc le budget total et les frontières de métriques, mais n'est pas démontrée
numériquement identique à un run continu.

Une interruption Python volontaire produit `status=interrupted` et conserve le dernier
checkpoint cohérent. Une erreur produit `status=failed`. Une déconnexion brutale de
Colab, un kill forcé ou une panne avant l'exécution du gestionnaire peut ne produire ni
statut final ni nouvelle sauvegarde.
