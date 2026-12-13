# Journal P3 (v2)

Tous les essais sont notés, échecs compris. Les chiffres viennent des sorties des commandes indiquées.

## 2026-12-12 — Mise en place, tâches 1 et 2, empreinte de validation

### Git
- `git fetch --all` échouait (certificat SSL, OpenSSL sous Windows) : relancé avec
  `git -c http.sslBackend=schannel fetch --all --prune` (magasin Windows, vérification maintenue).
- `main` mis à jour (`def2e49`), branche `p3/ameliorations` créée, `origin/p2/ameliorations` fusionnée
  sans conflit (`dcbd00d`).
- État de départ : 3 tests P3 cassés (`_save_checkpoint` attend 12 arguments, §1 du brief), 13 passés ;
  tests P2 : 46 passés, 2 ignorés.

### Tâche 1 — contraintes harmonisées (commit `5891a9b`, complété ensuite)
- `contraintes.py` : seule lecture de `cybervision_data/artifacts/contraintes_harmonisees.json` ; règles
  imposées = `decision == "gardee"` ET `imposee_modele_B` ; décisions comparées sans accents.
- Fichier P1 : 147 règles = 144 `gardee` (toutes imposées) + 2 `a surveiller` + 1 `ecartee`.
  Les 3 non gardées sont les relations IAT <= `flow_duration`.
- `penalites.py`, `reparation.py`, `comparaison.py` lisent ce fichier. La réparation ne touche que des
  règles imposées ; le drapeau `reparee_P3` de P1 = exactement les 10 relations réparées par le code.
- Vérifié : même ensemble de 144 règles que le catalogue v1 ; pénalités identiques à la v1
  (`torch.testing.assert_close` sur 512 vecteurs aléatoires).
- Complément (critère « à surveiller mesurées ») : `comparaison.plausibilite` mesure à part les 2 règles
  « à surveiller » (`surveiller_*` : global, par règle, par classe cible). Test sur tout le train réel :
  taux identiques à ceux publiés par P1 (0,00306 et 0,00989, tolérance 5e-6).

### Tâche 2 — branchement sur P2 V4 (commits `258c471` et `c757524`, complétés ensuite)
- Point d'extension dans le code P2 (validé par P3 avant application, pas encore par P2) :
  `train_wgan_gp(..., generator_loss_extra=None)`, `build_models(config, critic_factory=None)`,
  `run_experiment(..., critic_factory=None, generator_loss_extra_factory=None)`.
- Non-régression bit à bit du modèle A, code P2 avant/après le changement (script
  `empreinte_A.py` : C2, CPU, seed 42, 50 updates, données synthétiques) :
  SHA-256 (poids G + C, pertes, distances de validation) = `96b8657d3e9f6c4ce8c9c71605cca8546454adb7c2f44abfef89c9aeaef6e475`
  avant ET après. Tests P2 : 46 passés avant, 51 après (5 nouveaux dans `test_generator_loss_extra.py`).
- `entrainement.py` n'a plus de boucle copiée : il appelle `run_experiment` de P2. Configs
  `configs/B_c2.yaml` et `configs/C_proj_c2.yaml` héritées de C2 (`training`, `validation`, `paths`
  interdits dans une config P3).
- Vérification sur vraies données, config C2 exacte, 20 updates CPU, runner P2 contre runner P3 à λ = 0 :
  `critic_updates` 20/20, `generator_updates` 4/4, SHA G `b18293a4…`, SHA C `0a9b6eb8…`,
  SHA des pertes `6daab205…`, distance 0,7608414590358734 : **tout identique**.
- Instrumentation (smoke B et C_proj, 5 updates, CPU) : `run_summary.json` contient temps, paramètres
  (G 137 247 ; C 123 745 pour B, 116 609 pour la projection), compteurs, `cuda_memory_bytes`
  (`None` sur CPU : **mémoire GPU non vérifiée** faute de GPU) ; courbes `figures/training_curves.png`.
  Ajout : `figures/p3_penalite.png` (pénalité totale et par famille) pour les runs à λ > 0.
- Budget 10 000 C / 2 000 G : vérifié seulement sur budgets réduits (20 → 20 C / 4 G).
  **Run complet non vérifié** (≈ 0,2 s/update sur CPU, soit ≈ 35 min : à faire au premier run GPU).
- Tests : `python -m pytest -q cybervision_gan cybervision_plausibility` → 83 passés, 2 ignorés.

### ⚠️ Empreinte de validation : 91d9107b… au lieu de 82563aec… (non résolu, signalé)
Référence P2 (runs `calibration_c2`, `seed_43`, `calibration_c0`, et sorties du notebook Kaggle V4) :
`82563aecd418b50a3a3cc3d971132e3fb4a7ef324d05282bfb079d08931ff3be`.
Local (runner P2 avec la config C2 exacte, comme runner P3) :
`91d9107be13190985efeafb06376cfeb49bb2b1ad07a37f984a58bd403db1028`.

Recherche de la cause :
1. Métadonnées du protocole : version, seeds (20261209 / 20261210), 161 par classe, batch 512,
   latent 128, 11 classes, intervalle 1000, 1771 sélectionnés, 0 répétition : **toutes identiques**.
2. Effectifs de validation par classe : **identiques** (total 336 496).
3. Encodage des labels : `label_encoding.json` inchangé depuis `3c64ce5` (ordre alphabétique, 0 = BENIGN).
4. Identifiants : les 6 listes `splits/*_ids.csv.gz` correspondent au `MANIFEST.json` de P1
   (empreinte = SHA-256 des `row_uid` triés en int64, méthode de `split.save_id_list`) ;
   `train_scaled` et `val_scaled` contiennent exactement ces `row_uid`, sans doublon ;
   `train_scaled` suit l'ordre de `train_raw` (tri `ts`, `row_uid` du pipeline).
   *Erreur de ma part corrigée* : une première comparaison hachait les fichiers `.gz` et concluait à tort
   « DIFFERENT » ; P1 ne hache pas les fichiers mais les identifiants triés.
5. Versions : Kaggle = Python 3.13, torch 2.11.0, numpy 2.1.3, pandas 2.3.3 ; local = Python 3.14,
   torch 2.15.0, numpy 2.5.5, pandas 3.1.1. Recalcul dans un environnement `uv` jetable avec
   numpy 2.1.3 + torch 2.11.0 : **même empreinte 91d9107b…**, mêmes permutation, bruit latent et lignes
   sélectionnées. Les versions ne sont pas en cause.
6. Aucun SHA-256 des parquet n'est publié (ni MANIFEST P1, ni docs P2) : impossible de comparer
   localement. Le dossier `CyberVision_P2_Final/` n'est pas présent sur ce poste.

Conclusion : le code et la config sont identiques ; l'écart vient du **contenu de `val_scaled.parquet`**
(valeurs ou ordre des lignes) entre la copie locale (Drive, 22/11) et celle de P2 sur Kaggle
(`val_scaled (1).parquet`). Données non modifiées (règle). Empreintes locales pour comparaison avec P2 :

| Mesure | Local |
|---|---|
| SHA-256 du fichier | `f854703b4e391da6f753c044f5c1dfe7ad1bcc55b2c8a63f8e4097d86cf9755d` |
| Ordre des `row_uid` | `a9be8462feeb66a315183f972cd8a1f91dd24057365f6299a5c3525164908475` |
| Valeurs (63 var. float32, triées par `row_uid`) | `2489329be5136ee9f44e99ecfb8d1bbc972a440a9157cf64943797608f920926` |
| Labels triés par `row_uid` | `032d82c9f442cd6bc27eb242a735756efa52c42ec57922f54935fa2e0f8aafb6` |
| SHA-256 de `train_scaled.parquet` | `e2973dafd3f2fc993bb1e67a708fdfe4d1ba29c746cd51fa78e5ee6c17f77f2f` |

**[CORRIGÉ le 12/12 après le run Colab — CONCLUSION FAUSSE, voir « Cause exacte de l'écart d'empreinte »]** **Conséquence : aucune comparaison avec A-C2 n'est valide tant que l'empreinte n'est pas 82563aec….**

### Livraison P2 (`CyberVision_P2_Final/`, lecture seule) — checkpoints et empreinte
Checkpoints de référence A-C2 (`Resultats_Complets_V4/experiments/`), vérifiés :

| Run | SHA-256 de `latest.pt` | C / G | Seed | Config | Distance finale |
|---|---|---|---|---|---|
| `calibration_10k/calibration_c2` | `652fabe6…8a47` (conforme) | 10000 / 2000 | 42 | model, training, validation = C2 ; G 137 247, C 123 745 paramètres | 0,10477417707443237 |
| `final_models/c2_seed_43_10k` | `60082ca7…8a5c` (conforme) | 10000 / 2000 | 43 | idem | 0,11375826597213745 |

Les deux portent l'empreinte `82563aec…` et `processed_dir: /kaggle/working/cybervision_data_v4`.

Suite de la recherche de l'écart d'empreinte :
7. Code : `validation.py` et `runner.py` de la livraison = commit `3b46b92` ; entre `3b46b92` et notre
   HEAD, `validation.py` est inchangé et `runner.py` ne diffère que par les points d'extension P3
   (pas le chargement des données).
8. Artefacts P1 de la livraison : contenu JSON identique aux nôtres (seules les fins de ligne
   diffèrent : CRLF dans notre copie de travail, `core.autocrlf=true`).
9. Traces de données de P2 : `cybervision_data_v4` = liens vers `train_scaled (1).parquet` et
   `val_scaled (1).parquet` du dataset Kaggle `safiatirar/cybervision-gen-p2-v4-final`. Seules traces :
   tailles 161,33 et 35,46 MiB (locales : 161,33 et 35,46 MiB), dimensions (336 496, 65) pour la
   validation, effectifs train des classes rares (Bot 991, PortScan 1209, DoS Slowhttptest 3976 :
   identiques), ordre des 63 variables identique. **Aucun SHA-256 des parquet d'entrée** (ni
   `run_summary.json`, ni `provenance.json`, ni `MANIFEST_SHA256.txt`).
10. Test d'ordre des lignes (en mémoire, données non modifiées) : protocole reconstruit avec nos valeurs
    triées par `row_uid` (`4899eed4…`), par label puis `row_uid` (`039b9f84…`), par label stable
    (`cc14634f…`) : aucun ne donne `82563aec…`.

Conclusion inchangée : **les données de validation utilisées par P2 diffèrent des nôtres** (valeurs ou
ordre des lignes, impossible à trancher sans son fichier ou son SHA-256). Arrêt, rien modifié.

### Échecs et incidents
- Script de comparaison sans garde `if __name__ == "__main__"` : sous Windows les workers du DataLoader
  (`num_workers: 2`) relançaient le run → corrigé dans le script (le CLI `entrainement.py` a la garde).
- Les commits `5891a9b`, `258c471`, `c757524` ont été faits avant l'adoption des règles de
  règles de travail P3 (sans journal ni vérification d'empreinte).

### Commits des compléments (accord explicite malgré l'empreinte non conforme)
Vérifications avant commit : `python -m pytest -q cybervision_gan cybervision_plausibility` → voir chaque
commit ci-dessous ; code P2 non touché par ces compléments ; aucune donnée privée dans `git status` ;
empreinte de validation **non conforme** (`91d9107b…` au lieu de `82563aec…`), commit autorisé par P3
avec la mention « empreinte de validation non conforme à P2, écart de données en cours de vérification ».
- Tâche 1 : mesure des règles « à surveiller » (`comparaison.py`, `test_comparaison.py`) et ce journal.
- Tâche 1 : commit `26e4430`.
- Tâche 2 : vérification bit à bit sur vraies données (C2) dans le journal ; courbe `figures/p3_penalite.png` ;
  test de l'instrumentation de chaque run P3 (`entrainement.py`, `test_entrainement.py`).
- Tâche 2 : commit `cb08c48`.

### Outils d'empreinte et plan B (non lancé)
- `outils/empreinte_donnees.py` (autonome : numpy + pandas, pour P2 sur Kaggle) : SHA-256 du fichier,
  de l'ordre des `row_uid`, et du contenu trié par `row_uid` (valeurs, labels). Sur nos données :

  | Fichier | `ordre_row_uid` | `contenu_valeurs…` | `contenu_labels…` |
  |---|---|---|---|
  | `val_scaled.parquet` (`f854703b…`) | `a9be8462…` | `2489329b…` | `032d82c9…` |
  | `train_scaled.parquet` (`e2973daf…`) | `7ae86bf8…` | `27829662…` | `d62ef8a2…` |

- `outils/reevaluer_reference_p2.py` (plan B) : réévalue les `latest.pt` A-C2 de P2 (seeds 42 et 43, SHA
  vérifiés) avec NOTRE protocole de validation (mêmes mesures que `p3_validation.json`). S'arrête si
  les empreintes de contenu fournies par P2 diffèrent des nôtres (données différentes au-delà de
  l'ordre) ; sans elles, refus (vérifié : code retour 1, aucun fichier écrit) sauf `--sans-condition`.
  **Non lancé** sur les checkpoints de P2.
- Tests (`test_outils.py`, données synthétiques) : séparation ordre/contenu ; condition ; réévaluation
  d'un run sur son propre protocole = distance enregistrée exactement ; refus SHA/config.

## 2026-12-12 — Décision : référence A réentraînée sur les données P1

**Décision (P3)** : la référence A est réentraînée sur nos données P1, avec exactement la config C2
de P2 (`cybervision_gan/configs/model_a_calibration_small.yaml`, seeds 42 et 43, budget 10 000 C /
2 000 G) et via le runner de P2. Les `latest.pt` de P2 ne servent plus que de **contrôle** : ils sont
réévalués avec `outils/reevaluer_reference_p2.py` (option `--sans-condition`, résultat marqué
« condition non vérifiée ») et on rapporte l'écart entre nos distances A et les siennes
(0,10477 pour la seed 42, 0,11376 pour la seed 43).

**Justification** :
**[CORRIGÉ le 12/12 après le run Colab — CONCLUSION FAUSSE, voir « Cause exacte de l'écart d'empreinte »]** 1. L'empreinte du protocole de validation de P2 (`82563aec…`) diffère de la nôtre (`91d9107b…`) alors
   que code, configuration, artefacts, versions des bibliothèques et effectifs sont identiques
   (entrée précédente) : l'écart vient du contenu de `val_scaled.parquet`.
2. Le dataset Kaggle de P2 (`safiatirar/cybervision-gen-p2-v4-final`) est privé : ses fichiers ne
   peuvent pas être vérifiés, ni l'hypothèse « ordre seul » du plan B.
3. Nos données sont vérifiées contre P1 (6 listes d'identifiants conformes au `MANIFEST.json`).
   Comparer A, B et C sur les MÊMES données et le MÊME protocole impose de réentraîner A dessus.

**[CORRIGÉ le 12/12 après le run Colab — CONCLUSION FAUSSE, voir « Cause exacte de l'écart d'empreinte »]** **Conséquence** : l'empreinte de référence est désormais
`91d9107be13190985efeafb06376cfeb49bb2b1ad07a37f984a58bd403db1028` (données P1) pour tous les runs P3
et pour le A réentraîné (règle n°3 des règles de travail P3 mise à jour). Données de référence :
`val_scaled.parquet` `f854703b…`, `train_scaled.parquet` `e2973daf…` (`outils/empreinte_donnees.py`).
Les runs A-C2 seeds 42 et 43 sont ajoutés au plan GPU (`docs/plan_gpu.md`).

## 2026-12-12 — Tâche 3 : calibration de λ_plaus (code et configs prêts, GPU non lancé)

### Règle de choix (fixée AVANT tout run réel ; aucun run 10 000 C n'a encore été lancé)
- Runs : B à λ_plaus ∈ {0,03 ; 0,1 ; 0,3}, seed 42, config C2 héritée, λ_cls = 0 (classifieur auxiliaire
  pas encore branché) ; seul facteur changé par rapport à A : λ_plaus.
- Référence : A-C2 réentraîné sur les données P1, seed 42 (`A_c2_seed42`), `latest.pt` au budget final.
- Mesures (sur `latest.pt`, protocole de validation de P2 reconstruit sur nos données) : distance de
  validation finale et pénalité de plausibilité (`p3_validation.json`).
- λ **admissible** si distance(B) ≤ distance(A) × 1,10 (seuil inclus).
- λ **retenu (version finale)** : parmi les λ admissibles **qui réduisent la pénalité de plausibilité de
  validation par rapport à A** (pénalité(B) < pénalité(A)), celui qui a la **pénalité la plus faible** ;
  égalité → plus petit λ ; **aucun → λ = 0** (A), documenté « aucune pénalité bénéfique » dans `choix.json`.
- *Historique de la règle (toutes les versions sont antérieures à tout run réel)* :
  - v1 (commit `42e804a`) : réduction > 0 exigée, mais aucun λ retenu en l'absence de candidat (pas de repli) ;
  - v2 (commit `039d52e`) : repli λ = 0 ajouté, mais condition de réduction retirée (un λ admissible plus
    pénalisé que A pouvait être retenu) ;
  - v3, finale (12/12, à la demande de P3) : condition de réduction remise + repli λ = 0.
    Tests : `test_admissibles_sans_reduction_donnent_lambda_0`, `test_seul_l_admissible_qui_reduit_est_candidat`,
    `test_penalite_la_plus_faible_et_non_lambda_maximum`, `test_aucun_admissible_donne_lambda_0`.
- Contrôles bloquants : empreinte `91d9107b…`, seed 42, budget 10 000 C / 2 000 G pour chaque run.
- L'écart à A-C2 de P2 (0,10477, autres données) est rapporté pour information seulement.
- Une seule seed : le choix n'est pas définitif (seed 43 à la tâche 9) ; validation de DoS
  Slowhttptest bruitée (161 flux).

### Code
- `calibration_lambda.py` : `plan`, `lancer` (A-C2 seeds 42 et 43 via le runner de P2 + bilan ;
  B aux 3 λ via le runner P3 ; runs terminés sautés, runs incomplets repris), `selectionner`
  (contrôles + règle ; écrit `resultats/v2/calibration_lambda/{tableau.csv, tableau.md, choix.json}`).
- `configs/calibration_lambda/B_c2_lambda{0p03,0p1,0p3}.yaml` (héritées de C2, seul λ change).
- `entrainement.py` : `EMPREINTE_REFERENCE`, `p3_validation.json` indique `seed` et
  `empreinte_reference` ; `--bilan-run` pour un run A lancé par le runner de P2.
- Tests (`test_calibration_lambda.py`, 6) : règle (maximum, exclusion, seuil inclus, égalité, aucun
  retenu), contrôles empreinte/seed/budget, configs, cycle complet lancer → reprise → sélection.
- Smoke sur données réelles (CPU, 5 updates par run, `sorties/runs/smoke_t3`, tableau hors dépôt) :
  5 runs (A 42, A 43, B ×3) avec `empreinte_reference = true`, C/G = 5/1 ; relance : runs sautés
  (`latest.pt` inchangés) ; sélection exécutée. Chiffres sans valeur scientifique (5 updates).
- Incident : `calibration_lambda.py plan` plantait sur une console Windows (cp1252, caractère λ) →
  sortie forcée en UTF-8.

## 2026-12-12 — Contrôle : `latest.pt` de P2 réévalués avec notre protocole (CPU)

Commande : `python cybervision_plausibility/outils/reevaluer_reference_p2.py --sans-condition --device cpu`
(résultat : `resultats/v2/plan_b_reference_A_C2_notre_protocole.json`, condition « ordre seul » non
vérifiée, notre protocole `91d9107b…`). SHA-256 des checkpoints conformes (`652fabe6…`, `60082ca7…`),
10 000 C / 2 000 G, lecture seule.

| Seed | Distance P2 (son protocole `82563aec…`, GPU) | Distance avec notre protocole (CPU) | Écart |
|---|---|---|---|
| 42 | 0,10477417707443237 | 0,10477416962385178 | −7,5e-9 |
| 43 | 0,11375826597213745 | 0,11375824920833111 | −1,7e-8 |

Contre-vérification sur les `best.pt` de P2 (autres poids) : seed 42 (10 000 C) écart −7,45e-9 ; seed 43
(9 000 C, distance P2 0,11062712781131268) écart −1,68e-8.

**[CORRIGÉ le 12/12 après le run Colab — CONCLUSION FAUSSE, voir « Cause exacte de l'écart d'empreinte »]** **Constat (à confirmer, pas une conclusion)** : des écarts de l'ordre de 1e-8 (arrondi float32 GPU/CPU)
sur 4 jeux de poids indiquent que les 1 771 lignes sélectionnées (valeurs, labels) et les bruits de
notre protocole sont les mêmes que ceux de P2. L'écart d'empreinte viendrait alors seulement des
`selected_indices` (positions des lignes dans le fichier), donc d'un ordre global des lignes différent
avec le même ordre à l'intérieur de chaque classe. Cela ne prouve pas que les ~336 000 autres lignes,
ni le train, soient identiques. La décision du 12/12 (A réentraîné sur nos données) n'est pas modifiée.

Runs de smoke supprimés (`sorties/runs/smoke`, `sorties/runs/smoke_t3`) ; `sorties/modele_B_smoke`
(v1, antérieur) conservé.

### Décision maintenue : A réentraîné sur nos fichiers (justification complétée)
Le contrôle ci-dessus montre que la validation de P2 a le même contenu que la nôtre (distances identiques
à 1e-8 près sur 4 jeux de poids) : l'écart d'empreinte vient de l'ordre des lignes. On réentraîne quand
même A sur nos fichiers, pour que A, B et C voient la même suite de batches à seed égale (l'ordre des
lignes du train détermine les batches tirés par le `DataLoader`) : un seul facteur change entre A et
chaque variante. Les checkpoints de P2 servent de **contrôle de reproduction**.

## 2026-12-12 — Tâche 4 : classifieur auxiliaire gelé (CPU, aucun GPU)

### Code
- `classifieur_auxiliaire.py` : MLP 63→256→256→128→11 (SiLU, dropout 0,1, 116 491 paramètres (mesuré, `parametres` du JSON)),
  entraîné sur `train_scaled.parquet` (P1) avec tirage uniforme par classe (batch 512, Adam 1e-3, 6 000 pas),
  **sélectionné sur `val_scaled.parquet`** (rappel moyen par classe, évalué tous les 250 pas), puis gelé
  (`requires_grad=False`, `.grad=None`, `eval()`), poids hors Git (`sorties/classifieur_auxiliaire/`, `*.pt`),
  métadonnées + SHA-256 versionnés (`resultats/v2/classifieur_auxiliaire/`). Le split test est refusé par `charger_xy`.
- Différent de la RF de fidélité de P4 (`cybervision_eval`, sklearn `RandomForestClassifier`) : autre famille,
  autre code, graine propre (20261212).
- Perte G : `fabrique_perte_classification` (λ_cls × CE(clf(G(z,y)), y), `classification_auxiliaire.lambda` /
  `dossier` / `sha256` dans la config) ; `entrainement.fabrique_pertes_g` additionne plausibilité et
  classification ; λ_cls = 0 ⇒ `None` ⇒ run inchangé (non-régression bit à bit : `test_entrainement.py` passe).
  Le critique n'est pas modifié. **Branchée mais pas encore lancée en entraînement** (tâche 5, GPU).
- Régime réduit (tâche 10) : `entrainer --train <train_fracX.parquet> --sortie <dossier>` réentraîne sur la même fraction.

### Commandes et résultats
- `python cybervision_plausibility/classifieur_auxiliaire.py entrainer` : 83 s CPU, pas retenu 3 000,
  SHA-256 des poids `0d1727236be299f1cb15403116cb2673bdcebbd6f5a21554de85045c18e41081`.
- `python cybervision_plausibility/classifieur_auxiliaire.py verifier` : gelé = True, même SHA-256.
- Validation (336 496 lignes) : rappel moyen par classe 0,9849 ; F1 macro 0,6040 ; détail dans
  `resultats/v2/classifieur_auxiliaire/validation_par_classe.csv`.

  | Classe | Rappel | Précision | Effectif val |
  |---|---|---|---|
  | BENIGN | 0,938 | 0,999 | 284 483 |
  | Bot | 0,995 | 0,037 | 212 |
  | PortScan | 0,969 | 0,062 | 388 |
  | DoS Slowhttptest | 0,988 | 0,107 | 161 |
  | DoS slowloris | 0,999 | 0,618 | 667 |
  | SSH-Patator | 0,998 | 0,117 | 445 |
  | Web Attack | 0,960 | 0,322 | 326 |
  | autres (DDoS, GoldenEye, Hulk, FTP) | 0,99–1,00 | 0,83–1,00 | — |

### Points à retenir
- Rappels élevés pour toutes les classes, mais précisions faibles pour les classes rares : effet attendu
  du tirage équilibré (a priori 1/11 par classe) appliqué à une validation très déséquilibrée (BENIGN 85 %).
  Pour la perte auxiliaire, seul compte que le classifieur reconnaisse la classe demandée (rappel) ;
  sa précision n'intervient pas. À ne pas présenter comme une performance de détection.
- DoS Slowhttptest : 161 flux en validation, rappel bruité (±1 flux = 0,6 point).
- Sélection : un seul entraînement, une seule graine ; rappel moyen quasi plat (0,97–0,985) après 2 000 pas.
- Le classifieur a vu le train réel : les exemples générés qu'il reconnaît ne prouvent pas la fidélité
  (la mesure de fidélité reste la RF de P4/tâche 8).

## 2026-12-12 — Complément tâche 4 : matrice de confusion et risques de la perte auxiliaire (CPU)

Commande : `python cybervision_plausibility/classifieur_auxiliaire.py confusion` (classifieur gelé, **sans
réentraînement** ; SHA-256 inchangé `0d172723…1081`, vérifié par `verifier`). Fichiers :
`resultats/v2/classifieur_auxiliaire/{matrice_confusion_validation_normalisee.csv, matrice_confusion_validation_effectifs.csv,
benign_vers_classes_rares.json}` (validation : 336 496 lignes, dont 284 483 BENIGN).

Matrice normalisée par ligne (extrait ; lignes = vraie classe) : rappel BENIGN 0,938 ; Bot 0,995 ; PortScan 0,969 ;
DoS Slowhttptest 0,988.

| Flux BENIGN réels classés… | Taux | Effectif |
|---|---|---|
| Bot | 1,92 % | 5 472 |
| PortScan | 1,99 % | 5 650 |
| DoS Slowhttptest | 0,46 % | 1 322 |

Lecture : environ 4,4 % des flux BENIGN réels sont rangés dans l'une de ces 3 classes rares par le classifieur.
C'est la cause de leurs précisions faibles (0,04 à 0,11) ; du côté rappel, PortScan est confondu avec Bot (2,3 %).

### Deux risques de la perte auxiliaire λ_cls × CE(clf(G(z,y)), y)
- **(a) Classifieur trop permissif sur les classes rares.** Si le classifieur « reconnaît » une classe rare
  dans des flux qui ressemblent à du trafic normal (cf. BENIGN → Bot/PortScan/DoS Slowhttptest ci-dessus), la perte
  est satisfaite sans que le flux soit réellement de cette classe : le générateur peut laisser passer des flux
  proches du BENIGN étiquetés « rare ».
- **(b) Tromper un classifieur gelé.** Le générateur minimise la CE d'un réseau fixe : il peut trouver des flux
  irréalistes (hors du support réel) que ce réseau classe avec confiance (exemples adverses). La baisse de la perte
  auxiliaire ne prouve alors ni la fidélité ni le réalisme.
- **Garde-fous** : (1) la fidélité mesurée par la **RF indépendante** (autre famille, entraînée à part, jamais dans
  la perte) ; (2) la **plausibilité** (pénalité de contraintes, violations avant réparation, ampleur) ; ils seront
  **vérifiés à la tâche 8** (par classe, avant et après réparation, copies DCR). Le classifieur a aussi vu le train
  réel : ses rappels ne remplacent pas ces mesures.

## 2026-12-12 — Tâche 5 : calibration de λ_cls préparée (CPU ; aucun run lancé, aucun GPU)

### Règle de choix (fixée AVANT tout run λ_cls ; elle n'a pas été modifiée depuis)
- Runs : B+classification auxiliaire sur C2, seed 42, λ_cls ∈ {0,1 ; 0,5 ; 1}, classifieur gelé SHA-256
  `0d172723…`. **λ_plaus = valeur retenue à la tâche 3, lue automatiquement** dans
  `resultats/v2/calibration_lambda/choix.json` (jamais codée en dur ; fichier absent ⇒ arrêt avec message). « B retenu » =
  le run désigné par ce fichier (A-C2 si λ_plaus = 0).
- Un λ_cls est **admissible** si distance de validation ≤ 1,10 × distance(A-C2 réentraîné, seed 42).
- Parmi les admissibles dont la **pénalité de plausibilité de validation ≤ 1,10 × pénalité(B retenu)** et dont la
  **diversité ≥ 0,90 × diversité(A)** : on retient le **meilleur rappel moyen des classes rares (Bot, PortScan,
  DoS Slowhttptest) mesuré par la RF de fidélité**. Égalité (à 1e-12) → plus petit λ_cls. Aucun candidat →
  **λ_cls = 0** (B retenu), documenté.
- Mesures : voir « Mesures partagées » ci-dessous (précisées par P3 le 12/12 ; remplacent l'interprétation initiale).
- Si la pénalité du λ_cls retenu dépasse celle de B retenu (même < 10 %), `controle_equilibre_requis = true` ⇒
  essai de contrôle à λ_plaus voisin (un facteur à la fois, brief tâche 5).
- Une seule seed : choix non définitif (seed 43 à la tâche 9) ; validation de DoS Slowhttptest bruitée (161 flux).
- **Point non tranché par la règle** : un candidat retenu peut avoir un rappel RF inférieur à celui de B retenu
  (λ_cls = 0) ; la règle ne l'exclut pas. À comparer dans le tableau (`rappel_rare_moyen_B_retenu` est écrit dans
  `choix.json`) avant de conclure.

### Code
- `calibration_cls.py` : `plan`, `lancer` (3 runs ; reprise/saut comme la tâche 3), `mesurer` (écrit `p3_fidelite.json` par
  run, A et B retenu compris), `selectionner` (contrôles empreinte/seed/budget + règle ; écrit
  `resultats/v2/calibration_cls/{tableau.csv, tableau.md, choix.json}`).
- `configs/calibration_cls/B_cls_c2.yaml` : base héritée de C2 **sans** λ_plaus ni λ_cls ; `entrainement.charger_config`
  / `lancer` acceptent `surcharges` (refus de toucher à training/validation/paths) ; λ_plaus, λ_cls et SHA-256 du
  classifieur (lu dans son JSON) sont injectés et écrits dans `config_effective.yaml`.
- Smoke CPU (5 updates, données réelles, `choix.json` factice dans le dossier temporaire, run supprimé) : config effective
  λ_plaus 0,1 (lu), λ_cls 0,5, SHA-256 `0d172723…` ; `empreinte_reference = true` ; `mesurer` fonctionne (rappel RF
  généré 0 : générateur non entraîné, aucune valeur scientifique).
- Non vérifié : `selectionner` sur de vrais runs (aucun run 10 000 C n'existe) ; seulement testé sur données synthétiques.

### Mesures partagées (fidélité RF et diversité) — `mesures_generation.py`, utilisé par les tâches 5 ET 8
Précisions de P3 : la fidélité RF est la part des exemples générés de chaque classe rare que la RF reconnaît dans leur
classe ; la RF est entraînée sur le train réel seul et **n'est pas réentraînée sur la validation** (la validation ne sert
qu'à figer le protocole de génération et la sélection). Définitions exactes :
- **Génération** (`generer_protocole`) : `torch.manual_seed(4242)` posée une fois, puis les 11 classes dans l'ordre de
  `label_encoding.json` ; **5 000 exemples par classe rare** (Bot, PortScan, DoS Slowhttptest), 1 000 par autre classe ;
  z ~ N(0, I), sortie brute du générateur (espace normalisé), sur `latest.pt` du run.
- **Forêt** (`entrainer_juge`) : RandomForest 200 arbres, `random_state` 42, train réel seul, ≤ 3 000 lignes par classe
  (tirage `random_state` 42) ; autre famille que le classifieur auxiliaire (MLP) ; même forêt pour tous les runs d'une mesure.
- **Fidélité RF** de la classe c = #{exemples générés de classe c classés c par la forêt} / #{exemples générés de classe c}.
  **Rappel moyen des classes rares** = moyenne simple des 3 fidélités (c'est le critère de la règle de la tâche 5).
- **Diversité** de la classe c = moyenne, sur les variables dont l'écart-type réel du train > 1e-6, de σ_généré(c) / σ_réel(c)
  (espace normalisé) ; **diversité des classes rares** = moyenne simple des 3 classes (1 = même dispersion que le réel).
- Le rappel de la RF sur la validation réelle est écrit à titre de **référence seulement** (`reference_rf_validation_reelle`
  dans `p3_fidelite.json`) ; il n'entre pas dans la règle.
- Écart avec la v1 : `comparaison.py` (résultats v1) génère avec la graine 42 ; il est conservé tel quel pour ne pas changer
  les résultats v1. `comparaison.entrainer_juge` délègue maintenant au module partagé (mêmes paramètres). La tâche 8 devra
  appeler `mesures_generation.mesurer` / `generer_protocole` (graine 4242), pas `comparaison.generer`.
- Tests : `test_mesures_generation.py` (formule de fidélité, diversité, moyennes, effectifs, reproductibilité seed 4242).

## 2026-12-12 — Tâches 6 et 7 préparées (CPU ; aucun run lancé, aucun GPU)

### Tâche 6 — C_proj et ablation C_proj + aux (variantes de COMPARAISON)
- **Statut scientifique** : la contribution centrale est la **classification auxiliaire** (demande du professeur) ;
  la projection (et la reconstruction) sont des **variantes de comparaison / extensions**, jamais présentées comme
  la contribution principale.
- `configs/C_proj_c2.yaml` : le `lambda: 0.1` écrit en dur a été **retiré** ; λ_plaus est lu dans
  `resultats/v2/calibration_lambda/choix.json` (tâche 3). C_proj = B retenu + critique à projection ([256,256,128]).
- `configs/C_proj_aux_c2.yaml` (nouveau) : C_proj + classification auxiliaire ; λ_cls lu dans
  `resultats/v2/calibration_cls/choix.json` (`lambda_cls_retenu`, tâche 5), SHA-256 du classifieur gelé lu dans son JSON.
  Si λ_cls retenu = 0, l'ablation est identique à C_proj : `ValueError` (à documenter, pas de run redondant).
- `variantes.py` : `plan`, `lancer` (GPU, reprise/saut comme les tâches 3 et 5), `mesurer` (réutilise `p3_fidelite.json`).
  Runs : `C_proj_c2_seed42`, `C_proj_aux_c2_seed42`, `B_recon_c2_seed42`. Fichier de sélection absent ⇒ arrêt avec message.
- Même budget, validation et données que C2 (hérités, vérifié par test). Non vérifié : aucun run 10 000 C n'existe.

### Tâche 7 — B_recon (`reconstruction.py`)
Couche **sans paramètre** après le générateur (state_dict identique à celui de P2, vérifié par test) :
y → inverse du scaler → x réel ; dépendantes recalculées ; re-scale (log1p signé + min-max) ; `clamp(-1, 1)`.
- **Reconstruites (3 égalités gardées, imposées)** : `total_len_fwd = n_fwd × mean_fwd`
  (`total_length_of_fwd_packets` ← `total_fwd_packets` × `fwd_packet_length_mean`), `total_len_bwd = n_bwd × mean_bwd`
  (`total_length_of_bwd_packets` ← `total_backward_packets` × `bwd_packet_length_mean`),
  `pkt_len_var = pkt_len_std²` (`packet_length_variance` ← `packet_length_std`).
- **Écartées (7 relations gardées « a ≤ b »)** : `fwd/bwd_iat_max ≤ iat_total`, `fwd/bwd_pkt_len_max ≤ total_len`,
  `fwd/bwd_pkt_len_max ≤ max_pkt_len`, `act_data_pkt_fwd ≤ total_fwd_packets`. Ce ne sont pas des égalités : on ne peut pas
  fixer une valeur sans choisir laquelle des deux variables corriger. Elles restent sous la pénalité λ_plaus et la
  réparation. **Écart avec le brief** : le brief parle de « 10 relations gardées » ; la couche n'en reconstruit que **3**
  (les 7 autres sont des inégalités). Conséquence à surveiller : recalculer un total peut casser `max ≤ total`.
- Les « à surveiller » (2) et l'« écartée » (1) ne sont pas touchées. Les ordres min ≤ moyenne ≤ max ne sont pas concernés.
- **Ordre de calcul sûr** : aucune dépendante n'est entrée d'une autre relation (contrôlé à la construction, `ValueError`
  sinon ; testé avec un schéma piégé).
- **Limite** : si la valeur calculée sort de [-1, 1] après re-scaling, elle est bornée → égalité inexacte pour cette ligne et
  gradient nul pour la dépendante ; `taux_bornes` mesure cette part (à reporter à la tâche 8).
- **Câblage sans toucher à P2** : `entrainement._modeles_p3` remplace `build_models` du module runner de P2 le temps du run
  (seulement si `reconstruction.actif`) ; `construire_modeles` applique la même couche à l'évaluation. `configs/B_recon_c2.yaml`
  = B retenu (λ_plaus lu, λ_cls = 0) + couche : un seul facteur change.
- **Tests** (`test_reconstruction.py`, `test_variantes.py`) : égalités exactes (rtol 1e-3) ; 0 violation au sens de l'outil de P1
  hors bornage (et témoin : > 50 % de violations avant la couche) ; valeurs dans [-1, 1] y compris aux coins du cube ;
  colonnes non dépendantes inchangées ; gradient non nul vers les 5 indépendantes et nul vers la valeur générée de la dépendante ;
  run complet (mini-données) avec le runner de P2 et checkpoint rechargeable.

### Mesures prévues pour la tâche 8 (ajoutées ici, pas encore réalisées)
1. **Fidélité avec une RF entraînée sur la distribution naturelle** (sans rééquilibrage des classes), comparable à la RF de P4 et
   au constat du professeur (2 à 5 % des Bot synthétiques reconnus). **Pour le rapport seulement** : ne sert ni à la
   sélection de λ ni aux règles de choix (celles-ci restent sur la RF équilibrée de `mesures_generation.py`).
   À côté de la fidélité de la RF équilibrée, pour chaque modèle et par classe.
2. **Répartition par variable du rapport σ** (diversité = σ_généré / σ_réel) : au lieu de la seule moyenne, donner le rapport pour
   chacune des variables (par classe rare), afin de repérer les variables écrasées ou trop dispersées et de ne pas laisser
   une moyenne masquer un effondrement partiel.

## 2026-12-12 — Tâche 8 (script final) + préparation des tâches 9 et 10 (CPU ; aucun GPU, aucun run scientifique)

### Vérification : B_recon et λ_plaus
- `configs/B_recon_c2.yaml` ne contient aucun λ ; `variantes.surcharges` lit `lambda_retenu` dans
  `resultats/v2/calibration_lambda/choix.json` (sélection de la tâche 3) pour les 3 variantes. Fichier absent ⇒ `FileNotFoundError`.
- Test ajouté (`test_regime_reduit.py::test_B_recon_lit_lambda_plaus…`, λ ∈ {0,03 ; 0,1 ; 0,3}) : la config effective de B_recon
  diffère de celle de B au même λ **uniquement** par `project.name`, `reconstruction` et `p3` (chemin de config) ; seed, budget,
  validation, modèle, λ_cls = 0 identiques. Un seul facteur change. (`choix.json` n'existe pas encore : tâche 3 non lancée.)

### Tâche 8 — `comparaison_finale.py` (tests : `test_comparaison_finale.py`, sur de faux runs)
- Modèles : A, B, C_aux (variante centrale), C_proj, C_proj + aux, B_recon ; runs retrouvés par les noms des modules
  des tâches 3, 5, 6, 7 (λ lus dans les fichiers de sélection). Run absent ou λ retenu = 0 ⇒ listé dans `modeles_manquants.csv`.
- Génération et fidélité/diversité : uniquement `mesures_generation.py` (graine 4242) ; `comparaison.generer` jamais appelé
  (test avec `monkeypatch` qui lève une erreur). Empreinte de validation de chaque run contrôlée (sinon arrêt).
- Par classe rare, avant ET après réparation : fidélité RF équilibrée, fidélité RF « distribution naturelle » (rapport seulement ;
  réglage de la RF de P4 : ≤ 200 000 lignes par classe, 100 arbres, sans pondération), diversité, Wasserstein, corrélations,
  copies exactes / quasi-copies / DCR médiane. Rapport σ par variable (`sigma_par_variable.csv`).
- Violations AVANT réparation (sorties brutes) : taux et ampleur par règle (`violations_par_regle.csv`, statuts imposée /
  à surveiller / écartée) et par groupe (3 égalités imposées, 31 inégalités imposées = 7 relations + 24 ordres, 2 « à surveiller ») :
  part des connexions avec ≥ 1 erreur relative > 10 %, excès médian. Anomalies IAT > durée (3 règles de P1) en information ;
  `taux_bornes` pour B_recon ; taux de violation après réparation (contrôle).
- Temps, mémoire GPU, paramètres, budget, λ, SHA-256 du classifieur : lus dans `run_summary.json` / `p3_validation.json`
  (`instrumentation_runs.csv`). Plusieurs graines : moyenne ± écart-type (ddof = 1) ; une graine : « seed unique ».
- Sorties : `resultats/v2/comparaison_finale/` (CSV, `resume.md`, 4 figures).
- Vérifié : 8 tests sur faux runs (mini-config, 20 updates ; A seeds 42/43, B, C_proj, B_recon) ; figures regardées.
  Smoke sur les **vraies** données (train/validation réels, forêts réelles ; 2 runs de 5 updates, sans valeur scientifique :
  fidélité 0 % attendue) : empreinte 91d9107b… acceptée, 11 s de mesure, 29 s de chargement + 2 forêts.
- **Non vérifié** : aucun résultat réel (aucun run de 10 000 C n'existe) ; mesures sur GPU non faites (mémoire GPU = vide sur CPU).

### Préparation des tâches 9 et 10 — `regime_reduit.py`
- **Écart signalé** : `cybervision_data/scripts/verif_regime_reduit.py` lancé tel quel → `FileNotFoundError: val_raw.parquet`
  (`val_raw`/`test_raw` absents en local) ; il lit aussi les identifiants du split test (interdit pour P3). Non modifié.
  Remplacé par `regime_reduit.py preparer` (listes d'identifiants de P1, SHA-256 comparés au MANIFEST, tous dans le train,
  aucun dans la validation, emboîtement ; split test non lu). Résultat : `resultats/v2/regime_reduit/verification_fractions.json`.

| Fraction | Lignes | SHA-256 des identifiants (= MANIFEST) | Bot / PortScan / DoS Slowhttptest | SHA-256 `train_scaled` réduit |
|---|---|---|---|---|
| 1 % | 202 377 | 82c9b6e4175d3b13be51661ed8dc17480f864a046d8cd5683825971e1cbe5f4c | 20 / 20 / 40 | c6d676b8b095dd674…53 (`c6d676b8b095dd67…`) |
| 5 % | 211 772 | 4ea0b0ea10a43d04db52df76fbb36402b4bed677dbeceaa6cf7c65ba4ec93606 | 50 / 60 / 199 | ea4eac1ff4681456… |
| 10 % | 223 541 | 507dff478c62075da2c8f37a38f255d48bcd28dacd851a183a0a41ae5b23fe1d | 99 / 121 / 398 | 1186ea7a0409ae9f… |

  (SHA-256 complets des `train_scaled` réduits dans `verification_fractions.json` ; fichiers hors Git.) Emboîtement OK,
  hors train 0, dans validation 0. **À noter** : BENIGN reste à 200 000 lignes dans les trois fractions (choix de P1) :
  « 1 % » ne veut dire 1 % que pour les classes d'attaque ; classes rares du 1 % = 20 flux ⇒ risque de mémorisation à surveiller (copies).
- Données : `cybervision_data/data/processed/reduced/frac<p>/{train_scaled,val_scaled}.parquet` (`processed_dir` du runner de P2).
  `charger_config` accepte maintenant UNE seule surcharge de `paths` : `processed_dir` (le reste de `paths`, `training`, `validation`
  reste interdit ; test). Empreinte du protocole de validation recalculée (CPU) pour A à 100 / 1 / 5 / 10 % :
  **91d9107be131… = empreinte de référence dans les 4 cas** (budget 10 000 C).
- Classifieurs auxiliaires réentraînés sur la même fraction (CPU, graine 20261212, sélection sur la même validation) :

| Fraction | SHA-256 | pas retenu | rappel moyen val. | rappel Bot / PortScan / DoS Slowhttptest |
|---|---|---|---|---|
| 1 % | 3b7fdb3f31ebc18e4adb941f60f422f7ab843085aab713c662d4c264654d0c69 | 3000 | 0,949 | 0,991 / 0,915 / 0,727 |
| 5 % | 22f0d8a26c3ff9ef569514c8c207560bed86f592ef703ac8e8a26d0881ed7180 | 5250 | 0,971 | 0,991 / 0,925 / 0,882 |
| 10 % | f9588c9239dc980a435d51fb21a9c00b0e102dc31dab51919262ffd3fe82504a | 5250 | 0,976 | 0,991 / 0,948 / 0,882 |

  Poids dans `sorties/classifieur_auxiliaire_frac*/` (hors Git, à copier sur Colab, SHA-256 vérifié au chargement) ; métadonnées
  dans `resultats/v2/regime_reduit/classifieur_frac*.json`. Classifieur plein-train inchangé (`0d172723…`).
- Configs : `regime_reduit.config_effective(modele, seed, fraction)` ; A = `configs/regime_reduit/A_c2.yaml` (C2 + nom) ; la
  variante retenue vient de `resultats/v2/variante_retenue.json` (**à écrire après la tâche 8** ; absent ⇒ arrêt), λ_plaus/λ_cls des
  fichiers de sélection, mêmes règles ; classifieur et SHA-256 de la fraction. Tâche 9 : A et variante, seed 43, données complètes
  (noms identiques à ceux de `comparaison_finale`). Tâche 10 : mêmes 2 modèles, seed 42, 3 fractions (6 runs ;
  noms `…_frac<p>_seed42`). Commandes : `regime_reduit.py plan` / `lancer --tache 9|10 --device cuda`.
- Tests : `test_regime_reduit.py` (18) : fractions, config seed 43 = seed 42 sauf la seed, config réduite = même budget/validation/
  règles et classifieur de la fraction (SHA différent), refus si λ retenu = 0.
- **Non vérifié** : `plan` / `lancer` sur la vraie variante (variante_retenue.json et choix.json absents) ; aucun run.

### Vérifications avant commit
`python -m pytest -q cybervision_gan cybervision_plausibility` → **171 passed, 2 skipped, 0 échec**. Code P2 non touché
(seul `entrainement.py` de P3 modifié) ; le test λ = 0 bit à bit vs P2 est dans la suite et passe. Aucune donnée privée dans `git status`.

## 2026-12-12 — Règle de choix de la variante retenue (écrite AVANT tout run GPU) + plan complémentaire

**Aucun run de 10 000 updates n'existe à cet instant** : la règle ci-dessous est donc fixée avant d'avoir vu un seul résultat.

### Règle (seed 42, mesures APRÈS réparation, `latest.pt`, sur le train et la validation uniquement)
Candidates : B, B_recon, C_aux, C_proj, C_proj + aux. A est la référence (jamais candidate). « B retenu » = le B au λ_plaus de la
tâche 3 (si λ_plaus = 0, B = A et la variante B n'existe pas : voir plus bas). Une variante est **admissible** si les quatre
conditions sont vraies :
1. distance de validation finale ≤ 1,10 × distance(A) ;
2. pénalité de plausibilité de validation ≤ 1,10 × pénalité(B retenu) ;
3. diversité moyenne des 3 classes rares (après réparation, σ_gén/σ_réel) ≥ 0,90 × diversité(A) ;
4. taux de quasi-copies (moyenne des 3 classes rares, après réparation ; inclut les copies exactes) ≤ celui de A (pas d'augmentation,
   comparaison exacte sans tolérance).
Parmi les admissibles : meilleure **fidélité RF équilibrée moyenne des classes rares** (après réparation). Égalité (arrondie à
1e-12) → la plus simple dans l'ordre **B, B_recon, C_aux, C_proj, C_proj + aux**. Aucune admissible → **B**, documenté (`raison`).
Le script (`choix_variante.py`) écrit `resultats/v2/variante_retenue.json` ; il lit uniquement les CSV de `comparaison_finale.py`
(seed 42), aucun chiffre n'est saisi à la main. Si λ_plaus = 0 (B absent), la référence « B retenu » de la condition 2 est A et le
repli « B » est impossible : le script s'arrête avec un message, à traiter à la main (cas à documenter, pas à contourner).
Limites connues : une seule seed pour le choix (seed 43 ensuite) ; validation de DoS Slowhttptest bruitée (161 flux) ; la condition 4
est stricte (A à 0 copie exclut toute variante qui en produit une).

### Ajouts au plan
- **C_aux en seed 43 dans tous les cas** (contribution centrale), en plus de A et de la variante retenue (tâche 9). Si la variante
  retenue est C_aux, il n'y a pas de doublon.
- **Régime réduit** : le DCR (distance au plus proche voisin du train de la fraction, copies exactes et quasi-copies) est mis en
  avant à **1 %** (20 flux Bot, 20 PortScan dans le train réduit), avec comme repère la DCR des flux réels de validation vers
  ce même train réduit (distance « naturelle » d'un exemple non mémorisé).

### Pipeline Colab
Notebook unique `notebooks/04_P3_v2_complet.ipynb` + module `pipeline_colab.py` (toute la logique, testée en local) + script
`creer_zip_colab.py` (code sans données). Sorties redirigées vers le Drive par les variables d'environnement `P3_RUNS_V2` et
`P3_RESULTATS_V2` (`chemins.py`) ; chaque étape reprenable (run terminé sauté, run interrompu repris depuis `latest.pt`).

### 2026-12-12 — Notebook Colab unique et test smoke de bout en bout (CPU local ; aucun run scientifique)
- Ajouts : `choix_variante.py` (règle ci-dessus, 9 tests), `mesures_regime_reduit.py` (DCR / copies contre le train de la fraction,
  repère « flux réels de validation », 1 % mis en avant ; 2 tests), `donnees_colab.py` (SHA-256 de val, train, train_raw, 3 fractions,
  4 classifieurs ; arrêt au premier écart ; 8 tests), `pipeline_colab.py`, `chemins.py` (sorties redirigeables via `P3_RUNS_V2` /
  `P3_RESULTATS_V2`, défaut inchangé), `notebooks/04_P3_v2_complet.ipynb`, `creer_zip_colab.py` (contrôle du contenu du zip).
  `regime_reduit.taches` : C_aux seed 43 ajouté dans tous les cas (omis seulement si λ_cls = 0). Code P2 (`cybervision_gan`) non modifié.
- Smoke : faux Drive local (vraies données P1, copies), zip décompressé, notebook exécuté avec nbclient, `SMOKE=True` (5 updates).
  Résultat : **OK en 372 s**, 13 fichiers vérifiés conformes, pytest dans le dépôt décompressé **194 passed, 2 skipped**, 19 runs, empreinte
  `91d9107b…` conforme pour les 19. Choix du smoke (SANS valeur scientifique, 5 updates) : λ_plaus 0,3 ; λ_cls 0,1 ; variante B (égalité
  de fidélité à 0 entre 5 admissibles → la plus simple : cas d'égalité de la règle exercé). Deuxième exécution (`SKIP_TESTS`) : **9 s**,
  tout est sauté ou relu (reprise vérifiée au niveau des étapes).
- **Non vérifié** : durées réelles sur GPU (estimations seulement), exécution sur Colab réel (Drive monté, `google.colab`), reprise d'un run
  interrompu en cours de route par le pipeline (logique `_etat_run` de P2/P3 déjà testée, pas ce chemin de bout en bout), tout résultat scientifique.
- Vérification avant commit : `python -m pytest -q cybervision_gan cybervision_plausibility` → **194 passed, 2 skipped, 0 échec**.

## 2026-12-12 — Deux corrections avant Colab (« corrigé avant tout run réel »)

Aucun run scientifique n'existe à cet instant : ces corrections précèdent donc tout résultat.

### 1. Aucune étape ne s'arrête sur un résultat scientifique
- **Principe** : le notebook ne s'arrête que sur une **erreur technique** (fichier ou run manquant, pytest en échec) ou un **hash / une
  empreinte non conforme**. Un λ retenu = 0 est un résultat, pas une erreur.
- **λ_plaus = 0 (B = A)** — avant : `choix_variante.choisir` levait « B absent » et arrêtait le pipeline. Maintenant : B est exclu des
  candidates ; la référence de la condition 2 (pénalité ≤ 1,10 × …) devient **A** ; le pipeline continue avec **C_aux (A + aux), C_proj,
  C_proj + aux et B_recon (= A + reconstruction)**. Repli si aucune variante n'est admissible (B n'existant pas) : **C_aux**
  (contribution centrale) s'il existe, sinon la plus simple des variantes mesurées (ordre B_recon, C_aux, C_proj, C_proj_aux) ; `raison`
  l'écrit dans `variante_retenue.json`. Seule « aucune variante mesurée » (runs absents) reste une erreur technique.
- **λ_cls = 0** — C_aux et C_proj + aux sont omis (étape variantes, tâche 9, comparaison finale : déjà gérés) ; vérifié par les tests
  ci-dessous et par le smoke.
- **Tests ajoutés** : `test_choix_variante.py` (B absent, repli C_aux, repli sans C_aux, A seul = erreur technique, tolérance de copies,
  lecture du fichier par les tâches 9/10), `test_regime_reduit.py` (configs de C_aux / C_proj / C_proj + aux / B_recon à λ_plaus = 0 ;
  λ_cls = 0 ; les deux à 0 ; `taches`), `test_pipeline_colab.py` (forçage λ = 0 réservé au smoke).
- **Outil de smoke** : `pc.initialiser(..., forcer_zero=("lambda_plaus", "lambda_cls"))` (paramètre `FORCER_ZERO` du notebook) remplace
  le choix par λ = 0 après la sélection, uniquement avec `smoke=True` (sinon `ValueError`) ; le `choix.json` porte `force_smoke: true`.

### 2. Copies : définition exacte et critère d'admissibilité
- **Définition d'une copie** (mesure de P1/P2, `cvgen_data.audit.near_duplicate_rate`, inchangée) : un flux généré d'une classe est une
  **quasi-copie** si sa **distance euclidienne** au plus proche flux du **train réel de la même classe**, dans l'espace normalisé [-1, 1]
  (63 variables, `FlowScaler` de P1), est **≤ τ_classe** ; une **copie exacte** si cette distance est ≤ 1e-6. Les copies exactes sont
  comprises dans les quasi-copies. τ_classe = percentile 1 des distances validation → train de la classe
  (`cybervision_data/artifacts/nn_thresholds.json`, règle « percentile 1.0 »). Valeurs : BENIGN 6,99e-4 ; Bot 2,79e-3 ; DDoS 1,40e-4 ;
  DoS GoldenEye 1,66e-3 ; DoS Hulk 4,86e-3 ; DoS Slowhttptest 1,19e-7 ; DoS slowloris 0 (⇒ seules les copies exactes comptent) ;
  FTP-Patator 1,80e-3 ; PortScan 1,17e-4 ; SSH-Patator 3,15e-3 ; Web Attack 2,89e-4. Un exemple non mémorisé a donc ~1 % de chance
  d'être une « copie » par construction.
- **Taux** = copies / exemples générés de la classe (fraction dans [0, 1]) ; critère de choix : **moyenne des 3 classes rares**, après réparation.
- **Critère d'admissibilité (condition 4, modifiée)** : taux de copies de la variante **≤ taux de A + 0,1 % des exemples générés**, c'est-à-dire
  ≤ taux(A) + 0,001 (`choix_variante.TOL_COPIES`). Avant : ≤ taux(A) sans tolérance (A à 0 copie excluait tout bruit). Les autres conditions
  sont inchangées (distance ≤ 1,10 × A ; pénalité ≤ 1,10 × référence ; diversité ≥ 0,90 × A).

### Smoke refait avec les cas λ = 0 forcés (CPU local, 5 updates, `SKIP_TESTS` ; aucune valeur scientifique)
Vraies données P1 dans un faux Drive, code décompressé depuis le zip, étapes `pipeline_colab` enchaînées (pytest lancé à part, ci-dessous).
- **λ_plaus = 0 ET λ_cls = 0 forcés** : toutes les étapes terminées (`SMOKE TERMINE`), 13 fichiers de données conformes, **17 runs, toutes les
  empreintes = `91d9107b…`**. Étape variantes : C_proj + aux omis (message) ; choix de variante : B et C_aux absents, candidates
  B_recon et C_proj → **B_recon** ; tâche 9 / régime réduit / comparaison finale / récapitulatif sans arrêt.
- **λ_plaus = 0 seul forcé** (λ_cls = 0,1 naturel) : **19 runs, empreintes toutes conformes** ; candidates C_aux, C_proj, C_proj + aux, B_recon
  (4 admissibles, égalité de fidélité à 0 → B_recon, la plus simple) ; aucun arrêt.
- Un premier essai a échoué pour une raison technique propre au script de smoke (pas de garde `__main__` sous Windows + UnicodeEncodeError
  de la console cp1252) : corrigé dans le script, pas dans le pipeline.
- `python -m pytest -q cybervision_gan cybervision_plausibility` → **203 passed, 2 skipped, 0 échec** (194 avant : +9). Code P2 non touché
  (`cybervision_gan` inchangé). Aucune donnée privée dans `git status`.
- **Non vérifié** : Colab réel, GPU, durées réelles ; le smoke ne dit rien sur la science (5 updates).

### 2026-12-12 — Repli du choix de variante : précisions (avant tout run réel)
- Règle confirmée : **λ_plaus > 0 et aucune variante admissible → B** (règle d'origine, inchangée). Le repli sur **C_aux** (ou, sans C_aux, la plus
  simple des variantes mesurées) ne s'applique **que si λ_plaus = 0** (B absent, exclu).
- Dans les deux cas, `variante_retenue.json` porte `"admissible": false`, `"repli": "B"` ou `"<variante> (B absent : λ_plaus = 0)"`, et `raison`
  commence par « VARIANTE DE REPLI, NON ADMISSIBLE » ; `choix_variante.md` écrit « NON ADMISSIBLE (repli) ». Variante admissible : `"admissible": true`,
  `"repli": null`. Test : `test_repli_sur_B_seulement_si_B_existe_et_repli_marque_dans_json_et_rapport`.
- Dossier Drive renommé **`CyberVision_P3_v2`** : `DRIVE_DIR` du notebook 04 et du guide mis à jour.

## 2026-12-12 — Run réel Colab : cause exacte de l'écart d'empreinte (Windows ≠ Linux) ; la conclusion « écart de données » était FAUSSE

### Constat
Run Colab (SMOKE=False, Tesla T4, torch 2.14.1, numpy 2.4.6, Linux) : 13 SHA-256 de données conformes, 206 tests passés, A-C2 terminés
(seed 42 : distance **0,10416** ; seed 43 : **0,11062**), puis arrêt à la tâche 3 : `A_c2_seed42 : empreinte 82563aec… ≠ 91d9107b…`.
Avec nos données P1 vérifiées octet par octet, **Linux donne l'empreinte de P2 (`82563aec…`)**. L'écart venait donc de la **plateforme
(Windows)**, pas des données : les entrées « l'écart vient du contenu de `val_scaled.parquet` », « ordre des lignes », « aucune comparaison
n'est valide tant que l'empreinte n'est pas 82563aec » et la décision du 12/12 fondée sur « données différentes » reposaient sur une
hypothèse non testée sur Linux. Elles sont marquées « CORRIGÉ » ci-dessus (texte d'origine conservé).

### Cause exacte (prouvée avec `outils/diagnostic_empreinte.py`, `validation.py` de P2 NON modifié)
L'empreinte est un SHA-256 de 4 tableaux (lignes réelles sélectionnées float32, labels int64, **bruit latent** float32, indices int64) et des
réglages JSON. Même fichier `val_scaled.parquet` (`f854703b…`), mêmes versions de bibliothèques que Colab (WSL2 Ubuntu 24.04 :
**numpy 2.4.6, torch 2.14.1**, identiques à Colab ; Windows : numpy 2.5.5, torch 2.15.0), SHA-256 par composant :

| composant | Windows | Linux (WSL, mêmes versions que Colab) |
|---|---|---|
| valeurs de validation float32 | `c36bb112…` | `c36bb112…` identique |
| labels int64 | `293ec98e…` | identique |
| indices sélectionnés (int64, `dtype` intp = int64, 8 octets) | `4fe1a027…` | identique |
| lignes réelles sélectionnées / labels sélectionnés | `b6b99781…` / `743b5e8f…` | identiques |
| réglages JSON | identiques | identiques |
| **bruit latent `torch.randn(1771, 128)` float32** | `8fdcb1f2…` | `baf3b6a6…` **DIFFÉRENT** |
| **empreinte** | **`91d9107b…`** | **`82563aec…`** |

- **Ni le dtype, ni `intp`, ni l'encodage, ni l'ordre des lignes** ne sont en cause (tous identiques, y compris la permutation).
- Seul le bruit latent diffère : **2 226 valeurs sur 226 688 (0,98 %)** diffèrent, de **1 ULP (1 910)** ou **2 ULP (316)**, écart absolu max
  **2,4e-7** ; les 4 premières valeurs sont identiques, la première différence est à l'indice 156. Un seul bit de différence change le SHA-256.
- Cause : `torch.randn` CPU (Box–Muller : log / sqrt / cos / sin) n'est **pas reproductible au bit près entre builds** : Windows (MSVC) ≠ Linux
  (GCC), à l'arrondi de la dernière unité près. Ce n'est ni la version de torch (Linux 2.14.1 et 2.15.0 : même bruit `baf3b6a6…` ; le journal du
  12/12 notait déjà Windows 2.11 et 2.15 = `91d9107b…`), ni le jeu d'instructions (`ATEN_CPU_CAPABILITY` = default / avx2 / avx512 : sous
  Windows avx2 = avx512 ≠ default ; sous Linux avx2 = avx512 ≠ default ; mais **aucun niveau Windows n'égale un niveau Linux**).
- **Preuve causale (symétrique)** : en remplaçant SEUL le bruit latent par celui de l'autre plateforme, l'empreinte recalculée avec la fonction
  de P2 (`_protocol_fingerprint`) devient : Windows + bruit Linux = **`82563aec…`** ; Linux + bruit Windows = **`91d9107b…`**.
- Conséquence sur les résultats : le bruit de validation diffère de ≤ 2,4e-7 : négligeable pour les distances, mais l'empreinte (hachage exact)
  n'est comparable qu'entre exécutions de la même plateforme.

### Corrections
- `entrainement.py` : `EMPREINTE_P2 = 82563aec…` (référence, plateforme d'entraînement Linux), `EMPREINTE_WINDOWS = 91d9107b…` (contrôle local),
  `empreinte_attendue()` (Linux → P2 ; Windows → contrôle local ; autre plateforme → erreur technique) ; `EMPREINTE_REFERENCE` = valeur de la plateforme
  courante ; `p3_validation.json` enregistre aussi la `plateforme`. Les sélections (`calibration_lambda`, `calibration_cls`) et le récapitulatif lisent
  `empreinte_attendue()` ; le récapitulatif exige en plus **une seule empreinte** pour tous les runs du pipeline (sinon ÉCART).
- **Runs A déjà faits sur le Drive réutilisés, pas relancés** : leur `p3_validation.json` porte `82563aec…` ; `_etat_run` les voit « termine » (budget atteint
  + fichier présent) donc `lancer_reference_a` les saute ; la sélection les accepte sur Linux et les refuserait sous Windows (pas de mélange). Test :
  `test_runs_A_deja_faits_sur_linux_sont_acceptes_par_la_reprise_et_la_selection`. (Leur champ `empreinte_reference` enregistré vaut `false` : il a été
  calculé avec l'ancienne constante ; il n'est lu par aucun code.)
- Tests : `test_empreinte_attendue_par_plateforme`, `test_empreinte_reelle_de_la_validation_vaut_la_valeur_attendue_sur_cette_plateforme` (données
  réelles : `91d9107b…` sous Windows, `82563aec…` sous Linux — vérifié aux deux endroits), reprise des runs Colab.
- Règle n°3 des règles de travail P3 et guide d'exécution Colab mis à jour.

### Comparabilité avec P2 rétablie ; A réentraîné conservé
Sur Linux, notre protocole de validation EST celui de P2 (même empreinte `82563aec…`) : les distances A de P2 et les nôtres sont mesurées sur les
mêmes lignes et les mêmes bruits. On garde notre A réentraîné (même budget, mêmes données, même seed que B et C) ; il **reproduit P2 à 0,6 % (seed 42 :
0,10416 vs 0,10477) et 2,8 % (seed 43 : 0,11062 vs 0,11376)** (écarts relatifs −0,58 % et −2,76 %), sans être identique au bit (GPU différent, non-déterminisme).
L'écart à A-C2 de P2 reste rapporté à titre d'information ; la référence du choix reste notre A. Les données d'entraînement de P2 (dataset Kaggle privé)
restent invérifiables : seule la validation est prouvée identique (même empreinte).

### Vérifications avant commit
`python -m pytest -q cybervision_gan cybervision_plausibility` → **207 passed, 2 skipped, 0 échec** (Windows) ; `test_calibration_lambda.py` rejoué sous Linux (WSL, numpy 2.4.6 / torch 2.14.1) : 12 passed, dont le test d'empreinte réelle (`82563aec…`). Code P2 (`cybervision_gan`) non modifié.


## 2026-12-12 — Résultats Colab v2 reçus (17 runs, empreintes 82563aec…) : copie et analyse (rien relancé)

### Copie
`resultats_colab_v2/resultats_v2/` → `resultats/v2/` (52 fichiers au total dans `resultats/v2`, 0 `.pt` / `.parquet`). Aucun run n'a été relancé.
Les dossiers de runs (`latest.pt`, courbes, `run_summary.json`) restent sur le Drive : **non disponibles localement**.

### λ_cls : les 3 runs et le critère qui a exclu chacun (`resultats/v2/calibration_cls/tableau.csv`, seed 42, λ_plaus = 0,3)
Seuils : distance ≤ 0,114579 (1,10 × A = 0,104162) ; pénalité ≤ 0,062947 (1,10 × B retenu = 0,057224) ; diversité ≥ 0,583709 (0,90 × A = 0,648566).
| λ_cls | distance (/A) | pénalité (/B) | diversité (/A) | fidélité RF équilibrée, moy. 3 classes rares (avant) | critère qui exclut |
|---|---|---|---|---|---|
| 0,1 | 0,11547 (×1,1085) | 0,05995 (×1,048) | 0,6453 (×0,995) | 28,25 % | distance seule, dépassée de 0,78 % du seuil |
| 0,5 | 0,14889 (×1,4294) | 0,07664 (×1,339) | 0,6256 (×0,965) | 33,18 % | distance (+30 %) ET pénalité |
| 1 | 0,17837 (×1,7125) | 0,08735 (×1,526) | 0,6404 (×0,988) | 34,19 % | distance (+56 %) ET pénalité |
Références seed 42 (`comparaison_finale/metriques_par_seed.csv`) : A 33,22 %, B 30,26 %. λ = 0,1 : rejet **à la marge** (une seule condition, 0,78 %) ; il
ne gagne d'ailleurs rien en fidélité (−2,0 pts vs B). λ = 0,5 et 1 : rejets **nets** (distance et pénalité hors seuil), pour +2,9 / +3,9 pts de fidélité vs B.
Écart-type de A entre 2 seeds sur cette fidélité : 1,6 pt ; une seule seed ici : pas de conclusion définitive. La fidélité **par classe rare** des 3 runs
n'est pas dans les fichiers copiés (`tableau.csv` ne porte que la moyenne) : elle sera produite par `comparaison_finale.py` dès que les 3 runs sont
disponibles (voir ci-dessous).

### Code : candidats C_aux dans la comparaison finale
`comparaison_finale.py` : `CANDIDATS_CLS` (C_aux_l0p1 / l0p5 / l1p0), `runs_candidats_cls` (seed 42 seulement), colonnes ajoutées à tous les tableaux
et figures, section « Candidats C_aux — NON RETENUS par la règle » dans `resume.md`. Test ajouté. `pytest test_comparaison_finale.py test_choix_variante.py` →
**26 passed**. **Non vérifié sur les vrais runs** : il faut copier les 3 dossiers `B_cls_c2_lcls*_seed42` du Drive puis relancer `comparaison_finale.py`.


## 2026-12-12 — Complément seed 43, runs Colab rapatriés, analyses, résultats v1 déplacés

### Complément de confirmation seed 43 (hors règle de sélection) : code, notebook, smoke
- Nouveau `complement_seed43.py` : B (λ_plaus lu dans `choix.json`), C_aux λ_cls = 0,1 et C_aux λ_cls = 1,0, seed 43, config C2. Le SHA-256 de
  `calibration_lambda/choix.json`, `calibration_cls/choix.json` et `variante_retenue.json` est relevé avant/après ; arrêt si l'un change.
  Sortie : `resultats_v2/complement_seed43/tableau.{md,csv}` (seed 42 et 43 côte à côte ; seuils de la règle rappelés à titre indicatif, `indicatif_*`).
  Libellé obligatoire dans le journal et le rapport : « complément de confirmation, hors règle de sélection ». Aucune nouvelle sélection.
- `pipeline_colab.etape_complement_seed43` (estimation 9 min T4) ; cellule 14 du notebook (séparée, après le récapitulatif).
  `comparaison_finale.runs_candidats_cls` intègre automatiquement les runs seed 43 s'ils existent (B seed 43 entrera aussi dans les tableaux).
- Smoke local (CPU, 5 updates, vraies données P1, faux Drive, `SMOKE=True`) : A 42/43, B 42, C_aux 0,1 et 1,0 (seed 42), puis l'étape complément :
  3 runs seed 43 créés, `choix.json` et `variante_retenue.json` inchangés (SHA-256 identiques avant/après), tableau écrit, 2e passage tout sauté,
  récapitulatif : **8 runs, toutes les empreintes `91d9107b…` conformes** (smoke Windows, sans valeur scientifique).
- Tests : `test_complement_seed43.py` (3). Pytest complet : **211 passed, 2 skipped** (`cybervision_gan` + `cybervision_plausibility`), `cybervision_data` : **17 passed**.
- **Non vérifié** : exécution sur Colab/GPU (durées réelles).

### Runs Colab rapatriés (17) et instrumentation
Copiés dans `sorties/runs/v2/` (hors Git, `sorties/` ignoré). `outils/instrumentation_runs.py` → `resultats/v2/instrumentation_tous_les_runs.{csv,md}`,
`courbes/pertes_par_run.csv` et 29 figures `courbes/<run>__*.png`. **17 runs sur 17 : temps (127–174 s), mémoire GPU (pic 30,3–30,8 Mio), paramètres,
100 points de courbe, empreinte `82563aec…` ; colonne `manquants` vide pour tous.**

### Comparaison finale avec les candidats C_aux (mesurée en local, Windows)
`comparaison_finale.py --empreinte 82563aec…` (option ajoutée : runs Linux analysés sous Windows) → `resultats/v2/comparaison_finale/` (3 candidats C_aux
marqués « candidat, non retenu » ; section dédiée dans `resume.md`). La version Colab d'origine (6 modèles) est conservée dans `comparaison_finale_colab/`.
**Reproductibilité inter-plateformes** (Colab vs local, mêmes checkpoints, mêmes seeds) : diversité, violations, DCR/copies **identiques** (écart max 0) ;
seule la **fidélité RF** diffère (RF recalculée sous Windows / autre version de scikit-learn) : écart max par classe 3,6 points, sur la moyenne des 3 classes
rares de −0,36 à +1,29 point (A seed 42 : 33,22 % Colab, 34,51 % local). **Conséquence : des écarts de fidélité < ~1,5 point entre modèles ne sont pas
interprétables** ; les décisions (règle de la tâche 5 : distance, pénalité) ne dépendent pas de la RF et restent inchangées.
RuntimeWarning « invalid value encountered in divide » : reproduit à l'exécution (numpy `_function_base_impl.py:3037-3038`, c'est-à-dire `np.corrcoef`) ;
cause : variables constantes du train réel (4 pour Bot, 3 pour DoS Slowhttptest, 6 pour PortScan) ; paires non finies masquées (`np.isfinite`) ; aucun NaN dans les sorties.

### Classifieur auxiliaire : précision (hypothèse sur l'effet limité) — `classifieur_auxiliaire/analyse_precision.md`
Rappel 0,995 / 0,969 / 0,988 mais précision 0,037 / 0,062 / 0,107 (Bot / PortScan / DoS Slowhttptest) : 99,8 / 99,8 / 99,7 % de ses faux positifs sont des BENIGN
(5 472 / 5 650 / 1 322 flux BENIGN réels classés Bot / PortScan / Slowhttptest, contre 212 / 388 / 161 vrais flux rares). Pendant l'entraînement des runs C_aux,
le classifieur classe correctement 89 % (λ = 0,1) à 95 % (λ = 0,5 et 1) des flux générés, alors que la RF reconnaît 1,1 % / 0,1 % / 0,5 % des Bot (mesure Colab).
**Hypothèse, non testée** : le générateur satisfait une région « classe rare » trop large du classifieur sans ressembler aux vrais flux tels que la RF les voit.

### Tâche 12 (partielle) : résultats v1 déplacés
`resultats/comparaison/` et `resultats/catalogue_contraintes.{csv,md}` → `resultats/v1/` (git mv) ; chemins mis à jour dans `comparaison.py`, `catalogue_contraintes.py`,
`contraintes.py`, README, `test_contraintes.py`, `test_penalites.py` et `cybervision_data/scripts/harmoniser_contraintes.py` (chemin du catalogue v1 uniquement).
README v2 et tableaux v2 du rapport : **pas encore faits**.


## 2026-12-12 — Cellule 14 complétée : comparaison finale complète sur Colab (source unique des chiffres finaux)

### Décision : une seule source pour les chiffres du rapport
- La cellule 14 (`etape_complement_seed43`) lance, après les 3 runs seed 43, `comparaison_finale.py` sur Colab avec **tous** les modèles (A, B, B_recon, C_proj, les 3 candidats
  C_aux marqués « candidat, non retenu », et le complément seed 43) dans **`resultats_v2/comparaison_finale_complete/`**. **Le rapport n'utilisera que ces chiffres.**
  Reprenable : si le dossier existe déjà, il n'est pas recalculé (`FORCER`). Les choix (`choix.json`, `variante_retenue.json`) restent inchangés (SHA-256 vérifiés avant/après).
- Le recalcul local (Windows) de `resultats/v2/comparaison_finale/` et la version Colab d'origine (`comparaison_finale_colab/`) restent dans le dépôt **uniquement comme mesure du
  bruit de la RF** : mêmes checkpoints, diversité / violations / copies identiques (écart 0), fidélité RF différente de −0,36 à +1,29 point sur la moyenne des 3 classes rares
  (jusqu'à 3,6 points sur une classe). Bruit de la RF ≈ 1,5 point : un écart de fidélité plus petit n'est pas interprétable.

### Lien avec le risque (b) écrit avant les runs (section « Deux risques de la perte auxiliaire »)
Le risque (b) disait : le générateur peut tromper le classifieur gelé, et la baisse de la perte auxiliaire ne prouve ni la fidélité ni le réalisme ; le garde-fou était la RF
indépendante. Constat des runs (seed 42, `classifieur_auxiliaire/analyse_precision.md`) : le classifieur gelé classe correctement **89 % (λ_cls = 0,1) à 95 % (λ_cls = 0,5 et 1)** des flux
générés en fin d'entraînement, alors que la RF reconnaît seulement **1,1 % / 0,1 % / 0,5 %** des Bot (Colab). **Cela correspond au scénario (b)** : la perte auxiliaire est satisfaite sans
que la fidélité RF suive. Nuance : ces mesures ne permettent pas de distinguer (b) du risque (a) (classifieur permissif : précision 0,037 / 0,062 / 0,107, faux positifs
quasi tous des BENIGN) ; les deux sont cohérents avec l'observation, **aucun n'est démontré** (hypothèse).

### B et B_recon : équivalents en fidélité, B_recon retenu pour sa plausibilité
Fidélité RF équilibrée moyenne des 3 classes rares après réparation (seed 42, Colab, `choix_variante.md`) : B 30,55 %, B_recon 31,26 % : écart 0,7 point, **inférieur au bruit de la RF (~1,5 point)**.
Les deux sont donc **équivalents en fidélité**. La règle l'a désigné car il a la meilleure fidélité des admissibles, mais de 0,7 point seulement (dans le bruit) : ce n'est pas un gain de fidélité démontré. Ce qui le distingue réellement, c'est sa **plausibilité** est nettement meilleure (pénalité de validation 0,0195 contre 0,0572, égalités imposées exactes : 0,00 % de violations > 10 % contre 95,96 % pour B) à distance
comparable (0,10347 contre 0,10702). À écrire ainsi dans le rapport (pas « B_recon améliore la fidélité »).

### Ligne modifiée dans le script de P1 (à signaler dans la PR)
`cybervision_data/scripts/harmoniser_contraintes.py` ligne 54 : le chemin du catalogue v1 de P3 devient
`REPO / "cybervision_plausibility" / "resultats" / "v1" / "catalogue_contraintes.csv"` (avant : `.../resultats/catalogue_contraintes.csv`). Raison : tâche 12
(résultats v1 déplacés dans `resultats/v1/`) ; sans cette ligne le test « désaccord P1/P3 » du script aurait été sauté en silence (`if cat.exists()`). Aucune autre ligne de P1 modifiée.


## 2026-12-12 — Cellule 14 rapatriée, complément seed 43 (hors règle de sélection), tâche 11 (exports P4)

### Rapatriement
`resultats_colab_v2/resultats_v2/` → `resultats/v2/` (seuls `comparaison_finale_complete/`, `complement_seed43/` et `durees_etapes.json` étaient nouveaux ; `recapitulatif.json` identique ; aucun `.pt`/`.parquet`).
3 runs seed 43 → `sorties/runs/v2/` (20 dossiers). SHA-256 identiques entre le dossier Colab et le dépôt : `calibration_lambda/choix.json` `1ba76209…5973`,
`calibration_cls/choix.json` `becad166…8ebdd8`, `variante_retenue.json` `88267357…67a8` (et égaux à `complement_seed43/fichiers_figes.json`).
Empreinte de validation (`validation_protocol.json`, `fingerprint_sha256`) : **20 runs sur 20 = `82563aec…ff3be`** (Colab/Linux).

### Complément seed 43 — moyenne ± écart-type (n = 2 seeds ; source : `comparaison_finale_complete/synthese_moyenne_ecart_type.csv`, après réparation)
| | A | B | C_aux 0,1 | C_aux 1,0 |
|---|---|---|---|---|
| fidélité RF, moyenne des 3 classes rares | 32,36 ± 1,64 % | 28,75 ± 2,56 % | 27,53 ± 1,42 % | 32,07 ± 3,64 % |
| fidélité RF Bot | 0,93 ± 0,61 % | 0,36 ± 0,17 % | 1,29 ± 0,10 % | 0,36 ± 0,37 % |
| diversité, moyenne des 3 classes rares | 0,684 ± 0,032 | 0,698 ± 0,003 | 0,655 ± 0,009 | 0,667 ± 0,044 |
Tableau distance/pénalité par seed : `complement_seed43/tableau.md` (distance C_aux 1,0 : 0,178 / 0,175 contre B 0,107 / 0,109 ; pénalité C_aux 1,0 : 0,087 / 0,104 contre B 0,057 / 0,063).
Lecture : (i) « λ_cls = 0 » tient sur 2 seeds au sens de la règle (C_aux 1,0 rejeté aux deux seeds : distance +58 à +71 % vs B, pénalité +53 à +65 % ; C_aux 0,1 rejeté à la marge en seed 42
mais admissible en seed 43 sur les 3 seuils indicatifs : à la marge, donc non tranché par une seed de plus) ; (ii) l'échec sur Bot tient : la fidélité RF de Bot reste ≤ 1,3 % pour tous les modèles, C_aux compris
(écarts entre modèles de l'ordre de l'écart-type, donc non interprétables) ; (iii) le gain de fidélité moyenne de C_aux 1,0 vs B (+3,3 pts) vient de PortScan (80,7 % contre 71,2 %), pas de Bot,
avec une diversité DoS/PortScan plus faible et un DCR médian DoS ×1,7 (2,57 contre 1,52) ; écart-type de A 1,6 pt, bruit RF ~1,5 pt, 2 seeds : **non définitif**. Aucune nouvelle sélection ; « complément de confirmation, hors règle de sélection ».
Taux de copies exactes : 0 % pour tous.

### Tâche 11 — exports pour P4 (`exports_p4.py`, `verifier_exports_p4.py`, `test_exports_p4.py`)
Modèle : B_recon (`variante_retenue.json`), `latest.pt` seeds 42 et 43 (10 000 mises à jour critique, distance de validation 0,10347 pour la seed 42, égale à `choix_variante.md`).
Fonction de P2 `generate_and_export_ratios` appelée **sans modification** (graines de classe 4242 + indice, effectifs floor(ratio × train + 0,5)). Seule différence, écrite dans `provenance.json` :
`synthetic_postprocessed` = arrondi P1 + réparation P3 (règles imposées) ; `scaled` et `raw` = contrat P2. Sortie : `projet/Livraison_P4_P3/p3-B-recon-c2/seed_{42,43}/ratio_{0p5,1,2}/` (hors Git) + README + `verification_exports.csv`.
Commandes : `python exports_p4.py --sortie ../../Livraison_P4_P3` puis `python verifier_exports_p4.py --livraison ../../Livraison_P4_P3 --p2 ../../CyberVision_P2_Final/05_Livraison_P4/exports`
→ **174 contrôles, 0 échec** (formes (n, 65), 63 variables dans l'ordre + label + label_index, effectifs par classe, label_index, aucun NaN/inf, scaled dans [−1, 1], mêmes étiquettes dans les 3 fichiers,
SHA-256 = provenance, effectifs totaux 3 089 / 6 176 / 12 352 = Safia, effectifs par classe = provenances P2, 0 violation des règles imposées dans `postprocessed`).
Points d'attention : générés sous Windows/CPU (bruit `torch.randn` ≠ Linux à ~1 ULP, voir plus haut) ; la réparation modifie au moins une valeur dans 100 % des lignes (arrondi des entiers inclus), 12,0 % des valeurs, dont 7,7 % de plus de 10 % (seed 42, ratio 1) ;
`export_validation.csv` de P2 ne couvre pas notre livraison, c'est `verification_exports.csv` qui la remplace.
Tests : `cybervision_gan` + `cybervision_plausibility` **212 passed, 2 skipped** ; `cybervision_data` **17 passed**. Code P2 non touché (aucun fichier de `cybervision_gan` modifié) : pas de test de non-régression bit à bit requis.


## 2026-12-12 — Tâche 12 : rapport v2, README, nettoyage des résultats

### Rapport et README
- `RAPPORT_P3_v2.md` (nouveau) : objectif, protocole C2, validation (empreinte, cause Windows/Linux), A réentraîné, contraintes P1,
  λ_plaus, classification auxiliaire (règle écrite avant, résultat négatif sur 2 seeds, risques (a)/(b) comme hypothèses),
  B_recon, C_proj, mesures avant/après réparation, régime réduit, limites, justifications (perte contrastive, AMP), tableau de réponse
  à la fiche du professeur, perspectives, livraison P4. Sources : `resultats/v2/comparaison_finale_complete/` et fichiers de calibration
  et de choix. Figures reprises de `resultats/v2/`.
- `README.md` de P3 réécrit (contenu v2, commandes de reproduction, résultats, limites). README racine et fichiers P1/P2/P4 non touchés.

### Nouveaux fichiers de résultats (pour que chaque chiffre du rapport ait une source dans le dépôt)
- `outils/distances_runs.py` → `resultats/v2/distances_runs/` : distance de validation finale et pénalité des 20 runs, lues dans
  `p3_validation.json` (lecture seule). Nécessaire car la distance de **B_recon seed 43 (0,11433)** et celles du régime réduit
  n'étaient dans aucun fichier de résultats. Constat : sur 2 seeds, B_recon 0,10890 ± 0,00768 contre A 0,10739 ± 0,00457 (en seed 43,
  B_recon est au-dessus de A : 0,11433 contre 0,11062, mais sous le seuil +10 %). Les 20 runs ont l'empreinte `82563aec…`.
- `outils/bruit_rf_plateformes.py` → `resultats/v2/bruit_rf/` : écart Colab/Windows de la fidélité RF (mêmes checkpoints) : −0,36 à
  +1,29 point sur la moyenne des classes rares, 3,58 points max sur une classe. **Correction du journal** (entrée « Comparaison finale
  avec les candidats C_aux ») : hors RF, les écarts ne sont pas exactement 0 mais ≤ 2e-4 (1 flux sur 5 000 sur les taux IAT, ≤ 1e-5
  ailleurs).
- `verifier_exports_p4.py --copie-resultats` : la vérification des exports P4 est relancée (174 contrôles, 0 échec, contenu identique au
  fichier de la livraison) et copiée dans `resultats/v2/exports_p4/verification_exports.csv` (aucun fichier copié depuis la livraison).
- `outils/verifier_chiffres_rapport.py` : extrait chaque nombre du rapport et le cherche dans les fichiers de synthèse (hors gros fichiers
  de détail, où une valeur trouvée par hasard serait probable) ; les valeurs dérivées (écarts relatifs A/P2, rapport de budget, rapports
  ×A et ×B, écart B_recon − B, bruit RF) sont recalculées avec un motif de contexte ; une seule convention (seuil 1,5 point). Résultat :
  `python cybervision_plausibility/outils/verifier_chiffres_rapport.py --git` → **680 nombres contrôlés, aucun sans source** (454 fichier,
  197 entiers < 100 non contrôlés, 14 calculés, 1 convention). Limite : une correspondance à 1-2 chiffres significatifs prouve l'existence
  de la valeur dans un fichier, pas sa provenance exacte.
- Budget v1 / C2 : 100 époques × floor(1 560 917 / 512) = 3 048 batches = 304 800 mises à jour du critique, contre 10 000 (≈ 30 fois).

### Nettoyage
- Retirés du dépôt : `resultats/v2/comparaison_finale_colab/` et `comparaison_finale_seed42/` : toutes leurs valeurs sont identiques
  (écart 0, 920 et 608 lignes) aux lignes correspondantes de `comparaison_finale_complete/` ; les originaux restent dans la copie Colab hors
  dépôt. `comparaison_finale/` (Windows) est gardé, uniquement comme source du bruit RF.
- CSV de `comparaison_finale_complete/`, `distances_runs/`, `bruit_rf/` et `exports_p4/` ajoutés avec `git add -f` (`*.csv` est ignoré à la racine).
- Chemins personnels retirés : `plan_b_reference_A_C2_notre_protocole.json` (chemin des checkpoints de P2 raccourci, valeurs inchangées),
  `modeles_manquants.csv` (nom du run seul) ; le code écrit désormais des chemins relatifs (`reevaluer_reference_p2.py`,
  `comparaison_finale.py`). Le chemin absolu reste dans l'historique Git (commits déjà faits, non réécrits).


## 2026-12-12 — Corrections du rapport avant la PR

- **Incohérence relevée par P3** : la fidélité de B en seed 42 valait 30,26 % (section 5.4) et 30,55 % (section 6.2). Ce ne sont pas
  deux erreurs mais deux définitions : 30,26 % = fidélité RF équilibrée moyenne des 3 classes rares **avant réparation** (sorties brutes,
  forêt Colab ; mesure de la règle de la tâche 5, `complement_seed43/tableau.md`, = `fidelite_rf_avant` de `comparaison_finale_complete`) ;
  30,55 % = même forêt **après réparation** (règle du choix de variante, `choix_variante.md`, = `fidelite_rf_apres`). Les deux viennent de
  Colab ; aucune valeur Windows n'est citée. De même, la diversité du tableau de la tâche 5 (0,6453…) est avant réparation.
- Rapport : une seule définition par tableau, écrite dans la légende (tâche 5 : avant ; seed 43 et B_recon : après ; section 8.2 scindée
  en un tableau « après » et un tableau « avant » ; 8.3 et régime réduit : avant) ; étiquettes ajoutées dans le texte (5.4, 5.5, 5.6, 6.3, 7, 9).
  Section 7 : « non prévu dans le plan : priorité à la comparaison centrale, conformément à la fiche ». Section 8.2 : « dans l'esprit de la
  forêt de P4, non vérifié ».
- Nouveau `outils/verifier_coherence_rapport.py` : pour chaque nombre qui correspond à une seule version d'une mesure (avant/après
  réparation, Colab/Windows ; contexte = ligne + en-tête + légende, ou paragraphe ; la grandeur doit être nommée ; écarts-types ignorés),
  vérifie l'étiquette et l'absence de valeur Windows. Sur le rapport commité en `72307b5` : 32 problèmes (dont 30,26 / 30,55) ; après
  correction : 0. Mesures citées sous deux versions, toutes étiquetées : B, C_aux λ_cls = 0,5 et C_proj, seed 42, fidélité moyenne.
  Première version trop permissive (écarts-types et distances confondus avec des mesures) : corrigée avant usage.
- Mentions des fichiers de travail hors dépôt remplacées par « règles de travail P3 » / « guide d'exécution Colab » (journal, `plan_gpu.md`,
  notebook 04, `creer_zip_colab.py`, `donnees_colab.py`) ; historique Git non réécrit. En-tête « document de planification (historique) »
  ajouté à `plan_gpu.md`. `tests_pytest.txt` et `durees_etapes.json` gardés (preuves).


## 2026-12-13 — Exports P4 du régime réduit (demande de P4)

- `exports_p4.py --regime-reduit` (nouveau) : A et B_recon, fractions 1 / 5 / 10 %, seed 42, `latest.pt` des runs Colab
  (`sorties/runs/v2/{A_c2,B_recon_c2}_frac{0p01,0p05,0p1}_seed42`). Fonction de P2 `generate_and_export_ratios` appelée sans
  modification (seed 4242, ratios 0,5 / 1 / 2), mais avec les étiquettes du **train réduit de la même fraction** (SHA-256 vérifié
  contre `regime_reduit/verification_fractions.json`, sinon arrêt) ; dossiers déplacés vers `<modele>/frac_<x>/seed_42/` pour ne pas
  modifier la config enregistrée dans la provenance. `postprocessed` : réparation P3 pour B_recon (même code que la tâche 11, extrait
  dans `_reparer_et_completer`, comportement inchangé), post-traitement de P2 inchangé pour A. Chemin du checkpoint écrit en relatif.
  Sortie : `Livraison_P4_P3/regime_reduit/` (hors Git), 18 dossiers, 8,8 s (CPU Windows).
- `verifier_exports_p4.py --regime-reduit` (nouveau) → **630 contrôles, 0 échec** (`resultats/v2/exports_p4/verification_exports_regime_reduit.csv`).
  La vérification principale ignore désormais `regime_reduit/` (sinon « un seul dossier attendu ») : relancée, 174 contrôles, 0 échec.
- Effectifs (Bot / PortScan / DoS Slowhttptest, total) : 1 % (train 20 / 20 / 40) → 10/10/20 (40), 20/20/40 (80), 40/40/80 (160) ;
  5 % (50 / 60 / 199) → 25/30/100 (155), 50/60/199 (309), 100/120/398 (618) ; 10 % (99 / 121 / 398) → 50/61/199 (310),
  99/121/398 (618), 198/242/796 (1 236), pour les ratios 0,5 / 1 / 2.
- Test ajouté (`test_exports_p4.py::test_export_regime_reduit_et_verification`) : export + vérification à 1 %, refus d'écraser,
  altération du `postprocessed` de A détectée. `Livraison_P4_P3/README_P4_P3.md` complété (section « Régime réduit »).
- À signaler (non modifié) : les `provenance.json` de la livraison principale `p3-B-recon-c2/` contiennent le chemin absolu local du checkpoint
  (écrit par la fonction de P2) ; hors Git.

### Exports P4 — structure demandée par P4 et chemins relatifs (aucune donnée régénérée)

- Régime réduit renommé (déplacement, pas de régénération) : `Livraison_P4_P3/reduit/{A,B_recon}_frac{0.01,0.05,0.1}/seed_42/ratio_{0p5,1,2}/`
  (même organisation que la livraison principale) ; ancien dossier `regime_reduit/` supprimé. SHA-256 des 72 fichiers (54 parquet +
  18 provenance) identiques avant / après. Les `provenance.json` ne contenaient aucun chemin vers l'arborescence de livraison
  (seulement des chemins relatifs au dépôt : config, données P1, run) : rien à y changer. `exports_p4.py` (`dossier_reduit`),
  `verifier_exports_p4.py`, `test_exports_p4.py` et `README_P4_P3.md` mis à jour.
- Livraison principale `p3-B-recon-c2/` : dans les 6 `provenance.json`, seule la clé `checkpoint` est passée du chemin absolu local à
  `sorties/runs/v2/B_recon_c2_seed{42,43}/checkpoints/latest.pt` (autres clés vérifiées identiques par script ; parquet non touchés).
- Vérifications : `verifier_exports_p4.py --livraison ../../Livraison_P4_P3 --p2 ../../CyberVision_P2_Final/05_Livraison_P4/exports`
  → **174 contrôles, 0 échec** (sans `--p2`, 168 : les 6 contrôles « effectifs identiques à P2 » sautent) ;
  `--livraison ../../Livraison_P4_P3/reduit --regime-reduit` → **630 contrôles, 0 échec**. Les deux CSV de `resultats/v2/exports_p4/`
  sont inchangés.
- Recherche de `D:\`, `D:/`, `5IADATA`, `C:\Users`, `C:/Users` et du nom d'utilisateur dans les 99 fichiers de `Livraison_P4_P3`
  (octets, parquet compris, insensible à la casse) : **0 occurrence**.
- pytest complet : 238 passés, 2 ignorés.
