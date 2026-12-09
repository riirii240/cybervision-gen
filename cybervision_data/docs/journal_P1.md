# Journal P1 — Vérifications demandées par le professeur

Branche `p1/ameliorations`, fusionnée dans `main` (PR #5, 9 décembre 2026). Tous les essais sont notés, y compris ceux qui ont échoué.

| # | Essai | Résultat | Décision |
|--:|:--|:--|:--|
| 1 | Audit des doublons sur toutes les colonnes numériques | 0 doublon, mais le test n'est **pas valide** : `row_uid` et `row_in_file` étaient inclus (65 colonnes) | Exclure les colonnes d'identifiant, refaire le test |
| 2 | Ordre temporel vérifié par **fichier** source | 6 fichiers sur 8 en « chevauchement » | Faux problème : le split est fait par (jour, classe) dans `split.py` |
| 3 | Ordre temporel vérifié par **(jour, classe)** | 16/17 en ordre strict ; Sql Injection (21 flux, horodatage à la minute) impossible à couper strictement | Accepté et documenté |
| 4 | Doublons sur les 63 variables | 0 interne, 0 entre splits | Pas de fuite par doublon |
| 5 | Scaler réajusté sur le train seul / sur train+val+test | écart 0,0 / écart 0,30 (10 variables) | Ajusté sur le train uniquement : prouvé |
| 6 | Harmonisation des contraintes avec la règle de P3 | 144 / 2 / 1 ; 0 désaccord | `contraintes_harmonisees.json` = référence |
| 7 | Analyse IAT > durée | excès médian de 0,1 à 0,27 s, aucun ≤ 1 ms | Ni corrigé ni imposé, mesuré |
| 8 | Régime réduit, 1re exécution | « SHA absent du manifest » (le script lisait la mauvaise clé) | Clé corrigée (`files_sha256`) → SHA OK |
| 9 | Export du régime réduit | le dossier `reduced/` n'était pas ignoré par Git | Ajouté au `.gitignore` (licence CIC) |

## Points transmis à l'équipe
- P2 : le padding est la cellule (7,7), qui doit être exclue des pertes.
- P3 : `artifacts/contraintes_harmonisees.json` est le fichier commun.
- P4 : DoS Slowhttptest n'a que 161 flux en val (1 091 en test), donc la sélection sur val est bruitée pour cette classe.
