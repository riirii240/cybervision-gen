# Bilan scientifique final P2

## Périmètre et évolution

Avant les remarques du professeur, P2 disposait d'un WGAN-GP conditionnel fonctionnel
et d'un run historique Colab, mais la traçabilité des budgets, seeds, reprises, temps,
mémoire et protocoles était insuffisante. Le travail final conserve le GAN A et ses
hyperparamètres de référence tout en ajoutant instrumentation, validation déterministe,
checkpoints reprenables, runners contrôlés, comparaison de configurations et exports
traçables.

Le modèle reste un MLP tabulaire : le générateur concatène un bruit 128D et un
embedding de classe 32D pour produire 63 variables avec `tanh`; le critique concatène
les 63 variables au même type d'embedding et produit un score réel. La perte critique
est `mean(C(fake)) - mean(C(real)) + 10 × GP`; G minimise `-mean(C(fake))`, avec cinq
updates C par update G. La grille 8×8 est uniquement une visualisation ; son padding
n'entre ni dans les pertes ni dans les exports.

## Calibration

Les trois configurations utilisent seed 42, batch 512, latent 128, embedding 32,
Adam `(0.0, 0.9)`, sampling équilibré et un budget identique de 10 000 C / 2 000 G.

| ID | Facteur modifié | Paramètres G+C | Distance finale | Temps | Pic CUDA alloué |
|---|---|---:|---:|---:|---:|
| C0 | référence | 914 432 | 0.1138250679 | 87.487 s | 49.324 MiB |
| C1 | LR 5e-5 | 914 432 | 0.1467321925 | 86.813 s | 49.324 MiB |
| C2 | capacité réduite | 260 992 | 0.1047741771 | 88.399 s | 31.324 MiB |

C2 est retenue sur le critère fixé avant export : distance à la frontière finale.
Elle améliore C0 de 7.95 % et C1 de 28.59 %, avec moins de paramètres et de mémoire
allouée. La seed 43 donne `0.1137582660`; la moyenne des deux seeds vaut
`0.1092662215`, écart-type échantillonnal `0.0063527102`.

## Génération et exports

Les checkpoints `latest.pt` à 10 000 C sont utilisés pour les seeds 42 et 43. Pour
Bot, PortScan et DoS Slowhttptest, les ratios 0.5/1/2 produisent respectivement
3 089, 6 176 et 12 352 lignes par seed. Les versions normalisée, inverse brute et
post-traitée donnent 18 Parquet et six provenances. Le notebook valide ordre des 63
variables, labels, effectifs, finitude, absence de valeurs manquantes et SHA-256 des
checkpoints.

## Reprise GPU historique

Le checkpoint Colab authentifié à 50 C / 10 G est repris sur Kaggle jusqu'à 300 C /
60 G. RNG CPU/CUDA et protocole de validation sont conservés. Le run est `completed`
en 4.154938305 s de reprise, avec 36 968.06 exemples/s et 55 396 352 / 62 914 560
octets de pics CUDA alloué/réservé. La distance finale reprise est `0.1962677017`,
contre `0.1923010424` en continu, soit 2.0627 % d'écart. La compatibilité fonctionnelle
est validée, pas l'identité bit à bit.

## Limites et passation

La distance de moments n'établit ni plausibilité, ni diversité, ni absence de
mémorisation, ni utilité aval. Deux seeds ne suffisent pas à estimer finement la
variance. AMP, CNN, CTGAN, classification auxiliaire, calibration de plausibilité et
perte contrastive sont reportés, pas déclarés réalisés.

P3 doit analyser violations, réparation, diversité et fidélité sans modifier la
référence P2. P4 doit comparer réel seul, pondération, SMOTE et GAN sur les trois
ratios, garder les seeds séparées et n'ouvrir le test réel qu'après gel du protocole.
