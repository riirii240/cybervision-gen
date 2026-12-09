# Contraintes harmonisées P1 ↔ P3

Règle commune : **gardée** si ≤ 1 % de violations au total ET dans chaque classe cible (Bot, PortScan, DoS Slowhttptest) ; **à surveiller** si ≤ 1 % au total mais > 1 % dans une cible ; **écartée** si > 1 % au total. Seules les règles gardées sont imposées (modèle B) et réparées (P3).

| Décision | Nombre |
|:--|--:|
| gardee | 144 |
| a surveiller | 2 |
| ecartee | 1 |

## Règles non gardées

| Règle | Décision | Global | Max classes cibles | Réparée P3 |
|:--|:--|--:|--:|:--:|
| `rel:flow_iat_max<=flow_duration` | a surveiller | 0.31 % | 8.38 % | non |
| `rel:fwd_iat_total<=flow_duration` | ecartee | 2.48 % | 14.44 % | non |
| `rel:bwd_iat_total<=flow_duration` | a surveiller | 0.99 % | 8.65 % | non |

## Cohérence
- Désaccords avec P1 : aucun
- Désaccords avec P3 : aucun
- Relations gardées non réparées par P3 : aucune

## Anomalies temporelles (IAT > durée du flux)

| Relation | Violations | Taux | Excès médian (µs) | Part ≤ 1 ms |
|:--|--:|--:|--:|--:|
| `flow_iat_max<=flow_duration` | 4783 | 0.31 % | 105374 | 0.0 % |
| `fwd_iat_total<=flow_duration` | 38789 | 2.49 % | 269439 | 0.0 % |
| `bwd_iat_total<=flow_duration` | 15438 | 0.99 % | 236024 | 0.0 % |
