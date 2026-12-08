"""Génère results/RESULTS.md : tableaux comparatifs, qualité, ablation, échecs, synthèse, limites.

Règle FIXÉE AVANT les résultats : « gain net » seulement si le gain est positif pour toutes
les graines ET supérieur à 2 écarts-types ; sinon « pas de différence nette ».
"""
from __future__ import annotations

import os

import pandas as pd

from .figures import NAMES

KEYS = [("macro_f1", "F1 macro"), ("macro_f1_attacks", "F1 attaques"), ("macro_f1_targets", "F1 rares"),
        ("balanced_accuracy", "Exactitude équilibrée"), ("benign_false_alarm_rate", "Fausses alertes BENIGN")]


def _table(mean, std, clf, cols):
    rows = []
    for sc in mean.loc[clf].index:
        r = {"Scénario": NAMES.get(sc, sc)}
        for k, lab in cols:
            r[lab] = f"{mean.loc[(clf, sc), k]:.4f} ± {std.loc[(clf, sc), k]:.4f}"
        rows.append(r)
    return pd.DataFrame(rows).to_markdown(index=False)


def _verdict(r) -> str:
    if r["n_seeds"] > 1 and r["wins"] == r["n_seeds"] and r["delta_mean"] > 2 * r["delta_std"]:
        return "gain net"
    if r["n_seeds"] > 1 and r["wins"] == 0 and -r["delta_mean"] > 2 * r["delta_std"]:
        return "perte nette"
    return "pas de différence nette"


def write_report(ev) -> str:
    cfg, T = ev.cfg, ev.targets
    mean, std = ev.summ["test"]
    vmean, vstd = ev.summ["val"]
    clfs = list(dict.fromkeys(mean.index.get_level_values(0)))
    d = ev.deltas.copy()
    if not d.empty:
        d["verdict"] = d.apply(_verdict, axis=1)
    seeds = cfg["classifier_seeds"][:1] if ev.quick else cfg["classifier_seeds"]
    md = ["# CyberVision Gen — Évaluation (Personne 4)", "",
          "_Généré automatiquement par `cvgen_eval`. Test = flux réels jamais utilisés pour entraîner ni pour choisir._", "",
          "## 1. Protocole", "",
          f"- Partitions figées de la Personne 1 ; {len(ev.feats)} variables ; {len(ev.labels)} classes.",
          f"- Train réel plafonné à {cfg['train_subsample']['max_per_class']} flux par classe "
          f"(mêmes lignes pour tous les scénarios) ; {len(ev.train)} flux utilisés.",
          f"- Classes rares : {', '.join(T)} ; **{cfg['augmentation']['n_per_target']} exemples ajoutés par classe** "
          "pour SMOTE et pour chaque GAN.",
          f"- Synthétique principal : `{cfg['synthetic']['main_variant']}` ; ablation : `{cfg['synthetic']['ablation_variant']}`.",
          f"- Random Forest ({cfg['models']['rf']['n_estimators']} arbres, unités réelles) et "
          f"MLP {tuple(cfg['models']['mlp']['hidden_layer_sizes'])} (espace normalisé P1), hyperparamètres fixes.",
          f"- Graines : {seeds} → moyenne ± écart-type.",
          "- `Réel + poids` : RF avec poids de classes équilibrés, sans données ajoutées.", "",
          "## 2. Résultats principaux (test réel)", ""]
    for clf in clfs:
        md += [f"### {clf.upper()}", "", _table(mean, std, clf, KEYS), ""]
    md += ["![F1 macro](figures/02_f1_macro_test.png)", "", "![F1 rares](figures/03_f1_classes_rares_test.png)", "",
           "## 3. Classes rares (test réel)", ""]
    for clf in clfs:
        cols = []
        for c in T:
            cols += [(f"{c}|recall", f"{c} rappel"), (f"{c}|precision", f"{c} précision")]
        md += [f"### {clf.upper()}", "", _table(mean, std, clf, cols), "",
               f"![classes rares](figures/04_classes_rares_{clf}.png)", ""]
    md += ["## 4. Différences avec le réel seul (appariées par graine, test)", "",
           "Règle fixée avant les résultats : **gain net** = positif pour toutes les graines et > 2 écarts-types.", ""]
    if not d.empty:
        dd = d.copy()
        dd["scenario"] = dd["scenario"].map(lambda s: NAMES.get(s, s))
        dd["metric"] = dd["metric"].map({"macro_f1": "F1 macro", "macro_f1_targets": "F1 rares"})
        md += [dd[["clf", "scenario", "metric", "delta_mean", "delta_std", "wins", "n_seeds", "verdict"]]
               .round(4).to_markdown(index=False), ""]
    md += ["## 5. Validation (sert aux choix, pas au bilan)", ""]
    for clf in clfs:
        md += [f"### {clf.upper()}", "", _table(vmean, vstd, clf, KEYS[:3]), ""]
    md += ["## 6. Qualité des données synthétiques", "",
           "Référence : train réel (violations) et validation réelle (fidélité du même juge). "
           "Violations = lignes violant ≥ 1 contrainte fiable du schéma P1.", "",
           ev.quality.round(3).to_markdown(index=False), "", "![qualité](figures/01_qualite_synthetique.png)", ""]
    if not ev.ablation.empty:
        a = ev.ablation[ev.ablation.split == "test"].groupby("scenario")[["macro_f1", "macro_f1_targets"]].agg(["mean", "std"])
        md += ["## 7. Ablation : synthétique non réparé (RF, test)", "",
               "Même protocole avec la sortie brute du GAN ; à comparer aux lignes `Réel + GAN` du RF (section 2).", "",
               a.round(4).to_markdown(), ""]
    if ev.failures:
        conf = ev.failures["confusions"].copy()
        conf["scénario"] = conf["scénario"].map(lambda s: NAMES.get(s, s))
        md += ["## 8. Analyse des échecs (RF, test)", "",
               f"Scénario d'augmentation choisi sur la **validation** : {NAMES.get(ev.failures['best_by_val'])}.", "",
               "![confusions](figures/05_confusions_rf.png)", "", "### Erreurs principales par classe rare", "",
               conf.round(1).to_markdown(index=False), "", "### Variation du F1 par classe", "",
               ev.failures["delta"].round(4).to_markdown(), "", "![delta](figures/06_delta_f1_par_classe_rf.png)", ""]
    md += ["## 9. Synthèse", ""] + _synthesis(ev, d) + ["", "## 10. Limites", "",
           "- GAN entraînés sur le train **complet** : pas d'évaluation valide en régime réduit sans les réentraîner.",
           "- Un seul entraînement par GAN : la variabilité mesurée vient des classifieurs, pas des générateurs.",
           "- « Réparé » ≠ entièrement conforme : la réparation P3 ne couvre pas 2 contraintes de durée jugées fiables par P1.",
           "- Seuils de quasi-copie quasi nuls pour DoS slowloris et DoS Slowhttptest : seules les copies exactes y sont détectées.",
           "- Une seule capture (CIC-IDS2017, 5 jours simulés) : pas de validation sur un autre réseau.",
           "- Effectifs de test faibles pour les classes rares ("
           + ", ".join(f"{c} : {int(ev.test.label.eq(c).sum())}" for c in T) + ") : prudence sur les petits écarts.",
           "- Grosses classes plafonnées dans le train (mémoire), identiquement pour tous les scénarios."]
    path = os.path.join(ev.R, "RESULTS.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    return path


def _synthesis(ev, d: pd.DataFrame) -> list[str]:
    mean, _ = ev.summ["test"]
    out = []
    for clf in dict.fromkeys(mean.index.get_level_values(0)):
        m = mean.loc[clf]
        best = m["macro_f1_targets"].idxmax()
        out.append(f"- **{clf.upper()}** : F1 macro réel seul = {m.loc['real', 'macro_f1']:.4f} ; meilleur F1 rares : "
                   f"{NAMES.get(best)} ({m.loc[best, 'macro_f1_targets']:.4f} contre {m.loc['real', 'macro_f1_targets']:.4f}).")
        if not d.empty:
            for _, r in d[(d.clf == clf) & (d.metric == "macro_f1_targets")].iterrows():
                out.append(f"  - {NAMES.get(r['scenario'])} : Δ F1 rares = {r['delta_mean']:+.4f} ± {r['delta_std']:.4f} → **{r['verdict']}**.")
    if not d.empty:
        g = d[(d.metric == "macro_f1_targets") & d.scenario.str.startswith("gan_")]
        s = d[(d.metric == "macro_f1_targets") & (d.scenario == "smote")]
        for clf in g.clf.unique():
            bg = g[g.clf == clf].sort_values("delta_mean").iloc[-1]
            ss = s[s.clf == clf]
            if len(ss):
                comp = "au-dessus" if bg.delta_mean > ss.delta_mean.iloc[0] else "en dessous"
                out.append(f"- {clf.upper()} : le meilleur GAN ({NAMES.get(bg.scenario)}) est {comp} de SMOTE "
                           f"({bg.delta_mean:+.4f} contre {ss.delta_mean.iloc[0]:+.4f}).")
    out.append("- Phrases générées à partir des chiffres : à relire et compléter avec l'analyse des échecs.")
    return out