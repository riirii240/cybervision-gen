"""Évaluation v2 (Personne 4) : ratios synthétique/réel et graines de GAN séparées.

    python -m cvgen_eval.runner_v2 --config config_v2.yaml            # tout
    python -m cvgen_eval.runner_v2 --config config_v2.yaml --quick    # essai rapide
    python -m cvgen_eval.runner_v2 --config config_v2.yaml --analyse  # analyse seule

Scénarios (mêmes lignes réelles pour tous) :
  real              réel seul
  real_cw           réel + poids de classes équilibrés (RF)
  smote_r{ratio}    réel + SMOTE, ratio x effectif réel de chaque classe rare
  {GAN}_s{seed}_r{ratio}   réel + fichier du GAN (déjà dimensionné : ratio x effectif réel)

Chaque entraînement est écrit au fil de l'eau dans results_v2/runs.jsonl : relancer reprend où on s'est arrêté.
Le test réel n'est jamais utilisé pour choisir quoi que ce soit.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import average_precision_score

from . import data, metrics, models

log = logging.getLogger("cveval")


def ratio_dir(r: float) -> str:
    return "ratio_" + f"{float(r):g}".replace(".", "p")


# ------------------------------------------------------------------ données
class Donnees:
    def __init__(self, cfg, max_per_class=None, fraction=None):
        self.cfg, self.fraction = cfg, fraction
        self.scaler = data.load_scaler(cfg)
        self.feats = list(self.scaler.features_)
        cap = max_per_class or cfg["train_subsample"]["max_per_class"]
        full = data.load_real(cfg, "train", self.feats)
        if fraction:  # régime réduit : mêmes lignes que celles du GAN (listes figées par P1)
            ids_path = os.path.join(cfg["paths"]["real_dir"], "splits", "reduced", f"train_frac{fraction}_ids.csv.gz")
            ids = set(pd.read_csv(ids_path)["row_uid"])
            uid = pd.read_parquet(os.path.join(cfg["paths"]["real_dir"], "train_raw.parquet"), columns=["row_uid"])["row_uid"]
            full = full[uid.isin(ids).to_numpy()].reset_index(drop=True)
            log.info("Régime réduit %s : %d lignes de train", fraction, len(full))
        self.real_counts = full["label"].value_counts().to_dict()
        self.train = data.subsample_train(full, cap, cfg["seed"])
        self.val = data.load_real(cfg, "val", self.feats)
        self.test = data.load_real(cfg, "test", self.feats)
        self.labels = sorted(self.train["label"].unique())
        self.targets = cfg["classes"]["targets"]
        with open(os.path.join(cfg["paths"]["artifacts_dir"], "label_encoding.json"), encoding="utf-8") as f:
            self.label_map = json.load(f)
        del full

    def gan_file(self, model, seed, ratio, variant):
        if self.fraction:  # dossiers des générations en régime réduit (absents = GAN ignoré)
            pattern = self.cfg.get("gan_models_reduit", {}).get(model)
            if not pattern:
                return "__absent__"
            folder = pattern.format(frac=self.fraction)
        else:
            folder = self.cfg["gan_models"][model]
        return os.path.join(self.cfg["paths"]["synthetic_dir"], folder, f"seed_{seed}", ratio_dir(ratio), variant)

    def load_gan(self, model, seed, ratio, variant):
        p = self.gan_file(model, seed, ratio, variant)
        if not os.path.exists(p):
            return None
        synth, info = data.load_synthetic(p, self.feats, self.scaler, self.label_map)
        synth = synth[synth["label"].isin(self.targets)]      # on n'ajoute QUE des classes rares
        return synth, info


# ------------------------------------------------------------------ scénarios
def add_smote(train, feats, targets, ratio, scaler, k, seed):
    """SMOTE dans l'espace normalisé ; ajoute ratio x effectif réel pour chaque classe rare."""
    Xs = scaler.transform(train[feats]).to_numpy()
    y = train["label"].to_numpy()
    counts = pd.Series(y).value_counts()
    strategy = {c: int(counts[c] + np.floor(ratio * counts[c] + 0.5)) for c in targets}
    k_eff = max(1, min(k, min(counts[c] for c in targets) - 1))
    Xr, yr = SMOTE(sampling_strategy=strategy, k_neighbors=k_eff, random_state=seed).fit_resample(Xs, y)
    new = slice(len(Xs), len(Xr))
    synth = scaler.inverse_transform(pd.DataFrame(Xr[new], columns=feats))
    synth["label"] = yr[new]
    return pd.concat([train, synth], ignore_index=True)


def jobs(cfg, D, quick=False, only=None):
    """Liste des entraînements : (clf, scénario, graine_gan, ratio, graine_clf, variante)."""
    clfs = [only] if only else ["rf", "mlp"]
    seeds = cfg["classifier_seeds"][:1] if quick else cfg["classifier_seeds"]
    ratios = [1] if quick else cfg["ratios"]
    gseeds = cfg["gan_seeds"][:1] if quick else cfg["gan_seeds"]
    out = []
    for clf in clfs:
        for s in seeds:
            out.append((clf, "real", None, None, s, "principale"))
            if clf == "rf":
                out.append((clf, "real_cw", None, None, s, "principale"))
            for r in ratios:
                out.append((clf, f"smote_r{r:g}", None, r, s, "principale"))
            for m in cfg["gan_models"]:
                for g in gseeds:
                    for r in ratios:
                        if os.path.exists(D.gan_file(m, g, r, cfg["variant"])):
                            out.append((clf, f"{m}_s{g}_r{r:g}", g, r, s, "principale"))
                        if (cfg.get("run_ablation") and clf == "rf" and not quick
                                and os.path.exists(D.gan_file(m, g, r, cfg["ablation_variant"]))):
                            out.append((clf, f"{m}_s{g}_r{r:g}", g, r, s, "brut"))
    return out


# ------------------------------------------------------------------ un entraînement
def run_one(cfg, D, clf_name, scenario, gseed, ratio, seed, variant, path):
    train = D.train
    info = {"added": 0}
    if scenario.startswith("smote"):
        train = add_smote(D.train, D.feats, D.targets, ratio, D.scaler, cfg["smote_k"], seed)
        info["added"] = int(len(train) - len(D.train))
    elif scenario not in ("real", "real_cw"):
        model = scenario.split("_s")[0]
        file = cfg["variant"] if variant == "principale" else cfg["ablation_variant"]
        synth, sinfo = D.load_gan(model, gseed, ratio, file)
        train = pd.concat([D.train, synth], ignore_index=True)
        info = {"added": int(len(synth)), "per_class": synth["label"].value_counts().to_dict(),
                "space": sinfo["space"], "nonfinite_dropped": sinfo["n_nonfinite_rows"]}
    X = models.features_for(clf_name, train, D.feats, D.scaler)
    clf = (models.make_rf(cfg, seed, "balanced" if scenario == "real_cw" else None)
           if clf_name == "rf" else models.make_mlp(cfg, seed))
    # Étiquettes encodées en entiers (ordre alphabétique de D.labels) : certaines versions de
    # scikit-learn plantent avec des étiquettes texte + early_stopping (MLP). Résultats identiques.
    idx = {c: i for i, c in enumerate(D.labels)}
    t0 = time.time()
    clf.fit(X, train["label"].map(idx).to_numpy())
    fit_s = time.time() - t0
    classes = [D.labels[int(i)] for i in clf.classes_]
    lines = []
    for split, df in (("val", D.val), ("test", D.test)):
        Xe = models.features_for(clf_name, df, D.feats, D.scaler)
        proba = clf.predict_proba(Xe)
        pred = np.asarray(classes)[proba.argmax(axis=1)]
        m = metrics.evaluate(df["label"].to_numpy(), pred, D.labels, D.targets)
        y = df["label"].to_numpy()
        m["pr_auc"] = {c: float(average_precision_score(y == c, proba[:, classes.index(c)]))
                       for c in D.targets if c in classes and (y == c).any()}
        m["pr_auc_targets"] = float(np.mean(list(m["pr_auc"].values())))
        lines.append({"clf": clf_name, "scenario": scenario, "gan_seed": gseed, "ratio": ratio,
                      "seed": seed, "variant": variant, "split": split, "n_train": int(len(train)),
                      "fit_s": fit_s, "build": info, "metrics": m})
    with open(path, "a", encoding="utf-8") as f:
        for l in lines:
            f.write(json.dumps(l, default=str) + "\n")
    v = lines[0]["metrics"]
    log.info("%-3s | %-5s | %-18s | clf %d | %5.0fs | val : F1 rares %.4f  PR-AUC rares %.4f",
             clf_name, variant, scenario, seed, fit_s, v["macro_f1_targets"], v["pr_auc_targets"])


# ------------------------------------------------------------------ analyse
def flatten(runs, targets):
    rows = []
    for r in runs:
        m = r["metrics"]
        row = {k: r[k] for k in ("clf", "scenario", "gan_seed", "ratio", "seed", "variant", "split")}
        row["famille"] = ("réel" if r["scenario"] == "real" else "réel+poids" if r["scenario"] == "real_cw" else
                          "smote" if r["scenario"].startswith("smote") else r["scenario"].split("_s")[0])
        for k in ("macro_f1", "macro_f1_targets", "benign_false_alarm_rate", "pr_auc_targets"):
            row[k] = m.get(k)
        for c in targets:
            pc = m["per_class"].get(c, {})
            for k in ("precision", "recall", "f1"):
                row[f"{c}|{k}"] = pc.get(k)
            row[f"{c}|pr_auc"] = m.get("pr_auc", {}).get(c)
        rows.append(row)
    return pd.DataFrame(rows)


def analyse(cfg):
    R = cfg["paths"]["results_dir"]
    with open(os.path.join(R, "runs.jsonl"), encoding="utf-8") as f:
        runs = [json.loads(l) for l in f]
    targets = cfg["classes"]["targets"]
    df = flatten(runs, targets)
    df.to_csv(os.path.join(R, "all_runs_v2.csv"), index=False)
    main = df[df["variant"] == "principale"]
    k = cfg["verdict_k_std"]
    out = {}
    for split in ("val", "test"):
        d = main[main["split"] == split]
        cols = ["macro_f1", "macro_f1_targets", "pr_auc_targets", "benign_false_alarm_rate"] + \
               [f"{c}|{m}" for c in targets for m in ("precision", "recall", "f1", "pr_auc")]
        g = d.groupby(["clf", "famille", "ratio"], dropna=False)[cols]
        summ = g.mean().round(4).join(g.std().round(4), rsuffix="_std").join(g.size().rename("n_runs"))
        summ.to_csv(os.path.join(R, f"summary_{split}_v2.csv"))
        out[split] = summ
    # Différences appariées avec le réel seul (même graine de classifieur) + verdict
    t = main[main["split"] == "test"]
    rows = []
    for clf, g in t.groupby("clf"):
        base = g[g["scenario"] == "real"].set_index("seed")
        for (fam, ratio), h in g[~g["scenario"].isin(["real"])].groupby(["famille", "ratio"], dropna=False):
            for metric in ("macro_f1_targets", "pr_auc_targets", "macro_f1"):
                d = h[metric].to_numpy() - base.loc[h["seed"], metric].to_numpy()
                # Décomposition : variance entre graines de GAN vs entre graines de classifieur
                by_gan = h.assign(d=d).groupby("gan_seed", dropna=False)["d"]
                sd_gan = float(by_gan.mean().std(ddof=1)) if by_gan.ngroups > 1 else float("nan")
                sd_clf = float(by_gan.std(ddof=1).mean()) if len(d) > by_gan.ngroups else float("nan")
                sd = float(np.std(d, ddof=1)) if len(d) > 1 else 0.0
                rows.append({"clf": clf, "famille": fam, "ratio": ratio, "metric": metric,
                             "delta_moyen": round(float(d.mean()), 4), "ecart_type": round(sd, 4),
                             "sd_entre_graines_gan": round(sd_gan, 4), "sd_entre_graines_clf": round(sd_clf, 4),
                             "n_paires": int(len(d)), "paires_positives": int((d > 0).sum()),
                             "gain_net": bool(len(d) > 1 and (d > 0).all() and d.mean() > k * sd)})
    deltas = pd.DataFrame(rows)
    deltas.to_csv(os.path.join(R, "deltas_vs_real_test_v2.csv"), index=False)
    # Sélection sur la VALIDATION uniquement : meilleur ratio par (clf, famille)
    v = out["val"].reset_index()
    best = v.loc[v.groupby(["clf", "famille"])["macro_f1_targets"].idxmax(), ["clf", "famille", "ratio", "macro_f1_targets"]]
    best.to_csv(os.path.join(R, "meilleur_ratio_par_validation.csv"), index=False)
    print("\n=== Test : F1 moyen des classes rares (moyenne ± écart-type) ===")
    s = out["test"].reset_index()
    for _, r in s.iterrows():
        print(f"{r['clf']:4s} {str(r['famille']):10s} ratio={str(r['ratio']):4s} "
              f"F1 rares={r['macro_f1_targets']:.3f} ± {r['macro_f1_targets_std']:.3f}  "
              f"PR-AUC={r['pr_auc_targets']:.3f}  fausses alertes={r['benign_false_alarm_rate']:.4f}  (n={r['n_runs']})")
    print("\n=== Gains nets (test, F1 rares) ===")
    print(deltas[(deltas.metric == "macro_f1_targets")][["clf", "famille", "ratio", "delta_moyen", "ecart_type",
                                                          "sd_entre_graines_gan", "sd_entre_graines_clf",
                                                          "paires_positives", "n_paires", "gain_net"]].to_string(index=False))
    print("\n=== Meilleur ratio choisi sur la validation ===")
    print(best.to_string(index=False))
    return out, deltas


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_v2.yaml")
    ap.add_argument("--quick", action="store_true", help="essai : 1 graine, ratio 1, petit train")
    ap.add_argument("--only", choices=["rf", "mlp"])
    ap.add_argument("--analyse", action="store_true", help="analyse seule (sans entraîner)")
    ap.add_argument("--fraction", choices=["0.01", "0.05", "0.1"], help="régime réduit (listes de P1)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = data.load_config(a.config)
    if a.quick:
        cfg["paths"]["results_dir"] = cfg["paths"]["results_dir"] + "_essai"
    if a.fraction:
        cfg["paths"]["results_dir"] = cfg["paths"]["results_dir"] + "_frac" + a.fraction
    os.makedirs(cfg["paths"]["results_dir"], exist_ok=True)
    path = os.path.join(cfg["paths"]["results_dir"], "runs.jsonl")
    if not a.analyse:
        D = Donnees(cfg, 20000 if a.quick else None, a.fraction)
        todo = jobs(cfg, D, a.quick, a.only)
        done = set()
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                done = {(r["clf"], r["scenario"], r["seed"], r["variant"]) for r in map(json.loads, f)
                        if r["split"] == "test"}
        todo = [j for j in todo if (j[0], j[1], j[4], j[5]) not in done]
        models_found = sorted({j[1].split("_s")[0] for j in todo if j[2] is not None})
        log.info("%d entraînements à faire (%d déjà faits) ; GAN trouvés : %s", len(todo), len(done), models_found)
        for i, (clf, sc, g, r, s, var) in enumerate(todo, 1):
            log.info("[%d/%d]", i, len(todo))
            run_one(cfg, D, clf, sc, g, r, s, var, path)
    analyse(cfg)


if __name__ == "__main__":
    main()
