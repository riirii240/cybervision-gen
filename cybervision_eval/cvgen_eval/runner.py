"""Orchestration de l'évaluation (Personne 4).

    python -m cvgen_eval.runner --config config.yaml [--quick] [--only rf|mlp] [--max-per-class N]

Étapes : 1) données  2) qualité du synthétique  3) entraînements  4) analyse  5) rapport.
Chaque entraînement est sauvegardé au fil de l'eau (results/runs.jsonl) : relancer reprend où on s'est arrêté.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time

import numpy as np
import pandas as pd

from . import data, figures, metrics, models, quality, scenarios

log = logging.getLogger("cveval")


class Evaluation:
    def __init__(self, cfg: dict, quick: bool = False):
        self.cfg, self.quick = cfg, quick
        self.R = cfg["paths"]["results_dir"]
        self.F = os.path.join(self.R, "figures")
        os.makedirs(self.F, exist_ok=True)
        self.runs_path = os.path.join(self.R, "runs.jsonl")
        self.targets = cfg["classes"]["targets"]

    # ------------------------------------------------------------ 1. données
    def step1_data(self):
        cfg = self.cfg
        self.scaler = data.load_scaler(cfg)
        self.feats = list(self.scaler.features_)
        self.schema = data.load_schema(cfg)
        self.tau = data.load_tau(cfg)
        train_full = data.load_real(cfg, "train", self.feats)
        self.train = data.subsample_train(train_full, cfg["train_subsample"]["max_per_class"], cfg["seed"])
        self.val = data.load_real(cfg, "val", self.feats)
        self.test = data.load_real(cfg, "test", self.feats)
        self.labels = sorted(self.train["label"].unique())
        missing = [c for c in self.targets if c not in self.labels]
        assert not missing, f"Classes cibles absentes du train : {missing}"
        self.synth, self.synth_info = data.load_all_synthetic(cfg, cfg["synthetic"]["main_variant"], self.feats, self.scaler)
        self.synth_abl, self.synth_abl_info = {}, {}
        if cfg["synthetic"].get("run_ablation"):
            self.synth_abl, self.synth_abl_info = data.load_all_synthetic(
                cfg, cfg["synthetic"]["ablation_variant"], self.feats, self.scaler)
        info = {"n_features": len(self.feats),
                "train_full": train_full["label"].value_counts().to_dict(),
                "train_used": self.train["label"].value_counts().to_dict(),
                "val": self.val["label"].value_counts().to_dict(),
                "test": self.test["label"].value_counts().to_dict(),
                "synthetic_main": self.synth_info, "synthetic_ablation": self.synth_abl_info}
        with open(os.path.join(self.R, "data_summary.json"), "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2, ensure_ascii=False, default=str)
        del train_full
        return info

    # ------------------------------------------------------------ 2. qualité
    def step2_quality(self):
        fid = models.make_rf(self.cfg, self.cfg["seed"])
        fid.fit(models.features_for("rf", self.train, self.feats, self.scaler), self.train["label"])
        n_ref = self.cfg["quality"]["n_ref_per_class"]
        q = quality.synthetic_quality(self.train, self.synth, self.feats, self.targets, self.scaler,
                                      self.schema, self.tau, n_ref, self.cfg["seed"], fid)
        # Référence : fidélité du même juge sur les VRAIS flux de validation
        for c in self.targets:
            v = self.val[self.val.label == c]
            ok = 100 * float((fid.predict(models.features_for("rf", v, self.feats, self.scaler)) == c).mean())
            q.loc[(q["modèle"] == "réel (train)") & (q["classe"] == c), "fidélité_%"] = ok
        q.insert(0, "variante", "principale")
        if self.synth_abl:
            qa = quality.synthetic_quality(self.train, self.synth_abl, self.feats, self.targets, self.scaler,
                                           self.schema, self.tau, n_ref, self.cfg["seed"], fid)
            qa = qa[qa["modèle"] != "réel (train)"]
            qa.insert(0, "variante", "ablation (non réparé)")
            q = pd.concat([q, qa], ignore_index=True)
        q.to_csv(os.path.join(self.R, "synthetic_quality.csv"), index=False)
        figures.quality_bars(q[q["variante"] == "principale"], os.path.join(self.F, "01_qualite_synthetique.png"))
        self.quality = q
        return q

    # ------------------------------------------------------------ 3. entraînements
    def _done(self) -> set:
        if not os.path.exists(self.runs_path):
            return set()
        with open(self.runs_path, encoding="utf-8") as f:
            return {(r["clf"], r["scenario"], r["seed"], r["variant"]) for r in map(json.loads, f) if r["split"] == "test"}

    def _run_one(self, clf_name, scenario, seed, variant, synth_data):
        if clf_name == "mlp" and scenario == "real_cw":
            return False                      # MLP scikit-learn : pas de poids de classes
        built = scenarios.build(scenario, self.train, self.feats, self.cfg, self.scaler, synth_data, seed)
        if built is None:
            return False
        tr, binfo = built
        Xtr = models.features_for(clf_name, tr, self.feats, self.scaler)
        clf = (models.make_rf(self.cfg, seed, "balanced" if scenario == "real_cw" else None)
               if clf_name == "rf" else models.make_mlp(self.cfg, seed))
        t0 = time.time()
        clf.fit(Xtr, tr["label"].to_numpy())
        fit_s = time.time() - t0
        res = {}
        for split, df in (("val", self.val), ("test", self.test)):
            pred = clf.predict(models.features_for(clf_name, df, self.feats, self.scaler))
            res[split] = metrics.evaluate(df["label"].to_numpy(), pred, self.labels, self.targets)
        with open(self.runs_path, "a", encoding="utf-8") as f:   # val + test écrits ensemble
            for split, m in res.items():
                f.write(json.dumps({"clf": clf_name, "scenario": scenario, "seed": seed, "variant": variant,
                                    "split": split, "n_train": int(len(tr)), "fit_s": fit_s,
                                    "build": binfo, "metrics": m}, default=str) + "\n")
        log.info("%s | %-10s | %-8s | graine %d | %4.0fs | F1 macro val=%.4f | F1 rares val=%.4f",
                 clf_name, variant, scenario, seed, fit_s, res["val"]["macro_f1"], res["val"]["macro_f1_targets"])
        return True

    def step3_train(self, classifiers=("rf", "mlp")):
        done = self._done()
        seeds = self.cfg["classifier_seeds"][:1] if self.quick else self.cfg["classifier_seeds"]
        jobs = [(c, s, sd, "principale", self.synth) for c in classifiers for s in self.cfg["scenarios"] for sd in seeds]
        if self.synth_abl and "rf" in classifiers:          # ablation : RF, scénarios GAN
            jobs += [("rf", s, sd, "ablation", self.synth_abl)
                     for s in self.cfg["scenarios"] if s.startswith("gan_") for sd in seeds]
        n = 0
        for clf, sc, sd, var, sdata in jobs:
            if (clf, sc, sd, var) not in done:
                n += self._run_one(clf, sc, sd, var, sdata)
        log.info("%d entraînements effectués (%d déjà présents)", n, len(done))

    # ------------------------------------------------------------ 4. analyse
    def load_runs(self) -> list[dict]:
        with open(self.runs_path, encoding="utf-8") as f:
            return [json.loads(l) for l in f]

    def step4_analysis(self):
        runs = self.load_runs()
        main = [r for r in runs if r["variant"] == "principale"]
        abl = [r for r in runs if r["variant"] == "ablation"]
        df = metrics.flatten(main, self.targets)
        df.to_csv(os.path.join(self.R, "all_runs.csv"), index=False)
        self.summ = {}
        for split in ("val", "test"):
            mean, std = metrics.summarize(df, split)
            mean.to_csv(os.path.join(self.R, f"summary_{split}_mean.csv"))
            std.to_csv(os.path.join(self.R, f"summary_{split}_std.csv"))
            self.summ[split] = (mean, std)
        mean, std = self.summ["test"]
        figures.bar_metric(mean, std, "macro_f1", "F1 macro — test réel (moyenne ± écart-type)",
                           os.path.join(self.F, "02_f1_macro_test.png"))
        figures.bar_metric(mean, std, "macro_f1_targets", "F1 moyen des classes rares — test réel",
                           os.path.join(self.F, "03_f1_classes_rares_test.png"))
        for clf in dict.fromkeys(mean.index.get_level_values(0)):
            figures.target_recall_precision(mean, self.targets, clf, os.path.join(self.F, f"04_classes_rares_{clf}.png"))
        self.deltas = pd.concat([metrics.paired_delta(df, "test", m) for m in ("macro_f1", "macro_f1_targets")],
                                ignore_index=True)
        self.deltas.to_csv(os.path.join(self.R, "deltas_vs_real_test.csv"), index=False)
        self.df = df
        self.ablation = metrics.flatten(abl, self.targets) if abl else pd.DataFrame()
        self._failures(main)
        return self.deltas

    def _failures(self, main):
        """Analyse des échecs (RF, test) : confusions, erreurs principales, Δ F1 par classe."""
        test = [r for r in main if r["split"] == "test" and r["clf"] == "rf"]
        if not test:
            self.failures = {}
            return

        def avg_cm(sc):
            cms = [np.array(r["metrics"]["confusion"]) for r in test if r["scenario"] == sc]
            return np.mean(cms, axis=0) if cms else None

        scen = [s for s in self.cfg["scenarios"] if avg_cm(s) is not None]
        # meilleur scénario d'augmentation choisi sur la VALIDATION (jamais le test)
        val = self.df[(self.df.split == "val") & (self.df.clf == "rf")].groupby("scenario")["macro_f1_targets"].mean()
        cands = [s for s in scen if s not in ("real", "real_cw")]
        best = max(cands, key=lambda s: val.get(s, -1)) if cands else "real"
        figures.confusion_pair(avg_cm("real"), avg_cm(best), self.labels, "RF — réel seul (test)",
                               f"RF — {figures.NAMES.get(best, best)} (test)", os.path.join(self.F, "05_confusions_rf.png"))
        rows = []
        for sc in scen:
            cm = avg_cm(sc)
            for c in self.targets:
                i = self.labels.index(c)
                row = cm[i].copy(); row[i] = 0
                col = cm[:, i].copy(); col[i] = 0
                j, k = int(np.argmax(row)), int(np.argmax(col))
                rows.append({"scénario": sc, "classe": c,
                             "manqués_total": float(cm[i].sum() - cm[i, i]),
                             "manqués_vers": self.labels[j], "n_manqués_vers": float(row[j]),
                             "fausses_alertes_total": float(cm[:, i].sum() - cm[i, i]),
                             "fausses_alertes_depuis": self.labels[k], "n_fausses_alertes_depuis": float(col[k])})
        conf = pd.DataFrame(rows)
        conf.to_csv(os.path.join(self.R, "failures_confusions.csv"), index=False)
        f1 = {sc: np.mean([[r["metrics"]["per_class"][c]["f1"] for c in self.labels]
                           for r in test if r["scenario"] == sc], axis=0) for sc in scen}
        delta = pd.DataFrame({sc: f1[sc] - f1["real"] for sc in scen if sc != "real"}, index=self.labels)
        delta.to_csv(os.path.join(self.R, "delta_f1_per_class_rf_test.csv"))
        figures.delta_per_class(delta, os.path.join(self.F, "06_delta_f1_par_classe_rf.png"),
                                "Variation du F1 par classe vs réel seul (RF, test)")
        self.failures = {"best_by_val": best, "confusions": conf, "delta": delta}

    # ------------------------------------------------------------ 5. rapport
    def step5_report(self):
        try:
            from .report import write_report
        except ImportError:
            log.warning("report.py pas encore créé : rapport ignoré")
            return None
        return write_report(self)

    def run_all(self, classifiers=("rf", "mlp")):
        for name, fn in (("1 données", self.step1_data), ("2 qualité", self.step2_quality),
                         ("3 entraînements", lambda: self.step3_train(classifiers)),
                         ("4 analyse", self.step4_analysis), ("5 rapport", self.step5_report)):
            t0 = time.time()
            log.info("== %s", name)
            fn()
            log.info("   ok (%.0fs)", time.time() - t0)
        return self


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--quick", action="store_true", help="1 seule graine (test rapide)")
    ap.add_argument("--only", choices=["rf", "mlp"], help="un seul classifieur")
    ap.add_argument("--max-per-class", type=int, help="remplace le plafond du train (essai rapide)")
    ap.add_argument("--results", help="autre dossier de résultats (essai)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = data.load_config(a.config)
    if a.max_per_class:
        cfg["train_subsample"]["max_per_class"] = a.max_per_class
    if a.results:
        cfg["paths"]["results_dir"] = os.path.abspath(a.results)
    Evaluation(cfg, quick=a.quick).run_all((a.only,) if a.only else ("rf", "mlp"))


if __name__ == "__main__":
    main()