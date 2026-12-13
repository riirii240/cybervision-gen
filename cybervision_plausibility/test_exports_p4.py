"""Tâche 11 : export P4 (contrat P2) — test sur le vrai run B_recon seed 42 si disponible (sinon sauté)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chemins  # noqa: E402

RUN = chemins.RUNS_V2 / "B_recon_c2_seed42" / "checkpoints" / "latest.pt"
pytestmark = pytest.mark.skipif(not RUN.exists(), reason="run B_recon seed 42 absent (données privées)")


def test_export_et_verification(tmp_path):
    import exports_p4 as ep
    import verifier_exports_p4 as vp
    ep.exporter(tmp_path, chemins.RUNS_V2, seeds=(42,), ratios=(0.5,))
    res = vp.verifier_partiel(tmp_path, seeds=(42,), ratios=(0.5,))
    assert (res["statut"] == "OK").all(), res[res["statut"] != "OK"]
    # une corruption doit être détectée
    f = next(tmp_path.rglob("synthetic_raw.parquet"))
    f.write_bytes(f.read_bytes()[:-8] + b"\0" * 8)
    with pytest.raises(Exception):
        vp.verifier_partiel(tmp_path, seeds=(42,), ratios=(0.5,))


@pytest.mark.skipif(not (chemins.RUNS_V2 / "A_c2_frac0p01_seed42" / "checkpoints" / "latest.pt").exists(),
                    reason="runs du régime réduit absents (données privées)")
def test_export_regime_reduit_et_verification(tmp_path):
    import pandas as pd
    import exports_p4 as ep
    import verifier_exports_p4 as vp
    sortie = tmp_path / "reduit"
    ep.exporter_regime_reduit(sortie, chemins.RUNS_V2, fractions=("0p01",), ratios=(0.5,))
    res = vp.verifier_regime_reduit(sortie, chemins.RUNS_V2, fractions=("0p01",), ratios=(0.5,))
    assert (res["statut"] == "OK").all(), res[res["statut"] != "OK"]
    # refus d'écraser
    with pytest.raises(FileExistsError):
        ep.exporter_regime_reduit(sortie, chemins.RUNS_V2, fractions=("0p01",), ratios=(0.5,))
    # A : postprocessed modifié -> n'est plus le post-traitement de P2 -> détecté
    assert sorted(d.name for d in sortie.iterdir()) == ["A_frac0.01", "B_recon_frac0.01"]
    f = sortie / "A_frac0.01" / "seed_42" / "ratio_0p5" / "synthetic_postprocessed.parquet"
    df = pd.read_parquet(f)
    df.iloc[0, 0] += 1.0
    df.to_parquet(f, index=False)
    res = vp.verifier_regime_reduit(sortie, chemins.RUNS_V2, fractions=("0p01",), ratios=(0.5,))
    assert set(res.loc[res["statut"] != "OK", "controle"]) >= {"= post-traitement de P2 (arrondi P1, sans réparation)"}
