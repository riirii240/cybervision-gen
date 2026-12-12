"""Point d'extension ``generator_loss_extra`` / ``critic_factory`` (ajouté pour P3).

Garantie principale : sans terme additionnel, le modèle A est bit à bit identique.
"""
import json

import pytest
import torch

from cybervision_gan.experiments.runner import build_models
from cybervision_gan.models import Critic
from cybervision_gan.tests.test_training_instrumentation import tiny_config, tiny_loaders, tiny_models
from cybervision_gan.training.train import set_seed, train_wgan_gp


def _run(tmp_path, name, config=None, *, loader=None, resume_from=None, **kwargs):
    config = config or tiny_config(budget=12)
    set_seed(7)
    generator, critic = tiny_models(config)
    train_loader, val_loader = tiny_loaders()
    run_dir = tmp_path / name
    history = train_wgan_gp(
        generator, critic, loader or train_loader, val_loader, config, run_dir / "checkpoints",
        artifact_dir=run_dir, run_id=name, resume_from=resume_from, **kwargs,
    )
    training = json.loads((run_dir / "checkpoints" / "training_metrics.json").read_text(encoding="utf-8"))
    return generator, critic, history, training


def _terme_carre(generated, labels):
    terme = generated.pow(2).mean()
    return terme, {"terme": float(terme.detach()), "un": 1.0}


def _memes_poids(a: torch.nn.Module, b: torch.nn.Module) -> bool:
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


def test_sans_terme_bit_a_bit_identique(tmp_path):
    g_ref, c_ref, h_ref, t_ref = _run(tmp_path, "omis")
    g_none, c_none, h_none, t_none = _run(tmp_path, "none", generator_loss_extra=None)
    g_zero, c_zero, h_zero, t_zero = _run(
        tmp_path, "zero", generator_loss_extra=lambda g, y: (g.sum() * 0.0, {}),
    )
    for g, c, h, t in ((g_none, c_none, h_none, t_none), (g_zero, c_zero, h_zero, t_zero)):
        assert _memes_poids(g, g_ref) and _memes_poids(c, c_ref)
        assert [r["val_distribution_distance"] for r in h] == [r["val_distribution_distance"] for r in h_ref]
        assert t == t_ref


def test_terme_non_nul_change_g_et_est_journalise(tmp_path):
    g_ref, _, h_ref, _ = _run(tmp_path, "ref")
    g_ext, _, h_ext, t_ext = _run(tmp_path, "extra", generator_loss_extra=_terme_carre)
    assert not _memes_poids(g_ext, g_ref)
    # Budget et calendrier de validation inchangés.
    assert [r["critic_updates"] for r in h_ext] == [r["critic_updates"] for r in h_ref]
    assert h_ext[-1]["generator_updates"] == h_ref[-1]["generator_updates"]
    for row in t_ext:
        if row["generator_observations"]:
            assert row["un"] == 1.0 and row["terme"] > 0
        else:
            assert row["un"] is None and row["terme"] is None


def test_reprise_conserve_les_sommes_du_terme(tmp_path):
    config = tiny_config(budget=8)
    config["training"].update(checkpoint_interval_updates=3, loss_log_interval_updates=4)
    config["validation"] = {"deterministic": False, "interval_critic_updates": 4}
    base_loader, _ = tiny_loaders()

    class InterruptAfterOneEpoch:              # 3 updates critique, puis interruption
        def __len__(self):
            return len(base_loader)

        def __iter__(self):
            yield from base_loader
            raise KeyboardInterrupt("interruption volontaire de test")

    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path, "run", config, loader=InterruptAfterOneEpoch(), generator_loss_extra=_terme_carre)
    latest = tmp_path / "run" / "checkpoints" / "latest.pt"
    state = torch.load(latest, map_location="cpu", weights_only=False)
    assert state["critic_updates"] == 3
    assert state["loss_accumulator"]["generator_extra_sums"]["un"] == 1.0   # G mis à jour à l'update 2

    _, _, _, training = _run(tmp_path, "run", config, resume_from=latest, generator_loss_extra=_terme_carre)
    ligne_4 = next(r for r in training if r["critic_updates"] == 4)
    assert ligne_4["generator_observations"] == 2
    assert ligne_4["un"] == 1.0                # 0,5 si la somme d'avant l'interruption était perdue


def test_checkpoint_sans_terme_inchange(tmp_path):
    _run(tmp_path, "a")
    state = torch.load(tmp_path / "a" / "checkpoints" / "latest.pt", map_location="cpu", weights_only=False)
    assert "generator_extra_sums" not in state["loss_accumulator"]


def test_build_models_critic_factory():
    config = tiny_config(budget=1)
    _, critique_a = build_models(config)
    assert isinstance(critique_a, Critic)

    class AutreCritique(torch.nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.lin = torch.nn.Linear(cfg["model"]["n_features"], 1)

        def forward(self, x, y):
            return self.lin(x).reshape(-1)

    _, autre = build_models(config, critic_factory=AutreCritique)
    assert isinstance(autre, AutreCritique)
