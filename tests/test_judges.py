"""The RLAIF loop on CPU judges, and the scripts built on it."""
import json

import numpy as np
import pytest

from src.train.rlaif_train import _ADAPTERS, _build_judge, _render_and_score, train


@pytest.mark.parametrize("name", ["stub", "mock"])
def test_audio_judges_return_real_scores(name):
    freqs = np.array([[220.0, 330.0, 440.0, 330.0, 220.0, 330.0, 440.0, 330.0]])
    scores, phys, critiques, per_note = _render_and_score(
        freqs, _ADAPTERS["melody"], _build_judge(name, "", "cpu"))
    assert np.isfinite(scores).all() and (1 <= scores).all() \
        and (scores <= 10).all()
    assert np.isfinite(phys).all() and per_note is None
    assert "failed" not in critiques[0]


@pytest.mark.parametrize("judge", ["stub", "theory"])
def test_rlaif_loop_writes_checkpoint_and_valid_json(judge, tmp_path):
    train("melody", judge=judge, n_steps=2, batch_size=2,
          init_from="does-not-exist", out_dir=str(tmp_path))
    assert (tmp_path / "rlaif_generator_best.pt").is_file()

    def no_nan(token):
        raise AssertionError(f"non-standard JSON constant {token}")
    history = json.loads((tmp_path / "history.json").read_text(),
                         parse_constant=no_nan)["history"]
    assert len(history) == 2


def test_refused_judgements_become_null_not_nan(tmp_path, monkeypatch):
    class Refuses:
        def score_audio(self, *a, **k):
            return type("R", (), {"score": None, "critique": "no"})()
    monkeypatch.setattr("src.train.rlaif_train._build_judge",
                        lambda *a, **k: Refuses())
    train("melody", judge="stub", n_steps=1, batch_size=2,
          init_from="does-not-exist", out_dir=str(tmp_path))
    step = json.loads((tmp_path / "history.json").read_text())["history"][0]
    assert step["mean_judge"] is None and step["judge_scores"] == [None, None]
    assert np.isfinite(step["mean_reward"])


def test_unknown_scale_key_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="scale_key"):
        train("melody_v3", judge="theory", n_steps=1, scale_key="H_major",
              out_dir=str(tmp_path))


def test_ralph_loop_scores_and_never_touches_git_by_default(monkeypatch):
    import inspect
    from scripts import ralph_loop
    score = ralph_loop._eval_avg_score("melody", "stub", "missing.pt", n=2)
    assert score == 5.0
    assert inspect.signature(
        ralph_loop.run_ralph).parameters["push_every"].default == 0
