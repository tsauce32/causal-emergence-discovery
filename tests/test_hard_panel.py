import json

import numpy as np
import pandas as pd
import pytest

from benchmarks.hard_panel.effects import score_effects
from benchmarks.hard_panel.generate import FEATURES, NAMES, generate, simulate
from benchmarks.hard_panel.score import score_structure
from causal_emergence_discovery.spec import StudySpec


def test_blind_panel(tmp_path):
    out = tmp_path / "challenge"
    generate(out, per_site=40)
    public = out / "inputs"
    assert {p.name for p in public.iterdir()} == {
        "panel.csv",
        "target.csv",
        "study.json",
    }
    panel = pd.read_csv(public / "panel.csv")
    target = pd.read_csv(public / "target.csv")
    spec = json.loads((public / "study.json").read_text())
    StudySpec.from_dict(spec)
    assert len({str(spec["columns"][x]) for x in FEATURES}) == 1
    assert list(panel) == ["entity", "time", "site", "assigned", "score", *FEATURES]
    assert panel.shape == (480, 205)
    assert set(panel.site) == {0, 1, 2}
    assert panel.groupby("entity").time.nunique().eq(4).all()
    assert target.shape == (40, 204)
    assert target.site.eq(3).all() and target.time.eq(0).all()
    assert "assigned" not in target and set(target.entity).isdisjoint(panel.entity)
    with pytest.raises(FileExistsError):
        generate(out, per_site=1)


def test_measurement_and_confounding():
    p, h, t = simulate(seed=8, per_site=400)
    assert len(t["edges"]) == 5
    assert all(len(g) == 24 for g in t["groups"].values())
    assert score_structure(t, t)["membership"]["f1"] == 1
    weights = np.array(t["loadings"])
    assert np.count_nonzero(weights.any(axis=0)) == 120
    for i, k in enumerate(NAMES):
        assert set(np.array(FEATURES)[weights[i] != 0]) == set(t["groups"][k])
    residual = p[FEATURES].to_numpy() - h[NAMES].to_numpy() @ weights
    for site, sd in enumerate(t["error_scale"]):
        assert residual[p.site == site][:, weights.any(axis=0)].std() == pytest.approx(
            sd, abs=0.025
        )
    assert h.loc[h.site == 3, "propensity"].eq(0.5).all()
    assert h.loc[h.site != 3, "propensity"].corr(h.loc[h.site != 3, "u"]) > 0.45
    assert p.groupby("entity").assigned.nunique().eq(1).all()
    np.testing.assert_allclose(p.score, np.where(p.assigned, h.y1, h.y0))
    np.testing.assert_allclose(h.effect, h.y1 - h.y0, atol=1e-12)
    assert set(h.effect) == {-1.0, 0.0, 3.0}


def test_paired_controls_and_reproducibility():
    p, h, t = simulate(5, 20)
    repeat, _, same = simulate(5, 20)
    pd.testing.assert_frame_equal(p, repeat)
    assert t == same and simulate(6, 20)[2]["groups"] != t["groups"]
    null, hn, tn = simulate(5, 20, "null")
    assert hn.effect.eq(0).all() and tn["edges"] == t["edges"]
    pd.testing.assert_frame_equal(p.drop(columns="score"), null.drop(columns="score"))
    d, hd, td = simulate(5, 20, "disconnected")
    assert not td["edges"]
    pd.testing.assert_frame_equal(d[d.time == 0], p[p.time == 0])
    delta = (
        h.loc[h.time == 0, NAMES].to_numpy()
        @ (np.array(t["transition"]) - np.array(td["transition"])).T
    )
    np.testing.assert_allclose((h - hd).loc[h.time == 1, NAMES], delta, atol=1e-12)


def test_effect_alignment():
    _, h, _ = simulate(42, 50)
    pred = h.loc[(h.time == 1) & (h.site == 3), ["entity", "effect"]].rename(
        columns={"effect": "prediction"}
    )
    assert score_effects(h, pred.iloc[::-1])["effect_rmse"] == 0
    for bad in [
        pred.iloc[1:],
        pd.concat([pred, pred]),
        pred.assign(prediction=np.nan),
        pred.assign(entity=pred.entity + 1000),
    ]:
        with pytest.raises(ValueError):
            score_effects(h, bad)
