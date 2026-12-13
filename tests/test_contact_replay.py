"""Check that observing reference contacts leaves the recorded trajectories intact."""

import numpy as np
import pymunk

from counterfactual import world_engine as engine
from counterfactual.contact_replay import trace_reference
from counterfactual.structural_repairs import make_layout
from counterfactual.world_scenarios import DEFAULT_PRIOR, sample_world_params


def test_callback_trace_is_passive_and_captures_shared_support():
    parent = 560105
    base, _, menu = make_layout(parent, 4)
    params = sample_world_params(
        np.random.default_rng(parent + 777000), 4, dict(DEFAULT_PRIOR, striker_mass=None)
    )
    actual = engine.apply_world_params(base, params)
    body, pairs = engine.simulate_pymunk(actual)
    path, other, spans = trace_reference(actual, 1920)
    assert engine.pymunk is pymunk
    np.testing.assert_allclose(body, path, atol=1e-12, rtol=0)
    assert pairs == other
    hits = [s for s in spans if s["surface"] == "bumper_1"]
    hit = hits[0]
    assert hit["disk"] == 3 and hit["first"] < hit["last"]
    assert any(
        s["disk"] == hit["disk"]
        and s["surface"] == "shelf_low"
        and s["first"] < hit["first"] <= hit["last"] < s["last"]
        for s in spans
    )
    moved = engine.apply_intervention(actual, next(m for m in menu if m.label == "second_bumper_+1"))
    assert all(s["surface"] != "bumper_1" for s in trace_reference(moved, 1920)[2])
