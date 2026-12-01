import numpy as np
import pytest

from counterfactual.relay_encounter import load
from counterfactual.relay_forecast import forecast, layout
from counterfactual.shelf_decoder import decode
from counterfactual.shelf_experiment import predict_edits
from counterfactual.shelf_results import grid_scores
from counterfactual.shelf_routes import CONFIG, ROOT, frame, local_motion, world_motion


def test_contact_frame_mirrors_spin_and_recovers_physical_components():
    world = layout(123019, True)
    shelf = next(s for s in world.scene.segments if s.id == "shelf")
    xy = np.array(
        [[shelf.a[0] - 0.05, shelf.a[1] + 0.10], [shelf.a[0] + 0.05, shelf.a[1] - 0.10]]
    )
    state = np.column_stack((xy, [[1.2, -1.5, 0.7], [-0.6, 1.3, -2.1]]))
    n, edge, _ = frame(xy, shelf, 1)
    assert edge[0] > 0 > edge[1]
    motion = local_motion(state, n, 1, world.scene.ball.radius)
    mirrored = state.copy()
    mirrored[:, [0, 2, 4]] *= -1
    other = shelf.model_copy(
        update={"a": (-shelf.a[0], shelf.a[1]), "b": (-shelf.b[0], shelf.b[1])}
    )
    m, e, _ = frame(mirrored[:, :2], other, -1)
    np.testing.assert_allclose(m, n)
    np.testing.assert_allclose(edge, e)
    np.testing.assert_allclose(
        local_motion(mirrored, m, -1, world.scene.ball.radius), motion
    )
    np.testing.assert_allclose(
        world_motion(motion, m, -1, world.scene.ball.radius), mirrored[:, 2:]
    )


def test_shelf_prediction_reproduces_archived_transfer_from_release_only():
    cfg = load(CONFIG)
    model = load(ROOT / "model.json")
    record = load(ROOT / "results.json")["archive"]
    parent, u = cfg["archive"]
    world = layout(parent, True)
    out = predict_edits(world, [u], model, cfg)
    actual = record["forecasts"]
    np.testing.assert_allclose(
        out["route_probabilities"], actual["p_context"], atol=1e-12
    )
    np.testing.assert_allclose(
        out["receiver_travel_m"], actual["predicted_travel_m"]["routed"], atol=1e-12
    )
    assert (out["transfer_tick"] >= 0).tolist() == actual["predicted_transfer"][
        "routed"
    ]
    baseline = forecast(world, [u], world.receiver.mass, 480, first_bumper_hz=1920)[0]
    tick = record["input"]["tick"]
    np.testing.assert_array_equal(
        baseline[:, : tick // 8 + 1], out["path"][:, : tick // 8 + 1]
    )
    blind = dict(record["input"])
    del blind["reference"]
    blind["eligible"] = False
    _, _, alternatives = decode([blind], model, cfg)
    for motion in alternatives.values():
        np.testing.assert_array_equal(motion, [blind["base"]])


def test_motion_splice_rejects_ambiguous_rows():
    world = layout(123019, True)
    with pytest.raises(ValueError, match="unique striker"):
        forecast(
            world,
            [0.0],
            world.receiver.mass,
            striker_motion={100: ([0, 0], np.zeros((2, 3)))},
        )


def test_travel_calibration_keeps_worst_edit_at_either_rate():
    records = [
        {
            "parent": 7,
            "edit_m": [-0.01, 0.01],
            "predicted_travel_m": {"coarse": [0.1, 0.2], "fine": [0.1, 0.2]},
            "rates": {
                "1920": {"true_travel_m": [0.1, 0.2], "route": [0, 1]},
                "3840": {"true_travel_m": [0.1, 0.205], "route": [0, 2]},
            },
        }
    ]
    scores, _, worst = grid_scores(records, "fine", [1920, 3840])
    np.testing.assert_allclose(scores, [5.0])
    assert (worst[0]["edit_m"], worst[0]["reference_hz"], worst[0]["route"]) == (
        0.01,
        3840,
        "bypass",
    )
