"""Fast checks for the interleaved training scheduler and checkpoint format."""

import json

import numpy as np
import pytest

jax = pytest.importorskip("jax")
from catanatron.jax_rl import joint


def test_training_pool_excludes_seeds_but_preserves_baseline(tmp_path):
    data, original, _ = joint.source()
    pop, strategy = joint.training_pool(data, original)
    assert original.names == data["names"]
    assert len(original) == 16
    assert pop.names == ["heuristic"] + [f"br_{i:02d}" for i in range(12)]
    assert pop.kinds == [2] + [-1] * 12
    expected = np.array([data["strategy"][original.names.index(n)] for n in pop.names])
    np.testing.assert_allclose(strategy, expected / expected.sum())
    config = joint.psro.PSROConfig(num_players=4)
    joint.export(tmp_path, "test", config, data, pop, strategy, strategy, {}, 0)
    dest = tmp_path / "test"
    saved = json.loads((dest / "population.json").read_text())
    assert saved["names"] == pop.names
    assert {p.stem for p in dest.glob("*.npz")} == set(pop.names[1:])
    for field in ("kinds", "skills", "strategy", "greedy_strategy"):
        assert len(saved[field]) == len(pop)


def test_rotation_balances_position_and_exposure():
    ids = list(range(1, 13))
    for start in (0, len(ids)):
        orders = np.array([joint.rotation(ids, start + i) for i in range(len(ids))])
        for row in [*orders, *orders.T]:
            assert sorted(row) == ids
        assert joint.rotation(ids, start + 2) == orders[2].tolist()


def test_meta_update_is_normalized_and_allows_reentry():
    scores = np.array([[1, 1], [-1 / 3, -1 / 3], [0, 0]])
    initial = np.array([0.5, 0.5, 0.0])
    updated = joint.update_mix(initial, scores)
    assert updated.sum() == pytest.approx(1)
    assert updated[0] > updated[1] > updated[2] > 0
    np.testing.assert_array_equal(initial, [0.5, 0.5, 0.0])


def test_resume_preserves_nested_learner_state(tmp_path):
    path = tmp_path / "resume.npz"
    state = ([None, {"w": np.ones(4, np.float32)}], {1: (jax.random.PRNGKey(1), None)})
    joint.save(path, state, {"signature": [5], "done": 7})
    restored, meta = joint.restore(path, state, [5])
    assert meta["done"] == 7
    assert jax.tree_util.tree_structure(restored) == jax.tree_util.tree_structure(state)
    jax.tree_util.tree_map(np.testing.assert_array_equal, state, restored)
    with pytest.raises(ValueError, match="configuration changed"):
        joint.restore(path, state, [6])


def test_four_update_checkpoint_continues_at_sixteen(tmp_path):
    path = tmp_path / "resume.npz"
    state = jax.random.PRNGKey(73)
    old = ["digest", 73, 4, 32768, 2198, 52, list(range(1, 13))]
    meta = dict(signature=old, done=448, sweep=112, strategy=[1 / 13] * 13)
    joint.save(path, state, meta)
    new = old.copy()
    new[2] = joint.BLOCK
    assert joint.BLOCK == 16
    key, restored = joint.restore(path, state, new)
    np.testing.assert_array_equal(key, state)
    assert restored == meta
    for index in (0, 1, 3, 4, 5, 6):
        invalid = new.copy()
        invalid[index] = None
        with pytest.raises(ValueError, match="configuration changed"):
            joint.restore(path, state, invalid)
