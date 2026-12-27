"""Interleaved PPO on copies of the deployed four-player v3 networks."""

import argparse
import hashlib
import json
import math
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import checkpoint, psro, v3
from .profiles import Profiles

SOURCE = Path("agents/psro-v3")
OUTPUT = Path("runs/gpu/psro4_v3_joint")
SEED = 73
BLOCK = 16
MILESTONES = (24, 48, 72)


def rotation(ids, sweep):
    """Every learner visits every position once per cycle, then reshuffle."""
    cycle, offset = divmod(sweep, len(ids))
    order = np.random.default_rng([SEED, cycle]).permutation(ids)
    return np.roll(order, offset).tolist()


def update_mix(strategy, scores, rate=0.08):
    """Online exponential weights with uniform exploration to prevent lockout."""
    weights = strategy * np.exp(rate * scores.mean(axis=1))
    return 0.999 * weights / weights.sum() + 0.001 / len(weights)


def source():
    manifest = SOURCE / "population.json"
    digest = hashlib.sha256(manifest.read_bytes())
    data = json.loads(manifest.read_text())
    pop = psro.Population()
    for name, kind in zip(data["names"], data["kinds"], strict=True):
        params = None
        if kind < 0:
            path = SOURCE / f"{name}.npz"
            digest.update(path.read_bytes())
            params = jax.device_put(checkpoint.load_params(path)[0])
        pop.add(name, kind, params, [0] * len(pop))
    return data, pop, digest.hexdigest()


def training_pool(data, original):
    """Keep the original deployment intact for the independent benchmark."""
    pop = psro.Population()
    weights = []
    for i, name in enumerate(original.names):
        if name in {"init", "v1", "v2_09"}:
            continue
        pop.add(name, original.kinds[i], original.params[i], [0] * len(pop))
        weights.append(data["strategy"][i])
    if pop.names != ["heuristic", *(f"br_{i:02d}" for i in range(12))]:
        raise ValueError("Expected the heuristic and 12 native v3 responses")
    return pop, np.asarray(weights, dtype=float) / sum(weights)


def save(path, state, metadata):
    # No pickle. The current trainer supplies the pytree structure on restore.
    arrays = jax.device_get(jax.tree_util.tree_leaves(state))
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, *arrays, metadata=json.dumps(metadata))
    checkpoint.replace_file(temporary, path)


def restore(path, template, signature):
    leaves, structure = jax.tree_util.tree_flatten(template)
    with np.load(path, allow_pickle=False) as saved:
        meta = json.loads(str(saved["metadata"]))
        # The old four-update schedule saved only after complete sweeps.
        # All learners are synchronized there, so only the switch interval may change.
        previous = list(signature)
        if len(previous) == 7 and previous[2] == 16:
            previous[2] = 4
        if meta["signature"] not in (signature, previous):
            raise ValueError(
                "Source or training configuration changed since checkpoint"
            )
        arrays = []
        for i, expected in enumerate(leaves):
            x = saved[f"arr_{i}"]
            if x.shape != expected.shape or x.dtype != expected.dtype:
                raise ValueError(f"Incompatible checkpoint array {i}")
            arrays.append(jax.device_put(x))
    return structure.unflatten(arrays), meta


def evaluate(trainer, config, pop, baseline, data, strategy, smoke):
    """Fit a greedy deployment mix, then test it against three original v3 bots."""
    n = len(pop)
    test = Profiles(trainer, replace(config, eval_envs=64 if smoke else 512), None, n)
    test.key = jax.random.PRNGKey(SEED + 1)
    test.rng = np.random.default_rng(SEED + 1)
    test.frozen = v3.bank(pop, pop.params[-1], n)
    greedy = strategy.copy()
    for _ in range(1 if smoke else 8):
        scores = test.mixed(np.arange(n), greedy, test.batch // n, True)
        greedy = update_mix(greedy, scores, rate=1.0)
    # Separate, repeatable evaluation stream at each milestone.
    test.key = jax.random.PRNGKey(SEED + 2)
    test.rng = np.random.default_rng(SEED + 2)
    test.frozen = jax.tree_util.tree_map(
        lambda a, b: jnp.concatenate([a, b]), test.frozen, baseline
    )
    games = 64 if smoke else 2048
    focal = test.rng.choice(n, games, p=greedy)
    opponents = n + test.rng.choice(
        len(data["names"]), (games, 3), p=data["greedy_strategy"]
    )
    result = test.play(focal, opponents, True)
    return greedy, dict(
        games=games, wins=int((result > 0).sum()), draws=int((result == 0).sum())
    )


def export(root, label, config, data, pop, strategy, greedy, result, steps):
    dest = root / label
    dest.mkdir(exist_ok=True)
    for name, params in zip(pop.names, pop.params):
        if params is not None:
            psro._save_member(dest, name, params, config)
    manifest = dict(
        data,
        names=pop.names,
        kinds=pop.kinds,
        skills=pop.skills,
        strategy=strategy.tolist(),
        greedy_strategy=greedy.tolist(),
        steps_per_network=steps,
        versus_original_v3=result,
    )
    temporary = dest / "population.tmp.json"
    temporary.write_text(json.dumps(manifest, indent=2))
    checkpoint.replace_file(temporary, dest / "population.json")
    print(f"{label}: vs 3 original v3 bots {result}", flush=True)


def run(root, check=False, smoke=False, stop_after=None, pause_halfway=False):
    data, original, digest = source()
    pop, strategy = training_pool(data, original)
    ids = [i for i, k in enumerate(pop.kinds) if k < 0]
    n = len(pop)
    config = psro.PSROConfig(num_players=4, eval_envs=4 * n, seed=SEED)
    unit = config.num_envs * config.rollout_ticks
    targets = {math.ceil(m * 1_000_000 / unit): f"{m}M" for m in MILESTONES}
    if smoke:
        targets = {1: "smoke"}
    total = max(targets)
    if pause_halfway:
        targets[total // 2] = "36M"
    signature = [digest, SEED, BLOCK, unit, total, config.eval_envs, ids]
    trainer = v3.PersistentTrainer(psro._response_config(config, total * unit, SEED))
    arena = Profiles(trainer, config, None, n)
    baseline = v3.bank(original, pop.params[ids[0]], len(original))
    key = jax.random.PRNGKey(SEED)
    probs = jnp.asarray(v3.distribution(pop, strategy, config), jnp.float32)
    learners = {}
    for i in ids:
        key, reset, draw = jax.random.split(key, 3)
        games = v3.Games(
            *trainer.init_carry(reset),
            v3.draw(draw, probs, (config.num_envs, config.num_players)),
        )
        learners[i] = (trainer.optimizer.init(pop.params[i]), games)
    codes = trainer.scripted_codes(jax.random.PRNGKey(SEED + 3))
    plan = trainer.skill_plan()
    path = root / "resume.npz"
    done = sweep = 0
    if path.exists():
        (pop.params, learners, key), meta = restore(
            path, (pop.params, learners, key), signature
        )
        strategy = np.asarray(meta["strategy"])
        done, sweep = meta["done"], meta["sweep"]
    print(
        jax.devices()[0],
        f"{len(ids)} learners, {done}/{total} PPO updates each, "
        f"{BLOCK} updates per turn, {sweep} completed sweeps",
    )
    if check:
        return
    if pause_halfway and done >= total // 2:
        print("Already at or past halfway. No training started.")
        return
    root.mkdir(parents=True, exist_ok=True)
    arena.frozen = v3.bank(pop, pop.params[ids[0]], n)
    while done < total:
        start = time.monotonic()
        end = min(done + BLOCK, min(t for t in targets if t > done))
        for i in rotation(ids, sweep):
            probs = jnp.asarray(v3.distribution(pop, strategy, config), jnp.float32)
            opt, games = learners[i]
            params = pop.params[i]
            for step in range(done, end):
                key, update = jax.random.split(key)
                params, opt, games, metrics = trainer.run_iteration(
                    params,
                    opt,
                    games,
                    codes,
                    arena.frozen,
                    probs,
                    step / max(1, total - 1),
                    update,
                    plan,
                )
            if not np.isfinite(float(metrics["entropy"])):
                raise FloatingPointError(f"Nonfinite entropy for {pop.names[i]}")
            learners[i] = opt, games
            pop.params[i] = params
            arena.frozen = v3.bank(pop, params, n)
            key, arena.key, rng = jax.random.split(key, 3)
            arena.rng = np.random.default_rng(np.asarray(rng))
            scores = arena.mixed(np.arange(n), strategy, config.eval_envs // n)
            strategy = update_mix(strategy, scores)
            print(
                f"Sweep {sweep+1} {pop.names[i]} update {end}/{total} "
                f"meta weight {strategy[i]:.4f}",
                flush=True,
            )
        done, sweep = end, sweep + 1
        if done in targets:
            greedy, result = evaluate(
                trainer, config, pop, baseline, data, strategy, smoke
            )
            export(
                root,
                targets[done],
                config,
                data,
                pop,
                strategy,
                greedy,
                result,
                done * unit,
            )
        save(
            path,
            (pop.params, learners, key),
            dict(
                signature=signature,
                strategy=strategy.tolist(),
                done=done,
                sweep=sweep,
            ),
        )
        print(
            f"Sweep {sweep} complete, {done*unit:,} plies per network, "
            f"{time.monotonic()-start:.1f}s, mixture {strategy.round(4).tolist()}"
        )
        if pause_halfway and done == total // 2:
            print(f"Paused at 50% after evaluation. Saved {path} at {done}/{total}.")
            return
        if sweep == stop_after:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument(
        "--pause-halfway",
        action="store_true",
        help="Evaluate and save at 50%%, then exit. Omit this flag to continue.",
    )
    args = parser.parse_args()
    if args.smoke:
        with tempfile.TemporaryDirectory() as tmp:
            run(Path(tmp), smoke=True)
            run(Path(tmp), smoke=True, check=True)
    else:
        run(OUTPUT, check=args.check, pause_halfway=args.pause_halfway)
