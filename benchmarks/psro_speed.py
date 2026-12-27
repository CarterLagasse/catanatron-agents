"""Short, synchronized PPO update benchmark. Does not save checkpoints."""

import argparse
import time
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from catanatron.jax_rl import checkpoint, psro, v3


def measure(path, updates):
    config = psro.PSROConfig(
        num_players=4,
        num_envs=256,
        rollout_ticks=128,
        hidden=48,
        rounds=3,
        self_fraction=52 / 256,
    )
    c = psro._response_config(config, 32768 * (updates + 2), 5)
    trainer = v3.PersistentTrainer(c)
    pop = psro.Population()
    for i in range(8, 12):
        p, _ = checkpoint.load_params(path / f"br_{i:02d}.npz")
        pop.add(str(i), -1, jax.device_put(p), [0.0] * len(pop))
    params = pop.params[-1]
    opt = trainer.optimizer.init(params)
    key, init, draw, code = jax.random.split(jax.random.PRNGKey(5), 4)
    carry = trainer.init_carry(init)
    codes = trainer.scripted_codes(code)
    frozen = v3.bank(pop, params, 20)
    weights = jnp.pad(jnp.full(4, 0.25), (0, 16))
    carry = v3.Games(*carry, v3.draw(draw, weights, (256, 4)))
    games = 0
    for i in range(updates + 2):
        key, step = jax.random.split(key)
        params, opt, carry, m = trainer.run_iteration(
            params, opt, carry, codes, frozen, weights, i / (updates + 1), step
        )
        if i == 1:
            jax.block_until_ready((params, opt, carry, m))
            start = time.perf_counter()
        if i >= 2:
            games += m["games"]
    jax.block_until_ready((params, opt, carry, m, games))
    elapsed = time.perf_counter() - start
    if not all(
        np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves((params, m))
    ):
        raise ValueError("Nonfinite update")
    print(
        "v3",
        round(32768 * updates / elapsed),
        "plies/s",
        int(games),
        "games",
        float(m["learner_fraction"]),
        "learner fraction",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--updates", type=int, default=5)
    args = parser.parse_args()
    print(jax.devices())
    measure(args.path, args.updates)
