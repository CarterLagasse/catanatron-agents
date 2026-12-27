"""GPU round robin over matching 48x3 BASE JAX checkpoints and PSRO mixtures."""

import argparse
from itertools import combinations, permutations
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from catanatron.jax_rl import checkpoint
from catanatron.jax_rl.env import CatanEnv
from catanatron.jax_rl.jax_player import _load_members, summarize
from catanatron.jax_rl.network import GraphPolicy
from catanatron.jax_rl.v3 import active_policy
from .runner import fingerprint, prepare

DUEL = {
    f"{family}-{level}": f"agents/{family}-{level}"
    + (".npz" if family == "ppo" else "")
    for family in ("ppo", "psro")
    for level in ("hard", "medium", "easy")
}
FOUR = {"v1": "runs/gpu/psro4", "v2": "runs/gpu/psro4_v2"}


def load_pool(paths, seats):
    params, choices, kinds = [], {}, []
    for name, path in paths.items():
        members, meta = _load_members(Path(path), checkpoint, greedy=True)
        if (meta["num_players"], meta["hidden"], meta["rounds"], meta["map_type"]) != (
            seats,
            48,
            3,
            "BASE",
        ) or meta.get("skills"):
            raise ValueError(f"Unsupported checkpoint: {path}")
        indices = []
        for kind, weights, _ in members:
            kinds.append(kind)
            indices.append(len(params))
            params.append(weights)
        choices[name] = (indices, meta["weights"])
    template = next((x for x in params if x is not None), None)
    if template is None:
        raise ValueError("At least one neural member is required")
    dummy = jax.tree_util.tree_map(jnp.zeros_like, template)
    trees = [dummy if x is None else x for x in params]
    stacked = jax.tree_util.tree_map(lambda *args: jnp.stack(args), *trees)
    return (stacked, jnp.asarray(kinds, jnp.int32)), choices


def compile_games(seats, batch):
    env = CatanEnv("BASE", num_players=seats)
    policy = GraphPolicy(env, 48, 3)
    rows = jnp.arange(batch)

    @jax.jit
    def games(key, pool, lineup):
        board, chance = jax.random.split(key)
        states = env.batch_reset(board, batch)

        def tick(carry):
            states, key = carry
            key, step = jax.random.split(key)
            masks = jax.vmap(env.legal_mask)(states)
            active = lineup[rows, states.current]
            logits, _ = active_policy(env, policy, *pool, states, active)
            actions = jnp.argmax(jnp.where(masks, logits, -jnp.inf), axis=1)
            events = jax.vmap(env.sample_chance)(
                jax.random.split(step, batch), states, actions
            )
            played = env.apply_chance(states, actions, events)

            def keep(old, new):
                return jnp.where(
                    states.done.reshape((batch,) + (1,) * (old.ndim - 1)), old, new
                )

            return jax.tree_util.tree_map(keep, states, played), key

        final, _ = jax.lax.while_loop(
            lambda c: ~jnp.all(c[0].done), tick, (states, chance)
        )
        return final.winner, final.vp_actual, final.num_plies

    return games


def run(args, paths, seats, matchups=None):
    out = args.out / f"{seats}p"
    device = jax.devices()[0]
    if device.platform != "gpu":
        raise RuntimeError(f"GPU required, got {device}")
    config = dict(
        device=device.device_kind,
        jax=jax.__version__,
        batch=args.batch,
        games=args.games,
        seed=args.seed,
        seats=seats,
        greedy=True,
        paths=paths,
        sha256={k: fingerprint("JAX:" + v + ":1") for k, v in paths.items()},
    )
    if matchups:
        config["matchups"] = [list(row) for row in matchups]
    elif args.finals:
        config["focal_seats"] = seats // 2
    prepare(out, config)
    print(config["device"], seats, "players", flush=True)
    pool, choices = load_pool(paths, seats)
    play = compile_games(seats, args.batch)
    if not matchups:
        pairs = (
            combinations(paths, 2)
            if seats == 2 or args.finals
            else permutations(paths, 2)
        )
        matchups = [(a, b, args.finals) for a, b in pairs]
    results = {}
    for a, b, split in matchups:
        records = []
        start = time.monotonic()
        for i in range(args.games // args.batch):
            path = out / f"{a}_vs_{b}_{i}.json"
            if path.exists():
                records.extend(json.loads(path.read_text()))
                continue
            rng = np.random.default_rng([args.seed, seats, i])
            focal = rng.permutation(np.arange(args.batch) % seats)

            def sample(name, size):
                ids, probs = choices[name]
                return rng.choice(ids, size=size, p=probs)

            lineup = sample(b, (args.batch, seats))
            lineup[np.arange(args.batch), focal] = sample(a, args.batch)
            second = np.full(args.batch, -2)
            if split and seats == 4:
                # Every group of four rotates the two version labels around the table.
                order = rng.permutation(args.batch)
                focal = (np.arange(args.batch) % 4)[order]
                gap = 1 + ((np.arange(args.batch) // 4 + i) % 3)[order]
                second = (focal + gap) % 4
                lineup = sample(b, (args.batch, seats))
                lineup[np.arange(args.batch), focal] = sample(a, args.batch)
                lineup[np.arange(args.batch), second] = sample(a, args.batch)
            key = jax.random.fold_in(jax.random.PRNGKey(args.seed), i)
            winners, scores, plies = jax.device_get(
                play(key, pool, jnp.asarray(lineup, jnp.int32))
            )
            rows = []
            for j, seat in enumerate(focal):
                winner = winners[j]
                assert 0 < plies[j] <= 6000
                assert winner == -1 or (0 <= winner < seats and scores[j, winner] >= 10)
                rows.append(
                    dict(
                        seed=i * args.batch + j,
                        seat=int(seat),
                        winner=int(winner),
                        result=(
                            "draw"
                            if winner < 0
                            else "win" if winner in (seat, second[j]) else "loss"
                        ),
                        plies=int(plies[j]),
                        vps=int(scores[j, seat]),
                        **({"second": int(second[j])} if second[j] >= 0 else {}),
                        members=lineup[j].tolist(),
                    )
                )
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(rows))
            tmp.replace(path)
            records.extend(rows)
            print(
                a,
                b,
                len(records),
                "games",
                round(time.monotonic() - start, 1),
                "s",
                flush=True,
            )
        result = summarize(records)
        results[a + " vs " + b] = result
        (out / "summary.json").write_text(json.dumps(results, indent=2))
        print(a, b, result["wins"], result["losses"], result["draws"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/benchmarks/dec24/gpu"))
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--games", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=24122026)
    parser.add_argument("--finals", action="store_true")
    parser.add_argument("--v3", help="48x3 four-player run to compare against v2")
    parser.add_argument("--baseline", choices=FOUR, default="v2")
    args = parser.parse_args()
    if args.batch <= 0 or args.games <= 0 or args.batch % 4 or args.games % args.batch:
        parser.error("Batch must be divisible by four and evenly divide games.")
    if args.v3:
        args.out = args.out / ("v3-finals" if args.finals else "v3")
        run(args, {"v3": args.v3, args.baseline: FOUR[args.baseline]}, 4)
    elif args.finals:
        args.out = args.out / "finals"
        run(args, {x: DUEL[x] for x in ("psro-hard", "ppo-hard")}, 2)
        run(args, {"v2": FOUR["v2"], "v1": FOUR["v1"]}, 4)
    else:
        run(args, DUEL, 2)
        run(args, FOUR, 4)
