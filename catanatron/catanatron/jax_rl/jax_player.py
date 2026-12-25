"""Plays trained JAX agents in the real Python engine.

JaxPlayer works anywhere a Player does, including the CLI:
    catanatron-play --players=JAX:runs/ppo/best.npz,F --num=100
A PSRO run directory plays its Nash mixture, drawing one member per game:
    catanatron-play --players=JAX:runs/psro,F --num=100
A skill network (skills.py) plays the skill named after @:
    catanatron-play --players=JAX:runs/skills/latest.npz@roads,F --num=100

An agent trained for more players plays games of that size only:
    catanatron-play --players=JAX:runs/psro4,F,F,F --num=100

Benchmark against the engine's bots, using several processes. With more than 2
players, every other seat plays the opponent:
    python -m catanatron.jax_rl.jax_player --agent runs/ppo/best.npz --opponents R,W,F,AB:2 --games 200
    python -m catanatron.jax_rl.jax_player --agent runs/psro4 --num-players 4 --opponents F
"""

import argparse
import json
import math
import os
import random
from pathlib import Path

import numpy as np

from catanatron.models.player import Color, Player


class _Model:
    """A loaded agent and its compiled functions."""

    def __init__(self, path, greedy=False):
        import jax
        import jax.numpy as jnp

        from catanatron.jax_rl import checkpoint
        from catanatron.jax_rl.bots import scripted_logits
        from catanatron.jax_rl.bridge import ActionCodec, state_from_game
        from catanatron.jax_rl.env import CatanEnv
        from catanatron.jax_rl.network import GraphPolicy
        from catanatron.jax_rl.obs import encode, encode_current
        from catanatron.jax_rl.skills import SkillSet, skill_index

        file, _, chosen_skill = str(path).partition("@")
        members, meta = _load_members(Path(file), checkpoint, greedy)
        self.members = [params for _, params, _ in members]
        self.member_kinds = [kind for kind, _, _ in members]
        skill_names = tuple(meta.get("skills", ()))
        if chosen_skill:
            if not skill_names:
                raise ValueError(
                    f"{file} has no skills to choose {chosen_skill!r} from"
                )
            fixed = skill_index(skill_names, chosen_skill)
            self.member_skills = [fixed] * len(members)
        else:
            self.member_skills = [skill for _, _, skill in members]
        self.weights = np.array(meta["weights"], np.float64)
        self.num_players = meta["num_players"]
        self.env = env = CatanEnv(
            meta["map_type"],
            num_players=self.num_players,
            skills=SkillSet(skill_names) if skill_names else None,
        )
        self.codec = ActionCodec(env.topo)
        policy = GraphPolicy(env, meta["hidden"], meta["rounds"])

        def network_logits(params, state, skill):
            if env.num_skills:
                state = state._replace(skill=jnp.full(env.num_players, skill))
            return policy.apply(params, encode_current(env, state))[0]

        network = jax.jit(network_logits)
        scripted = jax.jit(lambda state, kind: scripted_logits(env, state, kind))

        def logits(game, active):
            if len(game.state.colors) != self.num_players:
                raise ValueError(
                    f"{path} was trained for {self.num_players}-player games, "
                    f"not {len(game.state.colors)}-player ones"
                )
            batched = state_from_game(game, env.topo)
            state = jax.tree_util.tree_map(lambda x: x[0], batched)
            kind = self.member_kinds[active]
            if kind < 0:
                skill = jnp.asarray(self.member_skills[active], jnp.int32)
                result = network(self.members[active], state, skill)
            else:
                result = scripted(state, jnp.asarray(kind))
            return np.asarray(result, np.float64)

        self.logits = logits

        @jax.jit
        def after_build(params, states, actions, skill):
            from .env import Chance

            seat = states.current[0]
            states = jax.tree_util.tree_map(
                lambda x: jnp.repeat(x, actions.size, axis=0), states
            )
            if env.num_skills:
                states = states._replace(skill=jnp.full_like(states.skill, skill))
            zeros = jnp.zeros_like(actions)
            successors = env.apply_chance(
                states, actions, Chance(dice=zeros + 6, stolen=zeros)
            )
            values = jax.vmap(lambda s: policy.apply(params, encode(env, s, seat))[1])(
                successors
            )
            return values, successors.winner == seat

        def evaluate_builds(game, active, actions):
            return jax.device_get(
                after_build(
                    self.members[active],
                    state_from_game(game, env.topo),
                    jnp.asarray(actions, jnp.int32),
                    self.member_skills[active],
                )
            )

        self.evaluate_builds = evaluate_builds


_MODELS = {}


def _model(path, greedy=False):
    """Compiling takes seconds, and the web server rebuilds players from the database
    on every request, so models are shared per process and never pickled."""
    if (path, greedy) not in _MODELS:
        _MODELS[path, greedy] = _Model(path, greedy)
    return _MODELS[path, greedy]


class JaxPlayer(Player):
    """Args:
    path: .npz checkpoint, or a PSRO run directory. For a skill network, add
        @SKILL to play one skill, e.g. runs/skills/latest.npz@roads; without it
        the network plays with no skill. A PSRO run plays each member's own skill.
    greedy: take the most likely action instead of sampling ("0"/"1" from the CLI)
    """

    def __init__(
        self,
        color,
        path="runs/ppo/best.npz",
        greedy=False,
        is_bot=True,
        *,
        build_width=0,
    ):
        super().__init__(color, is_bot)
        self.build_width = int(build_width)
        self.path = str(path)
        self.greedy = str(greedy).lower() not in ("0", "false", "no", "")
        self._game_id = None
        self._active = 0
        self._rng = np.random.default_rng()
        _model(self.path, self.greedy)

    def decide(self, game, playable_actions):
        if len(playable_actions) == 1:
            return playable_actions[0]
        model = _model(self.path, self.greedy)
        if self._game_id != game.id:
            self._game_id = game.id
            self._active = self._rng.choice(len(model.members), p=model.weights)

        logits = model.logits(game, self._active)
        choices = [
            model.codec.encode(a, game.state.color_to_index) for a in playable_actions
        ]
        scores = logits[choices]
        if self.greedy:
            best = int(scores.argmax())
            width = getattr(self, "build_width", 0)
            if width > 1 and model.member_kinds[self._active] < 0:
                from catanatron.models.enums import ActionType

                kind = playable_actions[best].action_type
                if kind in (
                    ActionType.BUILD_CITY,
                    ActionType.BUILD_ROAD,
                    ActionType.BUILD_SETTLEMENT,
                ):
                    ids = [
                        i
                        for i in np.argsort(-scores)
                        if playable_actions[i].action_type == kind
                    ][:width]
                    if len(ids) > 1:
                        actions = [choices[i] for i in ids]
                        values, won = model.evaluate_builds(
                            game,
                            self._active,
                            actions + [actions[0]] * (width - len(ids)),
                        )
                        rank = values[: len(ids)] + 0.05 * (scores[ids] - scores[best])
                        best = ids[
                            int(np.argmax(np.where(won[: len(ids)], np.inf, rank)))
                        ]
            return playable_actions[best]
        scores = scores - scores.max()
        probabilities = np.exp(scores)
        probabilities /= probabilities.sum()
        return playable_actions[self._rng.choice(len(choices), p=probabilities)]

    def __repr__(self):
        return f"JaxPlayer:{self.color.value}({self.path})"


def _load_members(path, checkpoint, greedy=False):
    """Returns ([(kind, params, skill)], meta with weights and skill names)."""
    if path.is_dir():
        data = json.loads((path / "population.json").read_text())
        skills = data.get("skills", [-1] * len(data["names"]))
        members = []
        weights = []
        for name, kind, weight, skill in zip(
            data["names"],
            data["kinds"],
            (
                data.get("greedy_strategy", data["strategy"])
                if greedy
                else data["strategy"]
            ),
            skills,
        ):
            if weight <= 0:
                continue
            params = None
            if kind < 0:
                params = checkpoint.load_params(path / f"{name}.npz")[0]
            members.append((kind, params, skill))
            weights.append(weight)
        total = sum(weights)
        return members, {
            "weights": [w / total for w in weights],
            "hidden": data["hidden"],
            "rounds": data["rounds"],
            "map_type": data["map_type"],
            "num_players": data.get("num_players", 2),
            "skills": data.get("skill_names", []),
        }
    params, meta = checkpoint.load_params(path)
    meta["weights"] = [1.0]
    return [(-1, params, -1)], meta


def _build_agent(spec, greedy):
    """A checkpoint or PSRO directory, or bot:<CLI code> for a control match."""
    from catanatron.cli.cli_players import parse_cli_string

    if spec.startswith("bot:"):
        agent = parse_cli_string(spec[len("bot:") :])[0]
        agent.color = Color.BLUE
        return agent
    return JaxPlayer(Color.BLUE, spec, greedy=greedy)


# Opponent colors; the agent plays BLUE
OPPONENT_COLORS = [Color.RED, Color.ORANGE, Color.WHITE]


def _play_games(args):
    """Returns one record per game. Everything random follows from the game's seed,
    so two agents given the same seeds face the same boards and can be paired."""
    agent_path, greedy, opponent_spec, seeds, map_type, *rest = args
    num_players = rest[0] if rest else 2
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    from catanatron.cli.cli_players import parse_cli_string
    from catanatron.game import Game
    from catanatron.models.map import build_map

    agent = _build_agent(agent_path, greedy)
    opponents = []
    for color in OPPONENT_COLORS[: num_players - 1]:
        opponent = parse_cli_string(opponent_spec)[0]
        opponent.color = color
        opponents.append(opponent)
    players = [agent] + opponents
    records = []
    for game_seed in seeds:
        random.seed(game_seed)
        for offset, player in enumerate(players):
            if isinstance(player, JaxPlayer):
                player._rng = np.random.default_rng([game_seed, offset])
                player._game_id = None
        game = Game(players, seed=game_seed, catan_map=build_map(map_type))
        winner = game.play()
        seat = game.state.color_to_index[Color.BLUE]
        records.append(
            {
                "seed": game_seed,
                "result": (
                    "draw"
                    if winner is None
                    else ("win" if winner == Color.BLUE else "loss")
                ),
                "seat": seat,
                "vps": game.state.player_state[f"P{seat}_ACTUAL_VICTORY_POINTS"],
                "member": int(agent._active) if isinstance(agent, JaxPlayer) else 0,
            }
        )
    return records


def wilson_interval(successes, total, z=1.96):
    """Stays meaningful near 0% and 100%, where the normal approximation gives +/- 0."""
    if total == 0:
        return 0.0, 1.0
    rate = successes / total
    denominator = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    spread = (
        z
        * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total))
        / denominator
    )
    return max(center - spread, 0.0), min(center + spread, 1.0)


def summarize(records):
    """Win rate with its uncertainty, plus the split by seat."""
    total = len(records)
    wins = sum(r["result"] == "win" for r in records)
    losses = sum(r["result"] == "loss" for r in records)
    low, high = wilson_interval(wins, total)
    seats = {}
    for seat in range(max([1] + [r["seat"] for r in records]) + 1):
        played = [r for r in records if r["seat"] == seat]
        seats[f"seat{seat}_games"] = len(played)
        seats[f"seat{seat}_win_rate"] = (
            sum(r["result"] == "win" for r in played) / len(played) if played else 0.0
        )
    return {
        "games": total,
        "wins": wins,
        "losses": losses,
        "draws": total - wins - losses,
        "win_rate": wins / total if total else 0.0,
        "ci_low": low,
        "ci_high": high,
        "mean_vps": sum(r["vps"] for r in records) / total if total else 0.0,
        **seats,
    }


def play_match(
    agent,
    opponent,
    games,
    pool,
    greedy=False,
    map_type="BASE",
    seed=0,
    records_path=None,
    chunk=25,
    num_players=2,
):
    """Plays seeds seed..seed+games-1. With records_path, finished games are kept
    in a JSON-lines file and a rerun plays only the seeds still missing."""
    records = []
    if records_path is not None and Path(records_path).exists():
        records = [
            json.loads(line) for line in Path(records_path).read_text().splitlines()
        ]
    finished = {r["seed"] for r in records}
    missing = [s for s in range(seed, seed + games) if s not in finished]
    jobs = [
        (agent, greedy, opponent, missing[i : i + chunk], map_type, num_players)
        for i in range(0, len(missing), chunk)
    ]
    for batch in pool.imap_unordered(_play_games, jobs):
        records.extend(batch)
        if records_path is not None:
            with Path(records_path).open("a") as f:
                f.writelines(json.dumps(r) + "\n" for r in batch)
    records.sort(key=lambda r: r["seed"])
    return records


def benchmark(
    agent_path,
    opponents,
    games,
    workers,
    greedy=False,
    map_type="BASE",
    seed=0,
    num_players=2,
):
    """Returns {opponent: result}, playing `games` real engine games per opponent."""
    import multiprocessing

    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        return {
            spec: summarize(
                play_match(
                    agent_path,
                    spec,
                    games,
                    pool,
                    greedy,
                    map_type,
                    seed,
                    num_players=num_players,
                )
            )
            for spec in opponents
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--agent", required=True)
    parser.add_argument("--opponents", default="R,W,F")
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--map-type", default="BASE")
    parser.add_argument(
        "--num-players",
        type=int,
        default=2,
        choices=[2, 3, 4],
        help="must match what the agent was trained for",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output", default=None, help="write results to this JSON file"
    )
    args = parser.parse_args()
    results = benchmark(
        args.agent,
        args.opponents.split(","),
        args.games,
        args.workers,
        args.greedy,
        args.map_type,
        args.seed,
        args.num_players,
    )
    for spec, r in results.items():
        print(
            f"{args.agent} vs {spec}: {r['wins']}W {r['losses']}L {r['draws']}D of {r['games']} "
            f"= {r['win_rate']:.3f} (95% CI {r['ci_low']:.3f}-{r['ci_high']:.3f}), "
            f"mean VPs {r['mean_vps']:.1f}"
        )
    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
