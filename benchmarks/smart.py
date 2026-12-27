"""BASE four-seat adapter for the STAC snapshot of originalsmartsettlers."""

import atexit
from functools import lru_cache
import subprocess

import networkx as nx
import numpy as np

from catanatron.jax_rl.bridge import state_from_game
from catanatron.jax_rl.topology import get_topology
from catanatron.models.enums import RESOURCES
from catanatron.models.player import Player
from .setup import ROOT, java

# Python resource and development card indices to originalsmartsettlers.
RESOURCE = np.array([1, 2, 0, 3, 4, 5])
DEV = np.array([0, 3, 4, 2, 1])


def indices(rows, target, nodes):
    by_nodes = {frozenset(row): i for i, row in enumerate(target)}
    return np.array([by_nodes[frozenset(nodes[row])] for row in rows])


def geometry(layout, topo):
    if len(layout) != 276:
        raise RuntimeError("Missing Java board. Run python -m benchmarks.setup stac")
    edges = layout[:144].reshape(72, 2)
    tiles = layout[144:258].reshape(19, 6)
    ports = layout[258:].reshape(9, 2)

    def graph(edges, ports):
        g = nx.Graph()
        g.add_edges_from(edges, port=False)
        g.add_edges_from(ports, port=True)
        return g

    matcher = nx.isomorphism.GraphMatcher(
        graph(topo.edges, topo.port_nodes),
        graph(edges, ports),
        edge_match=lambda a, b: a == b,
    )
    if not matcher.is_isomorphic():
        raise ValueError("Incompatible board layout")
    nodes = np.array([matcher.mapping[i] for i in range(54)])
    return (
        nodes,
        indices(topo.edges, edges, nodes),
        indices(topo.tile_nodes, tiles, nodes),
        indices(topo.port_nodes, ports, nodes),
    )


def encode(s, phase, topo, mapping):
    nodes, edges, tiles, ports = mapping
    p = int(s.current)
    last = s.last_settlement[p]
    data = [
        p,
        phase,
        s.num_turns,
        s.dev_drawn,
        tiles[s.robber_tile],
        s.road_holder,
        s.army_holder,
        nodes[last] if last >= 0 else -1,
    ]
    for t in np.argsort(tiles):
        data.extend([RESOURCE[s.tile_resource[t]], s.tile_number[t]])
    data.extend(RESOURCE[s.port_resource[np.argsort(ports)]])
    data.extend(DEV[s.dev_deck])
    data.extend(s.edge_owner[np.argsort(edges)] + 1)
    vertices = np.zeros(54, dtype=int)
    for a, b in topo.edges:
        if s.node_level[a]:
            vertices[b] = 1
        if s.node_level[b]:
            vertices[a] = 1
    built = s.node_level > 0
    vertices[built] = 2 + s.node_owner[built] + 4 * (s.node_level[built] - 1)
    data.extend(vertices[np.argsort(nodes)])
    for i in range(4):
        data.extend(
            [
                s.vp_actual[i],
                5 - s.settlements_left[i],
                4 - s.cities_left[i],
                15 - s.roads_left[i],
                s.road_length[i],
                s.played_dev[i],
            ]
        )
        data.extend(s.hand[i, np.argsort(RESOURCE[:5])])
        access = np.zeros(6, dtype=int)
        for j, pair in enumerate(topo.port_nodes):
            if i in s.node_owner[pair]:
                access[RESOURCE[s.port_resource[j]]] = 1
        data.extend(access)
        old = s.dev_hand[i].copy()
        if i == p:
            old[:4] *= s.dev_owned[i, :4]
        for counts in (s.dev_played[i], old, s.dev_hand[i] - old):
            data.extend(counts[np.argsort(DEV)])
    return " ".join(str(int(x)) for x in data)


def key(action, state, topo, mapping):
    nodes, _, tiles, _ = mapping
    name, v = action.action_type.name, action.value
    if name == "BUILD_ROAD":
        return (2, mapping[1][topo.edges.tolist().index(sorted(v))])
    if name in ("BUILD_SETTLEMENT", "BUILD_CITY"):
        return (1 if name == "BUILD_SETTLEMENT" else 3, nodes[v])
    if name == "MOVE_ROBBER":
        return (
            13,
            tiles[topo.tile_coordinates.index(v[0])],
            state.color_to_index.get(v[1], -1),
        )
    if name == "MARITIME_TRADE":
        return (
            6,
            sum(r is not None for r in v[:-1]),
            RESOURCE[RESOURCES.index(v[0])],
            1,
            RESOURCE[RESOURCES.index(v[-1])],
        )
    if name in ("PLAY_MONOPOLY", "PLAY_YEAR_OF_PLENTY"):
        if name == "PLAY_MONOPOLY":
            return (11, RESOURCE[RESOURCES.index(v)])
        return (10, *sorted(RESOURCE[RESOURCES.index(r)] for r in v))
    return (
        {
            "ROLL": 4,
            "END_TURN": 5,
            "BUY_DEVELOPMENT_CARD": 7,
            "PLAY_KNIGHT_CARD": 8,
            "PLAY_ROAD_BUILDING": 9,
        }[name],
    )


processes = []
game_seed = 0


def reset_engines(seed=0):
    global game_seed
    game_seed = seed
    while processes:
        process = processes.pop()
        process.stdin.close()
        process.wait(timeout=10)
        process.stdout.close()
    engine.cache_clear()


atexit.register(reset_engines)


@lru_cache(None)
def engine(budget):
    process = subprocess.Popen(
        [
            java("java"),
            "-Xmx512m",
            f"-DgameSeed={game_seed}",
            f"-Diterations={budget}",
            "-cp",
            ROOT / "classes",
            "Bridge",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    processes.append(process)
    topo = get_topology("BASE", 4)
    layout = np.fromstring(process.stdout.readline(), dtype=int, sep=" ")
    return process, topo, geometry(layout, topo)


class Smart(Player):
    """SMART:1000 or SMART:10000. Lower budgets are for smoke tests."""

    def __init__(self, color, iterations="1000"):
        super().__init__(color)
        self.budget = int(iterations)
        if self.budget < 1:
            raise ValueError("Positive SmartSettlers budget required")
        self.pending = None
        self.fallbacks = self.searches = 0

    def decide(self, game, playable_actions):
        actions = list(playable_actions)
        if len(actions) == 1:
            return actions[0]
        state = game.state
        prompt = state.current_prompt.name
        if prompt == "DISCARD":
            # Java pays the full tax at once. Here each card is a separate move.
            counts = state.player_state
            seat = state.current_player_index
            return max(actions, key=lambda a: counts[f"P{seat}_{a.value}_IN_HAND"])
        proc, topo, mapping = engine(self.budget)
        choices = {key(a, state, topo, mapping): a for a in actions}
        if self.pending is not None:
            gid, target = self.pending
            self.pending = None
            if gid == game.id and target in choices:
                return choices[target]
        s = state_from_game(game, topo, batch_dim=False)
        p = int(s.current)
        phase = {
            "BUILD_INITIAL_SETTLEMENT": 2 if s.settlements_left[p] == 5 else 4,
            "BUILD_INITIAL_ROAD": 3 if s.roads_left[p] == 15 else 5,
            "MOVE_ROBBER": 15,
            "PLAY_TURN": 100 if s.has_rolled[p] else 6,
        }[prompt]
        if s.road_building:
            phase = 13 if s.free_roads == 2 else 14
        print(encode(s, phase, topo, mapping), file=proc.stdin, flush=True)
        answer = tuple(map(int, proc.stdout.readline().split()))
        if not answer:
            raise RuntimeError("SmartSettlers Java process exited")
        self.searches += 1
        if answer[0] == 8:
            self.pending = (game.id, (13, *answer[1:3]))
        if answer[0] == 10:
            answer = (10, *sorted(answer[1:3]))
        for code, action in choices.items():
            if code == answer[: len(code)]:
                return action
        # Java's rules differ (e.g. finite bank). Record any substitution.
        self.fallbacks += 1
        return choices.get((5,), actions[0])
