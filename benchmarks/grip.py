"""CatanGRIP checkpoint and search adapters for the older Player interface."""

from functools import lru_cache
import sys
import numpy as np
from catanatron.models.player import Player
from .setup import source


@lru_cache(None)
def load(variant):
    import torch
    import catanatron.players as players

    path = source("catangrip")
    torch.set_num_threads(1)
    # This engine has CLI registration instead of upstream's REGISTRY.
    previous = getattr(players, "REGISTRY", None)
    sys.path.insert(0, str(path.resolve()))
    players.REGISTRY = {"IL", "LA", "TS"}
    try:
        from catangrip.search.turn_search import TurnSearch, _model, _log_policy
    finally:
        sys.path.pop(0)
        if previous is None:
            del players.REGISTRY
        else:
            players.REGISTRY = previous
    checkpoint = {"ppo": "ppo_v3/policy.pt", "imitation": "gnn_imitation/best.pt"}[
        variant
    ]
    return _model(str(path / "models" / checkpoint)), TurnSearch, _log_policy


class Grip(Player):
    """GRIP:ppo:3 for published turn search. Depth 0 is policy only."""

    def __init__(self, color, variant="ppo", depth="3"):
        super().__init__(color)
        self.variant, self.depth = variant, int(depth)
        if self.depth not in (0, 1, 2, 3):
            raise ValueError("Search depth must be 0 to 3")
        load(variant)

    def decide(self, game, playable_actions):
        if len(game.state.colors) != 4:
            raise ValueError("CatanGRIP requires 4 players")
        actions = list(playable_actions)
        if len(actions) == 1:
            return actions[0]
        model, search, policy = load(self.variant)
        if self.depth:
            scores = search(model, self.color, 0.25, 8, self.depth).root_scores(
                game, actions
            )
        else:
            scores = policy(model, game, self.color, actions)
        return actions[int(np.argmax(scores))]
