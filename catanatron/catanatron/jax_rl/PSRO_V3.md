# Four-player PSRO from v1 to v3

The web app defaults to a human and three PSRO v3 players on BASE. The existing
two-player PSRO and PPO levels are separate models. The server loads the greedy
mixture in `agents/psro-v3/`. Each bot samples one network for the game.
The shipped manifest and 15 networks suffice for inference without local runs.

## Architecture history

All three runs used a JAX graph actor-critic with 48 hidden units and three
message-passing rounds. The actor scores settlements and cities at intersections,
roads on edges, robber targets on tiles and other actions globally. A value head
estimates the outcome. PPO trains each new response and PSRO retains the frozen
responses as opponents. All runs used 256 parallel games, 128-ply rollouts,
20% self-play and a scripted heuristic in the starting population.

| Run | Starting weights | Response budgets | Wins vs three JSettlers bots |
| --- | --- | --- | --- |
| v1 | Widened two-player PSRO | 32M + 11 ? 24M plies | 43.4% |
| v2 | Final v1 response | 12 ? 24M plies | 42.3% |
| v3 | Final v2 response, with v1 final and v2 response 09 as additional opponents | 12 ? 24M plies | 45.3% (136/300) |

**v1** added per-opponent observations and robber victim choices. New feature
weights started at zero. The old trainer sampled four opponent groups every
five PPO updates. One policy filled all three opposing seats in each group.
Evaluation counted games completed in 1,600 plies across 512 environments.
Regret matching used the antisymmetric part of the pairwise payoff matrix.
That comparison cannot directly measure play against three different policies.

**v2** retained that architecture and solver. It retrained after corrections to
Longest Road, roads ending at opposing settlements, victory timing and bank
shortages. See the [round-by-round record](PSRO4_V2.md).

**v3** kept the network size and changed opponent sampling, inference and
evaluation as described below. In independent four-player games with two seats
per version, v3 seats won 2,120/4,096 against v2 (51.8%) and 2,258/4,096
against v1 (55.1%). The baseline there is 50%. The JSettlers baseline is 25%.
The three-point JSettlers gain over v2 alone is inconclusive at 300 games each.

## Running v3

From the repository root in WSL, use `bash train-v3.sh --check` then
`bash train-v3.sh`. The recipe uses the three seeds bundled in the v3 directory
and resumes `runs/gpu/psro4_v3`. The generic PSRO command also runs v3.
Only v3 training runs resume. Historical populations remain readable for
benchmarking, including the optional GPU comparisons that require local runs.

## Training and evaluation

- A padded bank of frozen networks stays on the JAX device. Each ply gathers
  only the acting member's parameters. The PPO loss still uses learner actions.
- By default 20% of environments use self-play (rounded to whole games).
  In other games each opponent seat independently draws from a mixture at
  reset and keeps that opponent across PPO updates. The default shares are 15%
  uniform ordinary networks, 20% skill specialists and 10% scripted bots.
  The remaining 55%, plus any absent category's share, follows the meta-strategy.
  Skills require compatible skill checkpoints and inputs.
- Pairwise evaluation starts with a pilot and adds games for close or high-weight
  matchups. V3 finishes each game, including draws at the engine limit.
  `--eval-envs` sets the target per pair and the batch size.
- In 1v1 the solver uses the antisymmetric payoff matrix. For 3 or 4 players,
  the pairwise matrix initializes regret matching. Each update evaluates each
  candidate against independently drawn opponents. The solver averages
  strategies over `--meta-batches` updates (default 8). A fresh batch estimates
  unilateral gains. This sampled maximum is noisy and can be biased upward.
  It only compares policies in the current population. Increase the evaluation
  batch as the population grows to keep games per candidate high.
- `population.json` stores `strategy` for stochastic play and `greedy_strategy`
  for greedy play. Both include any selected bots. The response score uses the
  previous stochastic strategy, before adding training diversity. The optional
  plateau rule uses approximate pairwise ratings. The member limit only removes
  unused networks and can be exceeded when many have positive weights.
- Resume restores the saved population, configuration checks, random keys and
  completed responses. An interrupted response restarts from its beginning.
  Use a training manifest for resume. The web copy contains only inference data.

## Short validation on the RTX 4050 Laptop GPU

Historical comparison before retirement of the old trainer.
Four players, BASE, 48 hidden units, 3 rounds, 256 environments, 128 plies,
52 self-play games, four frozen v2 networks and no scripts. Both paths used
two warmups and five timed PPO updates synchronized on device.

| Update loop | Simulated plies/s | Completed games | Last learner share |
| --- | ---: | ---: | ---: |
| v2 | 30,169 | 571 | 40.5% |
| v3 | 41,482 | 572 | 40.4% |

This single short comparison measured about 37% higher throughput. It excludes
compilation, pool management between phases, evaluation and checkpoint writes.
End-to-end speed depends on evaluation budget, mixture and hardware load.

A separate four-player smoke run starting from v2 br_11 completed six updates
and wrote its first response. Its 32-game payoff was +0.042 with standard
error 0.108. Greedy selection retained the warm start. This is insufficient
evidence of improved strength. The smoke run preceded the final alignment
of scripted greedy actions with the engine and reuse of the evaluation bank.

## Experiments

- A larger `--hidden` value can widen a v3 `--init-from` network with compatible
  rounds and features. Fresh channels initially have zero influence on old
  outputs. Additional seed members still need the target width.
- `JAXSEARCH:PATH:4` uses the greedy agent's build type and ranks up to four
  locations by the successor value plus a small policy preference. Other actions
  use the ordinary greedy decision. Search is off by default.
- `python -m benchmarks.gpu --v3 RUN_DIR` compares a compatible four-player
  48x3 BASE run against v2 in both directions. Use a separate output directory
  per run. Check individual responses as well as the selected mixture, then
  validate in the Python engine against external opponents before promotion.
