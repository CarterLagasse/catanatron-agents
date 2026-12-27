# Agent benchmarks

## Joint 48M and 72M checkpoints

From Git Bash or WSL, run `bash benchmark-joint.sh`. It reads both milestone
directories from `runs/gpu/psro4_v3_joint/` and the original `agents/psro-v3/`.
CUDA runs 10,000 games per matchup. Each new checkpoint plays one seat against
three original v3 seats. The direct 48M vs 72M series assigns two seats to each
version. All seats act independently. Windows Python runs 1,000 hidden-information
games against three Smart robots per checkpoint on the local JSettlers server.

Follow `runs/benchmarks/joint/gpu.log` and the individual `48M/games.log` and
`72M/games.log` under the same directory. The final summary is `report.md`.
Rerun to reuse completed GPU batches and completed robot series. An interrupted
robot series starts over. Use `bash benchmark-joint.sh --smoke` for a separate
56-game integration check in `runs/benchmarks/joint-smoke/`.

Run from the repository root. Start with a single game per matchup. The runner
uses the Python BASE engine with a 10-point target and shuffled seats.
Results stay in `runs/benchmarks/`. No benchmark installs anything in the web app.

## Setup

Use Python 3.12, Git and a JDK (17 or newer for SmartSettlers). Set JAVA_HOME
to your JDK if java and javac are not on PATH. The existing local environment
already contains the Python dependencies.

```sh
python -m pip install -e ".[gym,jax]" "torch>=2.6" stable-baselines3 sb3-contrib pyarrow
python -m benchmarks.setup
python -m benchmarks sb3 --list
python -m benchmarks sb3
```

Setup fetches the pinned [CatanGRIP](https://github.com/catangrip/catangrip/tree/6099af44024409d6ffe4e51e3c789d32686b6f29)
and [STAC SmartSettlers](https://github.com/sorinMD/StacSettlers/tree/8185c5e8fb3d8feee5557e83d398423d92d9cc38/src/originalsmartsettlers)
sources into the ignored `runs/benchmark_sources/` directory. To install only one,
use `python -m benchmarks.setup catangrip` or `python -m benchmarks.setup stac`.
Only the original SmartSettlers Java classes are compiled. DeepCatan's LFS
weights are unrelated and skipped. HexMachina and JSettlers use the existing
[versioned downloads and adapters](../catanatron/catanatron/sota/README.md).
Only use trusted source checkouts and model archives. SB3 loading can execute
serialized Python code.

## Presets

| Command suffix | Candidates | Opponents | Seats |
| --- | --- | --- | --- |
| `sb3` | Three historical top-level ZIPs | F and AB:2 | 2 |
| `sb3 --all-sb3` | Every ZIP under ppo_agents, including training snapshots | F and AB:2 | 2 |
| `sb3-hex` | Three historical ZIPs | HexMachina GPT, Mistral and Claude | 2 |
| `duel` | Bundled PSRO Hard and PPO Hard | F, AB:2 and all three HexMachina variants | 2 |
| `hex` | All three HexMachina variants | F and AB:2 | 2 |
| `four` | Local PSRO4 v2 and CatanGRIP | 3 F, 3 AB:2, mixed F + AB:2 + W | 4 |
| `grip` | Imitation and PPO, each with policy only, one-step and turn search | 3 F and 3 AB:2 | 4 |
| `smart` | SmartSettlers UCT at 1,000 and 10,000 simulations | 3 F and 3 AB:2 | 4 |

F is ValueFunction, AB:2 is depth-two AlphaBeta, W is weighted random, R is
random. The local ZIPs and PSRO4 run are ignored by Git. A fresh clone can use
`duel` or `grip` without those files. Use paths relative to the repository root.
The archived SB3 policies have 614 inputs and 332 actions and play two-player
BASE only. They cannot occupy a four-player table with CatanGRIP or SmartSettlers.

## Evaluate a checkpoint

Repeat `--agent` or `--vs` to replace that side of the preset. Each candidate
plays every table. A single opponent fills all other seats. A plus joins
different opponents. A final `:1` selects greedy JAX moves. Use a new output
directory for each configuration and only one writer per directory.

```sh
python -m benchmarks sb3 --all-sb3 --games 10 --out runs/benchmarks/history
python -m benchmarks sb3-hex --vs HM:gpt --games 100 --out runs/benchmarks/legacy-hm
python -m benchmarks duel --agent JAX:runs/ppo/best.npz:1 --agent JAX:agents/psro-hard:1 --vs F --vs AB:2 --vs PPO:ppo_agents/ppo_self_ab_50_50.zip:vector:BASE:1 --games 100 --out runs/benchmarks/new-duel
python -m benchmarks four --agent JAX:runs/gpu/psro4_v2:1 --vs GRIP+F+AB:2 --vs SMART:1000+F+W --games 10 --out runs/benchmarks/mixed
```

For direct comparisons with the incumbent, include it as an opponent. For
paired differences, include both candidates against the same opponents. The
four-player even baseline is 25% only when seats have equal strength.

## Interpretation

The default is **one game per cell** for compatibility checks. Use held-out
seeds and fix the game count before a strength evaluation. At 1,000 independent
games the worst-case 95% margin for a single win rate is about 3.1 percentage
points. Treat multiple pairwise intervals as exploratory.

The manifest records seats, seeds, specs and checkpoint hashes. Each completed
game appends to a JSONL file. Repeat the exact command to resume. After a change
to engine code or dependencies, start a fresh directory. The report contains
Wilson intervals, paired differences, seat splits, points, elapsed gameplay
time and Java substitutions. Timing includes first-use compilation and startup.
Shared seeds match boards and seating. Different policies can consume different
random draws. Time-limited search may vary across runs.

- `GRIP` uses the authors' PPO v3 weights, prior 0.25, width 8 and depth 3.
  `GRIP:imitation:0`, `GRIP:ppo:1` and `GRIP:ppo:3` select other configurations.
  It uses the authors' feature checks and turn search on this fork's game copies.
- `SMART:1000` and `SMART:10000` use a Java subprocess. The adapter maps board
  geometry, resources, development cards and actions. The two generated source
  changes set the simulation budget and seed the action sampler. Forced moves
  bypass search. For discards it chooses the resource held most often because
  the Java game pays its entire tax at once. If search returns an unavailable
  action, the adapter ends the turn when legal or uses the first legal action.
  Review substitution counts before interpreting results.
- In the Python engine SmartSettlers receives the actual hands and deck order.
  CatanGRIP simulates moves on game copies with the actual deck. These are
  engine-access comparisons with different information and compute budgets.
  Do not present them as hidden-information results or paper reproductions.

## Separate JSettlers track

The JSettlers robots run inside their own rules server. They cannot fill
individual seats in Python lineups. The wrapper registers both external
adapters before launching the existing bridge. Use a private, firewalled
environment because the server listens on all interfaces with debug enabled.

```sh
python -m benchmarks.jsettlers --players 2 --player PPO:ppo_agents/ppo_self_ab_50_50.zip:vector:BASE:1 --num 10 --check-tracking
python -m benchmarks.jsettlers --players 4 --player GRIP --num 10 --check-tracking
python -m benchmarks.jsettlers --players 4 --player SMART:1000 --num 10 --check-tracking
```

The bridge prints its own summary. Use `--log-dir` for protocol logs. Keep
hidden and fully observable matches separate. Review tracking mismatches,
declined moves, timeouts and abandoned games before comparing agents.

## December GPU tournament

See [the tournament results](RESULTS_2026-12-24.md). The dedicated GPU command
runs six two-player JAX models and two four-player populations. It requires
a CUDA-enabled JAX environment and the local 4-player runs listed in
`gpu.py`. It stops if JAX cannot find a GPU. Run from the repository root
inside the existing WSL environment.

```bash
export PYTHONPATH=catanatron XLA_PYTHON_CLIENT_PREALLOCATE=false
/root/catan-gpu/bin/python -m benchmarks.gpu
/root/catan-gpu/bin/python -m benchmarks.gpu --finals --games 4096 --seed 24122027
```

The GPU evaluates 256 independent games per batch. It selects each seat's
network at the beginning of the game, batches the active policies at every
move, and retains terminal results until the last game finishes. Reruns
reuse completed batches. For a new event use a new `--out` directory for
both commands. The finals matchups are fixed to the December finalists.

In the Windows virtual environment, run the companion Python engine track
and validate both sets of raw game records before generating the Markdown
report. These two commands use the December output paths.

```powershell
venv/Scripts/python.exe -m benchmarks.engine_track
venv/Scripts/python.exe -m benchmarks.report
```

The companion track runs four concurrent CPU processes. It includes
AlphaBeta, ValueFunction, historical SB3, HexMachina, CatanGRIP and
SmartSettlers. The separate JSettlers server is outside this tournament.

## Four-player v3 tournament

Run from the repository root in WSL with Windows interop, the Windows project
virtual environment and the JAX GPU environment available.

```bash
bash benchmark-v3.sh
```

This uses the greedy deployment mixture from `runs/gpu/psro4_v3`. The GPU
compares v3 with v2 and v1. Each comparison includes 4,096 games with two
seats per version, then 1,024 per direction with one focal seat. The Windows
track runs 300 games on a separate JSettlers server, 100 against ValueFunction,
32 against AlphaBeta and two shorter mixed tables. Keep TCP port 8893
firewalled from other machines while the JSettlers debug server is active.

Results are under `runs/benchmarks/psro4_v3`. Rerunning the command reuses
completed GPU batches and Python games. An interrupted JSettlers series starts
over. Its server chooses its own random games. Use the following commands in
a second WSL terminal to monitor progress or rebuild the final report.

```bash
tail -F runs/benchmarks/psro4_v3/{gpu,engine/jsettlers}.log
./venv/Scripts/python.exe -m benchmarks.v3_report
```
