# Simulator and PPO performance

Run from the repository root with the package installed in editable mode.

```sh
python -m catanatron.jax_rl.benchmark --num-envs 256 --hidden 48 --rounds 3 --num-players 2 --sim-ticks 1024 --iterations 2
```

A JAX tick is one action in one environment, including opponent actions. The simulation benchmark uses uniformly sampled legal actions, chance events and automatic resets. It counts terminal games including draws and time limits. Games still in progress at the end contribute ticks only. Use a longer horizon for games/s, especially with four players.

PPO includes rollout, advantage estimation and optimization. The benchmark excludes compilation, checkpoint writes and periodic evaluation. Both loops synchronize device work before stopping the clock. The component timings are best-of-five microseconds per position on opening states. The gradient uses a synthetic loss and now takes observations as runtime inputs. Component times should not be added to predict training throughput.

## Historical measurements

| Workload | Rate | Evidence |
| --- | ---: | --- |
| Python BASE, four random players | 61.5 games/s, 71,600 action ticks/s | Upstream branch commit cc78cfd, RUST_IMPLEMENTATION_PLAN.md, eight games in 130.12 ms |
| Legacy PPO first_agent | ~127 model timesteps/s | Local checkpoint interval from iter_200 to iter_5000 |
| Legacy PPO ppo_self_ab_50_50 | ~117 model timesteps/s | Local checkpoint interval from iter_200 to iter_1000 |
| JAX CPU opening step | 8.0 microseconds/position | runs/benchmark_cpu_20261103.log, excludes legal masks and action sampling |
| JAX CPU PPO | 2,706 ticks/s | Same November benchmark, Core Ultra 7 155H |
| JAX PPO training logs | 2,402 CPU and 38,800 GPU ticks/s | Median of consecutive step deltas divided by elapsed seconds in runs/ppo and runs/gpu/ppo metrics.jsonl |
| JAX four-player PSRO | ~48,000 training ticks/s | [Four-player report](PSRO4_V2.md), RTX 4050 Laptop through WSL |

The local runs and checkpoints may be absent from a fresh clone. Legacy rates use changes in num_timesteps and the ZIP data entry timestamps under ppo_agents/ppo_training. The intervals cover 1,260,824 timesteps in 9,924 seconds and 150,568 in 1,292 seconds. They include pauses and checkpoint overhead. Model timesteps can span multiple engine actions. The upstream Python rules, hardware and player count also differ from this fork's default JAX workload. These figures cannot establish a direct speedup.

See [CPU cost breakdown](IMPROVING.md#where-the-time-goes) and [training results](RESULTS.md). The older GPU benchmark measured 43,000 ticks/s at 256 environments and 38,000 at 1,024. Profile the target device before increasing batch size.

## December 24 CPU check

With JAX 0.12.0.1 and the command above, concurrent tests were running. Simulation reached 30,786 ticks/s and 186 games ended (21.8/s). PPO reached 1,345 ticks/s. This is a loaded-machine sample. Repeat on an idle host before drawing conclusions about regressions. The gradient (219.1 microseconds) and forward pass (93.4) dominated the individual timings compared with the opening step (6.0), mask (1.0) and encoding (6.7).

### Reset comparison

The simulator now skips board generation on ticks when no game ends. A CPU comparison against the staged implementation used 256 two-player environments, 512 ticks each, reset seed 0 and action seed 1. After compilation the order was old, new, new, old, new, old, old, new. Median throughput rose from 16,239 to 17,370 ticks/s (+7.0%). The shorter horizon favors early play, when resets are rare. An earlier 1,024-tick comparison was noisy (old 18,546 to 28,684, new 18,963 to 21,869 ticks/s). Both horizons produced identical final state arrays and game counts across versions. These measurements do not establish a PPO or GPU speedup.
