# PSRO: what the runs show, how to improve them, and skill learning

This covers three things:

1. **An analysis of the four PSRO runs so far:** how they converged, where their time
   went, and how their members did in the engine.
2. **The changes that analysis points to.** They are now options in `psro.py` and `ppo.py`.
3. **A skill learning setup:** one network that can play several styles, which PSRO can
   use as population members and as styles for new responses.

Nothing was trained for this document. The analysis is from runs already in `runs/`,
measured on 5 November 2026 with `analyze_psro.py`. The training plans are ready to run
as [recipes](#5-training-recipes).

`F` is the engine's `ValueFunctionPlayer` and `AB:2` is `AlphaBetaPlayer` at depth 2.
Payoffs are +1 for a win and -1/(P-1) for a loss, so 0 means even with the table.

## Summary

- **The meta-game is a ladder.** One rating per member explains 76–98% of each GPU run's
  payoff matrix. What's left over is about the size of the evaluation noise. A mixture
  can only beat its best member when strategies beat each other in a cycle, so PSRO has
  had nothing to mix. It reduces to training the newest network for longer.
- **No single round's gain can be measured.** At most 1 of 11 rounds per run beat its
  mixture by more than twice the noise. The ratings still rose slowly over each run, so
  progress was real, just smaller per round than the noise.
- **Mixture members play the same in the engine.** The members of the 4-player v2
  mixture won 59.0–60.1% against `F`, and the mixture 59.5%. The Nash weights don't
  predict engine strength.
- **Progress in the simulator didn't carry over.** v2 rose from +0.54 to +0.61 against
  the simulator's heuristic bot, but scored the same as v1 against `F`.
- **Evaluation time grows with the population.** It went from 1.1 to 3.4 minutes per
  round in v2, and took 10–23% of each run.
- **What was built:**
  - **Changes from the analysis:** a rating-based stop (`--patience`), a population cap
    (`--max-members`), seed members (`--seed-member`), learning-rate restarts for PPO
    (`--lr-cycles`), and a measured standard error saved for every response.
  - **Skills:** `skills.py` adds skill-conditioned training (`ppo.py --skills`). PSRO
    can be seeded with every skill (`--seed-skills`) and can train each response in a
    skill's style (`--response-skills cycle`).
  - **Six recipes** run each experiment end to end (`recipes.py`).

## 1. How the PSRO agents performed

### The runs

| Run | Players | Start | Responses | Games per payoff entry | Engine result |
| --- | --- | --- | --- | --- | --- |
| `runs/psro` (CPU) | 2 | scratch | 12 x 4M steps | about 290 | 61.5% vs `F` |
| `runs/gpu/psro` | 2 | GPU PPO, 200M steps | 12 x 16M | about 1,400 | 74.6% vs `F`, 76.6% vs `AB:2` |
| `runs/gpu/psro4` (v1) | 4 | GPU PSRO widened to 4 players | 32M + 11 x 24M | about 1,770 | 60.5% vs `F`, 53.3% vs `AB:2`, 43.4% vs JSettlers |
| `runs/gpu/psro4_v2` (v2) | 4 | v1, under the corrected rules | 12 x 24M | about 1,850 | 59.5% vs `F`, 57.7% vs `AB:2`, 42.3% vs JSettlers |

An equal player wins 50% of 1v1 games and 25% of 4-player ones. v1's engine results are
from its rerun under the corrected rules. JSettlers games run under the JSettlers
server's own rules. Games per entry are estimated from each run's training log, from
the game length and the evaluation size.

To reproduce any section below:

```bash
python -m catanatron.jax_rl.analyze_psro runs/gpu/psro4_v2 --log runs/gpu/psro4_v2_train.log \
    --engine F=runs/gpu/psro4_v2_eval/PSRO4-v2__F.jsonl
```

### The meta-game is a ladder

`analyze_psro.py` splits each run's meta-game, `(payoffs - payoffs.T) / 2` over the
network members, into two parts:

- a **transitive part**, one rating per member, with `meta[i, j]` approximated by
  `r_i - r_j`;
- a **cyclic part**, everything else.

Only the cyclic part gives a mixture something its best single member can't do.

| Run | Transitive share | Cyclic part (RMS) | Noise per entry | Final mixture's effective size |
| --- | --- | --- | --- | --- |
| CPU 1v1 | 43% | 0.046 | 0.059 | 4.3 |
| GPU 1v1 | 76% | 0.024 | 0.027 | 2.7 |
| 4-player v1 | 98% | 0.008 | 0.010 | 1.0 |
| 4-player v2 | 84% | 0.009 | 0.009 | 2.8 |

In every run the cyclic part is no bigger than the noise, so it is most likely noise. The
CPU run looks the least transitive only because its payoffs are the noisiest. Its
mixture's larger spread is noise too. Each response starts from the one before, so the
population is one line of near-identical networks.

### Single rounds can't be measured, but ratings climb

| Run | Gain after round 0: mean | Spread (SD) | 2 x SE | Rounds above 2 x SE | Rating change per member |
| --- | --- | --- | --- | --- | --- |
| CPU 1v1 | +0.021 | 0.029 | 0.118 | 0 of 11 | +0.0058 |
| GPU 1v1 | +0.018 | 0.026 | 0.053 | 0 of 11 | +0.0069 |
| 4-player v1 | +0.010 | 0.011 | 0.027 | 1 of 11 | +0.0087 |
| 4-player v2 | +0.004 | 0.017 | 0.027 | 1 of 11 | +0.0035 |

The **gain** is how much a new response beat the mixture it trained against, and the
standard error (SE) is for one payoff entry.

**Single rounds:** telling a +0.01 gain apart in 4-player games would take about
13,000 games per entry, seven times the current number.

**Across the run:** ratings pool every entry, so they show the climb. v1 rose from
-0.112 (its widened starting point) to +0.044, and v2 from -0.019 to +0.014. v2 started
from v1's last member, so it had less left to gain.

### Members play the same in the engine

| Run and opponent | Members (weight: engine win rate) | Mixture |
| --- | --- | --- |
| v2 vs `F` | br_09 (18%): 59.2%, br_10 (41%): 60.1%, br_11 (42%): 59.0% | 59.5% |
| v2 vs `AB:2` | br_09: 53.1%, br_10: 56.9%, br_11: 60.5% (49–137 games each) | 57.7% |
| GPU 1v1 vs `F` | br_07 (12%): 70.9%, br_08 (39%): 75.0%, br_11 (48%): 75.3% | 74.6% |
| GPU 1v1 vs `AB:2` | br_07: 78.6%, br_08: 77.4%, br_11: 75.7% | 76.6% |

The members' 95% intervals overlap in every row. The largest gap is br_07 in the 1v1
run, about 4 points below the other two against `F`. The mixture plays like any one of
its members.

### Simulator progress didn't carry over

Against the simulator's heuristic bot, v2's responses went from +0.55 (rounds 0–4) to
+0.61 at br_07, then settled between +0.58 and +0.60. In the engine, v2 and v1 were
level: 59.5% against 60.5% vs `F` (paired difference -1.0%, -4.9 to +2.9). The heuristic
bot is the only outside opponent inside training, and it's too weak to track engine
strength: the agents beat it about 69% of the time at a 4-player table.

### Evaluation time grows with the population

Each new member plays every existing member: once in 1v1, and in both directions with
more players.

- **v2 (4-player):** evaluation took 1.1 minutes in round 0 and 3.4 in round 9, against
  about 8.3 minutes of training per round. Overall it was 23% of the run, not counting
  the laptop's 27-minute standby in round 10.
- **The others:** 20% of v1, 13% of the CPU 1v1 run and 10% of the GPU 1v1 run.

For more than 12 rounds, or with more games per entry, evaluation would soon cost as
much as training.

### PSRO compared with PPO

In 1v1, GPU PSRO beat GPU PPO by 5 points against `F`, but it started from that PPO
agent and trained 192M steps more. Each of its responses also restarts the
learning-rate schedule. Head to head, PSRO won only 52.4% (50.8–53.9) against PPO.
Nobody has yet tested whether the mixtures add anything over training longer with
restarts.

## 2. How to improve them

These are in order of expected value. Each is now a flag, and a recipe runs it.

1. **Make the population diverse before adding rounds.** A ladder gives the mixture
   nothing to do, and a single line of networks can only be a ladder. The new options
   bring in different strategies from the start:
   - `--seed-member NAME=PATH`: other agents, such as v1 and the widened 1v1 agent;
   - `--seed-skills`: every skill of a skill network ([section 4](#4-psro-with-skills));
   - `--response-skills cycle`: responses trained in different styles.

   A JAX port of `F` would add a strong training opponent (IMPROVING.md, item 5). It
   is still the largest open task.
2. **Stop on ratings, not on single rounds.** `--patience N` stops once the newest
   response rates no more than `--min-gain-se` (default 2) standard errors above the
   best response from N rounds before.

   Replayed on the existing runs, `--patience 4` would not have stopped v2, and would
   have stopped v1 after 10 of 12 responses and the GPU 1v1 run after 11. Smaller
   values stop too early while the population is small: `--patience 2` would have
   stopped v2 after 3 responses. Use 4. With the CPU run's small evaluations, it would
   have stopped after 5 responses, so keep evaluations large.
3. **Cap the population.** `--max-members 8` drops the oldest networks with no mixture
   weight, so evaluation time stops growing. In a ladder, old low-rated members say
   little about new ones. Dropped members' files stay on disk.
4. **Measure payoffs more precisely.** `--eval-envs 1024` (from 512) cuts the noise per
   entry from 0.013 to about 0.009 in 4-player games. At most, it doubles evaluation
   time. With the cap, that is up to about 3 more minutes per round once the
   population is full.
5. **Pick the final agent in the engine.** The members played the same, and their Nash
   weights didn't predict engine strength. After a run, play the last few members
   against `F` (`tournament.py --agent br_11=RUN/br_11.npz:1 ...`). Ship the best one,
   or the mixture if none stands out.
6. **Find out what PSRO adds over PPO.** The `ppo4-restarts` recipe runs plain PPO from
   v1's starting point for v1's 296M steps, restarting the learning-rate decay 12 times
   (`--lr-cycles 12`). If it matches v1, the mixtures added nothing so far.
7. **Measure how exploitable v2 is.** The `exploit-v2` recipe trains one response
   against v2 alone, then plays it at a table of three v2s in the engine. A win rate
   well above 25% shows a weakness, and the exploiter is then a good new member.
8. **Try a wider network.** The network has 36K parameters and `hidden` 48 has never
   changed. A wider one can't be warm started, so compare it on equal wall-clock time
   (IMPROVING.md, item 6).

Responses still start from the previous one by default. `--response-init init`
restarts each from the warm start instead, which gives more independent members, at the
cost of each response's head start.

## 3. Skill learning

### What a skill is

A skill is a style the network is told to play. Each seat of each game gets a skill ID:

- **Input:** the network sees the skill as a one-hot input at the end of its global
  features.
- **Reward:** in training, the seat's reward includes a style bonus for its skill on top
  of the win reward. The bonus is potential-based, like the VP shaping: it pays for
  every change in the style's features, so over a game it adds up to `style_scale` times
  the style's features at the end. A win is still worth 1, so every skill still plays
  to win, in its own way.

One network learns all the skills at once and shares what they have in common. Skill
-1 means no skill: no input and no bonus.

### The built-in skills

| Skill | Style bonus (feature / scale) |
| --- | --- |
| `balanced` | none: plays only to win |
| `expand` | settlements / 5, plus half of roads / 15 |
| `cities` | cities / 4 |
| `roads` | longest road length / 10, plus holding Longest Road |
| `army` | knights played / 5, plus holding Largest Army |
| `devcards` | development cards bought / 8 |
| `ports` | ports settled / 3 |

Each feature is scaled to about 0–1 over a game. With the default `--style-scale 0.25`,
a fully reached style is worth a quarter of a win. Add skills in `skills.SKILLS`. The
features available are in `skills.FEATURES`.

### Training

```bash
python -m catanatron.jax_rl.ppo --run-dir runs/gpu/skills4 --num-players 4 \
    --skills balanced,expand,cities,roads,army,devcards,ports \
    --init-from runs/gpu/psro4_v2/br_11.npz --timesteps 100000000
```

- **Skill draws:** every seat draws a skill uniformly at random when its game starts.
  That covers self-play seats, the learner and the frozen past selves it plays.
- **Warm start:** `--init-from` gives the new skill inputs zero weights. Every skill
  starts out playing exactly as v2, and the style bonuses pull them apart.
- **Mixed setups:** a 1v1 checkpoint can be widened and given skills in one step.
- **Checkpoints** record their skill names, and loading checks they match.

### Checking that the skills differ

```bash
python -m catanatron.jax_rl.skills report runs/gpu/skills4/latest.npz
```

This plays each skill in one seat, with the same network and no skill in the others,
and prints its win rate and average end-of-game features. Trained skills should differ
in their own feature: more cities for `cities`, a longer road for `roads`. They should
also keep a win rate near the no-skill row. A skill that wins much less is chasing its
bonus instead of winning, so lower `--style-scale`.

### Playing a skill

Add `@SKILL` to a skill network's path anywhere a JAX agent goes:

```bash
catanatron-play --players=JAX:runs/gpu/skills4/latest.npz@roads,F,F,F --num=100
python -m catanatron.jax_rl.tournament --num-players 4 --run-dir runs/gpu/skills4_eval \
    --agent roads=runs/gpu/skills4/latest.npz@roads:1 --vs F=400
```

### Choices and limits

- **The styles are designed by hand.** That makes them easy to read and to test with the
  report. An alternative is to discover skills, rewarding each skill for being
  recognisable from its play, as DIAYN does. That needs a second network, and nothing
  shows yet that the hand-made styles fall short.
- **The style bonus isn't zero-sum,** unlike the win reward and VP shaping. This only
  matters for PPO's value targets, which already handle shaped rewards.
- **Skills are drawn uniformly.** A skill that is hard to play well gets the same share
  of games as an easy one.

## 4. PSRO with skills

A network member of the population is now a network plus the skill it plays with. Several
members can share one network:

- **Seeding:** `--seed-skills runs/gpu/skills4/latest.npz` adds one member per skill
  (`skill_roads`, `skill_cities` and so on), all sharing the skill network.
- **Response styles:** `--response-skills cycle` trains response i with skill
  `i mod K`. The response plays with that skill input, and its reward includes that
  skill's style bonus. Use a smaller `--style-scale` here, such as 0.1, so each response
  is still mostly a best response. `--response-skills NAME` keeps one skill, and `none`
  trains plain best responses.
- **Skills during play:** evaluation gives each side its own skill, and so does
  training: the response plays its skill, and each sampled opponent plays its member's
  skill.
- **Saved data:** `population.json` records each member's skill (`skills`) and the
  network's skill names (`skill_names`). Loading a run directory as a player plays
  each member with its own skill.
- **Other agents:** networks without skills, such as v2 as a seed member, get
  zero-weight skill inputs, so they play exactly as before.

The `psro4-skills` recipe puts this together. It starts from the skill network, with its
seven skills and v2 in the population, and runs two cycles of seven styled responses.

**What would show it worked:**

- **A less transitive meta-game:** the cyclic part is clearly above the noise, so the
  transitive share falls well below 80%.
- **A spread-out mixture:** an effective size above 3, with weight on more than one
  style.
- **A stronger agent:** an engine or JSettlers result at least as good as v2's.

If the meta-game stays a ladder even with seven styles, the styles are too alike or too
weak to matter. Then the strength has to come from elsewhere: stronger opponents and a
bigger network.

## 5. Training recipes

`recipes.py` runs each experiment end to end: training on the GPU (in WSL on Windows),
then measuring on the CPU. Each stage has its own log in `runs/recipes/<recipe>/`, is
retried 3 times if it crashes, and resumes when rerun. Nothing trains until `run`.

```bash
python -m catanatron.jax_rl.recipes list             # what each recipe tests
python -m catanatron.jax_rl.recipes show skills-4p   # the exact commands
python -m catanatron.jax_rl.recipes check            # parse every training stage's flags
python -m catanatron.jax_rl.recipes run skills-4p
python -m catanatron.jax_rl.recipes run psro4-skills --from engine
```

| Recipe | Stages | Estimated time | Tests |
| --- | --- | --- | --- |
| `psro4-tuned` | train, engine, jsettlers | 2.5–4 h GPU, then about 1 h CPU | items 1–4 of section 2, without skills |
| `skills-4p` | train, report, engine | about 45 min GPU, then about 30 min CPU | whether 7 distinct styles emerge from v2, and how strong each is |
| `psro4-skills` | train, engine, jsettlers | 3–3.5 h GPU, then about 1 h CPU | PSRO with skills (section 4). Run after `skills-4p` |
| `ppo4-restarts` | train, engine | about 2 h GPU, then about 50 min CPU | whether PSRO beats PPO with restarts at equal steps |
| `psro-1v1-retrain` | train, engine | about 1.5 h GPU, then about 1 h CPU | the 1v1 Hard agent retrained under the corrected rules |
| `exploit-v2` | train, engine | about 20 min GPU, then about 10 min CPU | how exploitable v2 is |

The times are estimates from the runs so far: 45,000–50,000 training steps/s on the
RTX 4050 Laptop GPU when plugged in, and the last engine tournament's speed on the CPU. Set
`CATAN_WSL_DISTRO`, `CATAN_WSL_USER` and `CATAN_WSL_PYTHON` if your WSL setup differs
from the defaults. Keep the laptop plugged in with the lid open: closing it suspended
the v2 run for 27 minutes.

A suggested order, by what each result tells you:

1. **`exploit-v2` and `skills-4p`:** cheap, and both tell you what the population is
   missing.
2. **`psro4-skills` or `psro4-tuned`:** whichever the first results favor.
3. **`ppo4-restarts`:** run alongside, to know whether PSRO itself is worth keeping.

## 6. What changed in the code

**New files:**

| File | Purpose |
| --- | --- |
| `skills.py` | Skill definitions, style bonuses, and the `report` and `list` commands |
| `analyze_psro.py` | The analysis in section 1, for any PSRO run |
| `recipes.py` | The training plans in section 5 |
| `tests/jax_rl/test_skills.py` | Tests for everything below |

**Changed files.** Without skills or the new flags, every changed file behaves exactly
as before. The parity and training tests still pass.

| File | Change |
| --- | --- |
| `env.py` | `State.skill`: a skill per seat, or `None` without skills. `CatanEnv(skills=...)` draws skills at reset and adds style bonuses to the rewards |
| `obs.py` | `feature_sizes(num_players, num_skills)`. The skill one-hot ends the global features |
| `network.py` | `adapt_params` also adds zero-weight skill inputs. `players_of` and `skills_of` read a network's shape |
| `checkpoint.py` | Checkpoints record their skill names |
| `ppo.py` | `--skills`, `--style-scale` and `--lr-cycles`. `Trainer.skill_plan` sets each game's skills. `build_parser()` for the recipes |
| `psro.py` | Members with skills, `--seed-member`, `--seed-skills`, `--response-skills`, `--response-init`, `--patience`, `--max-members`, and a measured SE per response. `--scripted-population ""` now works |
| `evaluate.py` | Arena matches take a skill for each side |
| `jax_player.py` | `PATH@SKILL`, and each member's own skill in PSRO runs |
| `bridge.py` | Handles the empty skill field of engine games |
