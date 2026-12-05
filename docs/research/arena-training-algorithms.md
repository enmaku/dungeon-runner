# Research: training algorithms for the Arena beyond PPO

Resolves [#41](https://github.com/enmaku/dungeon-runner/issues/41) (child of the Arena map [#35](https://github.com/enmaku/dungeon-runner/issues/35)). Researched 2026-12-04.

**Question.** Beyond **BC-anchored PPO policy training** (today's recipe), which training algorithms for imperfect-information games with 2–4 seats are feasible at this scale and worth making swappable in the **Arena**? For each candidate: does it work with more than two players, how sample-efficient is it, what does it cost on one Apple M2 / 16 GB, how hard is it to build, and can the result still be a single browser-runnable network (required for an **Arena champion**, per #35)?

## Answer

Ranked by value for effort on this hardware, for v1 and soon after:

| Rank | Algorithm | Make swappable? | >2 players | M2 cost | Single-network champion? |
|---|---|---|---|---|---|
| 1 | **BC-anchored PPO** with the Arena population as its opponent pool (league-style matchmaking) | **Yes: v1 default** | No guarantees, but works in practice in multiplayer (Pluribus-style argument) | Low | Yes |
| 2 | **Magnet-regularised PPO** (MMD; with a moving magnet it becomes "R-NaD-lite") | **Yes: v1 option**, a loss variant of PPO | Guarantees only for two-player zero-sum; the same caveat as PPO | Low, about the same as PPO | Yes |
| 3 | **Policy distillation** (population → one student) | **Yes, as an operator** rather than a full trainer | Not affected by player count (supervised learning) | Low | Yes, that is its point |
| 4 | **BC pretraining + BC anchor** (already exists) | Keep it as per-member hyperparameters (λ, β, on/off) | Evidence *favours* human anchoring in multiplayer | Low | Yes |
| 5 | **NFSP** | Later, optional | Guarantees for two-player zero-sum and potential games only | Medium: off-policy buffers, needs millions of steps | Yes (the average-policy network) |
| 6 | **IS-MCTS with a network prior, distilled (Expert Iteration)** | Later (v2 / better hardware) | Handles n players naturally (vector returns) | High: many engine steps per decision | Only the *distilled* network; search can't ship |
| ✗ | **ReBeL, Student of Games** | No | Guarantees for two-player zero-sum only; ReBeL inputs grow with infostates | Paper-scale compute far beyond an M2 | No: play requires search at test time |
| ✗ | **Full R-NaD / DeepNash** | No (take its idea through #2 instead) | Reward transform derived for two-player zero-sum | 768 + 256 TPU nodes in the paper | Yes in principle |
| ✗ | **PSRO as a trainer** | No. It *is* the Arena's outer loop; use its meta-solver ideas for matchmaking | Nash meta-solver intractable and ill-defined for 3–4 players; α-Rank instead | Medium–high | Only one member, or a distillation of the mixture |

Main points:

- **For 3–4 seats, no algorithm here has meaningful theoretical guarantees.** Every equilibrium-convergence result surveyed (NFSP, R-NaD, MMD, ReBeL, Student of Games, CFR) is for two-player zero-sum games. The strongest multiplayer precedent (Pluribus, 6-player poker) argues that self-play still works empirically ([Pluribus](#sources)). So the Arena should pick algorithms by **Arena Elo**, not by guarantees. That is exactly the empirical yardstick #35 already chose.
- **In multiplayer, who you train against matters more than which algorithm you use.** Pure self-play in 7-player Diplomacy "plays poorly with agents other than itself", while anchoring to human play and evaluating against a sampled population fixed that ([Bakhtin et al. 2022](#sources)). PSRO's authors show that independently trained policies overfit to their training partners ([Lanctot et al. 2017](#sources)). Mixed lineups drawn from the Arena population, plus the **BC anchor**, are the highest-value levers.
- **The swappable seam should be "loss + data source", not "whole trainer".** PPO, magnet-regularised PPO, R-NaD-lite and BC-anchored variants all share on-policy per-seat trajectories, a policy-value network and an action mask. They differ only in the loss and in what gets regularised toward. NFSP and search-distillation need extra pieces (replay buffers, a determinisation sampler), so they belong on a later interface version.

## Today's baseline (what "PPO with a BC anchor" actually is)

From `src/dungeon_runner/replay/ppo/` and `src/dungeon_runner/rl/` at `2ad1d30`:

- **Network**: Keras `PolicyValueModel`. An MLP trunk (default widths 512-512-512-256, LayerNorm, ReLU) with a 26-way masked policy head and a scalar value head, over an 87-dim **observation encoding** (`rl/model.py:1-33`).
- **Loss**: clipped PPO (clip 0.2, GAE γ 0.99 / λ 0.95, `ent_coef` 0.02, 4 epochs, minibatch 64) (`rl/ppo.py:41-49`). It alternates with **BC anchor** steps on a second Adam optimiser: **BC anchor CE** on human step rows (λ default 0.1) and optional **BC anchor KL** to the **frozen BC teacher** (β default 0) (`replay/ppo/trainer.py:45-88`, `:230-253`).
- **Budget**: fixed at 16 updates × 256 rollout steps, about 4k learner steps per run (`trainer.py:29-30`). The Arena's long-running daemon is a completely different regime, so today's PPO has not really been tested at scale.
- **Rollout opponent roster**: each new match samples 2–4 seats (`rollout_collector.py:30`) and a **rollout match template**: vs **Randombot** 20%, vs **BC-bot** 45%, self-play 35% (`template_sampler.py:12`). It runs on the **Python training sim**, not the **web game engine**.
- **Checkpoint selection**: the run keeps the update with the best **human-move validation masked accuracy** (`trainer.py:261-284`). #35 says human-move agreement is a diagnostic, not fitness. Arena training must select on Arena results instead.

Credit-assignment issues to fix before comparing algorithms. Any swap inherits these, and they would muddy the comparison:

1. **Losing seats usually never see the terminal −1.** The env assigns win/lose rewards to *all* seats at match end (`pettingzoo_aec.py:175-187`). But the collector records only `env.rewards[acting seat]` right after that seat's own step (`rollout_collector.py:97-102`). A learner seat that did not take the final action never gets its outcome reward. Its last stored step also has `done=False`, so GAE bootstraps into whatever row comes next.
2. **Self-play interleaves all seats into one trajectory.** In the self-play template every seat is the **learner** (`template_sampler.py:25`). Their steps are appended to one flat `RolloutBatch` (`rl/ppo.py:27-37`), and `compute_gae` walks it as a single sequence (`rl/ppo.py:52-80`). Seat A's advantage therefore bootstraps from seat B's value. Ray worker batches are also concatenated flat (`ray_workers.py:123`).
3. **Reward shaping outweighs winning.** A dungeon success pays +3.0 (`rl/rewards.py:23-24`), while a match win pays +1 and a loss −1 (`rl/rewards.py:4-6`).

Every algorithm below (PPO, R-NaD's v-trace, NFSP's per-player buffers) assumes **per-seat trajectories with per-seat terminal rewards**. That is a prerequisite for the swappable-algorithm interface.

## Candidates

### 1. Self-play PPO with opponent pools (league-style)

- **What it is.** PPO ([Schulman et al. 2017](#sources)), trained against a mixture of the current policy and past or other policies. OpenAI Five played the latest policy against itself in 80% of games and older versions in 20% ([Berner et al. 2019, §3 / App. N](#sources)). AlphaStar found that "even fictitious self-play techniques were insufficient" and that forgetting was the main weakness of self-play. Its League adds exploiter agents that target the main agents' weaknesses ([DeepMind AlphaStar blog](#sources); paper: [Vinyals et al. 2019](#sources)).
- **>2 players.** PPO has no equilibrium guarantee even for two players: in MMD's experiments, "PPO does not reliably reduce approximate exploitability over time" ([Sokota et al. 2022, deep multi-agent RL experiments](#sources)). For multiplayer, Pluribus notes that one can build toy games where self-play fails, yet "in practice self play has nevertheless been shown to do reasonably well in some games with more than two players" ([Brown & Sandholm 2019](#sources)).
- **Sample efficiency / M2 cost.** On-policy, so samples are used once. But each step is just a forward pass of a small MLP, and the game is tiny (13 monster cards, 26 action slots). A rough measurement on the maintainer's M2 (random legal actions, no network): the **Python training sim** steps at about 15–19k env steps/s single-threaded for 2–4 seats (scratch benchmark, not committed). Real throughput will be bounded by network inference and by whichever engine the Arena uses (#35 leaves engine speed open).
- **Implementation.** Already exists. Turning the **rollout opponent roster** into "sample opponents from the Arena population, weighted by Elo / win rate" (PFSP-style) is small.
- **Single network.** Yes.
- **Verdict.** v1 default. The Arena population *is* the opponent pool, which gets most of the League's benefit for free.

### 2. Regularised Nash dynamics (R-NaD / DeepNash) and its cheap cousin, magnet mirror descent (MMD)

- **What R-NaD is.** Three repeated steps ([Perolat et al. 2022, §2.2, Fig. 2](#sources)):
  1. *Reward transformation*: penalise each player by η·log(π/π_reg), and add the opponent's term.
  2. *Dynamics*: run replicator-style learning on the modified game until it reaches a fixed point.
  3. *Update*: set π_reg to that fixed point.

  DeepNash runs this model-free, **without search**, using v-trace and NeuRD. It reached a top-3 all-time ranking on Gravon in Stratego ([Perolat et al. 2022](#sources)).
- **>2 players.** The derivation and convergence results are for two-player zero-sum games ([Perolat et al. 2022, §2.2 and supplement "R-NaD in two-player zero-sum normal form games"](#sources)). In OpenSpiel's reference code the transform is applied with weight +1 for the current player and −1 for *every* other player (`_player_others`, "1 for the current player and -1 for others"). That is the zero-sum two-player form applied to n players: a heuristic, not a guarantee ([OpenSpiel `rnad.py` @ d1dcdf5d, L298-315, L803-830](#sources)).
- **Compute.** DeepNash used "768 TPU nodes used for Learners and 256 TPU nodes for Actors" ([Perolat et al. 2022, supplement](#sources)). Not reproducible here.
- **Implementation.** OpenSpiel's JAX R-NaD was **removed from OpenSpiel on 2025-05-27** ("Remove R-NaD codebase from OpenSpiel. (No longer maintained.)", commit `e165bbdd`). The last version is available at `d1dcdf5d` ([OpenSpiel history](#sources)). DeepNash also needed post-hoc "thresholding and discretization" of action probabilities to remove low-probability mistakes ([Perolat et al. 2022, §2.2 "Fine-tuning"](#sources)).
- **The cheap way to get the idea: MMD.** Magnetic mirror descent updates π_{t+1} = argmax E[q] − α·KL(π, ρ) − (1/η)·KL(π, π_t), where ρ is a "magnet" policy ([Sokota et al. 2022, eq. 10](#sources)). The authors "implemented MMD as a modification of RLlib's PPO implementation by changing the adaptive forward KL regularization to a reverse KL regularization". In self-play deep RL it beat both PPO and NFSP on approximate exploitability and head-to-head ([Sokota et al. 2022, deep multi-agent RL experiments](#sources)). They state MMD with an entropy mirror map "corresponds with KL-PPO with a flipped KL term" ([Sokota et al. 2022, related work](#sources)). They also relate it to piKL and to R-NaD's friction-FoReL lineage ([ibid.](#sources)).
  - **This maps directly onto today's recipe.** **BC anchor KL** with the **frozen BC teacher** *is* a magnet. Today's code computes the forward KL, Σ p_teacher·(log p_teacher − log p_student) (`replay/ppo/trainer.py:82`). MMD uses the reverse direction, KL(π‖ρ).
  - A uniform magnet gives entropy-regularised PPO. Periodically replacing the magnet with the current policy ("moving magnet", [Sokota et al. 2022, §H.5](#sources)) is essentially R-NaD's step 3. That gives "R-NaD-lite" with no new infrastructure.
- **Single network.** Yes.
- **Verdict.** v1 option, expressed as PPO-loss variants: `magnet ∈ {frozen BC teacher, uniform, periodic self-snapshot}`, `KL direction`, `α`. Cheap, principled for two players, and an empirical question for 3–4 seats.

### 3. Neural Fictitious Self-Play (NFSP)

- **What it is.** Each agent trains a best-response Q-network (DQN, circular buffer) and an **average-policy network** by supervised learning on its own best-response actions (reservoir buffer). It mixes the two using an anticipatory parameter η (0.1 in the paper) ([Heinrich & Silver 2016, Alg. 1 and experiments](#sources)).
- **>2 players.** Fictitious play's average strategies converge "in certain classes of games, e.g. two-player zero-sum and many-player potential games" ([Heinrich & Silver 2016, "Fictitious Self-Play" background](#sources)). A 3–4-seat winner-take-all race is neither, so there is no guarantee. The paper's experiments are all two-player poker.
- **Sample efficiency / cost.** Off-policy with replay, so samples are reused, but it trains two networks per agent and needs large buffers. In MMD's comparison, NFSP reached lower exploitability than PPO but higher than MMD at 1M–10M steps ([Sokota et al. 2022, deep multi-agent RL experiments](#sources)). Feasible on an M2 for a game this small, but it competes with the population for the budget.
- **Implementation.** Medium. OpenSpiel has maintained JAX and PyTorch versions (`open_spiel/python/jax/nfsp.py`, `open_spiel/python/pytorch/nfsp.py`; status "thoroughly tested" in [OpenSpiel algorithms](#sources)). Using them requires an OpenSpiel game wrapper or a port to the Arena's framework.
- **Single network.** Yes. The deployed policy is the average-policy network Π.
- **Verdict.** Later, optional. Its main appeal (approaching Nash in two-player zero-sum) doesn't carry over to the 3-seat headline.

### 4. Search-based methods

**ReBeL** ([Brown et al. 2020](#sources)):
- RL + search over *public belief states*. "Provably converges to a Nash equilibrium in any two-player zero-sum game".
- Its stated limitations: the input "grows linearly with the number of infostates in a public state", and its "theoretical guarantees are also limited only to two-player zero-sum games" (Conclusions).
- HUNL training used "90 DGX-1 machines, each with 8 × 32GB Nvidia V100 GPUs" for data generation (appendix). Even small Liar's Dice used one GPU and 60 CPU threads.
- Play requires running the CFR search at test time (Theorem 3).
- **Not feasible, and not single-network.**

**Student of Games** ([Schmid et al. 2023](#sources)):
- Growing-tree CFR search plus a counterfactual value-and-policy network.
- The authors write that outside two-player zero-sum "the theoretical guarantee of Nash equilibria … is less meaningful", and "In this work, we focus on the two-player zero-sum setting".
- Trained with "a similar amount of TPU resources" to an AlphaZero run with "3500 concurrent actors each on a single TPUv4". Plays with search.
- **Not feasible, and not single-network.**

**Information-set MCTS (IS-MCTS)** ([Cowling, Powley & Whitehouse 2012](#sources)):
- Searches a tree of information sets instead of determinised states. This avoids *strategy fusion*, where the search "makes the erroneous assumption that different decisions can be made" from states the player can't tell apart.
- Evaluated on Dou Di Zhu, "a three-player gambling card game", where it was on a par with determinised UCT, as well as on two-player games.
- MCTS handles n players natively by backing up a return vector. OpenSpiel's `ISMCTSBot` returns `state.returns()` and supports a network `evaluator.prior` with a PUCT child-selection policy.
- It needs a **resampler that draws a full hidden state consistent with the acting player's infostate** (`resample_from_infostate`) ([OpenSpiel `ismcts.py`](#sources)). For Dungeon Runner that means sampling unseen **dungeon pile** contents, set-aside monsters and deck order consistent with what the seat saw. The **web game engine** would have to expose this, plus cheap state cloning.

**Using search without breaking the single-network rule:**
- Run search **only at training time** and distil it into the policy network, as in Expert Iteration. There, "planning new policies is performed by tree search, while a deep neural network generalises those plans", and the network in turn guides the search ([Anthony et al. 2017](#sources)).
- Diplomacy is a 7-player precedent: the RL policy was trained to imitate a human-regularised search policy (RL-DiL-piKL) ([Bakhtin et al. 2022, App. H](#sources)). But their deployed agents still searched at test time, and search on top of plain imitation policies did *not* help on its own (App. H.2).
- Cost: every training decision costs hundreds of simulated engine steps, so this rides on the engine-speed decision.

**Verdict.** IS-MCTS as an ExIt-style training-time teacher is the only search method worth keeping on the roadmap: v2 / better hardware, with a distilled single-network champion. ReBeL and SoG are out.

### 5. PSRO and population methods

- **What it is.** Iteratively add an approximate best response (deep RL) to a meta-strategy mixture over the current population. A *meta-strategy solver* picks the mixture ([Lanctot et al. 2017](#sources)). It generalises fictitious self-play and double oracle.
- **Overfitting.** The paper introduces *joint-policy correlation* to measure how independently trained policies overfit to their partners.
- **>2 players.** Responses to equilibrium meta-strategies "overfit to a specific equilibrium in the n-player or general-sum case" ([Lanctot et al. 2017, §3](#sources)). α-Rank was proposed because "computing a Nash equilibrium for a general-sum game is known to be intractable" and has equilibrium-selection problems ([Omidshafiei et al. 2019](#sources)). OpenSpiel's `psro_v2` defaults to `meta_strategy_method="alpharank"` and also offers PRD ([OpenSpiel `psro_v2.py`](#sources)). Pluribus adds that even a computed multiplayer Nash may be unwise to play, because independently chosen equilibrium strategies need not form an equilibrium ([Brown & Sandholm 2019](#sources)).
- **Single network.** PSRO's *output* is a mixture over policies. A mixture is not one network unless it is distilled (§6) or one member is picked.
- **Verdict.** Not a per-member training algorithm. The **Arena is already a PSRO/League-shaped outer loop**. What it should borrow is the *meta-solver as matchmaking*: which population members a trainee plays against (uniform, PFSP-by-win-rate, α-Rank mass). Hand that to the arena-loop / evolution tickets.

### 6. Policy distillation from stronger population members

- **What it is.** Supervised transfer of one or more teacher policies into a student. It can make a network that "performs at the expert level" while being "dramatically smaller and more efficient", and can consolidate several policies into one ([Rusu et al. 2015](#sources)). AlphaStar used "a form of distillation throughout self-play to bias exploration towards human strategies" ([DeepMind AlphaStar blog](#sources)).
- **>2 players.** Unaffected: it imitates action distributions.
- **Cost / implementation.** Low. It is the same masked-CE / KL code the **BC anchor** already has, with a population member as teacher instead of the **frozen BC teacher**.
- **Single network.** Yes. This is the tool that turns non-exportable or search-based or mixture policies into a browser-deployable **Arena champion**. It also carries knowledge across **observation encoding** or architecture changes, alongside weight-surgery approaches like OpenAI Five's ([Berner et al. 2019, §3.3](#sources)).
- **Verdict.** Make it a first-class **operator** (teacher(s) → student architecture), usable by the evolution ticket for weight inheritance and by champion preparation.

### 7. Behaviour cloning from human replays (pretraining or anchor)

- **Evidence for multiplayer.** In 7-player Diplomacy, KL-regularising toward a human imitation policy made agents "substantially stronger" than imitation learning while matching its human-prediction accuracy ([Jacob et al. 2022](#sources)). RL with that regularisation (Diplodocus) ranked above a best-response-to-BC agent (BRBot) and a pure self-play agent (DORA) in a 200-game tournament with humans. Unregularised agents (DORA, DNVI) did "far worse" in population tests ([Bakhtin et al. 2022, tournament results](#sources)). They initialised RL from the human imitation policy and kept the anchor fixed for all of training (App. H).
- **AlphaStar** found learning and continuing to explore human strategies key to its performance ([DeepMind AlphaStar blog](#sources)).
- **Caveat from the same paper.** In general-sum multiplayer games, head-to-head win rate against one opponent is misleading because of non-transitivity: "a pair of independently and equally-well-trained RL agents may each appear very weak in a population composed of the other" ([Bakhtin et al. 2022, App. D](#sources)). This supports #35's mixed-lineup Arena Elo.
- **Verdict.** Keep it. Expose `init ∈ {BC run, random, parent}` and anchor strengths as per-member hyperparameters the Arena can vary. Do *not* select checkpoints by human-move accuracy (see baseline).

## Caveats for 3–4 seats (apply to every algorithm)

- **No solution concept to converge to.** Nash in games with three or more players is computationally hard and need not be safe to play ([Brown & Sandholm 2019](#sources); [Omidshafiei et al. 2019](#sources)). The fitness has to be empirical: **Arena Elo** over mixed lineups.
- **Overfitting to training partners.** Self-play agents converge to conventions that only work among themselves (joint-policy correlation, [Lanctot et al. 2017](#sources); DORA, [Bakhtin et al. 2022](#sources)). Mitigation: population opponents, the **BC anchor**, mixed seat counts.
- **Kingmaking and seat count.** Training currently samples 2–4 seats uniformly (`rollout_collector.py:30`). The headline is 3-seat (**Usual table size**), so the seat-count mix is a hyperparameter worth exposing.
- **Per-seat credit assignment** (see baseline) matters more with more seats, because more seats are not acting at the terminal step.

## Recommendation for the swappable interface (input to later tickets)

1. **v1 seam: "on-policy actor-critic with pluggable regulariser and opponent sampler"**:
   - `loss ∈ {PPO-clip, MMD/KL-PPO}`;
   - `magnet ∈ {none, frozen BC teacher, uniform, periodic self-snapshot}` with KL direction and α;
   - `anchor_ce λ`;
   - `opponent_sampler ∈ {roster templates, Arena population: uniform / PFSP / α-Rank}`;
   - `seat_count_mix`.

   All of these produce one `PolicyValueModel`-shaped network.
2. **v1 operator: distillation** (teachers → student), sharing code with the **BC anchor**.
3. **Prerequisite**: per-seat trajectory buffers with per-seat terminal rewards, and checkpoint selection by Arena results rather than human-move accuracy.
4. **Later**: NFSP (adds replay/reservoir buffers), then ExIt with IS-MCTS (needs a determinisation sampler and fast state cloning from the pinned web game engine).
5. **Not planned**: ReBeL, Student of Games, full R-NaD reproduction, PSRO as a trainer.

## Not covered

- Deep CFR / ESCHER (OpenSpiel has both; both are aimed at two-player zero-sum). Evolution strategies as a trainer (belongs to the evolution research ticket). Framework and export routes (separate ticket).
- No algorithm was run against Dungeon Runner; the rankings are judgement from the literature plus the codebase.

## Sources

Papers (primary):
- Schulman et al. 2017, *Proximal Policy Optimization Algorithms*. https://arxiv.org/abs/1707.06347
- Heinrich & Silver 2016, *Deep Reinforcement Learning from Self-Play in Imperfect-Information Games* (NFSP). https://arxiv.org/abs/1603.01121
- Perolat et al. 2022, *Mastering the Game of Stratego with Model-Free Multiagent Reinforcement Learning* (DeepNash / R-NaD), Science 378:990. https://arxiv.org/abs/2206.15378
- Sokota et al. 2022/2023, *A Unified Approach to Reinforcement Learning, Quantal Response Equilibria, and Two-Player Zero-Sum Games* (MMD). https://arxiv.org/abs/2206.05825
- Brown, Bakhtin, Lerer, Gong 2020, *Combining Deep Reinforcement Learning and Search for Imperfect-Information Games* (ReBeL). https://arxiv.org/abs/2007.13544
- Schmid et al. 2023, *Student of Games*, Science Advances. https://arxiv.org/abs/2112.03178
- Cowling, Powley & Whitehouse 2012, *Information Set Monte Carlo Tree Search*, IEEE TCIAIG 4(2). https://eprints.whiterose.ac.uk/75048/1/CowlingPowleyWhitehouse2012.pdf
- Anthony, Tian & Barber 2017, *Thinking Fast and Slow with Deep Learning and Tree Search* (Expert Iteration). https://arxiv.org/abs/1705.08439
- Lanctot et al. 2017, *A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning* (PSRO). https://arxiv.org/abs/1711.00832
- Omidshafiei et al. 2019, *α-Rank: Multi-Agent Evaluation by Evolution*. https://arxiv.org/abs/1903.01373
- Rusu et al. 2015, *Policy Distillation*. https://arxiv.org/abs/1511.06295
- Brown & Sandholm 2019, *Superhuman AI for multiplayer poker* (Pluribus), Science 365:885. https://par.nsf.gov/servlets/purl/10119653
- Jacob et al. 2022, *Modeling Strong and Human-Like Gameplay with KL-Regularized Search* (piKL). https://arxiv.org/abs/2112.07544
- Bakhtin et al. 2022, *Mastering the Game of No-Press Diplomacy via Human-Regularized Reinforcement Learning and Planning*. https://arxiv.org/abs/2210.05492
- Berner et al. 2019, *Dota 2 with Large Scale Deep Reinforcement Learning* (OpenAI Five). https://arxiv.org/abs/1912.06680
- Vinyals et al. 2019, *Grandmaster level in StarCraft II using multi-agent reinforcement learning*, Nature 575:350. https://www.nature.com/articles/s41586-019-1724-z. Paywalled; the claims above come from the first-party summary: https://deepmind.google/discover/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning/

OpenSpiel (source):
- Algorithm table: https://github.com/google-deepmind/open_spiel/blob/master/docs/algorithms.md
- R-NaD removal commit `e165bbdd` (2025-05-27) and last version `d1dcdf5d`: https://github.com/google-deepmind/open_spiel/commits/master/open_spiel/python/algorithms/rnad/rnad.py and https://github.com/google-deepmind/open_spiel/blob/d1dcdf5d/open_spiel/python/algorithms/rnad/rnad.py
- IS-MCTS: https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/algorithms/ismcts.py
- PSRO v2: https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/algorithms/psro_v2/psro_v2.py
- NFSP: https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/pytorch/nfsp.py

This repo (at `2ad1d30`): `src/dungeon_runner/replay/ppo/{trainer,template_sampler,rollout_collector,ray_workers,bc_anchor}.py`, `src/dungeon_runner/rl/{ppo,model,rewards}.py`, `src/dungeon_runner/pettingzoo_aec.py`; glossary `CONTEXT.md`; rules `docs/welcome-to-the-dungeon.md`.
