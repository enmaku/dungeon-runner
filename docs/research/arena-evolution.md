# Population-based training, neuroevolution and weight inheritance at small compute budgets

Research for [#40](https://github.com/enmaku/dungeon-runner/issues/40), part of the **Arena** map ([#35](https://github.com/enmaku/dungeon-runner/issues/35)). Written 2026-12-04.

**Question.** Which evolutionary and population-based methods are known to improve game-playing policy networks at small compute budgets, and which are plausible on one laptop (Apple M2 / 16 GB, shared with normal use)? This covers PBT, aging evolution, NEAT, weight inheritance, crossover, league training, and how to keep a population diverse. It also gives published population sizes and the simplest approach that captures most of the benefit.

**Scope note.** Glossary terms (**arena**, **arena Elo**, **rating anchor**, **arena champion**, **rules epoch**, **observation encoding**, **usual table size**) are used as defined in `CONTEXT.md`. Claims are cited inline. Anything marked *(inference)* is my reasoning from the cited evidence; no source states it directly.

---

## 1. Primer: the ideas in plain language

**Population.** Instead of training one policy network, you keep several at once, each with its own weights and settings. The point is to try many things in parallel and keep what works.

**Fitness.** The number used to decide which members are "better". In the **arena** that would be **arena Elo**. In most papers below it is a game score or a win rate.

**Hyperparameters.** Training settings that aren't learned by gradient descent: learning rate, entropy bonus, PPO clip, and so on. **Architecture** (layer widths and depth, the **observation encoding**) is another kind of setting, but it is much harder to change mid-training because the weights depend on it.

**Selection, mutation, crossover.** These are the three classic evolutionary operators. *Selection* picks the parents (the fitter members). *Mutation* makes a child by changing a copy of one parent a little: perturb a hyperparameter, add a layer, add noise to the weights. *Crossover* builds a child by combining parts of two parents.

**Darwinian vs Lamarckian.** In Darwinian evolution the child inherits only its parent's *recipe* (architecture and hyperparameters) and trains from scratch. In Lamarckian evolution the child also inherits the parent's *trained weights*, i.e. what the parent learned. PBT is Lamarckian. AmoebaNet-style architecture search is Darwinian ([Elsken et al. 2019, §4](https://arxiv.org/abs/1808.05377)).

**Population Based Training (PBT).** Train N networks in parallel. Every so often, a weak member **exploits**: it throws away its own weights and copies a strong member's weights and hyperparameters. It then **explores** by nudging those hyperparameters (for example, multiplying the learning rate by 0.8 or 1.2). Over time this produces a *schedule* of hyperparameters rather than one fixed setting ([Jaderberg et al. 2017](https://arxiv.org/abs/1711.09846)).

**Weight inheritance across architecture changes.** If a child has a different shape than its parent (wider or deeper), you can't copy the weights directly. *Function-preserving transforms* (Net2Net, network morphism) build the bigger network so that it computes exactly what the parent did on day one, then keep training. *Distillation* (also called "kickstarting") is the other route: train the child to imitate the parent's action probabilities, which works for any architecture.

**Self-play, fictitious self-play, leagues.** In games, fitness depends on who you play against. *Self-play* (play against your current self) learns fast but can chase cycles: A beats B, B beats C, C beats A. *Fictitious self-play* plays against a mixture of all your past selves, which provably avoids cycles in two-player zero-sum games. A *league* (AlphaStar) is a population of current and frozen past players, with some members whose job is to find weaknesses in the others ([Vinyals et al. 2019](https://storage.googleapis.com/deepmind-media/research/alphastar/AlphaStar_unformatted.pdf); [Heinrich & Silver 2016](https://arxiv.org/abs/1603.01121)).

**Non-transitivity.** The rock-paper-scissors problem. If strength isn't a single ladder, a population can go round in circles, and a single Elo number can't describe it ([Balduzzi et al. 2018](https://arxiv.org/abs/1806.02643)).

---

## 2. Method-by-method evaluation

### 2.1 Population Based Training (PBT)

**What the paper did.** In PBT ([Jaderberg et al. 2017](https://arxiv.org/abs/1711.09846)), each member trains asynchronously. When it is "ready" (it has trained a minimum number of steps since its last exploit), it compares itself against the population:
- **Exploit by truncation selection.** "If the current agent is in the bottom 20% of the population, we sample another agent uniformly from the top 20% of the population, and copy its weights and hyperparameters." The alternative is a *binary tournament*: copy a random other member if it scores better. Truncation selection was "a robustly useful choice" (§4.1.1, §4.4).
- **Explore.** Either *perturb* each hyperparameter by ×1.2 or ×0.8, or *resample* it from the prior (§4.1.1).
- **Both weights and hyperparameters matter.** An ablation on DM Lab found that exploiting only hyperparameters, or only weights, did worse than both together (§4.4, "PBT Targets").

**Population sizes and compute.** The paper used "population sizes between 10 and 80, where each member of the population is itself a distributed asynchronous" learner. Examples: UNREAL on DM Lab 40, FuN on Atari 80, A3C on StarCraft II 30, translation 32, GANs 45 (§4). On size: "if the population size is too small (10 or below) we tend to encounter higher variance and can suffer from poorer results ... PBT is a greedy algorithm and so can get stuck in local optima" and "a population size of between 20 and 40 is sufficient to see strong and consistent improvements" (§4.4).

**Small-population evidence (the important caveat for one laptop).**
- **PB2.** [Parker-Holder et al. 2020](https://arxiv.org/abs/2002.02518) tested B ∈ {4, 8} specifically "so the algorithm can be run locally on most modern computers", optimising PPO hyperparameters. With B = 4, "in 3/4 cases PBT actually underperforms random search ... demonstrating its reliance on large computational resources." The authors blame PBT's greediness and the narrow ×0.8/×1.2 perturbation. PB2 replaces the random explore step with a Gaussian-process bandit and beat PBT at both sizes (§5.1).
- **BG-PBT.** [Wan et al. 2022](https://arxiv.org/abs/2207.09405) used B = 8 on one V100 GPU. Random search was "a surprisingly strong baseline, performing on par or better than pbt and pb2" on 4 of the Brax tasks. They call this "a well-known failure mode in pbt-style algorithms where they may be overly greedy in copying sub-optimal behaviors early on and then fail to sufficiently explore in weight space when the population size is modest" (§4).
- **FIRE PBT.** [Dalibard & Jaderberg 2021](https://arxiv.org/abs/2109.13800): "the decision mechanisms of PBT are greedy and favour short-term improvements which can, in some cases, lead to poor long-term performance." The fix makes some members select on *rate of improvement* instead.

**PBT in a game population (the closest precedent to the Arena).** For the Quake III Capture-the-Flag agent ([Jaderberg et al. 2019, "FTW"](https://arxiv.org/abs/1807.01281)):
- The population was **P = 30**.
- Fitness was **Elo computed from games between population members**. For each agent, another agent was sampled periodically and their win probability estimated from Elo. "If the estimated win probability of an agent was found to be less than 70% then the losing agent copied the policy, the internal reward transformation, and hyperparameters of the better agent."
- Exploration perturbed values "by ±20% with a probability of 5%", followed by "a burn-in time of 1K games" before another exploit (§2.2, Methods).
- Matchmaking "biases co-players to be of similar skill", so that game outcomes stay informative.
- The authors list "the difficulty of maintaining diversity in agent populations" and "the greedy nature of the meta-optimisation performed by PBT" as open limitations.

**Library.** Ray Tune's `PopulationBasedTraining` scheduler implements this. Defaults: `quantile_fraction=0.25`, `resample_probability=0.25`, `perturbation_factors=(1.2, 0.8)`, asynchronous unless `synch=True`. Each perturbation "incurs checkpoint overhead" ([Ray docs](https://docs.ray.io/en/latest/tune/api/doc/ray.tune.schedulers.PopulationBasedTraining.html)). `ray[rllib]` is already a dependency of this repo (`pyproject.toml`).

*(inference)* Ray Tune's PBT ranks trials on a metric each trial reports for itself. The **arena**'s fitness is **arena Elo**, which comes from matches *between* members, i.e. state shared across the whole population. Wiring that into Tune is possible but awkward. A hand-written exploit/explore step inside the arena daemon (about 100 lines, run against the arena's own rating table) is probably simpler, and it keeps the **rating anchors** and the match scheduler in one place.

**Verdict: plausible on one laptop, but only in a less greedy form.** At 4–8 learners, plain PBT truncation is unreliable. Use FTW-style pairwise exploit with a strict margin and a burn-in period, use rare exploits, or use PB2-style explore. Always keep a random-search control in the logs.

### 2.2 Regularized ("aging") evolution (AmoebaNet)

**Algorithm.** From [Real et al. 2019](https://arxiv.org/abs/1802.01548), Algorithm 1: "keep a population of N models and proceed in cycles: at each cycle, copy-mutate the best of S random models and kill the oldest in the population." Each child is a *new architecture trained from scratch* (Darwinian: no weight inheritance). S controls greediness: "S = 1 reduces to a type of random search."

**Why aging.** Under ordinary tournament selection, a model that got lucky during noisy training can stay in the population and father many children. With aging, every model dies after a fixed lifetime, so an architecture only persists if it "re-train[s] well repeatedly". The authors frame this as regularization against noisy evaluation. A toy experiment where the only difficulty was a noisy evaluation supported it ("Discussion"; Supplement C).

*(inference)* This matters for the Arena: **arena Elo** is a noisy fitness (stochastic card game, finite games per policy). Aging is a cheap, proven defence against promoting lucky policies.

**Compute.** Main experiment: P = 100, S = 25 on 450 K40 GPUs, about 20k models evaluated. The authors also ran small-compute comparisons "on CPU instead of GPU" with tiny models trained for 4 epochs (P from 64 to 1024). There, aging "tends to be beneficial", and evolution "reached equal or better accuracy" than RL-based search in all cases (Supplements A–B, Fig. 7). Per the [NAS survey](https://arxiv.org/abs/1808.05377) §4, the margin over random search was small (about 4% vs 3.5% CIFAR-10 test error).

**Verdict.** The *selection rule* is ideal for the Arena's slow outer loop over architectures and encodings: it is simple, robust to noise, and resists collapse. Training every child from scratch is not affordable on a laptop, so pair the rule with inheritance or distillation (§2.4).

### 2.3 NEAT and HyperNEAT

**What NEAT does.** [Stanley & Miikkulainen 2002](https://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf) evolves both topology and weights, starting from minimal networks. It solves the "competing conventions" problem (the same function expressed by permuted neurons) using *historical markings*, i.e. gene innovation numbers, so that crossover lines up matching genes. It protects new structure with *speciation*. Population: 150.

**Crossover ablation.** On double-pole balancing, NEAT without crossover ("Nonmating NEAT") needed 5,557 evaluations versus 3,600 for full NEAT (Table 3). This is one of the few clean wins for crossover, on networks with a handful of neurons.

**HyperNEAT.** It evolves a small "CPPN" that *generates* the weight pattern from the geometry of the inputs and outputs (an indirect encoding). This lets very large networks be described compactly ([Stanley, Clune, Lehman & Miikkulainen 2019](https://doi.org/10.1038/s42256-018-0006-z)).

**Why NEAT is rarely used for modern deep nets.** The same review says the classic successes "involved tiny neural networks by modern standards, composed of hundreds or thousands of connections instead of the millions". NEAT's genome is one gene per connection, and it searches weights without gradients. The large-scale neuroevolution results since 2017 either drop topology search and evolve a fixed network's weights ([Such et al. 2017](https://arxiv.org/abs/1712.06567)), or hybridise evolution with gradient training (PBT, below).

*(inference)* The current Dungeon Runner policy is an MLP 87 → 512-512-512-256 → 26 actions + value head with LayerNorm (`src/dungeon_runner/rl/model.py`). That is about **712k parameters**: too big for NEAT's per-connection genome, and NEAT-evolved graphs wouldn't map onto the Keras/TF.js export path required of **arena champions**.

**Verdict: not recommended.** Borrow two ideas instead: *speciation* (protect new architectures from being out-competed before they've trained) and *start small and grow*.

### 2.4 Weight inheritance across architecture changes

**Net2Net** ([Chen, Goodfellow & Shlens 2016](https://arxiv.org/abs/1511.05641)).
- **Net2WiderNet** replicates units: copy a unit's incoming weights, copy its outgoing weights and divide them by the replication factor, and "add a small amount of noise to break symmetry".
- **Net2DeeperNet** inserts a layer initialised to the identity. This works for ReLU because relu(I·relu(x)) = relu(x). For batch norm it "requires additional work" (§2.3).
- Result: student networks reach the teacher's accuracy "much faster than training from scratch".

**Network morphism** ([Wei et al. 2016](https://arxiv.org/abs/1603.01670)) generalises this to changes of "depth, width, kernel size, and even subnet". It handles arbitrary nonlinearities with parametric activations.

The NAS survey notes that strict morphisms "can only make architectures larger and may thus lead to overly complex architectures". The fix is approximate morphisms that allow shrinking ([Elsken et al. 2019, §5](https://arxiv.org/abs/1808.05377)).

**Partial layer copying.** Several systems copy the layers a mutation didn't touch and randomly initialise the rest. This is not function-preserving, but it can still speed up learning compared with random initialisation (survey §4, citing Real et al. 2017). SEARL does exactly this for architecture mutations: "adding additional nodes to a given layer or adding a new layer altogether while reusing the trained weights and initializing new weights randomly" ([Franke et al. 2021](https://arxiv.org/abs/2009.01555), §3).

**Real-world precedent: OpenAI Five "surgery"** ([Berner et al. 2019](https://arxiv.org/abs/1912.06680), §3.3, App. B). This is the most relevant precedent for an arena that changes encodings and engine versions.
- OpenAI changed the model architecture, the observations and the game version about every two weeks. They carried weights across with Net2Net-style transforms, used exactly when possible and approximately otherwise.
- **New observation inputs** were handled by zero-initialising the new input weights (Ŵ = [W 0]) so that the output is unchanged (App. B).
- Removing parameters mostly wasn't possible, so "deprecated" observations stayed in as constants.
- They used "a learning rate of 0 for the first several hours of training after surgery" so that the Adam optimiser's moments could resettle.
- **The cost:** surgery saved roughly 40 months versus retraining after each of 20 changes. However, the from-scratch "Rerun", trained once on the final environment with about 20% of the compute, "reached over 98% winrate against the final version of OpenAI Five". Their summary: "the model ultimately plateaued at a weaker skill level than the from-scratch model was able to" reach (§4.2).

**Evidence that inherited ("warm-started") weights carry a hidden cost.**
- **Supervised learning.** Warm-starting "seems to yield poorer generalization performance than models that have fresh random initializations, even though the final training losses are similar" ([Ash & Adams 2020](https://arxiv.org/abs/1910.08475)).
- **Deep RL.** Agents show a *primacy bias* (they overfit to early experience), which periodic partial resets fix ([Nikishin et al. 2022](https://arxiv.org/abs/2205.07802)). Separately, transient non-stationarity "can permanently impact the latent representation". The remedy, ITER, repeatedly distills the current policy into a *freshly initialised* network ([Igl et al. 2021](https://arxiv.org/abs/2006.05826)).

**Distillation as the inheritance mechanism.**
- **Kickstarting** ([Schmitt et al. 2018](https://arxiv.org/abs/1803.03835)) "places no constraints on the architecture of the teacher or student agents". The student imitates the teacher early on and anneals towards pure RL, so it can surpass the teacher. Its hyperparameters were tuned by PBT. With multiple teachers it matched from-scratch performance "in almost 10× fewer steps".
- **BG-PBT** ([Wan et al. 2022](https://arxiv.org/abs/2207.09405)) runs *generations*. Each new generation proposes fresh architectures, initialises them randomly, and distills from the best agents of the previous generation with a joint supervised + RL loss annealed to pure RL. This "prevents collapse to suboptimal points in weight space", and larger networks became preferable later in training.
- DeepMind's **XLand** agents ([Open-Ended Learning Team 2021](https://arxiv.org/abs/2107.12808)) also chain generations by policy distillation.

*(inference)* **The current model uses LayerNorm after every hidden layer.** Net2WiderNet and Net2DeeperNet are *not* exactly function-preserving through LayerNorm, because replicating a unit, or inserting an identity layer followed by LayerNorm, changes the per-sample mean and variance that LayerNorm normalises by. Exactly morphable architectures would need residual blocks whose last layer is zero-initialised: a new block then outputs x + 0 = x. That is the same zero-init trick OpenAI Five used for new inputs. Changes of **observation encoding** (e.g. flat vector → per-card tokens) cannot be function-preserving in general; distillation is the only general route.

**Verdict.**
- **Weight inheritance is worth it.** It is the main reason population methods are affordable at all: PBT, SEARL and FTW are all Lamarckian.
- **Use three tools, from most to least frequent:**
  - Copy weights *within* the same architecture and encoding (PBT exploit).
  - Use **distillation (kickstarting)** across architectures and encodings. Teacher candidates: the parent, the current **arena champion**, or the BC checkpoint.
  - Keep exact Net2Net/zero-init surgery for cheap special cases: widening, and appending new input features to an existing encoding.
- **Periodically re-seed lineages** from a fresh initialisation via distillation, as BG-PBT and ITER do, rather than inheriting forever. OpenAI Five's Rerun result shows why.

### 2.5 Crossover of neural networks

- **Naive parameter crossover breaks networks.** Swapping or averaging weights between independently trained networks "leads to functionally damaged offspring" because of permutation symmetry (the competing-conventions problem). Aligning neurons by activation correlation first ("safe crossover") "significantly improves upon naive crossover" on MNIST/CIFAR MLPs. However, the authors list using it inside a GA for RL as *future work*. They did not show it beating mutation-only evolution ([Uriot & Izzo 2020](https://arxiv.org/abs/2003.10306)).
- **Strong mutation-only results.** The deep-neuroevolution GA that competed with DQN/A3C/ES on Atari used no crossover: "Historically, GAs often involve crossover ... but for simplicity we did not include it" ([Such et al. 2017](https://arxiv.org/abs/1712.06567)). AmoebaNet used mutation only ([Real et al. 2019](https://arxiv.org/abs/1802.01548)). SEARL uses "different single-parent mutation operators" ([Franke et al. 2021](https://arxiv.org/abs/2009.01555)).
- **Where crossover helped:**
  - NEAT on tiny networks with historical markings: about 35% fewer evaluations, §2.3.
  - **GPO** ([Gangwani & Peng 2018](https://arxiv.org/abs/1711.01012)) does crossover *in state space*: a child policy is trained by imitation learning to combine two parent policies. Population 8 on MuJoCo. In its ablation (normalised to full GPO = 1.0), mutation with data sharing scored 0.83 and adding crossover raised it to 0.90. Data sharing alone was the biggest single gain.

**Verdict: leave crossover out of v1.** The evidence for parameter crossover on gradient-trained nets is weak. The only form with RL evidence is "distill a child from two parents", which is a small add-on once distillation exists for §2.4. It is a cheap later experiment, not a foundation.

### 2.6 Weight-space neuroevolution (GA / ES without gradients)

- **Deep GA** ([Such et al. 2017](https://arxiv.org/abs/1712.06567)): about 4M-parameter Atari nets, population 1,000 (Atari) to 20,000 (humanoid). "On a single modern desktop with 4 GPUs and 48 CPU cores, the GA can train Atari in ∼4 hours". Random search also beat DQN on 3 of 13 games.
- **Evolution strategies (ES)** ([Salimans et al. 2017](https://arxiv.org/abs/1703.03864)) scale "extremely well with the number of CPUs". The headline result used 1,440 workers.
- **Libraries:**
  - [EvoTorch](https://docs.evotorch.ai/v0.5.1/) (PyTorch): GA, CMA-ES, PGPE, SNES, MAP-Elites, Gym neuroevolution, Ray clusters.
  - [evosax](https://github.com/RobertTLange/evosax) (JAX): 30+ strategies including CMA-ES, OpenAI-ES and SimpleGA, on CPU/GPU/TPU.

*(inference)* These methods trade gradient efficiency for massive parallel evaluation: thousands of episodes per generation. On a laptop with 8 CPU cores ([Apple M2 spec](https://support.apple.com/en-us/111867): 4 performance + 4 efficiency), and with fitness measured by noisy multi-seat card games, that is a poor trade against PPO.

**Verdict: not a primary training method for the Arena.** Possibly a niche mutation operator (Gaussian weight noise, as in SEARL).

### 2.7 Leagues and population training for games: the "fitness environment"

**AlphaStar league** ([Vinyals et al. 2019](https://storage.googleapis.com/deepmind-media/research/alphastar/AlphaStar_unformatted.pdf), Methods).
- **Learners.** 3 *main agents*, 3 *main exploiters* and 6 *league exploiters*, i.e. 12 learners, each on 32 TPUs for 44 days. "Almost 900 distinct players were created" as frozen snapshots.
- **Main agents** train 35% self-play, 50% *prioritised fictitious self-play* (PFSP) against all past players, and 15% against "forgotten" players they can no longer beat. They never reset.
- **PFSP** samples opponent B with probability ∝ f(P[A beats B]).
  - f_hard(x) = (1−x)^p focuses on opponents the agent loses to (a smooth max-min).
  - f_var(x) = x(1−x) focuses on opponents near the agent's own level (a curriculum).
- **Exploiters** are snapshotted into the league when they beat their targets more than 70% of the time (or on a timeout). Main exploiters then **reset to the supervised (human-imitation) parameters**; league exploiters reset with 25% probability.
- **Cycling.** Self-play "may chase cycles"; FSP avoids them but wastes games on opponents already beaten.

**OpenAI Five.** Played "the latest policy against itself for 80% of games, and ... against older policies for 20%" ([Berner et al. 2019](https://arxiv.org/abs/1912.06680), §3).

**PSRO** ([Lanctot et al. 2017](https://arxiv.org/abs/1711.00832)). It repeatedly trains a best response to a *meta-strategy*, a mixture over the population computed by a game-theoretic solver over the empirical payoff matrix. It generalises self-play, iterated best response, double oracle and fictitious play. The paper also shows that independently trained policies *overfit to each other*, measured by "joint-policy correlation". PSRO-rN adds "game-theoretic niching to construct diverse populations" ([Balduzzi et al. 2019](https://arxiv.org/abs/1901.08106)).

**Multi-seat caveat (important for Dungeon Runner's 2–4 seat tables).**
- Fictitious-play and PSRO guarantees are stated for two-player zero-sum games. Fictitious play converges there and in "many-player potential games" ([Heinrich & Silver 2016](https://arxiv.org/abs/1603.01121)).
- Computing a Nash equilibrium of a general-sum game is PPAD-complete ([Omidshafiei et al. 2019, α-Rank](https://arxiv.org/abs/1903.01373)), so PSRO's Nash meta-solver doesn't carry over cleanly. α-Rank is one proposed multi-player alternative.
- Pluribus (6-player poker) notes that "it is easy to construct toy games with more than two players in which commonly used self-play algorithms fail to converge", yet "in practice self-play has nevertheless been shown to do reasonably well". Its blueprint took "8 days on a 64-core server" with no GPUs ([Brown & Sandholm 2019](https://noambrown.github.io/papers/19-Science-Superhuman.pdf)).

**Verdict.**
- **Adopt:** the league's cheap parts, i.e. frozen snapshot pool, PFSP-style opponent sampling, and an exploiter role that resets to the BC checkpoint.
- **Skip:** full PSRO (a Nash meta-solver every iteration) for v1. It is costly and its guarantees don't cover 3-seat tables.

### 2.8 Diversity and avoiding collapse or cycles

**Why population size matters.** Real games look like "spinning tops": a transitive skill axis plus a non-transitive (cyclic) layer that is widest at middling skill. In their experiments, "for small population sizes, training does not converge and cycles for all games ... when the population exceeds a critical size, training converges to the best strategies" ([Czarnecki et al. 2020](https://arxiv.org/abs/2004.09468), §6). This is the theoretical reason to keep a pool of past snapshots, not just current learners. Frozen snapshots are cheap: disk plus inference.

**Elo can mislead as a fitness.** "Elo is meaningless – it has no predictive power – in cyclic games like rock-paper-scissors", and "an agent's Elo rating can be inflated by instantiating many copies of an agent it beats ... This can cause problems when Elo guides hyper-optimization methods like population-based training" ([Balduzzi et al. 2018](https://arxiv.org/abs/1806.02643)). PBT's exploit step *creates* near-copies, so this applies directly to an Elo-driven **arena**.

**Mechanisms with evidence behind them:**
- **Aging:** every member has a finite life (§2.2).
- **Exploiter resets:** AlphaStar's exploiters are "periodically reinitialized to encourage more diversity" (§2.7).
- **Hardest-opponent sampling:** PFSP f_hard (§2.7).
- **Fresh-init generations via distillation:** BG-PBT (§2.4).
- **Similar-skill matchmaking:** FTW (§2.1).
- **Niching / speciation:** NEAT (§2.3), PSRO-rN (§2.7).
- **Quality-diversity archives:** MAP-Elites keeps the best member per cell of user-chosen behaviour dimensions and "tends to find a better overall solution" by exploring more ([Mouret & Clune 2015](https://arxiv.org/abs/1504.04909)).

---

## 3. Published population sizes and compute

| System | Learners / population | Other pool | Compute | Source |
|---|---|---|---|---|
| PBT (Atari, DM Lab, SC2, GANs, MT) | 10–80; ≤10 unreliable; 20–40 "sufficient" | — | each member a distributed learner | [Jaderberg 2017](https://arxiv.org/abs/1711.09846) |
| PB2 vs PBT (PPO, Gym) | 4, 8 | — | "run locally on most modern computers" | [Parker-Holder 2020](https://arxiv.org/abs/2002.02518) |
| BG-PBT (PPO, Brax) | 8 (up to 24) | — | single V100, 150M steps | [Wan 2022](https://arxiv.org/abs/2207.09405) |
| SEARL (TD3, MuJoCo) | 20 | shared replay buffer | 2M env steps | [Franke 2021](https://arxiv.org/abs/2009.01555) |
| GPO (MuJoCo) | 8 | — | 8M env steps | [Gangwani 2018](https://arxiv.org/abs/1711.01012) |
| FTW Capture-the-Flag | 30 | — | large distributed | [Jaderberg 2019](https://arxiv.org/abs/1807.01281) |
| AlphaStar league | 12 | ~900 frozen players | 32 TPUv3 × 44 days per learner | [Vinyals 2019](https://storage.googleapis.com/deepmind-media/research/alphastar/AlphaStar_unformatted.pdf) |
| OpenAI Five | 1 | past-self pool (20% of games) | 10 months | [Berner 2019](https://arxiv.org/abs/1912.06680) |
| Aging evolution (NAS) | P=100, S=25; CPU small-scale P=64–1024 | — | 450 GPUs; CPU for small-scale | [Real 2019](https://arxiv.org/abs/1802.01548) |
| Deep GA (Atari) | 1,000 | — | 4 GPU + 48 cores, ~4 h | [Such 2017](https://arxiv.org/abs/1712.06567) |
| NEAT | 150 | species | tiny nets | [Stanley 2002](https://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf) |

**Rough sizing for one M2 laptop** *(inference)*:
- **4–8 actively training learners.** This is the PB2/BG-PBT regime, which is the only published regime close to a single machine. It is also below the size where plain PBT is reliable, hence the less-greedy recipe below.
- **Frozen opponent pool:** dozens to a few hundred snapshots, plus the **rating anchors**. Disk-bound rather than compute-bound.
- **Architecture/encoding turnover:** about one new architecture per "generation" slot, on an hours-to-days cadence.
- Actual throughput hangs on engine speed (#37) and the training framework (#38).

---

## 4. Simplest approach that captures most of the benefit

A **small Elo-driven PBT with a frozen-snapshot league, aging for architecture turnover, and distillation for inheritance**. In concrete steps *(inference, assembled from the cited pieces)*:

1. **Learners.** N ≈ 4–8 PPO learners. Each starts from the existing BC checkpoint or is kickstarted from it (the analogue of AlphaStar's supervised agent). Each has its own hyperparameters, and a few have varied architectures or **observation encodings**.
2. **Opponents.** Learners play mixed tables against current learners, frozen snapshots and **rating anchors**. Use PFSP-style weighting (f_var for weak learners, f_hard otherwise), plus a fixed self-play share, e.g. OpenAI Five's 80/20 or AlphaStar's 35/50/15. Snapshot each learner into the pool periodically.
3. **Exploit within an architecture/encoding (inner loop, hours).** Use the FTW rule. When a learner is clearly behind a same-shape peer on **arena Elo** at the **usual table size** (a significance margin, not a raw gap), copy the peer's weights and hyperparameters. Then perturb hyperparameters (×0.8/×1.2, or resample with p≈0.25) and enforce a burn-in before the next exploit.
4. **Turnover across architectures (outer loop, days).** Use aging evolution. When a slot's learner reaches its maximum age, retire it (it stays in the snapshot pool). Fill the slot with a child of a tournament-selected parent (best of S random members): mutate its architecture, encoding or hyperparameters, initialise it fresh, and **distill** from the parent and/or the current **arena champion** with an annealed imitation loss. Exact Net2Net/zero-init surgery is a shortcut only for widening and for appending encoding features.
5. **Diversity guardrails.**
   - Keep one learner as an *exploiter*: it trains only against the current top learners and resets to BC when it succeeds or times out.
   - Don't let one lineage occupy every slot (simple speciation: at most k slots per architecture family).
   - Watch the head-to-head matrix for cycles.
6. **Controls.** Log enough to compare against "random hyperparameters/architecture, no exploit". The small-population papers show random search is a real competitor.

**Deliberately excluded from v1:** parameter crossover, NEAT-style topology evolution, weight-space GA/ES, the full PSRO meta-solver, and PB2/BG-PBT's Bayesian-optimisation explore step. The last is a reasonable upgrade if plain perturb/resample stalls.

---

## 5. Findings that may affect other tickets on the map

- **Arena Elo as fitness (#42).** Elo is inflated by clones of a beaten opponent, and PBT's exploit step makes clones. Elo also cannot represent cycles ([Balduzzi 2018](https://arxiv.org/abs/1806.02643)). The rating ticket should consider lineage-aware matchmaking (don't seat near-clones together, or discount clone-vs-clone results) and a head-to-head diagnostic alongside Elo.
- **Architecture families (#39) and framework (#38).** The current model's LayerNorm-after-every-layer blocks exact Net2Net morphing. If cheap inheritance across width/depth changes is wanted, prefer residual blocks with a zero-initialised last layer. **Observation-encoding** changes need distillation regardless.
- **Rules epochs.** **Arena Elo** never spans **rules epochs**, but *weights* can: OpenAI Five carried one model across many game-version changes via surgery. Inheritance and distillation across an epoch boundary is a cheap way to restart an epoch's population. Its downside is a plateau below from-scratch training, so re-seed some lineages.
- **Storage and retention.** League methods want frozen snapshots kept as opponents (AlphaStar ≈ 900). Snapshot retention is part of training quality, not just record-keeping.
- **Existing BC checkpoint.** It is the natural reset target for exploiters and the default distillation teacher. This mirrors AlphaStar's use of its supervised agent.
