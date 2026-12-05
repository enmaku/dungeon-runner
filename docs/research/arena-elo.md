# Operating Arena Elo: anchoring, matchmaking and significance testing

Research for [#42](https://github.com/enmaku/dungeon-runner/issues/42), child of the Arena map [#35](https://github.com/enmaku/dungeon-runner/issues/35). Researched 2026-12-04.

**Question.** How should plain **Arena Elo** be run for a 2–4 seat, single-winner game so that ratings are stable, tied to **rating anchors**, useful for matchmaking, and able to show the v1 success bar: the **arena champion** beats v0.2.04 at 3-seat tables by a statistically significant margin?

**Taken as settled (from the map notes; not re-opened here):** plain Elo, kept separately per seat count, with 3 seats (the **usual table size**) as the headline. A multi-seat **match** counts as the winner beating each other seat, and losers are not compared. Anchors are **Randombot** and the v0.2.x line. Ratings never span **rules epochs**. Everything below is about *how to operate* these decisions. Section 9 lists the places where the evidence pushes back on them.

Two kinds of evidence appear below. **[src]** marks a claim taken from a cited primary source. **[sim]** marks a number from simulations and calculations I ran for this note; the setups are described inline so they can be re-run.

---

## 0. Recommendations at a glance

| Topic | Recommendation |
|---|---|
| Model | Bradley–Terry / Elo on the decomposed pairs (winner > each loser), logistic 400-point scale. Under a Luce choice model this is a consistent estimator and loses almost nothing against the full multi-way likelihood (§1). |
| Fitting | **Batch maximum-likelihood fit (Hunter's MM algorithm) over all games in the rules epoch**, re-run periodically. This replaces online K-factor updates. All arena policies have frozen weights, so the static model is the right one. Online Elo with K = 16–32 is 3–4× noisier and depends on game order (§2). |
| K-factor | Only needed for an optional live number between refits. For that, fit the one new policy by 1-D maximum likelihood against the current frozen ratings (the approach OpenAI Five used), not with a K-factor. If you still want a K: K≈8 per decomposed pair, and expect ±25–30 Elo of noise (§2). |
| Anchoring | **Pin exactly one anchor per seat count: v0.2.04 = 0.** Fit everything else, including Randombot and the other v0.2.x policies, and use their stability across refits as a health check. Don't pin Randombot, and don't pin several anchors at once (§3). |
| Uncertainty | **Bootstrap over whole games** (resample games, then refit), percentile 95% intervals relative to the anchor. A Wald interval that treats the decomposed pairs as independent games covers only about 90% instead of 95% [sim] (§4). |
| Matchmaking | Prefer tables whose members are close in rating (information ∝ p(1−p)). Choose a focal policy by uncertainty or newness. Make sure a share of tables contains a v0.2.x anchor so the comparison graph stays connected to the pin. Seat Randombot rarely (§5). |
| Lineups / seats | Randomise seats and the start player, balance the two cyclic orders, and log seat and start player so a position effect can be estimated (§6). |
| Success bar | A separate **confirmatory** run on fresh games after the champion is chosen, testing C + v0.2.04 + v0.2.04 (null win share exactly 1/3) and/or C + v0.2.04 + mixed third seat (null: C wins half of the games won by C or v0.2.04). At one-sided α = 0.05 and power 0.8: **~680 games for a win share of 0.38, ~350 for 0.40, ~120 for 0.45** (§7). |

---

## 1. What "winner beats each other seat" estimates

### 1.1 The model it matches

The Bradley–Terry model gives P(i beats j) = λᵢ / (λᵢ + λⱼ) [src: Caron & Doucet 2012, eq. 1, restating Bradley & Terry 1952]. Elo uses the same logistic form on a base-10, 400-point scale: p(a beats b) = 1 / (1 + 10^((e_b − e_a)/400)). AlphaZero fit exactly this curve ("using the standard constant c_elo = 1/400") [src: Silver et al. 2017, arXiv:1712.01815, Methods]. Its multi-way extension is the Plackett–Luce model [src: Caron & Doucet 2012, §1; Hunter 2004]. When only the winner of a k-seat game is recorded, Plackett–Luce reduces to Luce's choice rule:

  P(i wins | table S) = λᵢ / Σ_{j∈S} λⱼ.

The settled decomposition turns each game into k−1 pairs: winner > loser₁, winner > loser₂, and so on. In the rank-breaking literature this is **position-1 breaking**, one of the "position-k breakings" G_k = {{k, i} : i > k} [src: Azari Soufiani, Parkes & Xia, ICML 2014, §3]. Their Theorem 2: "For PL, a breaking B_G is consistent if and only if G is the union of position-k breakings" [src: same, §5]. So the settled decomposition belongs to the class that is consistent for Plackett–Luce. Their estimator there is a GMM estimator.

**Why the plain Bradley–Terry MLE on those pairs is also consistent (derivation, mine).** Luce's rule has the independence-from-irrelevant-alternatives (IIA) property. For any two seats i, j at a table S, P(i wins | i or j wins) = λᵢ/(λᵢ+λⱼ), whoever else is seated. A decomposed pair between i and j exists only when one of them won, so in expectation those pairs follow exact Bradley–Terry proportions. The Bradley–Terry likelihood equations, Σⱼ (w_ij − n_ij·λᵢ/(λᵢ+λⱼ)) = 0, therefore have expectation zero at the true λ. That is an unbiased estimating equation, and consistency follows. The pairs from one game are **not** independent (they share a winner), so standard errors that assume independence are wrong even though the point estimates are fine. §4 covers this.

**Simulation check [sim].** Setup: 8 policies with true Elo {−500 (a "Randombot"), 0 (v0.2.04, pinned), −100, −50, +50, +100, +150, +200}. Each replicate is 3,000 games at random 3-seat tables, with outcomes drawn from Luce's rule. 300 replicates. Bradley–Terry MM fit on the decomposed pairs vs. a direct Plackett–Luce top-1 MM fit:

| policy (true Elo) | decomposition bias / RMSE | full Luce MLE bias / RMSE |
|---|---|---|
| −100 | +0.4 / 16.0 | +0.3 / 15.6 |
| +50 | +0.5 / 15.4 | +0.6 / 15.3 |
| +200 | +0.2 / 15.5 | +0.1 / 15.3 |
| Randombot (−500) | −6.3 / 42.0 | −6.5 / 42.0 |

The decomposition is unbiased and within about 3% of the full likelihood's RMSE. Under this model it costs nothing that matters.

### 1.2 Where it can mislead: Luce/IIA may not hold in Dungeon Runner

Consistency depends on the game following Luce's rule. Two things in multiplayer games can break it:

- **Interaction effects (kingmaking).** A weak or reckless third seat can hand wins to one particular opponent, so P(C wins | C or V wins) changes with who the third seat is. In that case the 3-seat rating of a policy depends on lineup, and a single number per policy is an average over whatever lineups were played.
- **Non-transitivity.** Elo "bakes-in the assumption that relative skill is transitive" and "has no predictive power" in cyclic games [src: Balduzzi et al. 2018, *Re-evaluating Evaluation*, §1]. AlphaStar's league showed "around 3,000,000 rock–paper–scissor cycles" involving exploiters, while main agents "behave transitively" [src: Vinyals et al. 2019, Nature, Extended Data Fig. caption]. An evolving population can develop exploiter-like niches.

**Cheap diagnostic (recommended).** Luce implies that C's share of the games won by C or V does not depend on the third seat X. Group C-and-V games by the identity (or rating band) of X and run a χ² homogeneity test on that share. A failure means 3-seat Elo is lineup-sensitive, and the success bar should then be reported per lineup type as well as pooled.

This is also why per-seat-count ratings (settled) are the right call. Nothing guarantees that 2-, 3- and 4-seat strengths line up.

---

## 2. Batch fitting vs online updates; K-factor

### 2.1 Online Elo is stochastic gradient descent with a fixed step

Elo's update is online gradient descent on the logistic loss. "Choosing learning rate η = 16 or 32 recovers the updates introduced by Arpad Elo" [src: Balduzzi et al. 2018, §2.1]. FIDE uses K = 40 for new players, K = 20 below 2400, and K = 10 from 2400 up. It applies the update per game as ΔR = score − PD, scaled by K, and caps K·n ≤ 700 per period [src: FIDE Rating Regulations, §8.3.2–8.3.3]. These schedules exist because human strength **changes over time**. Glickman shows Elo's update is the special case of his dynamic model in which "all opponents' mean strengths are known without error." He also notes that static paired-comparison models address ability "when players' abilities remain fixed over time" [src: Glickman 1999, Appl. Statist. 48(3), §2–3].

Arena policies are frozen snapshots: a policy's weights never change, and a newly trained child is a new policy. That makes the **static** model the correct one, and its maximum-likelihood fit has no step size, no order dependence and no K. AlphaZero fit its Elo curves this way, by "Bayesian logistic regression, computed by the BayesElo program" over tournament results [src: Silver et al. 2017, Methods].

**Simulation [sim]** (same 3,000-game setup; online Elo uses the decomposed pairs, pre-game ratings, anchor fixed):

| method | RMSE vs truth (Elo) | SD of final rating across 5 orderings of the *same* games |
|---|---|---|
| batch Bradley–Terry MLE | **15.5** | 0 (order-free) |
| online Elo K = 8 | 31.0 | 25.3 |
| online Elo K = 16 | 45.2 | 38.9 |
| online Elo K = 32 | 62.5 | 59.9 |

The ordering noise of online Elo at K = 16–32 (±40–60 Elo) is as large as the effects the success bar needs to detect (35–85 Elo, §7). Online Elo is unsuitable as the measure of record.

### 2.2 Recommended fitting procedure

1. Keep a per-(rules epoch, seat count) table of games: the table's policies, their seats, the start player and the winner.
2. Periodically refit everything, for example every N games or every few minutes. The fit is cheap: Hunter's MM iteration for Bradley–Terry is

   λᵢ ← wᵢ / Σ_{j≠i} n_ij / (λᵢ + λⱼ)

   where wᵢ is i's total wins and n_ij is the number of comparisons between i and j [src: Hunter 2004, eq. (10), via Caron & Doucet 2012, eq. 7 with a = 1, b = 0]. Each iteration is O(number of distinct pairs).
3. Between refits, a newly added policy can get a provisional rating from a 1-D maximum-likelihood fit with all other ratings held fixed. OpenAI Five did the analogous thing: it updated the test agent "but treat[ed] the reference agent's TrueSkill as a constant" [src: Berner et al. 2019, arXiv:1912.06680, App. J].
4. **Existence and regularisation.** The maximum-likelihood estimate exists only if the comparison graph is strongly connected: for every split of the players into two groups, someone in each group has beaten someone in the other [src: Hunter 2004, Assumption 1; cf. Caron & Doucet §6.2: in Hunter's NASCAR data "the MLE cannot be found ... as four drivers placed last in each race they entered"]. A new policy with all wins or all losses would get ±∞. Two remedies:
   - (a) Ordo's approach: remove perfect winners and losers from the fit, then report a floor or ceiling equal to "the rating they would have had if one of the games was a draw" [src: Ordo manual, *Perfect winners and losers*].
   - (b) A weak Gamma prior. This gives the same MM update with λᵢ ← (a − 1 + wᵢ) / (b + Σ n_ij/(λᵢ+λⱼ)) [src: Caron & Doucet 2012, eq. 7].

   (b) is simpler to implement. Use a small a − 1 (≈ 1 pseudo-win) and a matching b, and report that the rating is prior-dominated until the policy has played some minimum number of games.

---

## 3. Anchoring

### 3.1 With a batch fit, "drift" becomes a choice of reference point

A Bradley–Terry fit is identified only up to an additive constant. One player's rating, or the pool average, must be fixed. Elostat-style lists use "a given average Elo over all the players" [src: Coulom, Bayesian Elo page]. Ordo's default is "the average rating of all the individuals is 2300," and "‑A will fix the rating of a given player as a reference anchor" [src: Ordo README/manual]. BayesElo offers `offset 2800 Fruit` [src: Coulom, Bayesian Elo page]. Long-run drift of the kind seen in pooled human systems comes from online updates and players entering and leaving. A batch refit over the whole epoch has no such mechanism, so **fixed vs floating comes down to which reference makes the numbers most useful.**

### 3.2 Pin v0.2.04 = 0; let every other anchor float

- **Pool-average centring is a poor fit for the Arena.** The population keeps changing (children added, policies retired), so every policy's number would move whenever the mix moves. Leaderboard history and Elo-over-time charts would become hard to read.
- **Pinning v0.2.04 makes the success bar readable straight off the leaderboard.** Ordo stresses that with an anchor, "the errors displayed in the output are always against the reference (anchor)": a policy at +100 ± 20 means the difference to the anchor is 100 ± 20 [src: Ordo manual, *Simulation and errors*]. With v0.2.04 = 0, the champion's 3-seat interval excluding 0 *is* the rating-side reading of the success bar. §7 still recommends a dedicated confirmatory test.
- **Don't pin Randombot.** The information in a pairwise result is p(1−p). Relative to an even pairing it is 0.73 at a 200-Elo gap, 0.33 at 400, 0.12 at 600 and 0.04 at 800 [sim: direct calculation]. The existing evidence says the gap is large: v0.2.04 won **16/16** 2-seat games vs Randombot in the legacy benchmark (`models/v0.2.04/metrics.json`; 2-seat, Python training sim, candidate always seat 0, per `src/dungeon_runner/replay/eval/sim_metrics.py`). The one-sided 95% lower bound on that win rate is 1 − 0.05^(1/16) ≈ 0.83, so the gap is **at least ~270 Elo** and plausibly far more. A reference that far below everything else ties the scale to the least-informative comparisons. OpenAI Five did set "an agent playing randomly" at µ = 0, but it bridged the range with 83 reference agents spaced so that it never played opponents "more than 10 TrueSkill points away (… winrate less than 15% or more than 85%)" [src: Berner et al. 2019, App. J]. The Arena has no such ladder yet.
- **Don't pin several anchors at fixed values.** Ordo supports multiple anchors (`-m`), meant for players "known to have very accurate ratings" [src: Ordo manual, *Multiple anchors*]. Pinning v0.2, v0.2.01 … v0.2.04 at assumed values adds information we don't have and would distort everyone else's ratings. If prior knowledge is wanted, Ordo-style **loose** or **relative** anchors (a Gaussian prior on a rating or on a difference) are the principled form [src: Ordo manual, *Loose anchors* / *Relative anchors*]. They are optional.
- **Floating anchors as a health check.** Randombot and the other v0.2.x policies keep fixed weights, so their *fitted* ratings relative to v0.2.04 should settle and stay put as games accumulate. A visible shift between refits points to a problem, such as a data bug, a mis-tagged rules epoch, or a seat or lineup mix that exposes a non-Luce effect (§1.2).
- **Rules epochs.** Refit from scratch in each epoch and pin v0.2.04 = 0 again. The numbers look continuous across epochs but are not comparable (glossary: **rules epoch**). The portal should label the epoch on every chart.
- **Elo over time.** Store each refit's ratings with a timestamp and plot "rating as of refit t". Older policies' points will be revised slightly as more data arrives. That is the estimate improving, not drift, and the confidence band should show it.

---

## 4. Confidence intervals

- **Bootstrap whole games.** Resample the game list with replacement, refit, repeat B times, and take percentiles. Resampling whole games keeps the within-game dependence between the decomposed pairs, which a naive analysis ignores. Ordo's equivalent is a parametric bootstrap: `-s <n>` "virtually replay[s] the games n times"; "about -s 100" is a minimum and "more than 1000 simulations is probably not needed" [src: Ordo manual, *Simulation and errors*]. BayesElo instead inverts "the Hessian of the log-likelihood" [src: Coulom, Bayesian Elo page].
- **Simulated coverage, 300 replicates [sim]:**

| interval | coverage of true rating | mean width |
|---|---|---|
| Wald, decomposed pairs treated as independent | **0.88–0.92** | 50–55 Elo |
| Game-level bootstrap (B = 200), percentile | **0.93–0.95** | 58–66 Elo |

  The naive interval is too narrow by about 15%. Use the bootstrap. A sandwich (robust) variance clustered by game is an acceptable cheaper alternative.
- **Pairwise superiority.** For "is A better than B?", report the bootstrap probability that rating(A) > rating(B). This is the analogue of BayesElo's LOS matrix and Ordo's CFS column [src: Coulom; Ordo manual, *Match up information*]. Error bars against the anchor are not the same as errors between two arbitrary policies; Ordo notes "it is incorrect to use this error to estimate relative values against other engines" and provides a full matrix (`-e`) for that [src: Ordo manual].
- **Champion selection inflates its rating (winner's curse).** Picking the top of a noisy leaderboard selects positive noise [sim]. With 20 near-equal candidates, each measured to SE 25 Elo, the selected champion's estimate is on average **+30 Elo too high**. That is +12 at SE 15 and +60 at SE 40. Don't test the success bar on the games used to pick the champion (§7).

---

## 5. Matchmaking that maximises information while sharing the budget

- **Information per game.** For a pairwise comparison, Fisher information is p(1−p), which peaks at even odds (§3.2 table). TrueSkill's Xbox Live matchmaking scored candidate matches by draw probability, and its authors note that "since the quality of a match is determined by the unpredictability of its outcome, the goals of matchmaking and finding the most informative matches are aligned" [src: Herbrich, Minka & Graepel 2006, NIPS, §4 "Experiments and Online Service"]. OpenAI Five's evaluator played only "reference agents that are nearby in skill in order to gain maximally useful information" [src: Berner et al. 2019, App. J].
- **3-seat tables.** In a table of C + two copies of V, the information about the C–V gap per game is p(1−p) on the natural-log scale. At p = 1/3 that is 0.222, versus 0.25 for an even 1-v-1 game [sim: derivation, p = e^θ/(e^θ+2)]. So a near-even 3-seat game carries about 89% of a 1-v-1 game's information about one gap, and it also informs a second pair.
- **Suggested rating-side scheduler** (starting values to tune, not settled facts):
  1. Pick a **focal policy**. Weight by uncertainty (bootstrap interval width or few games), with a boost for newly added policies.
  2. Fill the other seats with policies **near the focal rating**, for example sampling with weight ∝ exp(−|Δ|/150 Elo).
  3. **Connectivity floor:** make sure some fixed share of tables (say ≥ 20%) includes a v0.2.x anchor. Every refit should then pass a connectivity check like Ordo's `-g` "groups" report, because "isolated groups produce meaningless ratings when compared to the general pool" [src: Ordo manual, *Group connections*].
  4. **Randombot:** a small sanity share only (a few %). Under Luce it adds almost no information to the C–V comparison when present (§7, Design B), and it adds a non-Luce risk.
- **Sharing with training.** Training's opponent selection, for example AlphaStar-style prioritised fictitious self-play ("PFSP-based training outperforms FSP under all measures considered") [src: Vinyals et al. 2019, Extended Data Fig. 5 caption], aims at *learning signal*, not rating precision. Any finished arena game can feed the rating fit as long as policies are frozen during a game. So a single game stream serves both purposes: the scheduler mixes training-driven tables with rating-driven tables, and the rating fit uses all of them. A dedicated rating share is needed only for (i) the connectivity floor and (ii) the confirmatory success-bar runs (§7). The split between training and rating is for the arena-loop ticket to decide.
- **Caution on population mix.** In non-transitive settings, "an agent's Elo rating can be inflated by instantiating many copies of an agent it beats" [src: Balduzzi et al. 2018, §1]. Pinning to a fixed anchor and running the IIA diagnostic (§1.2) are the guards against a population of near-duplicates distorting the scale.

---

## 6. Lineup composition and seat order

- **Seat and start-player effects exist in the rules.** The rules pick a **random start player**, bidding goes **clockwise**, and each new round starts with the player who entered the dungeon (`docs/welcome-to-the-dungeon.md`, Setup step 7, Bidding phase, New round). At 3 seats there are two cyclic orders (C→V→X vs C→X→V), and who acts after whom can matter for bidding.
- **Randomise and balance.** Assign seats uniformly at random. Better, play the same seed in all 3! = 6 seat permutations, or at least both cyclic orders, so seat effects cancel in the comparison. Record seat index, start player, and each seat's position relative to the start player.
- **Estimate the order effect.** Bradley–Terry has a standard home-advantage extension, P(i beats j) = θλᵢ/(θλᵢ+λⱼ) when i is "home" [src: Caron & Doucet 2012, §3.1, restating Hunter 2004 / Agresti 1990]. BayesElo estimates the analogous "eloAdvantage" (≈33 Elo for White in its chess data) [src: Coulom], and Ordo's `-W` "lets Ordo calculate it automatically" [src: Ordo manual]. For the Arena, a first-to-act or position-relative-to-start effect can be fit the same way, as a diagnostic first. Fold it into the rating model only if it is material.
- **Note on the legacy benchmark:** `_play_vs_randombot` always seats the candidate at seat 0 in a 2-seat game. That is fine for its old purpose but shouldn't be reused for Arena measurement.
- **Lineup choice for testing a specific gap:** see §7.

---

## 7. The v1 success bar: how many 3-seat games?

### 7.1 Design A: champion C + two copies of v0.2.04 (cleanest null)

If C plays at the same strength as v0.2.04, the three seats are exchangeable (with seats balanced), so C's win share is **exactly 1/3**. This null needs no Luce assumption. Test H₀: p = 1/3 against H₁: p > 1/3 with an exact one-sided binomial test.

Under Luce, the win share p corresponds to an Elo gap of 400·log₁₀(2p/(1−p)) and a 1-v-1 head-to-head of 2p/(1+p).

Sample size, power 0.8. Normal approximation n = [z_α√(p₀q₀) + z_β√(p₁q₁)]² / (p₁ − p₀)². "Exact" is the smallest n from which the exact binomial test keeps power ≥ 0.8 [sim: `scipy.stats.binom`]:

| win share p₁ | Elo gap (Luce) | 1-v-1 equivalent | n, one-sided α=0.05 (normal / exact) | n, two-sided α=0.05 (normal / exact) |
|---|---|---|---|---|
| 0.36 | 20 | 0.53 | 1,956 / 2,025 | 2,480 / 2,559 |
| **0.38** | **35** | 0.55 | **644 / 683** | 815 / 860 |
| **0.40** | **50** | 0.57 | **317 / 349** | 402 / 431 |
| **0.45** | **86** | 0.62 | **105 / 121** | 132 / 146 |
| 0.50 | 120 | 0.67 | 52 / 60 | 65 / 77 |

One-sided is appropriate because the bar is directional ("beats").

### 7.2 Design B: C + v0.2.04 + mixed third seat X ("over mixed lineups")

With a mixed third seat, C's raw win share has no clean null. An equal-strength C would win less than 1/3 against a strong X and more against a weak one. Test instead **among games won by C or V**: H₀: P(C wins | C or V wins) = 1/2.

This null is exact under exchangeability: if C and V play identically and their seats are balanced, swapping them leaves everything unchanged. No Luce assumption is needed for the *validity* of the test. Luce is used only to translate effect sizes: q = 2p/(1+p) for the same Elo gap as Design A's p. Games won by X carry no information about C vs V, so:

| Elo gap (≙ Design-A p) | decisive games needed (exact) | X ≈ Randombot | X = 0.5·V (−120 Elo) | X = V | X = C | X = 2·V (+120 Elo) |
|---|---|---|---|---|---|---|
| 35 (p = 0.38) | 631 | ~630 | ~770 | ~910 | ~980 | ~1,200 |
| 50 (p = 0.40) | 321 | ~320 | ~390 | ~460 | ~500 | ~600 |
| 86 (p = 0.45) | 115 | ~115 | ~140 | ~160 | ~190 | ~200 |

(one-sided α = 0.05, power 0.8, total games = decisive / P(C or V wins) under Luce) [sim].

Takeaways:

1. A mixed third seat of about v0.2.04's strength costs ~1.3–1.4× the games of Design A.
2. A weak third seat is nearly as efficient as Design A *if* Luce holds. A random-acting seat is also the most likely kingmaker, though, so don't let Randombot dominate the mix.
3. A strong third seat (e.g. other top arena policies) is the most expensive.

### 7.3 Design C (not recommended): C and V in separate tables

Comparing C's win share in (C, Y, Z) with V's in (V, Y, Z) is an unpaired two-sample test. It needs ~2,600 / ~1,300 / ~430 games in total for p = 0.38 / 0.40 / 0.45 [sim, normal approx., one-sided α = 0.05]. Playing the same seeds in both arms recovers some of that, but Designs A and B are far cheaper.

### 7.4 Procedure

1. **Fix the protocol before the run.** Choose the design (A as primary; B to meet "mixed lineups"), α (one-sided 0.05), and the target effect. **p = 0.40 (≈ 50 Elo, 57% head-to-head) → ~350 games (A) or ~460 (B with X ≈ V)** is a reasonable v1 target. If a smaller edge must be detectable, budget ~700–900.
2. **Use fresh games after the champion is chosen.** The leaderboard estimate carries winner's-curse inflation (§4).
3. **Don't stop early on a fixed-n test.** Checking the p-value repeatedly as games arrive raises the false-positive rate. If early stopping is wanted, use a sequential test designed for it. Stockfish's Fishtest uses a generalised SPRT whose unknown parameters "are replaced by their maximum likelihood estimates" [src: Fishtest Mathematics docs]. That is the SPRT of Wald (1945).
4. **Balance seats** (all permutations or both cyclic orders) and **report** the win share with an exact (Clopper–Pearson) interval, the implied Elo gap, and the IIA diagnostic from §1.2 for Design B.
5. **Agree with the leaderboard.** The champion's bootstrap rating interval vs v0.2.04 = 0 (§3) should point the same way. If it doesn't, investigate before declaring success.

---

## 8. Implementation checklist for the spec

- [ ] Game record per (rules epoch, seat count): policy per seat, seat index, start player, winner, seed.
- [ ] Batch Bradley–Terry MM fit on decomposed pairs with a weak Gamma prior; v0.2.04 pinned at 0; refit on a schedule; snapshots stored for history.
- [ ] Game-level bootstrap intervals (B ≈ 200–1000) and a pairwise superiority matrix.
- [ ] Connectivity check on each refit; warn when a policy or group is disconnected from v0.2.04.
- [ ] Scheduler: focal-by-uncertainty, opponents near in rating, anchor-connectivity floor, small Randombot share, randomised and balanced seats.
- [ ] Confirmatory success-bar runner (Design A and/or B), separate from leaderboard games, exact binomial (or SPRT) report.
- [ ] Diagnostics: IIA homogeneity test; seat / start-player effect; drift of floating anchors between refits.

---

## 9. Flags on settled decisions

None of the settled decisions is badly flawed. Four points need care:

1. **Decomposition ("winner beats each other seat, losers not compared"): sound.** It is a consistent breaking for Plackett–Luce [src: Azari Soufiani et al. 2014, Thm 2], and in simulation it is unbiased and about as efficient as the full multi-way likelihood [sim]. Its one trap: the pairs from a game are dependent, so intervals must come from a game-level bootstrap. Naive intervals undercover (~0.90) [sim]. Khetan & Oh warn that naive rank-breaking "can result in inconsistent estimates" in general [src: arXiv:1601.05495, abstract]. That warning applies to other breakings (e.g. full breaking of partial rankings), not to position-1 breaking of winner-only data.
2. **Anchors "Randombot + v0.2.x": fine as fixed-weight members, but Randombot must not set the scale.** The v0.2.04 → Randombot gap is at least ~270 Elo (16/16, 2-seat) and probably much larger. Randombot results carry ≤ 1/3 of an even game's information at a 400-Elo gap [sim], so Randombot does little to anchor ratings near v0.2.x or above. This supports the map's open item **Heuristic anchor bots**: rungs between Randombot and v0.2.x would be needed if the Arena should also rate weak early policies precisely. They aren't needed for the success bar, which is measured against v0.2.04.
3. **"Win share above 1/3 vs v0.2.04" needs a precise lineup.** 1/3 is the correct null only when the other two seats are v0.2.04 (Design A). "Over mixed lineups" needs a different statistic, C's share of the games won by C or v0.2.04 tested against 1/2 (Design B). Read literally, "win share > 1/3 over mixed lineups" can pass or fail depending on how strong the third seats are, independent of C vs v0.2.04.
4. **One plain-Elo number per policy per seat count assumes Luce/IIA and transitivity.** Multiplayer kingmaking and population non-transitivity [src: Balduzzi et al. 2018; Vinyals et al. 2019] can break both. This doesn't invalidate the decision, but the IIA diagnostic (§1.2) should ship with v1 so a failure would show up.

---

## Sources

Primary sources consulted (accessed 2026-12-04):

- FIDE Handbook, *FIDE Rating Regulations* (effective 1 Oct 2025), §8.1–8.3. <https://handbook.fide.com/chapter/B022024>
- Elo, A. E. *The Rating of Chessplayers, Past and Present* (Arco, 1978). Cited via Balduzzi et al. 2018 [16] for the η = 16/32 update. The book itself is not freely online.
- Hunter, D. R. (2004). MM algorithms for generalized Bradley–Terry models. *Ann. Statist.* 32(1), 384–406. doi:10.1214/aos/1079120141. The Project Euclid full text couldn't be fetched; eq. (10), Assumption 1 and the home-advantage / Plackett–Luce MM forms are taken as restated in Caron & Doucet below.
- Caron, F. & Doucet, A. (2012). Efficient Bayesian inference for generalized Bradley–Terry models. *J. Comput. Graph. Stat.* arXiv:1011.1761. <https://arxiv.org/abs/1011.1761>
- Azari Soufiani, H., Parkes, D. C. & Xia, L. (2014). Computing parametric ranking models via rank-breaking. *ICML*, PMLR 32:360–368. <https://proceedings.mlr.press/v32/soufiani14.html>
- Khetan, A. & Oh, S. (2016). Data-driven rank breaking for efficient rank aggregation. *JMLR* 17. arXiv:1601.05495. <https://arxiv.org/abs/1601.05495>
- Coulom, R. *Bayesian Elo Rating* (BayesElo). <https://www.remi-coulom.fr/Bayesian-Elo/>
- Ballicora, M. *Ordo* README and `manual.tex`. <https://github.com/michiguel/Ordo>
- Glickman, M. E. (1999). Parameter estimation in large dynamic paired comparison experiments. *Appl. Statist.* 48(3), 377–394. <http://www.glicko.net/research/glicko.pdf>
- Herbrich, R., Minka, T. & Graepel, T. (2006). TrueSkill™: A Bayesian skill rating system. *NIPS 19*. <https://papers.nips.cc/paper_files/paper/2006/hash/f44ee263952e65b3610b8ba51229d1f9-Abstract.html>
- Weng, R. C. & Lin, C.-J. (2011). A Bayesian approximation method for online ranking. *JMLR* 12, 267–300 (partial-pair vs full-pair multi-player updates, eqs. 39–40). <https://www.jmlr.org/papers/volume12/weng11a/weng11a.pdf>
- Ebtekar, A. & Liu, P. (2021). Elo-MMR: A rating system for massive multiplayer competitions. *WWW '21*. arXiv:2101.00400 ("pairwise match outcomes are not independent, as they would be in a series of 1v1 matches"). <https://arxiv.org/abs/2101.00400>
- Silver, D. et al. (2017). Mastering chess and shogi by self-play with a general reinforcement learning algorithm (AlphaZero). arXiv:1712.01815, Methods (BayesElo, c_elo = 1/400, anchored baselines). <https://arxiv.org/abs/1712.01815>
- Berner, C. et al. (2019). Dota 2 with large scale deep reinforcement learning (OpenAI Five). arXiv:1912.06680, App. J. <https://arxiv.org/abs/1912.06680>
- Vinyals, O. et al. (2019). Grandmaster level in StarCraft II using multi-agent reinforcement learning (AlphaStar). *Nature* 575, 350–354, Extended Data figure captions. Methods paywalled; PFSP details not verified beyond the captions. <https://www.nature.com/articles/s41586-019-1724-z>
- Balduzzi, D., Tuyls, K., Perolat, J. & Graepel, T. (2018). Re-evaluating evaluation. *NeurIPS*. arXiv:1806.02643. <https://arxiv.org/abs/1806.02643>
- Stockfish Fishtest, *Fishtest Mathematics* (GSPRT). <https://official-stockfish.github.io/docs/fishtest-wiki/Fishtest-Mathematics.html>
- Wald, A. (1945). Sequential tests of statistical hypotheses. *Ann. Math. Statist.* 16(2), 117–186 (cited for SPRT; not re-read).

Repo evidence: `models/v0.2.04/metrics.json` (16/16 vs Randombot), `src/dungeon_runner/replay/eval/sim_metrics.py` (2-seat, seat-0 benchmark), `docs/welcome-to-the-dungeon.md` (random start player, clockwise bidding), `CONTEXT.md` (Arena Elo, Rating anchor, Rules epoch, Usual table size).

**Simulation provenance [sim].** Luce-model Monte Carlo in Python (numpy/scipy): 8 policies, 3,000 random 3-seat games per replicate, 300 replicates, game-level bootstrap B = 200. Online Elo used the decomposed pairs, pre-game ratings and a fixed anchor. Power tables used the normal-approximation formula plus an exact `scipy.stats.binom` search. Winner's-curse numbers: candidate strengths ~N(50, 30²), estimates = truth + N(0, SE²), 20,000 draws. The scripts were scratch work and are not checked in; the setups above are complete enough to re-run.
