# Research: Arena portal dashboards and "what's working" attribution

Answers wayfinder ticket #43 (child of map #35). Question: what do established tools and published projects show on dashboards for population-based or evolutionary training, how do they answer "what is and isn't working", and which charting library suits the portal's Quasar/Vue 3 frontend?

Glossary terms (**Arena**, **Arena Elo**, **rating anchor**, **Arena champion**, **rules epoch**, **usual table size**) follow `CONTEXT.md`. Sources are numbered and listed at the end; each claim cites its source as [n]. Lines marked **Recommendation** or **Inference** are this note's own synthesis, not claims from a source.

## TL;DR

- **Prior art agrees on a small set of views.** TensorBoard HParams ships three: a run table, parallel coordinates and a scatter-plot matrix [3]. W&B ships parallel coordinates plus a parameter-importance panel [1][2]. Optuna's plot set adds optimisation history, slice, contour, EDF, rank and timeline [5]. Population-specific papers add three more: a **phylogenetic tree** of exploit/copy events [8], **hyperparameter lineages** over time [8], and **population Elo over training against fixed reference agents** [9]. Head-to-head work shows **win-rate and match-count heatmaps** [13], and the multi-agent literature warns that a single Elo number hides cycles [11].
- **Recommended "what's working" method:** a **match-level structured Bradley–Terry (logistic) model**. It predicts each pairwise result from the *difference* in the two policies' feature vectors, with a per-policy random effect [16] and match-clustered (sandwich) standard errors [13]. Its coefficients read as "feature X is worth +k Arena Elo [95% CI]". Show it **next to a model-free view**: the top-quantile value of each feature, with a binomial CI, and how often each value appears among the top policies compared with the population's base rate [17][18].
- **Do not lead with fANOVA, a random-forest importance or SHAP.** They describe a surrogate fitted to a few dozen correlated, related policies. fANOVA averages over the *whole* configuration space [6]. Impurity importance is biased and correlated features hide each other [20]. SHAP is not causal without independence from confounders [19]. PBT populations tend to collapse to **one founder's descendants** [8], so features stop varying and become confounded with lineage [21].
- **Charting library recommendation: Apache ECharts via `vue-echarts`.** v8 targets Vue 3 [23]; ECharts is Apache-2.0 [27]. It has built-in heatmap, parallel coordinates, graph, tree, boxplot and custom series, plus dataZoom and brush [22][24]. Chart.js, which the maintainer already uses in portfolio-site, would need four third-party plugins to cover the same screens [26].

## 1. What existing tools show

| Tool / project | Views relevant to the Arena | Source |
|---|---|---|
| TensorBoard HParams | **Table view** (runs × hyperparameters × metrics). **Parallel coordinates view**: one line per run; brushing an axis highlights the runs passing through it; "useful for identifying which groups of hyperparameters are most important". **Scatter plot view**: each hyperparameter/metric against each metric, with brush-linking across plots. Clicking a run opens its metric-vs-step curve. | [3] |
| W&B | **Parallel coordinates**: one axis per config value or metric, one line per run, axes flippable and log-scalable. **Parameter importance**: a random forest trained on hyperparameters → metric, reporting its feature importance next to the linear correlation. | [1][2] |
| Optuna / Optuna Dashboard | `plot_optimization_history`, `plot_param_importances`, `plot_parallel_coordinate`, `plot_slice`, `plot_contour`, `plot_edf`, `plot_rank`, `plot_timeline`, `plot_intermediate_values`, Pareto/hypervolume plots (Plotly backend). The dashboard confirms history, importances and parallel coordinates. Importance evaluators are PED-ANOVA (default), fANOVA and MDI. | [4][5][31][32] |
| Ray Tune PBT | No built-in lineage UI. Every exploit/explore mutation is logged to `pbt_global.txt`, per-trial changes go to `pbt_policy_{i}.txt`, and `log_config` saves each config "so the config schedule can be reconstructed". The PBT guide plots parameter trajectories, with exploit "jumps", and the objective per trial. | [6a][7][7a] |
| PBT paper (Jaderberg et al. 2017) | **Fig. 6, phylogenetic tree**: branching = exploit (parameters copied), paths = training steps, edge colour = performance. **Fig. 7, hyperparameter lineages** of the final agents over training. | [8] |
| FTW / Capture the Flag (Jaderberg et al. 2019) | **Elo of the population throughout training**, plotted against baselines and fixed human/random reference bands. **Hyperparameter evolution** across the population as mean ± SD over time. Multi-agent Elo fitted by maximum likelihood with one agent anchored at 1000. | [9] |
| AlphaStar league | MMR of league competitors over training days. A league diagram where new competitors branch and old ones freeze. **Nash distribution over the league over time**. Strategy (unit mix) of the Nash mixture over time. | [10] |
| Chatbot Arena | **Pairwise win-rate heatmap plus battle-count heatmap** (Fig. 2). Bradley–Terry scores with **confidence intervals**, reported as approximate rank ranges. Bootstrap and sandwich CIs compared; sandwich chosen. | [13] |
| Re-evaluating Evaluation / α-Rank / Spinning Tops | Elo "bakes in" transitivity and has "no predictive power" in cyclic games. An agent's Elo "can be inflated by instantiating many copies of an agent it beats", which "can cause problems when Elo guides … population-based training". Alternatives: Nash averaging, mElo, α-Rank response graphs. Real games have a strong transitive axis plus cycles. | [11][12][14] |

**Inference:** prior art converges on (a) a sortable run table, (b) parallel coordinates with brushing, (c) per-run curves on click, (d) a lineage tree, and (e) a pairwise matrix. The FTW-style "population against anchors" chart maps directly onto Arena **rating anchors**.

## 2. Chart types per v1 must-have screen

**Recommendation**, built on §1. Every Arena Elo view is scoped to one **rules epoch** and one seat count, because ratings never span epochs (`CONTEXT.md`). Default to 3 seats, the **usual table size**.

### 2.1 Control (start/pause/resume, population & budget, add/pin/retire)
Mostly not charts. Use status tiles (daemon state, matches/hour, current epoch) and a population table with pin/retire actions. Add one small time series of compute used against the user-set budget (a line with a threshold markLine).

### 2.2 Leaderboard per seat count, with history and confidence
- **A table with an inline interval column** (a "forest plot" cell: dot = rating, whisker = 95% CI) and a rank-range column, following Chatbot Arena's rank-with-CI presentation [13]. Show games played, since CI width shrinks with sample size [13]. Mark **rating anchors** and **arena champion** eligibility visibly (champions must be browser-exportable, `CONTEXT.md`).
- **A per-row sparkline** of Arena Elo history.
- **Confidence needs a method.** Plain online Elo produces a point estimate only. Use one of these:
  - Glicko-style RD, where the 95% interval is rating ± 2·RD [15].
  - Periodic maximum-likelihood refits (Bradley–Terry/Elo MLE, as FTW does [9]) with bootstrap or sandwich CIs [13].

  **Inference:** this decision belongs to the rating/arena-loop ticket. The leaderboard cannot show confidence unless that ticket provides it.

### 2.3 Elo over time and training curves
- **Arena Elo over time:** one line per selected policy, with a **CI band** drawn as a lower series and a stacked upper-minus-lower area. ECharts ships this as its "Confidence Band" example [25]; in Chart.js it is `fill: '-1'` between datasets [28]. Add a **population envelope** (median and 10th–90th percentile band) against anchor reference lines, in the FTW style [9]. Draw a vertical marker at gated-promotion events. Start a fresh chart per rules epoch.
- **Training curves** (PPO loss, entropy, KL, value loss, …): small multiples with linked x-zoom (`dataZoom` [22]). For long curves, decimate (Chart.js LTTB/min-max decimation has constraints: line charts, linear/time x-axis, `parsing: false` [29]; uPlot is the high-volume specialist at ~50 KB [30]).
- **Hyperparameter schedules:** population mean ± SD over time [9], and per-lineage step lines [8].

### 2.4 Model detail (architecture, lineage, head-to-head)
- **Architecture:** a spec table (observation encoding, layers, parameter count, exportable yes/no).
- **Lineage:** a phylogenetic tree in the PBT Fig. 6 style [8]. Branch at each copy/exploit, colour edges by Arena Elo, and mark retired policies. ECharts `tree` supports orthogonal (LR/TB) and radial layouts. If crossover is adopted, a child has two parents, so lineage becomes a DAG. That needs the ECharts `graph` series with `layout: 'none'` and precomputed coordinates [24].
- **Head-to-head:** a row of the pairwise win-rate matrix with match counts, opponents sorted by Elo. A population-wide **win-rate heatmap plus count heatmap** follows Chatbot Arena [13]. Sorting by Elo makes non-transitive cells (a lower-rated policy that reliably beats a higher-rated one) stand out, which is the failure mode Balduzzi et al. warn Elo hides [11]. Multi-seat matches only produce winner-beat-each-loser pairs (`CONTEXT.md`), so cells show those derived pairwise counts.

### 2.5 "What's working" feature attribution
1. **A coefficient forest plot:** one row per architecture/hyperparameter feature, each showing an estimated Arena Elo effect with a 95% CI from the structured Bradley–Terry model (§3.1). Label each row with the number of policies and matches behind it.
2. **Conditional top-quantile plot** per feature value (strip or box plus a marker for the top-quantile value with a binomial CI) [17]. Next to it, a bar of the value's share among the top policies against its share in the whole population [17][18].
3. **Parallel coordinates** with Arena Elo as the last axis and brushing, the view every tool in §1 ships [1][3][5].
4. **Caveat panel:** a feature co-occurrence/correlation heatmap and a founder/lineage breakdown, so the reader sees when two features always travel together (§3.3).

## 3. Attribution methods and their pitfalls

### 3.1 Recommended: match-level structured Bradley–Terry with a policy random effect
- **Model.** P(i beats j) = σ(β·(x_i − x_j) + u_i − u_j), where x is a policy's feature vector and u_i ~ N(0, σ²) is a per-policy residual. BradleyTerry2 calls this the structured model, with ability as a linear predictor of "player-specific" covariates. The random effect "allows for variability between players with equal covariate values and induces correlation between comparisons with a common player", and it "produces more realistic (i.e., larger) standard errors" [16]. This is the same logistic family FTW used for its multi-agent Elo [9].
- **Why this over regressing per-policy Elo on features.** **Inference:** each policy plays many matches, so a match-level fit uses thousands of outcomes rather than N ≈ tens of noisy ratings. It also avoids treating estimated ratings as exact responses. β converts directly to Elo units (scale by 400/ln 10).
- **Uncertainty.** One 3-seat match yields two winner-beat-loser rows that share a match, so rows are not independent. Use cluster-robust (sandwich) standard errors clustered by match. Chatbot Arena uses sandwich errors for its BT coefficients and found them more stable than the bootstrap in small samples [13]. Add training steps / policy age as a covariate so "older" is not read as "better architecture" (**Inference**).
- **Implementation note (Inference).** `statsmodels` GLM/GEE (logit link, clustered SE) covers the fixed-effects version in Python. The random-effect version needs a mixed-model or Bayesian fit; if that is too heavy for v1, cluster the SE by policy instead.

### 3.2 Model-free companion: conditional top-quantile and over-representation
Andrychowicz et al. report two analyses per design choice [17]:
- For each value, the **95th-percentile performance** of configurations with that value, with a binomial CI. The authors frame this as roughly what you would get by random-searching the other choices with about 20 configurations.
- The **distribution of values among the top 5%** compared with the sampling distribution. Over-representation signals importance.

PED-ANOVA formalises this "top-γ set against a reference distribution" idea, using Pearson divergence and KDE with no random-forest surrogate [18]. It is now Optuna's default importance evaluator [4].

**Adaptation (Inference):** Arena candidates are produced by mutation and selection, not uniform sampling. Compare against the population's **actual base rate** of each value, not a uniform prior. With tens of policies, show raw counts rather than smoothed densities.

### 3.3 Pitfalls with small, non-independent populations
- **Shared ancestry.** In PBT's phylogenetic forests, "all final agents are descendants of the same, single initial agent" [8]. Species-level data related by phylogeny are not independent observations; Felsenstein's comparative method exists to correct for this [21]. **Inference:** inherited features end up confounded with founder lineage and can become fixed (zero variance), so their effect cannot be estimated at all. Show lineage, and consider a founder-level random effect.
- **Confounding and proxies.** SHAP and other predictive explanations make "correlations transparent", which "does not make them causal". Redundant features split or hide effects. Causal readings require features "independent … of unobserved confounders", and "randomized experiments remain the gold standard" [19].
- **Correlated features and biased importance.** Impurity (MDI) importance is "strongly biased" toward high-cardinality features. Correlated features lower each other's permutation importance. Importance describes "a particular model", so a poorly fitting model's importances mislead [20]. W&B's own docs say its correlation is linear-only, outlier-sensitive "when few hyperparameter configurations have been tried", and "not necessarily causation" [1].
- **fANOVA specifically.** It decomposes the variance of a random-forest surrogate over the **whole** configuration domain Θ [6]. The paper's demonstrations fit forests to the full set of (configuration, performance) pairs from a SMAC run [6]. **Inference:** an evolved population covers a narrow region, so fANOVA would mostly report the forest's extrapolation into regions the Arena never visited. The paper's "good region" variant caps performance values [6], and PED-ANOVA targets top subspaces directly [18].
- **Elo-specific traps.** Elo assumes transitivity and can be **inflated by copies of a beaten opponent** [11]. **Inference:** exploit/copy steps put near-duplicate policies in the population, which inflates the rating of policies that beat that family and biases any attribution fitted to Elo. The match-level model with policy random effects (§3.1) partly absorbs this. The head-to-head heatmap (§2.4) exposes it.
- **Survivorship (Inference).** Retired policies must stay in the attribution data. Fitting only the living population conditions on selection.

### 3.4 Strongest fix: designed comparisons
**Inference from [17][19]:** when the Arena varies a candidate, change **one feature at a time from a shared parent** (sibling or parent–child pairs), or randomise feature assignment within a generation. Each comparison then becomes a small randomised experiment, the "gold standard" in [19], instead of an observational regression. Andrychowicz et al. designed their study this way: choices randomly sampled within thematic groups, everything else held at a fixed base configuration [17].

## 4. Charting library for Quasar / Vue 3

| Library | Vue 3 binding | Covers the screens in §2? | Notes |
|---|---|---|---|
| **Apache ECharts + vue-echarts** | `vue-echarts` 8.3.2, peer deps `vue ^3.3`, `echarts ^6` [23][27] | Yes, natively: parallel, graph, heatmap, boxplot, custom series, tree (orthogonal/radial), dataZoom, brush, Canvas or SVG renderer [22][24]. Confidence band is an official example [25]. | Tree-shakable via `echarts/core` `use()`; `autoresize` option; events via `v-on` [23]. Apache-2.0 [27]. |
| Chart.js + vue-chartjs | `vue-chartjs` 5.3.7, supports Vue 3 and Chart.js 4 [26][27] | Lines, bars, bands (`fill`) [28], decimation [29]. Heatmap, graph/tree, parallel coordinates, boxplot and error bars all need community plugins (`chartjs-chart-matrix`, `-graph`, `-pcp`, `-boxplot`, `-error-bars`) [26]. | **Already used in portfolio-site** (`vue-chartjs` Bar/Line/Doughnut/PolarArea; `chart.js ^4.5.1` in `/Users/enmaku/code/portfolio-site/package.json`). |
| Plotly.js | none first-party (not checked) | Everything, including `parcoords` | Heavy: full bundle 4.82 MB min / 1.49 MB gzip. `parcoords` only ships in the `gl2d` (504 kB gz) and `strict` bundles [30a]. Optuna's plots use it [5]. |
| uPlot | community wrapper only [30] | Time series, lines, areas, OHLC, bars only [30] | ~50 KB, extremely fast. Worth adding later only if training curves get huge [30]. |
| Observable Plot | none | Exploratory, grammar-of-graphics, tabular data [33] | Better for ad-hoc analysis than for an interactive portal (**Inference**). |

**Recommendation:** use **ECharts via vue-echarts** for the portal. Every must-have chart type (heatmap, lineage tree/DAG, parallel coordinates with brushing, CI bands, boxplots) is first-party in one library with one interaction model. With Chart.js that coverage depends on four separately maintained plugins [26]. The cost is a second charting library in the maintainer's stack. **Inference:** the portal is a separate local app, not a portfolio-site page, so bundle sharing does not matter.

## 5. Things that may affect other tickets on the map
1. **Rating ticket:** "leaderboard with confidence" requires the rating method to produce uncertainty (Glicko RD [15] or periodic MLE + sandwich/bootstrap CIs [9][13]). Plain online Elo alone cannot. Elo inflation by copies [11] also matters if the Arena clones policies.
2. **Evolution / arena-loop ticket:** PBT-style exploit tends to collapse the population onto one founder [8]. That kills feature variance, and with it "what's working". If attribution is a goal, mutation design should keep diversity and prefer single-feature sibling variants (§3.4).
3. **Persistence/schema ticket:** attribution needs, per policy: a feature vector (architecture, observation encoding, hyperparameters), parent id(s) plus the mutation applied (Ray Tune's `pbt_policy` log is the analogue [7]), birth/retire time, training steps, and **retired policies' matches kept**. Head-to-head needs pairwise derived results with match id, for clustering. Two parents (crossover) would make lineage a DAG.

## Sources
1. W&B docs, "Parameter importance". https://docs.coreweave.com/guides/app/features/panels/parameter-importance/ (redirected from docs.wandb.ai)
2. W&B docs, "Parallel coordinates". https://docs.coreweave.com/guides/app/features/panels/parallel-coordinates/
3. TensorFlow, "Hyperparameter Tuning with the HParams Dashboard". https://www.tensorflow.org/tensorboard/hyperparameter_tuning_with_hparams
4. Optuna API, `optuna.importance.get_param_importances` and `optuna.importance`. https://optuna.readthedocs.io/en/stable/reference/generated/optuna.importance.get_param_importances.html ; https://optuna.readthedocs.io/en/stable/reference/importance.html
5. Optuna API, `optuna.visualization`. https://optuna.readthedocs.io/en/stable/reference/visualization/index.html
6. Hutter, Hoos, Leyton-Brown, "An Efficient Approach for Assessing Hyperparameter Importance", ICML 2014, PMLR 32. https://proceedings.mlr.press/v32/hutter14.html (PDF: https://proceedings.mlr.press/v32/hutter14.pdf, §1, §3, §4)
6a. Ray Tune, "Visualizing Population Based Training". https://docs.ray.io/en/latest/tune/examples/pbt_visualization/pbt_visualization.html
7. Ray Tune API, `PopulationBasedTraining`. https://docs.ray.io/en/latest/tune/api/doc/ray.tune.schedulers.PopulationBasedTraining.html
7a. Ray Tune, "A Guide to Population Based Training". https://docs.ray.io/en/latest/tune/examples/pbt_guide.html
8. Jaderberg et al., "Population Based Training of Neural Networks", arXiv:1711.09846 (Figs. 6–7 and their discussion). https://arxiv.org/abs/1711.09846
9. Jaderberg et al., "Human-level performance in first-person multiplayer games with population-based deep reinforcement learning", arXiv:1807.01281 (Fig. 2b; Supplementary "Elo Calculation"). https://arxiv.org/abs/1807.01281
10. DeepMind, "AlphaStar: Mastering the real-time strategy game StarCraft II" (league figures). https://deepmind.google/discover/blog/alphastar-mastering-the-real-time-strategy-game-starcraft-ii/ (Nature paper Vinyals et al. 2019, doi:10.1038/s41586-019-1724-z, paywalled, not read)
11. Balduzzi, Tuyls, Perolat, Graepel, "Re-evaluating Evaluation", NeurIPS 2018, arXiv:1806.02643 (§1). https://arxiv.org/abs/1806.02643
12. Omidshafiei et al., "α-Rank: Multi-Agent Evaluation by Evolution", arXiv:1903.01373 (response graphs; AlphaZero evaluations through training, Fig. 11). https://arxiv.org/abs/1903.01373
13. Chiang et al., "Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference", arXiv:2403.04132 (Fig. 2; §5 confidence intervals; App. A). https://arxiv.org/abs/2403.04132
14. Czarnecki et al., "Real World Games Look Like Spinning Tops", arXiv:2004.09468 (Fig. 1). https://arxiv.org/abs/2004.09468. Also Lanctot et al., "A Unified Game-Theoretic Approach to Multiagent RL" (PSRO), NIPS 2017, arXiv:1711.00832. https://arxiv.org/abs/1711.00832
15. Glickman, "The Glicko system". https://www.glicko.net/glicko/glicko.pdf
16. Turner & Firth, BradleyTerry2 vignette, "Bradley-Terry Models in R" (§3.1 structured model; random effects). https://cran.r-project.org/web/packages/BradleyTerry2/vignettes/BradleyTerry.html
17. Andrychowicz et al., "What Matters In On-Policy Reinforcement Learning? A Large-Scale Empirical Study", arXiv:2006.05990 (§2 "Basic experimental design"). https://arxiv.org/abs/2006.05990
18. Watanabe, Bansal, Hutter, "PED-ANOVA: Efficiently Quantifying Hyperparameter Importance in Arbitrary Subspaces", IJCAI 2023, arXiv:2304.10255. https://arxiv.org/abs/2304.10255
19. Dillon, LaRiviere, Lundberg, Roth, Syrgkanis, "Be careful when interpreting predictive models in search of causal insights", SHAP docs. https://shap.readthedocs.io/en/latest/example_notebooks/overviews/Be%20careful%20when%20interpreting%20predictive%20models%20in%20search%20of%20causal%20insights.html. SHAP itself: Lundberg & Lee, "A Unified Approach to Interpreting Model Predictions", NeurIPS 2017, arXiv:1705.07874.
20. scikit-learn User Guide, "Permutation feature importance". https://scikit-learn.org/stable/modules/permutation_importance.html
21. Felsenstein, "Phylogenies and the Comparative Method", *The American Naturalist* 125:1–15 (1985), doi:10.1086/284325 (metadata verified via Crossref; full text paywalled, cited for its well-known thesis that related taxa are not independent data points)
22. Apache ECharts, "Features". https://echarts.apache.org/en/feature.html
23. vue-echarts README. https://github.com/ecomfe/vue-echarts
24. ECharts source: `src/chart/graph/GraphSeries.ts` (`layout?: 'none' | 'force' | 'circular'`), `src/chart/tree/TreeSeries.ts` (`layout?: 'orthogonal' | 'radial'`, `orient`). https://github.com/apache/echarts
25. ECharts example "Confidence Band" (stacked lower/upper series). https://github.com/apache/echarts-examples/blob/gh-pages/public/examples/ts/confidence-band.ts
26. Chart.js "awesome" list (chart-type extensions; vue-chartjs). https://github.com/chartjs/awesome
27. npm registry metadata, checked 2026-12-04: echarts 6.1.0 (Apache-2.0); vue-echarts 8.3.2 (peer `vue ^3.3.0`, `echarts ^6.0.0`); chart.js 4.6.2; vue-chartjs 5.3.7 (peer `vue ^3.0.0-0 || ^2.7.0`, `chart.js ^4.1.1`). https://registry.npmjs.org/
28. Chart.js docs, "Area Chart" (fill modes). https://www.chartjs.org/docs/latest/charts/area.html
29. Chart.js docs, "Data Decimation". https://www.chartjs.org/docs/latest/configuration/decimation.html
30. uPlot README. https://github.com/leeoniya/uPlot
30a. plotly.js `dist/README.md` (bundle sizes and partial-bundle contents). https://github.com/plotly/plotly.js/blob/master/dist/README.md
31. optuna-dashboard README. https://github.com/optuna/optuna-dashboard
32. optuna-dashboard HITL tutorial (History and Parallel Coordinate plots). https://optuna-dashboard.readthedocs.io/en/latest/tutorials/hitl.html
33. Observable Plot README. https://github.com/observablehq/plot
