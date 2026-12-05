# Arena search space: architecture families and observation encodings

Research for [#39](https://github.com/enmaku/dungeon-runner/issues/39), a child of the Arena map [#35](https://github.com/enmaku/dungeon-runner/issues/35). Terms follow `CONTEXT.md` (**arena**, **observation encoding**, **arena champion**, **usual table size**, **web game engine**).

**Question.** Which architecture families and **observation encodings** belong in the **arena**'s search space for a small, imperfect-information, 2–4 seat press-your-luck card game? What does the literature say matters at this scale, and what does each option cost for browser inference?

Researched 2026-12-04. Sources are listed at the end. `[n]` refers to them. Local code is cited by path.

---

## Answer

1. **At this scale, what the policy can see matters more than how the network is built.** Every system cited here for a comparable card game uses small, plain networks: MLPs, sometimes with an LSTM over recent moves. Their gains come from feature design, history windows, and privileged training signals, not from exotic blocks [3][5][6][7][8]. Today's 87-dim encoding leaves out several pieces of honest information (§2). Fixing those is the cheapest likely win.
2. **Shortlist for the search space** (§5). Five architecture × encoding cells, plus a few knobs that apply to every cell:
   - **A.** The current MLP × **E0** (today's flat 87-dim vector). This is the control.
   - **B.** A pre-LN residual MLP × **E1** (a richer flat vector, honest).
   - **C.** An entity encoder (DeepSets-style pooling) × **E2** (tokens for seats, equipment and known cards).
   - **D.** A small Set Transformer / self-attention encoder × **E2 or E3** (E3 adds a public event log). Not exportable until the export path is proven, so it cannot be **arena champion** yet.
   - **E.** A bounded event-log encoder × **E3**. Use pooling or attention, not a recurrent layer, in TF.js (§6).
   - **Knobs for every cell:** separate vs shared policy/value trunk, phase-specific policy heads, activation, LayerNorm on/off, weight decay, width and depth.
3. **Deprioritise** mixture-of-experts, RMSNorm, and recurrent policies trained with backprop through time and carried hidden state. The evidence at this scale is weak or negative, or the export cost is high (§4).
4. **Browser inference cost is not the binding constraint. The export path is.** Every shortlisted model runs in roughly 2–12 ms per decision on the TF.js CPU backend (measured, §6), except a TF.js GRU at roughly 110–120 ms. Three things decide eligibility: which layers `tf.loadLayersModel` can deserialize, the hand-written per-architecture rebuild in portfolio-site's converter, and a JS twin for each encoding.
5. **Two things that affect other tickets.**
   - A **value network trained on hidden information** (a "privileged critic") costs nothing in the browser, because only the policy is exported. This is a cheap, evidenced win [7][8][17].
   - **The current JS twin disagrees with Python on sacrifice action indices** once any equipment has been sacrificed (§2.3). Every new encoding needs Python ↔ JS parity fixtures that cover mid-round states.

---

## 1. What the game's structure says an encoder should exploit

Sources: `docs/welcome-to-the-dungeon.md`, `src/dungeon_runner/match.py`, portfolio-site `engine/kernel.js`.

- **Tiny, fully known deck.** 13 monster cards with a fixed composition (2,2,2,2,2,1,1,1 over 8 species), all reshuffled every round. Any seat can therefore compute exactly which cards it has not seen: deck composition minus its own adds, its own sacrificed monsters and its pending card. This is the analogue of the explicit belief or range inputs used in poker solvers [5][6].
- **The dungeon pile is a stack.** The last card added is the first card revealed: Python `match.py` appends to `dungeon_pile` and pops from `d_remaining`, and JS `kernel.js` reverses `dungeonMonsters` on entering the dungeon. Pile count is public. So a seat that added a card knows that card's position in the pile. That matters for Polymorph (swap with the next card), Demonic Pact (also defeats the next card), Fire Axe timing and Vorpal declaration.
- **Each seat's private information is small and grows step by step.** It is the seat's own adds (species and position), its own sacrificed monsters, and its pending card. The public record is short: per round, at most 13 draw events (each followed by add or sacrifice-with-a-named-tile) plus passes. That is about 20 events per round. Rule (Learned Belief Search [9]): *the public trajectory plus the current private observation carries the same information as the entire private trajectory.* So an honest encoding is the public event log plus the seat's private card facts. No other hidden state is needed.
- **Each phase uses its own slice of the action space.** Bidding uses indices 0–8, pick-adventurer 9–12, and the dungeon 13–25 (`actions_codec.py`). This makes the case for phase-specific heads (§4.7).
- **Seats are permuted but ordered.** There are 2–4 seats, and clockwise order matters for who acts next. Opponents are interchangeable apart from their relative position. A set encoder over seats with a relative-position feature fits this. So does a simple self-centred seat rotation.
- **Equipment meaning depends on the hero.** Slot *k* means a different tile for each hero (24 tiles in total). Today the network must learn that interaction from a 4-way hero one-hot × 6 slot flags. An embedding per equipment tile removes that burden.

## 2. Today's observation encoding (E0, 87 dims)

### 2.1 What it carries

`src/dungeon_runner/rl/observation.py` (JS twin: portfolio-site `nn/policyAdapter.js`):

- one-hots for phase, bidding subphase and dungeon subphase;
- seat count, and the active seat as an *absolute* index;
- per absolute seat: success cards, aid flips, eliminated, passed;
- the hero one-hot;
- pile count, deck count and success cards left;
- 6 hero-slot flags for equipment still in the centre;
- the pending card (species, strength, icons), visible to the drawer only;
- own-add counts per species, capped at 2;
- is-active and is-runner flags;
- for the runner only: current monster species, HP, cards remaining, dungeon-subphase flags, Polymorph spent, Axe spent, and two scalar summaries of equipment still in play.

### 2.2 What it leaves out that an honest encoding could carry

None of the items below exposes opponents' hidden information.

| Omission | Why it matters here | Honest? |
|---|---|---|
| **Identities of own sacrificed monsters** this round (`sacrifice_rows` in Python, never encoded) | They are removed from the unseen pool, which sharpens counting of the pile's contents. | Yes. The seat drew the card. |
| **Derived unseen-card multiset** (8 counts) and **unknown-in-pile count** (pile size minus own adds) | This is the belief input. A ReBeL- or DeepStack-style range input is the solver analogue [5][6]. | Yes. Derived from own facts and public counts. |
| **Public per-seat round history**: number of adds, number of sacrifices, which tile each seat sacrificed, order of passing, events since own last action | Opponents' add/sacrifice choices are the only signal about what they put in the pile. This is what history encoders exploit in Dou Dizhu and Hanabi [3][7][10]. | Yes. Every one of these actions happens in public. |
| **Self-centred seat layout**. The player block uses absolute seat order, so the same situation looks different from seat 0 and seat 2. | Removes a symmetry the network has to learn, and matters more as table sizes vary between 2 and 4. | Yes. A permutation of existing features. |
| **Positions of own adds in the pile**, and in the dungeon **which own adds are still unrevealed** and whether **the next card is a known own add** | Turns Polymorph, Pact and Axe from a gamble into an informed decision when the next card is the seat's own. | Yes by table rules: pile count is public. **Fairness note:** this goes beyond the human memory aid in the rules doc, which lists contributions but not their positions. The maintainer should decide whether to also show it in the UI. |
| **Per-tile dungeon equipment state**. `_dungeon_block` computes 6 in-play flags but emits only `msum` and `mcnt`, which are nearly redundant (`observation.py:88–93`). | Healing Potion, Vorpal and Pact being spent is not distinguishable. | Yes. Runner's own state. |
| **Declared Vorpal target species**, and whether Vorpal is spent (`d_vorpal_target` is never encoded) | After declaring, the policy cannot see what it declared when deciding on Axe or Polymorph. | Yes. |
| **Monsters revealed so far in this run** (8 counts) | They determine what is left in the pile, which matters for Axe, Polymorph and the Omnipotence odds. | Yes. Reveals are public. |
| **Previous-round results**: who ran, hero, success or failure, cards revealed | Lets the policy model opponents' style across a match (for example, an opponent who keeps adding the Dragon). | Partly. **Careful:** JS `lastDungeonRun.monsters` contains the *whole* pile, including cards never revealed on a death (`kernel.js:570`). A cross-round encoder must use only cards that were actually revealed. |

There is a second leak trap. JS `bidding.discardedMonsterCards` pools *all* seats' sacrificed monsters together (`kernel.js:521`). A JS encoder that reads it for "own sacrifices" would leak opponents' cards. The JS side needs a per-seat record (a new engine state field, so a new **rules epoch** pin) or a stateful encoder that remembers its own pending cards.

### 2.3 Parity bug found while reading the twin

Python and JS disagree on sacrifice action indices.

- **Python** `actions_codec._index_for_sacrifice` indexes slots by the **full hero loadout**.
- **JS** `policyAdapter.getSacrificeSlots` first **filters to equipment still in the centre** (`policyAdapter.js:135–141`). It uses that filtered list both to encode (mask and labels) and to decode.

Checked with a Warrior after Plate Armor was sacrificed:

| Tile | Python index | JS index |
|---|---|---|
| `W_SHIELD` | 4 | 3 |
| `W_VORPAL` | 5 | 4 |
| `W_SPEAR` | 8 | 7 |

The masks are also shifted: Python legal slots are `[0,1,1,1,1,1]` and JS legal slots are `[1,1,1,1,1,0]`.

Consequences:

- After the first sacrifice in a round, a Python-trained policy running in the browser sacrifices the wrong tile.
- **Derived training rows** carry JS-convention labels, because the dataset harness calls `encodeActionIndex` (`src/dungeon_runner/replay/harness/build_match_dataset.mjs:126`). PPO uses the Python convention, so BC and PPO train on conflicting labels.

The JS tests (`policyAdapter.test.js`) only cover a full centre, so they miss this. This is outside #39's scope and is reported here because it bears directly on the "new encoding needs a JS twin" rule.

## 3. Encoding ladder for the search space

| Id | Shape | Content | JS twin effort |
|---|---|---|---|
| **E0** | flat 87 | Today's encoding. | Exists (but see §2.3). |
| **E1** | flat, roughly 170–200 | E0 **plus appended** blocks: own sacrifices, unseen multiset, unknown-in-pile count, per-seat public round stats, sacrificed-by-seat per tile, per-tile dungeon state, Vorpal target and spent flag, revealed-this-run counts, own-add positions. A sibling variant **E1-ego** also rotates the seat blocks to be self-centred. | Moderate. Mostly arithmetic over state the engine already has, plus a per-seat own-sacrifice record (§2.2). |
| **E2** | tokens (≤ ~32) | Seat tokens (relative offset, scores, passed, add and sacrifice counts); equipment tokens (tile id of 24, status: centre, sacrificed by offset *k*, in play, spent); known-card tokens (species, provenance: own add, own sacrifice, pending, revealed; pile position); one global token (phase, counts, hero). Seat count is handled by masking, not padding. | Higher. Token builder plus fixed-size padding and masks. |
| **E3** | E2 or E1 + event log (≤ ~24 events) | Public events this round: (relative seat, draw→add / draw→sacrifice(tile) / pass, pile size after), with order kept by a position feature. Optionally a few cross-round summary tokens. | Higher. Must filter hidden fields carefully (§2.2). |

Design notes:

- **Make E1 append-only relative to E0.** Then weights carry over: new input weights start at zero, which preserves the inherited function exactly. OpenAI Five's "surgery" did this kind of Net2Net-style function-preserving transfer when observations or layers changed [11]. This matters for weight inheritance in the evolution ticket. Self-centred rotation breaks the transfer, which is why it is a separate variant (E1-ego).
- **Multiset counts already are a DeepSets encoding when the vocabulary is tiny.** A sum of per-card embeddings over 8 species equals a linear map of the count vector. Deep CFR sums card embeddings per permutation-invariant group for the same reason [5]. Set and attention encoders only add value over E1 when tokens carry *per-entity* attributes such as owner, position or status (E2/E3), or when seat count varies.

## 4. Architecture families

Cost figures are for one decision at batch size 1. Latencies are from §6.

### 4.1 Plain MLP (control) and pre-LN residual MLP

- **Evidence.**
  - Small card-game systems use plain MLPs. ReBeL uses an MLP with GeLU and LayerNorm for HUNL and Liar's Dice, with a 2×256 value network for Liar's Dice [6]. Deep CFR uses a 7-layer, 98,948-parameter network [5]. DouZero uses a 6×512 MLP on top of an LSTM [3]. Hanabi's Rainbow baseline is a 2×512 MLP [10].
  - In RL, the pre-LN residual block plus a final LayerNorm (SimBa) improved sample efficiency across off-policy and on-policy RL, including **PPO** on Craftax [12]. BroNet (LayerNorm after every dense layer, plus residual blocks and weight decay) scaled better than plain MLPs [13]. Pre-LN residual blocks give a clean identity path [14] and train without learning-rate warm-up [15].
- **Why it might help here.** It allows deeper or wider trunks without optimisation trouble, and the arena will vary depth and width.
- **Browser cost.** The current MLP has about 0.71M parameters and runs in about 2.1–2.5 ms. A 3-block pre-LN residual MLP at d=256 has about 1.6M parameters and runs in about 4–4.8 ms. Both use stock tfjs layers only (`Dense`, `LayerNormalization`, `Add`). This is the lowest-risk path to **arena champion**.
- **Encoding.** E0, E1, E1-ego.

### 4.2 Normalisation variants: LayerNorm vs RMSNorm

- **Evidence.** RMSNorm drops LayerNorm's [2] re-centring, matches its quality, and is 7–64% faster on large models [16].
- **Why it might help here.** It barely does. At under 2M parameters the speed-up is noise.
- **Browser cost.** tfjs 4.22 has no RMSNorm layer, so it would need a custom JS layer (`node_modules/@tensorflow/tfjs-layers/dist/layers/normalization.*`).
- **Verdict.** Not worth a search dimension. Make "LayerNorm on/off, and where" the knob instead. LayerNorm plus weight decay is also the best-evidenced guard against loss of plasticity under nonstationarity [18]. The arena is nonstationary by construction, because opponents keep changing.

### 4.3 Gated activations (GLU, SwiGLU, GEGLU)

- **Evidence.** They improved transformer language-model perplexity with parameter count held equal [19]. There is no RL or card-game evidence. The paper credits their success to "divine benevolence" [19].
- **Why it might help here.** Possibly a little; it is cheap to try.
- **Browser cost.** Expressible with stock tfjs layers: `Dense(swish)` and `Dense(linear)` combined by `Multiply`. The `swish` and `gelu` activations are registered in tfjs 4.22.
- **Verdict.** Include it as a value of the **activation knob** {relu, gelu [4], swiglu} inside families A–C, not as its own family.

### 4.4 Set and permutation-invariant encoders (DeepSets, Set Transformer)

- **Evidence.**
  - DeepSets: any permutation-invariant function decomposes as ρ(Σφ(x)) [20].
  - The Set Transformer adds attention between elements, using induced points to keep cost at O(nm) [21].
  - Relational deep RL uses self-attention over entities [22]. OpenAI Five pools per-unit embeddings into a 4096-unit LSTM [11].
  - In card games, the sum of card embeddings per group in Deep CFR is DeepSets with a linear φ [5].
- **Why it might help here.**
  - It handles 2–4 seats natively instead of zero padding.
  - It shares weights across equivalent opponents.
  - It gives equipment tiles identity embeddings instead of hero-dependent slots.
  - It gives cards per-card attributes (owner, pile position, revealed).
  - It is **not** expected to beat E1 on card identities alone (§3).
- **Browser cost.**
  - **DeepSets (C)**: about 0.15M parameters and about 2.3–2.7 ms. It uses stock layers: `Dense` on a 3D tensor, `Multiply` by a mask, `GlobalAveragePooling1D` and `GlobalMaxPooling1D`, `Concatenate`.
  - **Self-attention (D)**: 2 blocks, 32 tokens, d=64, about 12 ms with raw tfjs ops. It is **not loadable with the stock layers API**: tfjs 4.22 ships `MultiHeadAttention` source under `layers/nlp/`, but the package entry point never imports it and the bundled `tf.node.js` / `tf.js` do not contain it (checked in portfolio-site `node_modules`). Deploying it needs one of: a custom JS layer, a TF.js graph model, or ONNX Runtime Web. ONNX Runtime Web's WASM backend supports all ONNX operators; WebGL, WebGPU and WebNN support only a subset [23].
- **Encoding.** E2, or E3 for attention.

### 4.5 Transformers over tokenised state

These are the same as D, with more tokens or layers. Ni et al. found that transformers help RL tasks that need *long* memory (up to 1500 steps) but not credit assignment [24]. This game's memory requirement is about 20 public events per round. A 1–2 block encoder is the most this game can use. A full-match token history adds cost with no clear benefit, so keep it out of v1.

### 4.6 Recurrent or attention models over move history

- **Evidence.**
  - Hanabi agents use LSTMs: SAD is 1 FC layer of 512 + 2 LSTM layers of 512 [25]; ACHA is a 2-layer LSTM of 256 [10]. The Hanabi Challenge authors suggest that the feed-forward Rainbow's lack of history "possibly mak[es] it harder to learn multi-step conventions" [10].
  - DouZero feeds **only the most recent 15 moves** into an LSTM inside an otherwise feed-forward model [3]. PerfectDou does the same: its LSTM length is 15, 5 moves per player [7].
  - In general RL, GRU was the best general-purpose memory model in POPGym, ahead of linear transformers [26]. Recurrent model-free RL is a strong POMDP baseline [27].
- **Why it might help here.** Opponents' add/sacrifice sequences are the only evidence about the pile. Card games use *bounded windows that are re-encoded statelessly* at each decision, not hidden state carried across the game. That avoids recurrent PPO (BPTT, storing hidden state) and avoids keeping hidden state across turns in the browser.
- **Browser cost.**
  - A tfjs `GRU(64)` over 24 events took **about 110–120 ms** per decision on the CPU backend. tfjs-layers runs RNNs one time step at a time, so the cost is per-step op dispatch.
  - That fits the game's 600 ms budget (`DEFAULT_NN_INFER_BUDGET_MS`) but is about 50× an MLP.
  - Encoding the same log with a position feature plus pooling (C) or attention (D) is about 10× cheaper.
- **Verdict.** Encode the event log (E3) with pooling or attention in TF.js. Keep a GRU variant only if non-champion probes show it clearly wins.

### 4.7 Mixture-of-experts and phase-specific heads

- **Evidence.**
  - Soft MoE unlocked parameter scaling for value-based deep RL on Atari. In the paper's own PPO and SAC appendix on MuJoCo it gave "no significant performance gains nor degradation", and Top-1 MoE degraded performance [28].
  - Suphx (Mahjong) uses **separate models per decision type**: discard, Riichi, Chow, Pong, Kong [8].
  - PerfectDou scores each legal action by concatenating its features with the state representation [7]. The analogue here is scoring sacrifice choices by equipment embedding rather than by hero-dependent slot.
- **Why it might help here.** Bidding, pick-adventurer and dungeon decisions use different action slices and rely on different features.
- **Browser cost.** Hard routing by phase is a known flag, so it needs no learned router. Compute all heads and select one, or let the mask do it: about 3 small `Dense` stacks on stock layers.
- **Verdict.** Make **phase-specific heads** a knob on every family. Drop learned MoE.

### 4.8 Separate vs shared policy/value trunks, and the privileged critic

- **Evidence.**
  - Separate trunks did better in 4 of 5 MuJoCo tasks [29], which recommends "a wide value MLP (no layers shared with the policy)".
  - Phasic Policy Gradient lays out the trade-off: shared features help, but the two objectives interfere [30].
  - Training a critic on **hidden information** that the actor never sees:
    - asymmetric actor-critic [17];
    - MAPPO's centralised value function, which is "only utilized during training" (cooperative setting) [31];
    - in a **competitive card game**, PerfectDou's perfect-training-imperfect-execution (PTIE). Its perfect-feature critic beat an imperfect-feature critic in head-to-head play against DouZero: win rate 0.732 vs 0.717 against DouZero trained on about 1e9 samples, and 0.524 vs 0.486 against DouZero trained on about 1e10 [7].
    - Suphx's "oracle guiding" gradually drops perfect features out of the *policy* instead [8].
- **Why it might help here.** portfolio-site's converter exports only `policy_logits_model` (`scripts/convert-dungeon-runner-policy-weights.py:53–61`). The value head never reaches the browser. A value trunk that sees the full pile and the set-aside cards is therefore **free at inference and honest at play**, *provided it is a separate trunk*. With a shared trunk, privileged features would flow into the policy.
- **Verdict.** Arena knob: {shared, separate, separate + privileged critic}.

### 4.9 Small-model regularisation

- **Evidence.**
  - LayerNorm plus weight decay is the most robust guard against loss of plasticity, including in RL [18]. BroNet pairs LayerNorm with weight decay [13].
  - Observation normalisation with running mean and variance is "crucial" across MuJoCo tasks [29] and is part of SimBa [12]. When exporting, fold it into the first `Dense` layer.
  - For warm-starting or weight inheritance, shrink-and-perturb recovers generalisation that plain warm-starts lose [32].
- **Search knobs.** Weight decay {0, small}, LayerNorm placement, and observation normalisation on/off. Shrink-and-perturb belongs in the evolution ticket's inheritance operator.

## 5. Recommended shortlist (search space v1)

| Cell | Architecture | Encoding | Champion-eligible today? | Approx. browser cost (CPU tfjs) | Why |
|---|---|---|---|---|---|
| A | Plain MLP (current shape) | E0 | Yes | ~0.7M params, ~2 ms | Control. Lets **arena Elo** separate architecture gains from encoding gains. |
| B | Pre-LN residual MLP (SimBa/BroNet style), activation ∈ {relu, gelu, swiglu} | E1 / E1-ego | Yes, once the E1 JS twin exists | ~0.5–1.6M, 2–5 ms | Best expected value per unit of effort. Gains come from the honest missing information (§2.2). Weights carry over from A if E1 is append-only. |
| C | DeepSets entity encoder → residual MLP | E2 | Yes, once the E2 JS twin exists | ~0.15M, ~2.5 ms | Native 2–4 seats, equipment identity, per-card attributes. Stock layers only. |
| D | 1–2 block Set Transformer / self-attention | E2 or E3 | **No** (needs a custom layer, graph model or ONNX export) | ~0.1M, ~12 ms | Upper-bound probe: is per-entity interaction worth the export work? |
| E | Event-log encoder (position feature + pooling or attention) + C or B trunk | E3 | Pooling: yes, once the twin exists. Attention: as D. | 3–12 ms | Tests whether public action history beats E1's summary counts. That is the main open question for opponent modelling. |

**Knobs on every cell:**

- trunk sharing ∈ {shared, separate, separate + privileged critic};
- phase-specific policy heads on/off;
- LayerNorm on/off;
- weight decay;
- width and depth;
- observation normalisation.

**Excluded from v1:** learned MoE, RMSNorm, recurrent hidden-state policies with BPTT, and full-match transformers.

Suggested order of work: A → B(E1) → B + separate privileged critic → C → E. Run D in parallel as a non-champion probe.

## 6. Browser inference cost: measurements and export constraints

**Measurements** were taken on the maintainer's Apple M2 with Node 23.7, `@tensorflow/tfjs` 4.22 **CPU backend** (pure JS), batch size 1, after 20 warm-up runs, averaged over 300 runs, in two passes. The scripts were throwaway and lived in the session scratchpad. The browser uses WebGL on the main thread (`nn/runtime.js` header), where per-op dispatch overhead is higher than in plain JS. Treat these numbers as a ranking, not absolute values.

| Model | Params | ms/decision |
|---|---|---|
| Current MLP 87→512×3→256→26 (LN, ReLU) | 711,962 | 2.1–2.5 |
| Pre-LN residual MLP, d=256, 3 blocks, input 170 | 1,629,210 | 4.0–4.8 |
| DeepSets, 32 tokens, d=96, + MLP 256×2 | 146,138 | 2.3–2.7 |
| 2-block self-attention, 32 tokens, d=64, 4 heads (raw ops) | ~0.1M | ~12 |
| GRU(64) over 24 events + MLP 256×2 | 149,722 | 107–122 |

Model **load** is the real latency risk, not FLOPs: `runtime.js` notes that cold predict or load on the worker "routinely exceeds" an 8 s timeout. Parameter count drives download size (float32 weights, about 2.8 MB for the current MLP). Families C, D and E are all *smaller* than today's model.

**Export constraints** (these shape the framework/export ticket):

1. `tf.loadLayersModel` only deserialises registered layer classes:
   - **Available:** `Dense`, `LayerNormalization`, `Add`, `Multiply`, `Concatenate`, global pooling, `Embedding`, `GRU`/`LSTM`, and the `gelu`/`swish` activations.
   - **Not available:** `MultiHeadAttention` (not imported by the entry point) and RMSNorm.
2. The converter **rebuilds a hard-coded Sequential MLP** and copies weights by layer name (`convert-dungeon-runner-policy-weights.py:53–68`), then patches the Keras 3 → TF.js JSON (`normalize_tfjs_model_json`). Every new family needs a generic export path in place of this one-off rebuild.
3. ONNX Runtime Web (WASM) would remove the operator-coverage limit [23]. It would mean a new inference runtime in portfolio-site, which is the "possibly a new inference runtime" item in the map's *Not yet specified* list.

## 7. Evidence from comparable games

| Game | System | Architecture | Encoding lessons |
|---|---|---|---|
| Dou Dizhu | DouZero [3] | LSTM over the last 15 moves + 6×512 MLP, Q(s,a) with the action as input | Card-count matrices, plus a bounded history window. |
| Dou Dizhu | PerfectDou [7] | LSTM policy with per-action features; MLP critic | The critic sees perfect information. Using imperfect features only for the value function cost head-to-head win rate (§4.8). |
| Mahjong | Suphx [8] | CNNs per decision type | Channel encodings, look-ahead features, and oracle guiding (perfect features dropped out over training). |
| Poker (HULH/HUNL) | Deep CFR [5], ReBeL [6] | Small MLPs with card embeddings, GeLU and LayerNorm | Card embeddings summed per set; explicit belief or range inputs. |
| Liar's Dice | ReBeL [6] | Value network of 2×256 | Last bid one-hot plus beliefs. Tiny networks are enough. |
| Hanabi | Hanabi Challenge [10], SAD [25], LBS [9] | MLP + 2-layer LSTM; a feed-forward net lagged | History or memory matters for conventions. Public and private observations are split. |
| Skull | — | — | **No primary research literature found**, so no evidence either way. |

---

## Sources

1. `CONTEXT.md`, `docs/welcome-to-the-dungeon.md`, `src/dungeon_runner/rl/{observation,model,actions_codec}.py`, `src/dungeon_runner/match.py`, `src/dungeon_runner/replay/harness/build_match_dataset.mjs` (this repo). portfolio-site `src/features/dungeon-runner/nn/{policyAdapter,runtime}.js`, `engine/kernel.js`, `scripts/convert-dungeon-runner-policy-weights.py`, and `node_modules/@tensorflow/tfjs-layers` 4.22.0 (read-only).
2. Ba, Kiros & Hinton, *Layer Normalization*, 2016. https://arxiv.org/abs/1607.06450.
3. Zha et al., *DouZero: Mastering DouDizhu with Self-Play Deep RL*, ICML 2021. https://arxiv.org/abs/2106.06135. Fig. 3 and App. C.1: last 15 moves → LSTM; 6-layer MLP of 512.
4. Hendrycks & Gimpel, *Gaussian Error Linear Units (GELUs)*, 2016. https://arxiv.org/abs/1606.08415.
5. Brown et al., *Deep Counterfactual Regret Minimization*, ICML 2019. https://arxiv.org/abs/1811.00164. §5.1: card embeddings summed per permutation-invariant set; 7 layers, 98,948 parameters.
6. Brown et al., *Combining Deep RL and Search for Imperfect-Information Games (ReBeL)*, NeurIPS 2020. https://arxiv.org/abs/2007.13544. App. E: MLP with GeLU and LayerNorm; Liar's Dice value network 2×256.
7. Yang et al., *PerfectDou: Dominating DouDizhu with Perfect Information Distillation*, NeurIPS 2022. https://arxiv.org/abs/2203.16406. §3–4: PTIE critic; LSTM length 15; Table 4 ablation.
8. Li et al., *Suphx: Mastering Mahjong with Deep RL*, 2020. https://arxiv.org/abs/2003.13590. §3.3 oracle guiding; per-decision-type models; look-ahead features.
9. Hu et al., *Learned Belief Search*, 2021. https://arxiv.org/abs/2106.09086. §4: the public trajectory plus the current private observation carry the same information as the private trajectory.
10. Bard et al., *The Hanabi Challenge*, AIJ 2020. https://arxiv.org/abs/1902.00506. ACHA uses a 2-layer LSTM of 256; Rainbow is a 2×512 feed-forward net "with no history of past actions".
11. OpenAI et al., *Dota 2 with Large Scale Deep RL*, 2019. https://arxiv.org/abs/1912.06680. §3.3 surgery (Net2Net-style function-preserving transfer when observations or layers change).
12. Lee et al., *SimBa: Simplicity Bias for Scaling Up Parameters in Deep RL*, ICLR 2025. https://arxiv.org/abs/2410.09754. Pre-LN residual block, final LayerNorm, observation normalisation; PPO + SimBa on Craftax.
13. Nauman et al., *Bigger, Regularized, Optimistic (BRO)*, NeurIPS 2024. https://arxiv.org/abs/2405.16158. BroNet: LayerNorm on every dense layer, residual blocks, weight decay.
14. He et al., *Identity Mappings in Deep Residual Networks*, ECCV 2016. https://arxiv.org/abs/1603.05027.
15. Xiong et al., *On Layer Normalization in the Transformer Architecture*, ICML 2020. https://arxiv.org/abs/2002.04745. Pre-LN trains without warm-up.
16. Zhang & Sennrich, *Root Mean Square Layer Normalization*, NeurIPS 2019. https://arxiv.org/abs/1910.07467. 7–64% speed-up at comparable quality.
17. Pinto et al., *Asymmetric Actor Critic for Image-Based Robot Learning*, RSS 2018. https://arxiv.org/abs/1710.06542.
18. Lyle et al., *Disentangling the Causes of Plasticity Loss in Neural Networks*, 2024. https://arxiv.org/abs/2402.18762. LayerNorm plus weight decay maintains plasticity, including in RL.
19. Shazeer, *GLU Variants Improve Transformer*, 2020. https://arxiv.org/abs/2002.05202.
20. Zaheer et al., *Deep Sets*, NeurIPS 2017. https://arxiv.org/abs/1703.06114.
21. Lee et al., *Set Transformer*, ICML 2019. https://arxiv.org/abs/1810.00825. ISAB costs O(nm).
22. Zambaldi et al., *Relational Deep RL*, 2018. https://arxiv.org/abs/1806.01830.
23. ONNX Runtime docs, *Web tutorials*. https://onnxruntime.ai/docs/tutorials/web/: "All ONNX operators are supported by WASM but only a subset are currently supported by WebGL, WebGPU and WebNN."
24. Ni et al., *When Do Transformers Shine in RL? Decoupling Memory from Credit Assignment*, NeurIPS 2023. https://arxiv.org/abs/2307.03864.
25. Hu & Foerster, *Simplified Action Decoder for Deep Multi-Agent RL*, ICLR 2020. https://arxiv.org/abs/1912.02288. App.: 1 FC layer of 512 + 2 LSTM layers of 512.
26. Morad et al., *POPGym: Benchmarking Partially Observable RL*, ICLR 2023. https://arxiv.org/abs/2303.01859. §7: "GRU is the best general-purpose memory model".
27. Ni et al., *Recurrent Model-Free RL Can Be a Strong Baseline for Many POMDPs*, ICML 2022. https://arxiv.org/abs/2110.05038.
28. Obando-Ceron et al., *Mixtures of Experts Unlock Parameter Scaling for Deep RL*, ICML 2024. https://arxiv.org/abs/2402.08609. App. F: PPO/SAC on MuJoCo show no significant gain with Soft MoE; Top-1 degrades.
29. Andrychowicz et al., *What Matters in On-Policy RL? A Large-Scale Empirical Study*, ICLR 2021. https://arxiv.org/abs/2006.05990. §3.2: separate networks better in 4 of 5 environments; §3.3: observation normalisation is crucial.
30. Cobbe et al., *Phasic Policy Gradient*, ICML 2021. https://arxiv.org/abs/2009.04416.
31. Yu et al., *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games (MAPPO)*, NeurIPS 2022. https://arxiv.org/abs/2103.01955. §3.2: the value function is "only utilized during training".
32. Ash & Adams, *On Warm-Starting Neural Network Training*, NeurIPS 2020. https://arxiv.org/abs/1910.08475. Shrink-and-perturb.
