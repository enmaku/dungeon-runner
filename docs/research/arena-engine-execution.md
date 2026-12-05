# Running the pinned web game engine fast enough for arena self-play

Research for [#37](https://github.com/enmaku/dungeon-runner/issues/37), a child of the Arena map [#35](https://github.com/enmaku/dungeon-runner/issues/35).
Date: 2026-12-04. Machine: Apple M2 (4 performance + 4 efficiency cores, 16 GB), Node v23.7.0, Python 3.13.2, torch 2.11.0, TensorFlow 2.21.0.
Engine under test: portfolio-site `src/features/dungeon-runner` at commit `c271fc9` (sibling checkout, read-only).

## Question

What are the practical ways to run portfolio-site's exact, pinned **web game engine** fast enough for **arena** self-play on one M2, and roughly what games/sec does each reach? For each option: per-step overhead, how batching works, how forward passes for many varied architectures fit in, and how pinning fits a **rules epoch**. Also: does each option let search-based training later sample hidden state consistent with a player's view, and clone game state cheaply?

## Short answer

1. **The engine itself is not the bottleneck.** In plain Node, a 3-seat game played entirely by **Randombot** seats takes about 86 decisions and runs at about **14,000 games/s on one core** (about 0.9 µs per decision). Building the current 87-float observation and 26-slot mask adds about 2 µs per decision. Neural network inference costs 5–20 µs per decision even when batched, so it dominates.
2. **Recommended: a Node vectorized environment with a binary pipe to Python, and PyTorch inference in Python.** Each Node process holds K games in memory. Per step it receives one action per game and returns packed float32 observations and masks. Measured end to end with a policy the size of v0.2.04: **47k–81k decisions/s from one Python process plus one Node process**. At about 86 decisions per 3-seat game, that is roughly **550–950 games/s**. Adding more process pairs scales this up until the cores you allow the arena are used up. Training and the population's varied architectures all stay in one framework.
3. **The all-Node alternative (game loop and onnxruntime-node inference both in Node) was slower:** 26k–39k decisions/s, or about 300–460 games/s. It also forces an ONNX export after every weight update and moves search code into JS. It is still the right home for **search** (see below), and for any population member whose browser runtime is ONNX.
4. **Embedding JS in Python is not worth it.** V8 through PyMiniRacer runs the engine at full speed, but each Python→JS call cost about 125 µs here because values cross the boundary as JSON. That is 4× worse than the binary pipe. QuickJS has no JIT and ran the engine about 40× slower (42 µs per decision). PythonMonkey shares typed arrays without copying but loads only CommonJS, while the engine is ES modules.
5. **tfjs in Node is the slowest inference route**, and `@tensorflow/tfjs-node` 4.22 crashes on Node ≥ 23 without a patch.
6. **Pinning:** bundle the engine's small import closure (about 60 KB) from a pinned portfolio-site commit into a vendored file. Record the commit SHA and the bundle hash; that pair identifies the rules epoch. A git submodule of the whole portfolio-site repo works too, but it is heavy (a 951 MB `.git`).
7. **Search later:** the kernel is pure and never mutates its input, so **cloning is free**: keep the old state reference. Hidden state is plain data, so a determinization sampler is easy to write. But it needs knowledge of which fields are hidden, which the engine does not own today (`getPlayerView` hides only the revealed monster card). Search belongs next to the engine in JS, or behind a handle-based API in the Node vectorized environment. Search does not fit embedded runtimes or a per-step JSON protocol.

## What the engine looks like (relevant facts)

- `engine/kernel.js` exposes `createInitialMatchState`, `getLegalActions(state, actor)`, `applyAction(state, action, actor)` and `getPlayerView`. `applyAction` checks legality, then returns `{ ok, state }`, a **new** object built with spread copies; the input is never mutated (kernel.js `applyAction`, around lines 262–311 at `c271fc9`).
- Match start goes through `setup/materializeNewMatchState.js`, which shuffles seats and deck from the seed. The replay harness uses the same function through `debug/replayBootstrap.js`.
- Engine randomness is a xorshift RNG stored **inside the state** (`state.rng`), advanced once per action. Its current value also seeds the next adventurer's deck reshuffle (`applyChooseNextAdventurerAction` calls `shuffle(createInitialMonsterDeck(), state.rng)`). **Randombot** samples from `state.rng.state` (`bots/randombot.js`). The browser NN path derives its sampling seed from `rng.seed:rng.state:rng.step:seat:modelId:backend` (`nn/runtime.js` `createSamplingSeed`).
- Every step appends to `state.history` by copying the whole array (`history: [...state.history, entry]`). Each step therefore costs time proportional to the game length so far. At about 86 steps this is negligible.
- The engine's import closure is small: `kernel.js` plus `data/gameDataCatalog.js`, `dungeonRunOutcome.js` and `engine/omnipotencePolicy.js`. Add `setup/`, `bots/randombot.js` and `nn/policyAdapter.js` for observations and masks. esbuild bundled all of these into a **59.6 KB** IIFE. `nn/runtime.js` imports `@tensorflow/tfjs` and browser APIs (`Worker`, `import.meta.env`), so the arena should not import it.
- Today's harness (`src/dungeon_runner/replay/harness/*.mjs`, driven by `replay/web_engine.py`) starts **one Node process per envelope**, imports the engine through `PORTFOLIO_SITE_ROOT`, and prints one JSON line. That is fine for verify, but it pays Node startup and module load for every match. Arena play needs long-lived processes.

## Measurements

Throwaway scripts lived in a session scratchpad and are not committed. Each figure is a single run after warmup. Treat them as rough, ±20%.

### Engine alone (plain Node, one core)

| Seats | Games/s | Decisions/game | µs/decision | Final state JSON | `structuredClone` of final state |
|---|---|---|---|---|---|
| 2 | 28,400 | 37 | 0.94 | 6.3 KB | 41 µs |
| 3 | 13,900 | 86 | 0.84 | 11.3 KB | 79 µs |
| 4 | 7,170 | 152 | 0.92 | 12.3 KB | 97 µs |
| 3, plus `buildPolicyObservation` + `buildPolicyLegalMask` each step | 3,780 | 86 | 3.09 | | |

All seats are **Randombot**. Building the observation costs more than the rules step. A deep copy of the state (`structuredClone`, or a JSON round trip at 46 µs) is about 50× the cost of a rules step, so search must not deep-copy (see below).

### Inference alone (MLP shaped like v0.2.04: 87→512→512→512→256→26, LayerNorm+ReLU, about 707k parameters)

| Runtime | batch 1 µs/call | batch 32 samples/s | batch 256 samples/s |
|---|---|---|---|
| PyTorch 2.11 CPU, 1 thread (BLAS = Accelerate) | 95 | 89k | **199k** |
| PyTorch 2.11 CPU, 4 threads | 83 | 85k | 176k |
| Keras 3 / TF 2.21, `tf.function`, default threads | 221 | 41k | 75k |
| onnxruntime-node 1.23.2 CPU, 1 intra-op thread | 94 | 49k | 52k |
| onnxruntime-node 1.23.2 CPU, 4 intra-op threads | 198 | 72k | 86k |
| tfjs-node 4.22 (libtensorflow; needed a patch on Node 23) | 1,063 | 15k | 12k |
| tfjs 4.22 wasm backend | 563 | 3.5k | 3.4k |
| tfjs 4.22 pure-JS cpu backend | 2,224 | 0.5k | 0.6k |

The tfjs rows load the real `v0.2.04` weights. The torch and ORT rows use the same architecture with random weights; the weights do not affect speed. This torch build reports `BLAS_INFO=accelerate` in `torch.__config__.show()`, which likely explains why its batched throughput beats ONNX Runtime's CPU provider on this chip.

### Python ↔ Node vectorized environment (3 seats, uniformly random legal actions chosen in Python)

| Games per Node process (K) | Wire format | µs per round trip | Decisions/s |
|---|---|---|---|
| 1 | JSON lines | 158 | 6.3k |
| 1 | length-prefixed float32 + uint8 | 34 | 29.6k |
| 64 | JSON lines | 7,057 | 9.1k |
| 64 | binary | 235 | **272k** |
| 256 | binary | 1,115 | 230k |

The wire format matters more than anything else here. JSON-encoding 64×87 floats makes batching useless. With binary frames, the fixed cost is about 30 µs per round trip, and each extra game costs about 3.5 µs, almost all of it engine plus observation building.

### End to end (3 seats, every seat driven by the v0.2.04-shaped MLP with masked sampling)

| Setup | Decisions/s | 3-seat games/s at 86 decisions/game |
|---|---|---|
| Python + torch (1 thread) driving one Node vectorized env, K=64 | 46.8k | ≈ 540 |
| Same, K=256 | 80.8k | ≈ 940 |
| Same Python process driving 4 Node envs, K=128 each, torch 2 threads | 45.5k | ≈ 530 (Python became the bottleneck; use more Python processes instead) |
| All in Node: engine + onnxruntime-node, K=64, 1 thread | 26.3k | ≈ 310 |
| All in Node: K=256, 1 thread | 29.9k | ≈ 350 |
| All in Node: K=256, 4 intra-op threads | 39.4k | ≈ 460 |

The games/s column converts from decisions/s using the 86 decisions of a Randombot 3-seat game. A random-weights network plays degenerate short games, so its own measured games/s is not meaningful. The browser path skips inference when only one action is legal (`chooseNnAction`), and an arena runner can do the same, so real figures should come out somewhat **higher**.

### Embedding a JS runtime in Python (same bundled engine)

| Runtime | Engine speed inside JS (3-seat Randombot) | Python-driven, one call per decision |
|---|---|---|
| PyMiniRacer 0.14.1 (V8) | 10,600 games/s (1.1 µs/decision) | 125 µs/decision |
| `quickjs` 1.19.4 (QuickJS) | 277 games/s (42 µs/decision) | 126 µs/decision |

## Options

### A. Node vectorized environment(s) + Python orchestration and inference (recommended)

A long-lived Node process per core imports the pinned engine bundle once and holds K live games. It also exposes a handle-based API (step, reset with seed and setup, and, later, clone and determinize; see the search section). The protocol is a length-prefixed binary frame: float32 observations, uint8 masks, done flags, and seat and policy ids. Python only sends an action index per game.

- **Per-step overhead:** about 30 µs fixed per round trip, plus about 3.5 µs per game step. At K ≥ 64 the overhead is small next to inference.
- **Batching:** the Python side groups each step's pending decisions by **policy** (which population member sits at that seat) and runs one forward pass per policy. With P distinct policies across K tables, each forward pass sees about K×(seats)/P samples per step. So make K large (256+) when the population is large, or have each Node env host games from only a few policy pairings at a time.
- **Varied architectures:** each population member is a torch module (or a Keras model; Keras was about 2.5× slower in this test). Inference uses the training framework directly, with no export per weight update. **Observation encodings** beyond E0 need either a JS twin (encoding in Node, sent as floats) or a Python encoder over a raw state dump. Per ADR-0001 and the map Notes, a JS twin is needed anyway before a policy can be **arena champion**, so do encoding in Node and give each encoding its own frame layout.
- **Scaling:** run several Python+Node pairs (for example 2–3 to stay under the user's compute budget) with a Python multiprocessing pool or Ray, which is already a dependency (`ray[rllib]`). Python became the bottleneck at about 45–80k decisions/s per process.
- **Pinning:** the Node env imports a vendored bundle, so `PORTFOLIO_SITE_ROOT` is not needed at runtime (see Pinning).
- **Fits ADR-0001:** dungeon-runner orchestrates Node, and portfolio-site owns all rules.

### B. All in Node: game loop and inference in Node, Python only for training

Node runs games and inference (onnxruntime-node). Python receives finished trajectories and pushes new ONNX weights.

- **Measured:** 26–39k decisions/s, slower than A on this M2 because ORT's CPU provider was 2–4× slower than Accelerate-backed torch at batch 256. onnxruntime-node officially supports macOS arm64 CPU only, with no CoreML provider prebuilt ([ONNX Runtime Node.js docs](https://onnxruntime.ai/docs/get-started/with-javascript/node.html)).
- **Costs:** every policy update needs an ONNX export and a reload in Node. Training-time recurrent or value heads have to be exportable. Mismatches between the exported graph and the torch module become a new source of bugs.
- **Upside:** if the browser **champion** runtime moves to ONNX ([onnxruntime-web runs ONNX in the browser on wasm/WebGPU/WebGL/WebNN; "All ONNX operators are supported by WASM"](https://onnxruntime.ai/docs/tutorials/web/)), Node arena inference and browser inference would execute the same artifact. That is attractive for champion verification games, which are a small share of all games, not for bulk training.
- **tfjs in Node is not viable for bulk play:** tfjs-node reached 12–15k samples/s, wasm 3.5k and pure-JS 0.6k. Also, `@tensorflow/tfjs-node` 4.22.0 crashed on Node 23 with `util_1.isNullOrUndefined is not a function`. Node removed `util.isNullOrUndefined` and the other `util.is*` helpers at End-of-Life in v23.0.0 ([Node deprecations, DEP0051](https://nodejs.org/api/deprecations.html#DEP0051)). tfjs-node binds the TensorFlow C library and supports macOS arm64 only on an arm64 Node build ([tfjs-node README](https://github.com/tensorflow/tfjs/tree/master/tfjs-node)). Pure tfjs remains useful for **parity checks** of exported champions against the browser runtime.

### C. Embed a JS runtime inside Python

- **PyMiniRacer (V8):** "Minimal, modern embedded V8 for Python", built on ctypes; for `call`, "Composite values are serialized using JSON"; macOS arm64 wheels exist ([PyMiniRacer README](https://github.com/bpcreech/PyMiniRacer)). It has no module loader, so the engine must be bundled first (esbuild did this in 9 ms). It runs the engine at V8 speed, but JSON marshalling cost about 125 µs per call in this test. It only helps if the whole batch crosses in one call, and then it is option A without process isolation. A V8 crash or out-of-memory would take down the training process. The test process also hung on interpreter exit after the benchmark finished.
- **QuickJS (`quickjs` on PyPI):** QuickJS is an interpreter with "very low startup time" ([QuickJS home](https://bellard.org/quickjs/)). With no JIT it ran the engine at 42 µs per decision, about 40–50× slower than V8. Ruled out.
- **PythonMonkey (SpiderMonkey):** "TypedArrays share mutable backing stores", and objects are passed as live proxies rather than copies. Its module system is "NodeJS+NPM-compatible CommonJS"; ES modules exist only as an `eval` option ([PythonMonkey README](https://github.com/Distributive-Network/PythonMonkey)). Zero-copy typed arrays are appealing, but the engine is ES modules, so it would also need a bundle. It is the least mature option. Not measured.
- **Verdict:** none of these beats A's binary pipe, and all of them put a JS engine inside the PyTorch training process.

### D. Batching many concurrent games per worker

This is not a separate option. Every viable design depends on it: B for batched ORT calls, and A for amortising the IPC round trip. The numbers above show batch 1 is 3–5× worse in every runtime (torch batch 1 costs 95 µs per call against about 5 µs per sample at batch 256). The design point is K ≈ 64–256 games per Node process, with decisions grouped by policy.

Node `worker_threads` is another way to parallelise B inside one process: "Workers (threads) are useful for performing CPU-intensive JavaScript operations", and they can share `SharedArrayBuffer`s ([Node worker_threads docs](https://nodejs.org/api/worker_threads.html)). For A, separate Node processes are simpler and isolate crashes.

## Pinning the engine for a rules epoch

- **Today:** the harness reads a live sibling checkout through `PORTFOLIO_SITE_ROOT` (CONTEXT.md decision for issue #3: "sibling checkout, not submodule/npm package"). Unpinned engine code is acceptable for verifying past human replays. It is not acceptable for the arena, where a silent rules change would mix **rules epochs**.
- **Git submodule:** the superproject records "a particular commit from that repository" as a gitlink (mode `160000`), and a fresh clone needs `--recurse-submodules` or `git submodule update --init` ([Pro Git, Submodules](https://git-scm.com/book/en/v2/Git-Tools-Submodules)). This gives an exact pin in git history. But it pulls the whole portfolio-site repo (the local `.git` is 951 MB), along with its `@tensorflow/tfjs` dependency if anyone runs an install.
- **Vendored bundle (recommended):** a dungeon-runner script runs esbuild over the engine's import closure (the arena entry module, kernel, catalog, setup, randombot, policyAdapter and the observation encoders) at a given portfolio-site commit. It writes `arena/engine/<sha>/engine.mjs` (about 60 KB) and a manifest with the portfolio-site SHA, the bundle's SHA-256 and the esbuild version. **Rules epoch id = portfolio-site SHA** (with the bundle hash as an integrity check). Bumping the pin means regenerating the bundle and starting a new epoch. Keeping old bundles costs about 60 KB each, so past epochs stay replayable.
- **Guard:** run the canonical golden replay (`engine/fixtures/golden-seed-4242-two-pass.json`) through the bundle when it is generated, and add a parity test that replays a few verified human envelopes through both the bundle and the live `PORTFOLIO_SITE_ROOT`. This proves the bundle is the same engine. Bundling reorders modules but does not change semantics; the test confirms that.

## Search later: hidden-state sampling and cheap cloning

| Need | What the engine gives | A (Node env + Python) | B (all Node) | C (embedded) |
|---|---|---|---|---|
| **Cheap clone** | Free: `applyAction` never mutates its input, so keeping a reference *is* a snapshot, and branches share structure. A deep copy costs 40–100 µs, about 50× a rules step, so never deep-copy. | Yes, if Node keeps a state table and offers `clone(handle) → handle`. But each tree node expanded from Python costs one IPC round trip (≥ 30 µs). Good only for batched, shallow search. | **Best:** search runs in JS with O(1) clones; batch leaf evaluations through ORT, or ship leaf observations to Python in one frame. | Clones are free inside JS, but each crossing costs JSON. Same problem as A, with worse constants. |
| **Sample hidden state consistent with a seat's view** | State is plain data, so a determinizer can rewrite it: permute unseen cards across `bidding.monsterDeck`, the unseen part of `bidding.dungeonMonsters`, `discardedMonsterCards` (sacrificed cards are seen only by the sacrificer), `dungeon.remainingMonsters`, and **replace `state.rng`**, since the RNG in state fixes the next round's deck reshuffle. `getPlayerView` only hides `revealedMonsterCard`, so it cannot define what a seat knows. | Possible as a Node-side `determinize(handle, seat, seed)`. | Same function, called in-process. | Same function; crossings are costly. |

Determinization needs a precise per-seat statement of what is hidden. Per ADR-0001 it belongs in portfolio-site (for example a `sampleConsistentState(state, seatId, rng)` next to `getPlayerView`). It connects to two known issues from the map's cross-repo work: `discardedMonsterCards` and `lastDungeonRun.monsters` leaking, and the missing per-seat "own sacrifices" field. dungeon-runner should not write this sampler against engine internals itself, or the arena will start forking rules.

**Implication:** if IS-MCTS distilled to a net (#41's "later" option) happens, the search loop should live in Node beside the engine (option B's process shape), with network evaluation batched. Bulk PPO self-play can stay on option A. The two coexist because both import the same pinned bundle.

## Sources

Primary documentation:

- Node.js deprecations, DEP0051 and the `util.is*` End-of-Life in v23.0.0: https://nodejs.org/api/deprecations.html#DEP0051
- Node.js `worker_threads`: https://nodejs.org/api/worker_threads.html
- ONNX Runtime Node.js bindings, platform and provider support: https://onnxruntime.ai/docs/get-started/with-javascript/node.html
- ONNX Runtime Web: https://onnxruntime.ai/docs/tutorials/web/
- tfjs-node README: https://github.com/tensorflow/tfjs/tree/master/tfjs-node
- PyMiniRacer README: https://github.com/bpcreech/PyMiniRacer
- PythonMonkey README: https://github.com/Distributive-Network/PythonMonkey
- QuickJS: https://bellard.org/quickjs/
- Pro Git, Submodules: https://git-scm.com/book/en/v2/Git-Tools-Submodules

Source code, read-only, portfolio-site `c271fc9`: `src/features/dungeon-runner/engine/kernel.js`, `setup/materializeNewMatchState.js`, `debug/replayBootstrap.js`, `bots/randombot.js`, `nn/policyAdapter.js`, `nn/runtime.js`. dungeon-runner: `src/dungeon_runner/replay/harness/*.mjs`, `src/dungeon_runner/replay/web_engine.py`, `docs/adr/0001-web-game-engine-authoritative.md`, `CONTEXT.md`.

First-party measurements: throwaway micro-benchmarks run on the M2 described above, on 2026-12-04 (not committed).
