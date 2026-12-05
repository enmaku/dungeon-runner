# Arena training framework and browser export route

Research for [#38](https://github.com/enmaku/dungeon-runner/issues/38), a child of the Arena map [#35](https://github.com/enmaku/dungeon-runner/issues/35). Terms follow `CONTEXT.md` (**arena**, **arena champion**, **rating anchor**, **observation encoding**, **gated promotion**, **TF.js model sync**, **web deployed latest**, **model catalog**).

**Question.** Which training framework and browser export route should the **arena** use? **Arena champions** must run in portfolio-site's browser runtime, which is TF.js 4.22 via `nn/runtime.js` today. The population will hold the architectures shortlisted in [#39](https://github.com/enmaku/dungeon-runner/blob/research/arena-architectures-encodings/docs/research/arena-architectures-encodings.md): residual MLP, set encoder, small attention and event-log encoder.

Researched 2026-12-04. `[n]` refers to the Sources list at the end. Measurements (`[M]`) come from throwaway probes run in the session scratchpad on the maintainer's Apple M2 (16 GB). They are not committed. The machine was in normal use during the runs, with a load average of 4–6, so treat timings as rankings, not absolute values.

---

## Answer

1. **Recommended: PyTorch for training, `torch.onnx.export(dynamo=True)` to ONNX, and onnxruntime-web on the WASM execution provider in portfolio-site.**
   - Every shortlisted cell exported with correct outputs (§3), including masked attention, RMSNorm and GRU.
   - In ONNX Runtime Web (ORT-web), each one runs in **0.06–0.6 ms** per decision in Node. TF.js takes 2–95 ms for the same models.
   - On the M2, PyTorch trains these tiny networks **2–4× faster on MPS than on CPU**, and about **5× faster than today's Keras-on-TF CPU stack** (§5).
   - RLlib's new API stack only supports PyTorch [7]. That is why this repo already hand-rolls PPO (`rllib_keras_module.py:3–9`).
2. **Second choice: stay on Keras 3 (TF backend), use `Model.export(format="onnx")`, and run ORT-web.** Export worked for masked MHA, GRU and the residual MLP [M]. The cost to portfolio-site is the same as option 1. Training stays CPU-only and slower (§5).
3. **Not recommended: stay on TF/Keras with TF.js.** It ships the MLP control and, with work, cells B and C, but not attention. The toolchain is decaying (§2.1).
4. **Rejected: PyTorch → ONNX → TF.js** (three conversion hops, and it inherits every TF.js gap) and **JAX/Flax** (no usable Apple GPU; no first-party browser export).
5. **What portfolio-site pays for options 1 and 2.**
   - A new runtime dependency: about **2.4 MB brotli / 3.8 MB gzip** of WASM, fetched once and cached.
   - A rewrite of the TF.js calls in `runtime.js` and `runtime.worker.js`. The touch points are `loadModel`, `inferAction` and backend bookkeeping.
   - The Python H5→TF.js converter is replaced by a file copy.
   - A format field in the **model catalog**.
   - TF.js can stay for legacy semver ids during the transition.
6. **Legacy v0.2.x weights stay fully usable** as **rating anchors** and BC/distillation teachers.
   - The H5 file ports to PyTorch with h5py in about 20 lines. For v0.2.04, argmax agreed on 512/512 test observations and the largest logit difference was 1.5e-4 [M].
   - Each anchor can then be frozen once as an `.onnx` file, which no longer depends on a framework.

## 1. The current pipeline and its constraints

- **Training.** `src/dungeon_runner/rl/model.py` defines a Keras 3 subclassed `PolicyValueModel`: 87 → 512-512-512-256 with LayerNorm and ReLU, a 26-logit policy head and a value head on a shared trunk.
  - TensorFlow 2.21 and Keras 3.14 run on **CPU only**. `tensorflow-metal` is not installed. Its last release, 1.2.0, was 2025-01-31 [10].
  - Ray is used only for sampling, because RLlib's new-stack PPO is torch-only (`rllib_keras_module.py:1–12`).
- **Export.** `scripts/convert-dungeon-runner-policy-weights.py` in portfolio-site works as follows:
  - It rebuilds a **hard-coded `Sequential` MLP** with the same widths (lines 53–61).
  - It copies weights by layer name (lines 64–68).
  - It saves through `keras_h5_conversion.save_keras_model`, loaded via `scripts/lib/tfjs_export.py`. That loader exists only because the `tensorflowjs` package "fails on Python 3.13 / recent TensorFlow" and uses removed NumPy aliases.
  - It then patches the Keras 3 JSON into Keras 2 shape (`normalize_tfjs_model_json`, lines 71–99).
- **Browser runtime.** `nn/runtime.js` and `nn/runtime.worker.js` touch TF.js in a few places:
  - `tf.loadLayersModel(model.json)` (runtime.js:285, worker:45).
  - `tf.tensor2d` → `model.predict` → `.data()` → `dispose` (runtime.js:348–359, worker:51–59).
  - `tf.getBackend` and `tf.setBackend` for traces and the CPU fallback (runtime.js:64, 242–251).
  - Inference runs on the main thread on WebGL. The worker path is disabled (runtime.js:11–15).

  Everything else is TF.js-free and would survive a runtime swap: observation building, masking, sampling and action decoding (`policyAdapter.js`, `selectActionFromScores`).
- **Only the policy ships.** The converter exports `policy_logits_model` only. Value heads and value networks stay in training.

## 2. Options compared

### 2.1 Stay on TF/Keras → TF.js

| What | Finding |
|---|---|
| TF.js maintenance | `@tensorflow/tfjs` **4.22.0 is still the latest release**. It was tagged 2024-10-21 [1]. Since mid-2025 the repo has received one chore commit (2026-04-06) [1]. The Python `tensorflowjs` 4.22.0 was also released in Oct 2024 [10]. |
| Converter health | On this repo's environment (TF 2.21, Keras 3.14, Python 3.13), `python -m tensorflowjs.converters.converter` fails on import: it needs `tensorflow_decision_forests`, then `tensorflow_hub` (which reaches the removed `tf.compat.v1.estimator`), then `jax`. It runs only once all three are stubbed out [M]. portfolio-site already works around this. |
| Keras 3 functional models → layers format | **Any non-`Sequential` Keras 3 model fails to load** in tfjs-layers 4.22, with `Corrupted configuration, expected array for nodeData`, even after portfolio-site's JSON normalisation [M]. Residual (`Add`) and DeepSets (`Multiply`, pooling, `Concatenate`) are functional models. The same models built with **`tf_keras` (Keras 2)** load fine [M]. |
| `MultiHeadAttention` | Not loadable as a layers model: `Unknown layer: MultiHeadAttention` [M]. The source `layers/nlp/multihead_attention.js` registers the class, but no bundle includes it. There are 0 occurrences in `tf.node.js`, `tf.fesm.js` and `tf-layers.node.js` (checked in portfolio-site `node_modules`). |
| Graph-model route (SavedModel → `tfjs_graph_model`) | Masked MHA converts and runs, but takes **45 ms** per decision on the CPU backend. The WASM backend fails with `Kernel 'Einsum' not registered` [M]. Keras's exact GELU lowers to `Erfc`, which the converter rejects as an unsupported op [M]. Its op list has `Erf` but not `Erfc` (`tfjs-converter/dist/operations/op_list`). A Keras GRU graph model would not execute (`While`/`Exit` dynamic ops, failing with both `execute` and `executeAsync`) [M]. |
| GRU (layers model) | Keras's default `reset_after=True` is rejected: `GRUCell does not support reset_after parameter set to true` [M]. With `reset_after=False` it loads and takes **94 ms** on CPU but **2.7 ms on the tfjs WASM backend** [M]. |
| RMSNorm | Keras 3's `RMSNormalization` cannot go through the layers format. In a graph model it decomposes and runs [M]. |
| portfolio-site cost | No runtime change for cells A–C. The converter must become generic: either a `tf_keras` mirror of every architecture, or a graph-model path with `loadGraphModel` and `execute` in place of `predict`. Attention and recurrent cells stay unsupported or slow. |

### 2.2 Keras 3 multi-backend

- `Model.export` supports `tf_saved_model`, `onnx`, `openvino`, `litert` and `torch` on the TF, JAX and Torch backends [4].
- **Keras 3 → ONNX works** on the TF backend via `tf2onnx` 1.17. The outputs match Keras within 4e-7 to 2e-6 for masked MHA, GRU and the residual MLP [M].
  - The GRU lowers to an ONNX `Loop` rather than the `GRU` op. It runs in ORT-web in 0.57 ms.
  - Masked MHA runs in 0.82 ms.
- With `KERAS_BACKEND=torch`, Keras trains on **MPS** automatically. `train_on_batch` timings for the MLP were 21, 34 and 78 ms at batch sizes 256, 2048 and 8192 [M]. That is faster than TF CPU but 2–7× slower than raw PyTorch on MPS, because of the wrapper and a host→device copy on every call.
- Keras 3 does **not** fix the TF.js problem: its layers JSON is still unloadable for functional models (§2.1).
- **Verdict.** This is the low-churn route if the maintainer wants to keep Keras code. It needs the same ORT-web runtime as option 1. Subclassed models such as `PolicyValueModel` must be called once before export.

### 2.3 PyTorch → ONNX → onnxruntime-web (recommended)

- **The exporter.** As of 2.9, `torch.onnx.export` defaults to `dynamo=True` (based on `torch.export`). The docs call this "the recommended and default way to export models to ONNX". Leaving `opset_version=None` lets the exporter pick the opset [2]. With torch 2.11 it emitted opset 20 [M].
- **Operator coverage.** "All ONNX operators are supported by WASM but only a subset are currently supported by WebGL, WebGPU and WebNN" [3].
  - The `onnxruntime-web` 1.31.1 README marks WebGL as "in maintenance mode" and recommends WebGPU [5].
  - For models this small, single-threaded WASM is fastest anyway (§4). It also needs no cross-origin isolation, which only multi-threading requires [6].
- **Size.** `ort-wasm-simd-threaded.wasm` is 14.8 MB raw, 3.8 MB gzip and 2.4 MB brotli. The `./wasm` subpath JS is 17 KB gzip [M].
  - By comparison, `tf.min.js` is 366 KB gzip, and the current policy weights are 2.8 MB.
  - ORT documents custom builds trimmed to the required operators [8], but its Web build section says "coming soon".
- **Same artifact in Node.** The WASM EP also runs in Node, single-threaded [5]. The arena can run the exact `.onnx` a champion would ship inside the pinned JS **web game engine**. That matters for the open engine-integration work.
- **portfolio-site cost.**
  1. Add `onnxruntime-web` and import `onnxruntime-web/wasm`. Set `ort.env.wasm.wasmPaths` so Vite serves the binary [6].
  2. In `runtime.js` and `runtime.worker.js`, replace `loadLayersModel` with `InferenceSession.create(url)`. Replace `tensor2d`/`predict`/`data` with `session.run({obs: new ort.Tensor(...)})`. Drop `getBackend`/`setBackend`, or map them to an EP name. Update `runtime.test.js`.
  3. Replace `convert-dungeon-runner-h5.mjs` and the Python converter with a copy of `model.onnx` plus a small metadata file: **observation encoding** id, input names and shapes.
  4. Add a `format` field (`tfjs-layers` | `onnx`) to `models.json`. Keep TF.js for legacy semver ids until they are re-exported or dropped.
  5. New **observation encodings** still need JS twins, whatever the runtime.

### 2.4 PyTorch → ONNX → TF.js

- The old `onnx-tensorflow` backend's last release was v1.10.0 in March 2022 [11].
- The maintained route is `onnx2tf` → SavedModel → `tensorflowjs_converter --output_format tfjs_graph_model`. Its README gives the steps, including installing `tensorflow_decision_forests`, `ydf` and `tensorflow_hub` with `--no-deps` [12].
- `onnx2tf` 2.6.9 pins exact versions: `numpy==2.2.6`, `protobuf==7.35.1`, `onnx==1.20.1`, `tensorflow==2.21.0`, plus `ai-edge-litert`. It would need its own virtual environment. It did not import without `ai_edge_litert` [M].
- **Verdict.** Three conversion hops that still end at TF.js graph models, so they carry the Einsum, Erfc and loop gaps from §2.1. Rejected.

### 2.5 JAX/Flax

- **Apple GPU.** `jax-metal` is "experimental and not all JAX functionality may be supported" [9]. Its last release, 0.1.1, was in Oct 2024 [10]. In practice JAX would train on the M2's CPU.
- **Export.** There is no first-party browser path. The routes are `jax2tf` → SavedModel → TF.js graph model (`tensorflowjs/converters/jax_conversion.py`; same gaps as §2.1) or the third-party `jax2onnx` (0.19.2, 2026-12) [10].
- **Ecosystem.** `evosax` is strong, but [#40](https://github.com/enmaku/dungeon-runner/issues/40) ruled out evolution strategies.
- Not measured. Rejected on the points above.

## 3. Export support for each shortlisted cell

Cells are from #39 §5. "ok" means converted and outputs matched, measured here [M] unless marked otherwise.

| Cell | Ops that matter | TF.js layers (tfjs 4.22) | TF.js graph | PyTorch → ONNX (dynamo) | Keras 3 → ONNX |
|---|---|---|---|---|---|
| **A** MLP × E0 | Dense, LayerNorm, ReLU | ok (today's path) | ok | ok, max err 5e-7 | ok (not run; subset of B) |
| **B** pre-LN residual MLP × E1 | Add, LayerNorm, SwiGLU (`Multiply`, swish) | **only if built in `tf_keras`**; Keras 3 functional JSON fails | ok, 3 ms CPU / 0.66 ms WASM | ok, max err 6e-7 | ok |
| B with RMSNorm | RMSNorm | no layer | ok (decomposed) | ok with dynamo (decomposed at opset 20); legacy TorchScript exporter fails (`aten::rms_norm`) | not run |
| **C** DeepSets × E2 | Dense on 3-D input, mask `Multiply`, mean/max pooling, Concatenate | ok if `tf_keras`; 1.45 ms CPU / 0.31 ms WASM | not run (stock ops only) | ok, max err 2e-7 | not run |
| **D** masked self-attention × E2/E3 | MHA + key-padding mask, Softmax, LayerNorm | **no** (`Unknown layer: MultiHeadAttention`) | converts if FFN avoids exact GELU; 45 ms CPU; **WASM backend lacks Einsum** | ok both as `nn.TransformerEncoderLayer` (dynamo only; legacy fails on `_transformer_encoder_layer_fwd`) and hand-written SDPA (both exporters) | ok, max err 4e-7 |
| **E** event log, pooling | as C | as C | as C | as C | as C |
| E, attention | as D | as D | as D | as D | as D |
| E, GRU (excluded by #39, checked anyway) | GRU | `reset_after=False` only; 94 ms CPU / 2.7 ms WASM | did not execute | ok, native `GRU` op | ok, lowered to `Loop` |

**Implication for #39's table.** #39 marked cells B and C "champion-eligible today" because they use stock tfjs layers. That holds only if they are rebuilt in `tf_keras` (Keras 2) for export, or exported as graph models. A Keras 3 functional model will not load through today's route.

## 4. Browser model size and latency

Each decision is batch size 1 with 20 warm-up runs, averaged over 200–300 runs on the M2 in Node 23.7 [M].

| Model | Params | ONNX file | ORT-web WASM, 1 thread | TF.js 4.22 CPU | TF.js 4.22 WASM |
|---|---|---|---|---|---|
| A MLP (v0.2.x shape) | 0.71M | 2.86 MB | 0.12–0.15 ms | 1.9 ms (real `latest`) | 0.70 ms |
| B residual MLP, d=256, 3 blocks, SwiGLU | ~1.2M | 4.9 MB | 0.13–0.16 ms | 2.9 ms | 0.62 ms |
| C DeepSets, 32 tokens | ~0.12M | 0.5 MB | 0.06–0.09 ms | 1.45 ms | 0.31 ms |
| D 2-block attention, 32 tokens, d=64 | ~0.13M | 0.4–0.7 MB | 0.23 ms (SDPA) – 0.59 ms (`TransformerEncoder`); 0.82 ms (Keras export) | 45 ms (graph) | fails (Einsum) |
| GRU(64) over 24 events | ~0.06–0.15M | 0.5 MB | 0.06–0.08 ms; 0.57 ms (Keras `Loop`) | 94 ms | 2.7 ms |

- **Latency is not a constraint** on any route except TF.js attention and RNNs on the CPU backend. The game's per-decision budget is 600 ms (`DEFAULT_NN_INFER_BUDGET_MS`).
- The browser's current WebGL main-thread path was not measured here.
- **Download size scales with parameters**: about 4 bytes per float32 parameter on every route. ORT-web adds a one-time 2.4–3.8 MB runtime download. Model load and first predict are already the known latency risk (`runtime.js` timeouts of 8 s and 12 s), and the extra fetch should be preloaded with the existing `warmNnRuntime`.
- ORT session creation took 5–20 ms per model after the first (about 200 ms cold, including WASM instantiation) [M].

## 5. Apple-silicon training speed for tiny networks

Times are for one optimizer step (forward, backward and Adam) in milliseconds; "infer" is a batch-1 forward pass with the result copied back to the host [M]. All PyTorch runs use torch 2.11 with 4 CPU threads.

| Model | B=256 CPU / MPS | B=2048 CPU / MPS | B=8192 CPU / MPS | infer B=1 CPU / MPS |
|---|---|---|---|---|
| A MLP (PyTorch) | 5.5 / 3.1 | 28.8 / 10.5 | 90 / 34 | **0.13** / 2.3 |
| B residual MLP | 19.9 / 6.5 | 60 / 14.6 | 176 / 58 | **0.19** / 3.2 |
| C DeepSets | 9.0 / 3.3 | 44 / 16.6 | 154 / 59 | **0.13** / 2.6 |
| D attention (SDPA) | 31 / 9.9 | 187 / 100 | 721 / 341 | **0.37** / 2.0 |
| GRU | 17.7 / 9.8 | 90 / 31 | 346 / 128 | **0.47** / 6.0 |
| A MLP, **Keras 3 on TF (today), CPU only** | 12.3 | 53.6 | 206 | 5.6 eager / 0.21 `tf.function` |
| A MLP, Keras 3 on torch backend (MPS, `train_on_batch`) | 21 | 34 | 78 | — |

- **Learner on MPS, actors on CPU.**
  - MPS cuts PPO/BC minibatch updates by 2–4× once the batch reaches 256 or more.
  - For batch-1 action selection, MPS is 5–20× *slower* than CPU because of dispatch and sync overhead.
  - Rollout workers should keep a CPU copy of the policy, or run the exported ONNX in onnxruntime.
- **Today's stack is the slowest learner.** Keras on TF CPU takes 53.6 ms per step at B=2048. That is about 2× PyTorch on CPU and about 5× PyTorch on MPS.
- **A free win in any framework.** `ppo.sample_action` calls the Keras model **eagerly** for each decision. That costs 5.6 ms, against 0.21 ms under `tf.function` (26×).
- The M2's 16 GB unified memory is shared with normal use. None of these models comes close to the memory limit.

## 6. Legacy Keras v0.2.x weights under each option

- **Format.** `models/v0.2.04/policy.weights.h5` is a Keras 3 weights file. Its datasets are plain arrays under `layers/sequential/layers/{dense,dense_1..3,layer_normalization,…_3}/vars/{0,1}` plus `layers/dense` (logits) and `layers/dense_1` (value).
- **Port to PyTorch.** Read the file with `h5py` (no TensorFlow needed), transpose each Dense kernel into `nn.Linear.weight`, and map gamma/beta to `LayerNorm.weight/bias`.
  - Set **`eps=1e-3`**, Keras's default, not PyTorch's 1e-5.
  - Verified on v0.2.04 [M]: across 512 random observations, the largest logit difference was 1.5e-4 and argmax agreed on every one. With eps=1e-5 the difference grows to 3.8e-4.
  - The value head ports too, so a legacy model can be a BC or distillation teacher, or warm-start a same-shape cell A member.
- **As rating anchors.**
  - Options 1 and 2: export each anchor once to `.onnx` (via the PyTorch port or Keras `export(format="onnx")`) and freeze it. Anchors then run through the same ORT path as every other **arena** policy, in Python or inside the Node engine.
  - Option 3: anchors run as they do today.
  - Their existing TF.js trees in portfolio-site stay valid for human play under any option.
- **Promotion artifacts change under options 1 and 2.** **Gated promotion** copies `policy.weights.h5`, and **TF.js model sync** converts H5. A new framework means the promoted bundle carries `policy.onnx` (plus a framework checkpoint and encoding metadata), and sync becomes a file copy. ADR-0002's semver and symlink scheme is unaffected. The glossary entries for **TF.js model sync**, **web deployed latest** and **model catalog** would need rewording.

## 7. Ecosystem fit for the arena

- **PPO and RL.** RLlib's new API stack is PyTorch-only [7]. TorchRL 0.15 (2026-11) and CleanRL's single-file PPO are both PyTorch [10]. The repo's hand-rolled PPO ports directly.
- **PBT.** Ray Tune's `PopulationBasedTraining` and PB2 are framework-agnostic. A trainable only needs save and restore. Low performers "clone the checkpoints of top performers and perturb the configurations" [13].
  - #40's design (4–8 members, exploit only between same-shape members, distillation across architectures) is simple enough to write in-house over `state_dict` copies.
  - Ray Tune is available if wanted.
- **Architecture mutation and distillation** are plain module construction plus a KL loss in any framework. PyTorch's eager `nn.Module` makes per-member architecture configs straightforward.
- **Neuroevolution libraries** (EvoTorch, evosax) are not needed, since #40 ruled out ES, NEAT and GA.

## Sources

1. TensorFlow.js repo and releases: https://github.com/tensorflow/tfjs (latest release `tfjs-v4.22.0`, 2024-10-21; commit log via GitHub API). npm `@tensorflow/tfjs` 4.22.0. Local: portfolio-site `node_modules/@tensorflow/tfjs-layers/dist/layers/nlp/multihead_attention.js:582` (`registerClass(MultiHeadAttention)`), bundles grepped; `tfjs-converter/dist/operations/op_list/*.js`.
2. PyTorch 2.15 docs, *torch.onnx*: https://docs.pytorch.org/docs/2.15/onnx.html. `dynamo` "is now True by default" (2.9); "the recommended and default way to export models to ONNX"; `opset_version=None` uses the recommended version.
3. ONNX Runtime docs, *Web*: https://onnxruntime.ai/docs/tutorials/web/. Quote on WASM operator coverage; ORT format; custom package.
4. Keras API docs, *Model export*: https://keras.io/api/models/model_saving_apis/export/. Formats `tf_saved_model`, `onnx`, `openvino`, `litert`, `torch`; TF, JAX and Torch backends.
5. `onnxruntime-web` 1.31.1 package README (npm, 2026-11-12). EP/browser matrix; "[4]: WebGL support is in maintenance mode. It is recommended to use WebGPU"; "Node.js only support single-threaded `wasm` EP"; full operator coverage on WASM.
6. ONNX Runtime docs, *Env flags and session options*: https://onnxruntime.ai/docs/tutorials/web/env-flags-and-session-options.html. Multi-threading only when `crossOriginIsolated`; `env.wasm.wasmPaths`.
7. Ray docs, *RLlib new API stack*: https://docs.ray.io/en/latest/rllib/rllib-new-api-stack.html (PyTorch only). Local: `src/dungeon_runner/rl/rllib_keras_module.py:1–12`.
8. ONNX Runtime docs, *Custom build*: https://onnxruntime.ai/docs/build/custom.html. `--include_ops_by_config`; minimal builds; the Web section is "coming soon".
9. Apple, *Accelerated JAX on Mac*: https://developer.apple.com/metal/jax/. "The Metal plug-in is experimental"; unsupported float64; doesn't pass all JAX tests.
10. PyPI JSON API, checked 2026-12-04: `tensorflowjs` 4.22.0 (2024-10-21), `tensorflow-metal` 1.2.0 (2025-01-31), `jax-metal` 0.1.1 (2024-10-08), `keras` 3.16.0 (2026-12-03), `tf2onnx` 1.17.0 (2026-03-04), `jax2onnx` 0.19.2, `torchrl` 0.15.0, `evosax` 0.3.2, `evotorch` 0.6.1, `cleanrl` 1.2.0. npm: `onnxruntime-web` 1.31.1 (2026-11-12).
11. `onnx/onnx-tensorflow` latest release v1.10.0, 2022-03-17 (GitHub API).
12. `onnx2tf` 2.6.9 README/METADATA, §19 "Conversion to TensorFlow.js", and `Requires-Dist` pins: https://github.com/PINTO0309/onnx2tf.
13. Ray Tune docs, *Trial schedulers* (PBT, PB2): https://docs.ray.io/en/latest/tune/api/schedulers.html.
14. Local code: this repo's `src/dungeon_runner/rl/{model,ppo,rllib_keras_module}.py`, `models/v0.2.04/policy.weights.h5`. portfolio-site (read-only): `src/features/dungeon-runner/nn/{runtime,runtime.worker,policyAdapter}.js`, `scripts/convert-dungeon-runner-policy-weights.py`, `scripts/lib/tfjs_export.py`, `scripts/convert-dungeon-runner-h5.mjs`, `package.json`, `public/models/dungeon-runner/latest/`.
15. Prior arena research: [#39 architectures and encodings](https://github.com/enmaku/dungeon-runner/blob/research/arena-architectures-encodings/docs/research/arena-architectures-encodings.md), §4–§6.

**[M] Probe set-up.**
- PyTorch 2.11.0, onnx 1.23.2, onnxruntime 1.32.0 and onnxscript 0.7.2 for export and parity checks.
- TF 2.21.0, Keras 3.14.0, tf_keras 2.21.0, tensorflowjs 4.22.0 (optional imports stubbed) and tf2onnx 1.17.0.
- Node 23.7 running onnxruntime-web 1.31.1 (`wasm`, `numThreads=1`) and @tensorflow/tfjs 4.22.0 with the cpu and wasm backends.
- Throwaway scripts lived in the session scratchpad.
