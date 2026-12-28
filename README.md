<div align="center">

# GatedCumulativeAttention

**A softmax-free sequence mixer built on a gated cumulative field.**
**O(T·D) time, O(D) streaming state, causal by construction, no T×T matrix — ever.**

*Trained from scratch. One GPU account trains one layer. Diffusion-flavored inputs.
Independently trained layers merge into one model by summation.*

![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Backbone](https://img.shields.io/badge/pretrained%20backbone-NONE%20%2F%20from%20scratch-8A2BE2?style=for-the-badge)
![Hardware](https://img.shields.io/badge/1%20layer%20%3D%201%20free%20Colab%20T4-yes-F9A825?style=for-the-badge&logo=googlecolab&logoColor=white)
![Tests](https://img.shields.io/badge/tests-IN%20PROGRESS-F59E0B?style=for-the-badge)

</div>

---

> **TL;DR** — GatedCumulativeAttention (GCL) replaces pairwise attention with a
> *running field*: a token writes a gated value into a cumulative summary of its
> past, the field itself computes a second, history-dependent gate, and the
> current token retrieves from the field with a multiplicative query. This repo
> trains **four GCL layers completely from scratch** — the only pretrained
> artifact is the frozen GPT-2 embedding codebook used as a shared coordinate
> system — with **one layer per account**, then merges the four independent
> artifacts into one chat model.

---

## Table of contents

1. [Why not attention?](#why-not-attention)
2. [GatedCumulativeAttention](#gatedcumulativeattention) — the layer, in depth
3. [The numerical stability contract](#the-numerical-stability-contract)
4. [Wrapped as a transformer block](#wrapped-as-a-transformer-block)
5. [The delta readout](#the-delta-readout)
6. [How training works](#how-training-works) — diffusion-style, layer-independent
7. [Merging four independent layers](#merging-four-independent-layers)
8. [Quickstart](#quickstart)
9. [Repository layout](#repository-layout)
10. [Tests](#tests)
11. [Design post-mortem](#design-post-mortem)

---

## Why not attention?

Softmax attention is the quadratic bottleneck of a transformer. For a sequence
of `T` tokens in `D` dimensions it materializes a `T × T` score matrix —
`O(T²·D)` time, `O(T²)` activations — because every token must compare itself
against every other token before deciding what matters.

GatedCumulativeAttention takes a different route. Instead of *comparing* tokens
pairwise, it **accumulates** them: the model maintains a running field — a
gated, cumulative summary of everything seen so far — and each token reads its
output directly out of that field with one multiplicative query. No pairwise
scores, no softmax, no `T × T` matrix. The two cumulative sums are prefix
scans, so the layer is **fully parallel during training** and carries only a
**single `D`-vector of state** per stream at inference — RNN-like cost with
transformer-like parallelism.

| | Softmax attention | GatedCumulativeAttention |
|---|---|---|
| pairwise matrix | materializes `T × T` | never formed |
| time per layer | `O(T²·D)` | **`O(T·D)`** |
| activations per layer | `O(T²)` | `O(T·D)` |
| causal masking | required, or it leaks | **structural** — nothing to mask |
| inference state | KV cache grows with `T` | one `D`-vector per stream |
| mixing rule | `softmax(QKᵀ/√d)·V` | gate → accumulate → query |
| parallel training | yes | yes (cumsum = prefix scan) |
| context-length limit | quadratic blow-up | none from the mixer itself |

---

## GatedCumulativeAttention

> The layer is implemented as `GatedCumulativeLayer` in
> [`train_gcl_layer.py`](train_gcl_layer.py) (~2.4M params) and wrapped in a
> pre-LN residual block, `GCLBlock` (~7.7M params). Everything below is
> exactly what the code does — no pseudocode simplification.

### The idea in one sentence

**Two learned gates decide what flows into a cumulative field, and the current
token queries that field multiplicatively** — the gate that decides what to
remember is itself computed from what has been remembered so far.

### The pipeline

```text
 x (B, T, D)
   │
   ├─────────────────────────────►  q = W_Q · x ───────────────────┐
   │                                                               │
   ▼                                                               │ ⊙
 v = W_V · x                                                       │
   │                                                               │
 g1 = σ(W_G)                    # static learned write-gate        │
   │                                                               │
 F1 = cumsum(v ⊙ g1)            # running field   (fp32, causal)   │
   │                                                               │
 g2 = σ(W_GM · RMSNorm(F1))     # dynamic gate, fn of history      │
   │                                                               │
 F2 = cumsum(v ⊙ g2)            # gated main field (causal)        │
   │                                                               │
 k = W_K · RMSNorm(F2)          # "key" read from the field        │
   │                                                               │
 y = out_norm(q ⊙ k)  ◄───────────────────────────────────────────┘
   │
 x + γ_attn · w_o(y)  ──►  LN  ──►  MLP  ──►  x + γ_mlp · MLP(LN(·))
```

### The math, stage by stage

#### Stage 1 — the gated write

$$
v_t = W_V\,x_t \in \mathbb{R}^{D}, \qquad
g^{(1)} = \sigma(W_G) \in (0,1)^{D}
$$

`W_G` is a **single learned per-channel vector** — the same for every
position. It decides which channels even belong in the running field. Because
it is static, it acts as a persistent channel-selection prior rather than a
per-token computation.

#### Stage 2 — the running field

$$
F^{(1)}_t \;=\; \sum_{\tau = 1}^{t} v_\tau \odot g^{(1)}
$$

One fp32 cumulative sum. `F¹_t` is a running integral of the past: *what the
sequence has built up so far, per channel*. This is the first half of the
memory mechanism — and it is causal automatically, because a cumulative sum
can only ever see positions `τ ≤ t`.

#### Stage 3 — the history-dependent gate

$$
g^{(2)}_t \;=\; \sigma\!\big(W_{G_M}\,\mathrm{RMSNorm}(F^{(1)}_t)\big)
$$

This is the heart of the layer. The gate that decides **what to remember next
is computed from what has been remembered so far** — a feedback loop computed
in a single pass, with no recurrence loop in Python and no `T × T` matrix.
`g²` is data-dependent and position-dependent, yet it costs nothing more than
one linear layer on top of the field that already exists.

#### Stage 4 — the gated main field

$$
F^{(2)}_t \;=\; \sum_{\tau = 1}^{t} v_\tau \odot g^{(2)}_\tau
$$

Each historical value `v_τ` is written into the field scaled by the gate of
**its own moment** — a gate that already knows the summary of everything
before it. The result is a memory whose write pattern adapts to its content:
repetitive history gates the write down, novel history lets it through.

#### Stage 5 — multiplicative retrieval

$$
y_t \;=\; \mathrm{LayerNorm}\big(W_Q\,x_t \;\odot\; W_K\,\mathrm{RMSNorm}(F^{(2)}_t)\big)
$$

The current token produces a query `q = W_Q·x_t`; the field produces a key
`k = W_K·RMSNorm(F²_t)`; their **elementwise product** is the retrieved
content. There is no softmax and no scores over positions — retrieval happens
in feature space, not in sequence space. The query selects *which channels of
the accumulated field matter right now*; the field holds *everything that
happened*.

### Reading the whole thing back

A token's output is computed in five moves:

1. **write** — project the token into values, gated by a static channel prior;
2. **accumulate** — prefix-sum them into a running field (memory);
3. **reflect** — let the field compute a second, content-aware gate;
4. **re-accumulate** — build the real working field with that gate;
5. **retrieve** — query the field multiplicatively and normalize.

That is the entire mixer. One forward pass, two cumulative sums, two gates,
one multiplicative readout — and it is a strict `O(T·D)` computation with
zero attention matrices.

### Causal by construction

Both fields are cumulative sums over `τ ≤ t`, and both gates at position `t`
are functions of field values at positions `≤ t`. Information physically
cannot flow from future to past — there is nothing to mask. The repo verifies
this at every startup with a runtime perturbation check (`VERIFY_CAUSALITY`):
the block's output at position `t` must be unchanged when the input after `t`
is perturbed.

### The numerical stability contract

A naive cumulative mixer does **not** train — these four rules are what make
from-scratch training at `T = 1024` possible, and each one exists because its
absence broke a real run:

| rule | why it exists |
|---|---|
| **the accumulator is fp32** | 1024 sequential adds in fp16/bf16 accumulate random-walk error large relative to unit-RMS signals; both fields and their norms always run in fp32, regardless of autocast |
| **every sigmoid sees RMS-normalized input** | raw cumulative sums grow like `√T ×` the input scale — that saturates gates to 0/1 (dead gradients) and explodes the readout; `RMSNorm` before `W_GM` and before `W_K` keeps the gates in their sensitive range at any `T` |
| **the block is an exact identity at init** | both LayerScale gammas (`γ_attn`, `γ_mlp`) start at zero, so an untrained stack reads exactly its input embeddings — training starts at the uniform-guessing baseline, `ln(50257) ≈ 10.8` nats, and can only improve from there |
| **the readout reads the delta** | a tied head over `h` learns "copy the current token" instantly; reading `(h − x0)` makes the copy path structurally absent — see [the delta readout](#the-delta-readout) |

### The core forward, verbatim

```python
def forward(self, x):                              # (B, T, D) — causal
    v  = self.W_V(x).float()
    g1 = torch.sigmoid(self.W_G.float())           # static per-channel gate
    f1 = torch.cumsum(v * g1, dim=1)               # running field (fp32)
    g2 = torch.sigmoid(self.W_G_M(rms_norm(f1)))   # gate from history
    f2 = torch.cumsum(v * g2.float(), dim=1)       # gated main field
    return self.out_norm(self.W_Q(x) * self.W_K(rms_norm(f2)))
```

---

## Wrapped as a transformer block

The mixer is wrapped in a pre-LN residual block with a position-wise MLP and
zero-initialized LayerScale gates:

```python
def forward(self, x):                              # (B, T, D)
    x = x + self.gamma_attn * self.w_o(self.mixer(self.ln1(x)))
    x = x + self.gamma_mlp  * self.mlp(self.ln2(x))
    return x
```

Because `gamma_attn` and `gamma_mlp` are zero at init, the block is an
**exact identity** — the untrained model is literally the frozen embedding
plus nothing. Gradient flow is still immediate (LayerScale gradients are
non-zero from step one), so the layer grows its correction smoothly out of an
identity instead of detonating the residual stream.

**Parameter budget** (per layer / whole merged model):

| component | params |
|---|---|
| mixer (`W_V`, `W_G`, `W_GM`, `W_Q`, `W_K`, norm) | 2.36 M |
| + output proj, MLP ×4, norms, LayerScale | **7.68 M per block** |
| merged model (4 blocks) | **30.7 M trainable** |
| frozen codebook (`wte` + `wpe`, shared by all layers) | 39.4 M, never trained |

---

## The delta readout

A layer emits 768-dim states, not tokens. To define a next-token loss at all,
the states must be projected onto a vocabulary — and the projector chosen
here is the **frozen tied GPT-2 codebook**, reading not the state but the
**correction** the layer wrote into the residual stream:

$$
\mathrm{logits}_t \;=\; s \cdot W_E\,(h_t - x_{0,t})^{\top}, \qquad s = 0.3
$$

where `W_E = wte` (50257 × 768, frozen), `x0` is the clean input embedding and
`s = READOUT_SCALE = 0.3` is a frozen logit temperature — one of the shared
interface constants that must be identical on every account.

Why read the delta `(h − x0)` instead of `h`?

- **It removes the copy shortcut.** An identity block plus a tied readout is a
  perfect *current-token copier* — exactly the wrong thing for next-token CE,
  and its loss starts far above the uniform baseline. With the delta, the copy
  path is structurally absent: at init `h − x0 = 0`, so the model *must* write
  real corrections to reduce the loss.
- **It makes layers additive.** Each layer's contribution is a correction
  field; the merged model reads their sum. That is what lets four layers
  trained on four different GPUs compose without ever seeing each other.

> **Frozen ≠ free.** The frozen head is 50257 × 768 = 38.6M parameters —
> ~77 MFLOP per token, more compute than the entire 7.7M trainable block.
> It is the single most expensive op in the training step, which is why the
> loss below is computed on *sampled* positions.

---

## How training works

*Diffusion-flavored inputs, independent layers, one GPU per layer.*

### The premise: one account = one layer

The training protocol is a layered-decomposition experiment in the spirit of
Sakana AI's independent-layer training: **each GPU account instantiates and
trains exactly one GCL block** — nothing else. In memory on account `k`:

```text
frozen wte + wpe   ──►   [ ONE GCL block, 7.68M params ]   ──►   frozen delta readout
(shared codebook)         the only trainable thing                (tied codebook, frozen)
```

- The 124M GPT-2 backbone is **never instantiated** — `wte`/`wpe` are read
  straight out of the safetensors file.
- No stage files, no waiting for account `k−1`, no whole model ever built.
- All four accounts can start at the same moment, and nothing crosses account
  boundaries until the merge.

```mermaid
flowchart TB
    CB["frozen GPT-2 codebook (wte + wpe)<br/>read from safetensors"]
    subgraph P["four accounts — one free T4 each — started simultaneously"]
        L1["account A<br/>CONFIG['LAYER'] = 1"]
        L2["account B<br/>CONFIG['LAYER'] = 2"]
        L3["account C<br/>CONFIG['LAYER'] = 3"]
        L4["account D<br/>CONFIG['LAYER'] = 4"]
    end
    CB --> L1 & L2 & L3 & L4
    L1 --> F1["layer1.pt"]
    L2 --> F2["layer2.pt"]
    L3 --> F3["layer3.pt"]
    L4 --> F4["layer4.pt"]
    F1 & F2 & F3 & F4 --> M["infer_gcl_stack.py<br/>merge + auto-calibration"]
    M --> C["chat"]
```

### Why independent layers can stack at all

Four layers trained on four machines could never be stacked if each invented
its own coordinate system. The shared coordinate system here is the **frozen,
unit-RMS GPT-2 embedding codebook**: every account embeds tokens with the same
`wte + wpe`, divided by the same deterministic RMS constant. Every layer
therefore learns to write its correction **in the same vector space**, and the
merged model simply sums the corrections:

```text
x0 ──► blk1 ──► blk2 ──► blk3 ──► blk4 ──► h
│                                        │
└──────────────► logits = 0.3 · (h − x0) @ wteᵀ ◄── the total correction
```

Each block is residual (`x + correction`), so `h − x0` is exactly the sum of
the four corrections — the readout field of the merged model *is* the ensemble
of everything the independent layers learned.

### What each layer trains on — the diffusion flavor

A layer that trains alone never sees its real post-merge input (the output of
the upstream stack). Instead it trains on a **mix of the two operating points
it will actually meet**, with noise injected the way diffusion models corrupt
their inputs:

- **Layer 1** trains on clean embeddings `x0` — that is its real merge input.
- **Layer k > 1** trains 75% of batches on `x0` *plus a simulated upstream
  correction* (the self-upstream trick below) — that is what a deeper layer
  really sees after merging.
- On top of both, a small Gaussian jitter is added with a **per-layer noise
  band**, drawn log-uniform per sample, `σ ~ logU[top·e⁻⁶, top]`:

| layer | input during training | jitter band | readout field optimized |
|---|---|---|---|
| 1 | clean `x0` | `σ ≤ 0.10` | `h − x0` (total correction) |
| 2 | 75% `x0` + simulated upstream | `σ ≤ 0.15` | `h − x_in` (own complement) |
| 3 | 75% `x0` + simulated upstream | `σ ≤ 0.20` | `h − x_in` |
| 4 | 75% `x0` + simulated upstream | `σ ≤ 0.30` | `h − x_in` |

All inputs live in unit-RMS space, so the noise level — not the absolute
scale — is what defines the difficulty. The legacy pure-diffusion mode
(`UPSTREAM_MODE = "noise"`) uses the EDM-style preconditioning
`x_in = (x0 + σ·ε) / √(1+σ²)`, which keeps the input at unit RMS at *any*
sigma; it is kept as an ablation baseline (see the post-mortem for why it
lost).

### The self-upstream trick

The obvious proxy for "an upstream layer exists below me" — Gaussian noise —
has the wrong geometry. A trained GCL correction is a large, structured,
logit-shaping field, strongly anti-aligned with random token rows; Gaussian
noise with the same RMS has none of that structure. Layers trained on noise
bands prepare for inputs that never occur at merge time — and measurably make
the merged stack *worse*.

The fix is self-simulation. When layer `k` trains, 75% of its batches use its
**own current correction, detached**, as the stand-in for the upstream field:

$$
x_{\text{in}} \;=\; x_0 + \lambda\cdot\big(\mathrm{blk}_k(x_0) - x_0\big),
\qquad \lambda = 1,\ \ \text{no grad through the correction}
$$

This proxy is:

- **self-consistent** — it converges toward the true distribution of GCL
  corrections as training progresses;
- **account-independent** — it needs no file from any other account, ever;
- **optimistic** — it starts as an identity (nothing upstream) and becomes
  realistic exactly as fast as the layer itself improves.

### The loss

$$
\mathcal{L} \;=\;
\underbrace{\mathrm{CE}\big(s\cdot W_E (h - x_0)_{\text{sampled}},\; y^{+}\big)}_{\text{next-token CE through the frozen head}}
\;+\;
\underbrace{0.15 \cdot \mathrm{MSE}\big(h,\; x_{\text{in}}\big)}_{\text{drift leash}}
$$

- **The CE is computed on a random subset of positions per step**
  (`CE_TOKENS = 4096` of 8192). Because the frozen 38.6M-param head costs more
  compute than the whole trainable block, pushing every token of every step
  through it is what makes a "single-layer" run cost whole-model money.
  Position sampling is an **unbiased** estimate of the full CE with the same
  expected gradient; the block still sees every position through the leash,
  and evaluation CE is always full-vocabulary and exact.
- **The drift leash** `MSE(h, x_in)` keeps the block's output near its input —
  a stability rail that bounds the correction each layer writes, so the merged
  stack stays calibrated. It is a leash, not an objective to drive to zero:
  as the layer starts writing useful corrections, the leash value is expected
  to *rise* from its initial zero.

---

## Merging four independent layers

Drop `layer1.pt … layer4.pt` into one folder and run the inference engine.
It verifies that all four artifacts agree on the shared interface (codebook,
`D`, MLP ratio, readout scale), rebuilds the frozen anchor, stacks the blocks
sequentially, and auto-calibrates the merge:

- **Merge-scale calibration.** Summing `k` correlated correction fields
  over-sharpens the softmax. The engine sweeps a small grid of merge scales
  **per prefix** (1, 2, 3, 4 blocks) on held-out validation data and uses the
  winner for generation — so you can also inspect what each additional layer
  buys via the prefix-CE ladder it prints.
- **Partial stacks work.** Any contiguous prefix of layers is a valid model;
  a mid-training snapshot (`layer{k}_progress.pt`, renamed or not) is also
  accepted per slot — the loader detects it, warns loudly, and synthesizes the
  shared-interface defaults. Quality is just partial.
- **Chat engine.** Interactive REPL or one-shot mode; live controls for
  temperature, top-k, top-p, repetition penalty, active depth (`/layers N`)
  and merge scale (`/scale s`) under `/help`.

---

## Quickstart

Everything is CONFIG-driven — no argparse anywhere. Colab: paste the file in
one cell and run.

**1 — train your layer (×4 accounts, in parallel)**

```python
CONFIG["LAYER"] = 1        # 1..4 — a different number on each account
run(train_gcl_layer.py)
# → ./gcl_layers/layer1.pt   (~33 MB: your block + interface metadata)
```

One layer trains in minutes on a single free-tier T4. If `./gcl_cache/`
exists from an earlier run it is reused; otherwise the dataset is tokenized
once. Re-running resumes from the progress file.

**2 — collect the artifacts**

Download all four `layer{k}.pt` files into one folder `./gcl_layers/`.
No file sharing is needed before this point.

**3 — merge and chat**

```python
run(infer_gcl_stack.py)    # LAYER_DIR=./gcl_layers → auto-calibration → chat
```

---

## Repository layout

| file | purpose |
|---|---|
| `train_gcl_layer.py` | trains **one** GCL block per run — one account, one T4; needs nothing from other accounts |
| `infer_gcl_stack.py` | merges `layer1..N.pt`, auto-calibrates the merge scale, REPL / one-shot chat |
| `train_gpt2_gcl.py` | the older experiment: GCL grafted as parallel branches onto a frozen GPT-2 (kept for reference) |
| `infer_gpt2_gcl.py` | chat engine for the frozen-backbone checkpoint |

**Artifact format** (`layer{k}.pt`): the block state dict, the shared-interface
metadata (`MODEL_NAME`, `D_MODEL`, `MLP_RATIO`, `USE_POS_EMB`, `SEQ_LEN`,
`READOUT_SCALE`, `EMB_RMS`), validation metrics and the training history —
enough for the merger to verify that all layers agree on the interface.

**Data**: any HuggingFace chat-style dataset (default: `nphearum/Code-Reasoning-4k`),
flattened to `role: content` lines, GPT-2-tokenized into a uint16 memmap cache
shared across all runs.

<details>
<summary><b>Key configuration</b> (<code>train_gcl_layer.py</code>)</summary>

| key | default | meaning |
|---|---|---|
| `LAYER` | `1` | which layer THIS account trains (`1..N_LAYERS`) |
| `N_LAYERS` | `4` | total layers of the final merged model |
| `STEPS` / `LR` | `2000` / `4e-4` | cosine to 10%, warmup 80 |
| `BATCH_SIZE × GRAD_ACCUM × SEQ_LEN` | `8 × 1 × 1024` | 8192 tokens per step |
| `CE_TOKENS` | `4096` | positions sampled for the CE loss per step (`0` = all) |
| `DENOISE_WEIGHT` | `0.15` | drift-leash weight |
| `READOUT_SCALE` | `0.3` | frozen logit temperature — must match on all accounts |
| `UPSTREAM_MODE` | `"self"` | self-simulated upstream (`"noise"` = legacy ablation) |
| `UPSTREAM_PROB` / `SELF_UPSTREAM_LAMBDA` | auto by depth | `0 / —` for layer 1, `0.75 / 1.0` for deeper |
| `SIGMA_BAND_TOP` | `[0.1, 0.15, 0.2, 0.3]` | per-layer jitter band |
| `READOUT_FROM` | auto by depth | `x0` (total field) for layer 1, `xin` (own complement) for deeper |
| `VERIFY_CAUSALITY` | `True` | runtime perturbation check of the mixer |
| `RESUME` | `True` | continue from `layer{k}_progress.pt` |
| `SMOKE_TEST` | `False` | tiny fast end-to-end sanity run |

</details>

---

## Tests

> **Status: in progress.** No benchmark numbers are published while the suite
> is running — results, plots and ablation tables will land here as they are
> completed.

The evaluation suite under development covers:

- **Causality fuzzing** — perturbation tests of the mixer at every stage,
  beyond the startup check, across sequence lengths and dtypes.
- **Merge-scale calibration stability** — how the per-prefix calibrated scales
  vary with data, depth and seed.
- **Self-upstream ablations** — self-simulation vs Gaussian-corruption vs
  clean-only training, measured on merged stacks.
- **Depth scaling** — prefix-CE ladders for stacks beyond four layers.
- **Long-context behavior** — stability of the fp32 accumulator and gate
  saturation beyond the current 1024-token window.
- **Generation quality** — qualitative and quantitative evaluation of the
  merged chat engine.

---

## Design post-mortem

<details>
<summary><b>Four ways this exact idea failed first</b> (and the fix that stuck)</summary>

1. **Denoising is not language modeling.** The first version asked layers to
   MSE-denoise corrupted embeddings. The loss plateaued at the noise variance
   and contained zero language gradient. Fix: the objective is next-token
   cross-entropy, measured directly through the frozen delta readout.
2. **Raw cumulative sums explode.** At `T = 1024`, unnormalized cumsum
   magnitudes grow like `√T ×` the input scale — sigmoid gates saturated to
   0/1, gradients died, and the unnormalized readout produced logits with a
   standard deviation in the thousands (the loss metric itself exploded, not
   just "trained badly"). Fix: fp32 accumulation + RMSNorm before every gate
   and readout.
3. **Absurd noise scales.** GPT-2 embeddings have an RMS of roughly 0.2;
   injecting noise orders of magnitude larger buries the signal completely —
   a layer cannot recover what is not there. Fix: unit-RMS space, SNR-aware
   per-layer bands, EDM-style preconditioning for the pure-noise ablation.
4. **Greedy stacking breaks independence.** An earlier design initialized
   blocks `1..k` and made account `k` wait for account `k−1`'s stage file —
   the exact opposite of what layer independence promises. Fix: one block per
   account, shared frozen codebook, self-simulated upstream, additive merge.

</details>

---

<div align="center">

*Built as a from-scratch research playground: one novel mixer, one novel
training decomposition, zero pretrained transformer layers.*

**GatedCumulativeAttention** — gate it, accumulate it, query it.

</div>
