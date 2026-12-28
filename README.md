<div align="center">

# GatedCumulativeAttention

**A softmax-free sequence mixer built on a gated cumulative field.**
**O(T·D) time, O(D) streaming state, causal by construction — no T×T matrix, ever.**

*Two learned gates. Two cumulative sums. One multiplicative readout.*

![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Complexity](https://img.shields.io/badge/time%20complexity-O%28T%C2%B7D%29-0F9D58?style=for-the-badge)
![Tests](https://img.shields.io/badge/tests-IN%20PROGRESS-F59E0B?style=for-the-badge)

</div>

---

> **TL;DR** — GatedCumulativeAttention replaces pairwise attention with a
> *running field*: a token writes a gated value into a cumulative summary of its
> past, the field itself computes a second, history-dependent gate, and the
> current token retrieves from the field with a multiplicative query. No
> pairwise scores, no softmax, no attention matrix.

---

## Why not attention?

Softmax attention is the quadratic bottleneck of a transformer. For a sequence
of `T` tokens in `D` dimensions it materializes a `T × T` score matrix —
`O(T²·D)` time, `O(T²)` activations — because every token must compare itself
against every other token before deciding what matters.

GatedCumulativeAttention takes a different route. Instead of *comparing* tokens
pairwise, it **accumulates** them: the model maintains a running field — a
gated, cumulative summary of everything seen so far — and each token reads its
output directly out of that field with one multiplicative query. The two
cumulative sums are prefix scans, so the layer is **fully parallel** and carries
only a **single `D`-vector of state** per stream — RNN-like cost with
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

## The idea in one sentence

**Two learned gates decide what flows into a cumulative field, and the current
token queries that field multiplicatively** — the gate that decides what to
remember is itself computed from what has been remembered so far.

---

## The math, stage by stage

### Stage 1 — the gated write

$$
v_t = W_V\,x_t \in \mathbb{R}^{D}, \qquad
g^{(1)} = \sigma(W_G) \in (0,1)^{D}
$$

`W_G` is a **single learned per-channel vector** — the same for every
position. It decides which channels even belong in the running field. Because
it is static, it acts as a persistent channel-selection prior rather than a
per-token computation.

### Stage 2 — the running field

$$
F^{(1)}_t \;=\; \sum_{\tau = 1}^{t} v_\tau \odot g^{(1)}
$$

One fp32 cumulative sum. `F¹_t` is a running integral of the past: *what the
sequence has built up so far, per channel*. Causal automatically — a
cumulative sum can only ever see positions `τ ≤ t`.

### Stage 3 — the history-dependent gate

$$
g^{(2)}_t \;=\; \sigma\!\big(W_{G_M}\,\mathrm{RMSNorm}(F^{(1)}_t)\big)
$$

This is the heart of the layer. The gate that decides **what to remember next
is computed from what has been remembered so far** — a feedback loop computed
in a single pass, with no recurrence loop and no `T × T` matrix. `g²` is
data-dependent and position-dependent, yet it costs nothing more than one
linear layer on top of the field that already exists.

### Stage 4 — the gated main field

$$
F^{(2)}_t \;=\; \sum_{\tau = 1}^{t} v_\tau \odot g^{(2)}_\tau
$$

Each historical value `v_τ` is written into the field scaled by the gate of
**its own moment** — a gate that already knows the summary of everything
before it. The result is a memory whose write pattern adapts to its content:
repetitive history gates the write down, novel history lets it through.

### Stage 5 — multiplicative retrieval

$$
y_t \;=\; \mathrm{LayerNorm}\big(W_Q\,x_t \;\odot\; W_K\,\mathrm{RMSNorm}(F^{(2)}_t)\big)
$$

The current token produces a query `q = W_Q·x_t`; the field produces a key
`k = W_K·RMSNorm(F²_t)`; their **elementwise product** is the retrieved
content. There is no softmax and no scores over positions — retrieval happens
in feature space, not in sequence space. The query selects *which channels of
the accumulated field matter right now*; the field holds *everything that
happened*.

---

## The code

The complete mixer — exactly what runs, no pseudocode:

```python
import torch
import torch.nn as nn


def rms_norm(x):
    """Param-free RMSNorm (fp32 inside). Scale-free by construction."""
    dt = x.dtype
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
    return x.to(dt)


class GatedCumulativeLayer(nn.Module):
    """GatedCumulativeAttention, numerically stabilized for long contexts:
      * the cumsum accumulator runs in fp32 (half-precision random-walk
        error over hundreds of sequential adds is too large);
      * RMSNorm BEFORE the second gate and the K-readout -- raw cumsum
        magnitudes (~sqrt(T) x input) saturate the sigmoids and blow up
        the output;
      * causal by construction, O(T*D), no T x T matrix.
    """

    def __init__(self, d_model, gate_bias=True, value_bias=False, qk_bias=False,
                 gate_init=0.0):
        super().__init__()
        self.d_model = d_model
        self.W_V = nn.Linear(d_model, d_model, bias=value_bias)
        # stage-1 gate: constant learnable per-channel vector, sigmoid -> (0,1)
        self.W_G = nn.Parameter(torch.empty(d_model))
        nn.init.uniform_(self.W_G, -1e-2 + gate_init, 1e-2 + gate_init)
        # stage-2 gate: normalized running field -> per-channel gate
        self.W_G_M = nn.Linear(d_model, d_model, bias=gate_bias)
        # final per-channel Q/K projections
        self.W_Q = nn.Linear(d_model, d_model, bias=qk_bias)
        self.W_K = nn.Linear(d_model, d_model, bias=qk_bias)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x):                              # (B, T, D), causal
        v = self.W_V(x).float()                        # fp32 accumulator path
        g1 = torch.sigmoid(self.W_G.float())
        h_global = torch.cumsum(v * g1, dim=1)         # causal stage 1
        g2 = torch.sigmoid(self.W_G_M(rms_norm(h_global)))
        h_main = torch.cumsum(v * g2.float(), dim=1)   # causal stage 2
        x_new = self.W_Q(x) * self.W_K(rms_norm(h_main))
        return self.out_norm(x_new)
```

Five moves: **write** (gated values), **accumulate** (running field),
**reflect** (content-aware gate from the field), **re-accumulate** (gated main
field), **retrieve** (multiplicative query). One forward pass, two cumulative
sums, two gates, one multiplicative readout — a strict `O(T·D)` computation.

---

## Wrapped as a residual block

The mixer is the only sequence mixer inside a pre-LN residual block with a
position-wise MLP:

$$
x \;\leftarrow\; x + \gamma_{\mathrm{attn}} \cdot w_o\big(\mathrm{GCA}(\mathrm{LN}(x))\big),
\qquad
x \;\leftarrow\; x + \gamma_{\mathrm{mlp}} \cdot \mathrm{MLP}\big(\mathrm{LN}(x)\big)
$$

Both LayerScale gammas (`γ_attn`, `γ_mlp`) are **initialized to zero**, so the
untrained block is an exact identity — it reads exactly its input, and grows
its contribution smoothly from there.

**Parameter budget:**

| component | params |
|---|---|
| mixer (`W_V`, `W_G`, `W_GM`, `W_Q`, `W_K`, norm) | 2.36 M |
| + output proj, MLP ×4, norms, LayerScale | **7.68 M per block** |

---

## Causal by construction

Both fields are cumulative sums over `τ ≤ t`, and both gates at position `t`
are functions of field values at positions `≤ t`. Information physically
cannot flow from future to past — there is nothing to mask. The
implementation additionally verifies this at startup with a runtime
perturbation check: the block's output at position `t` must be unchanged when
the input after `t` is perturbed.

---

## The numerical stability contract

A naive cumulative mixer does **not** work at long context — these three rules
are what make the design numerically sound, and each one exists because its
absence breaks the layer:

| rule | why it exists |
|---|---|
| **the accumulator is fp32** | hundreds of sequential adds in fp16/bf16 accumulate random-walk error large relative to unit-RMS signals; both fields and their norms always run in fp32, regardless of autocast |
| **every sigmoid sees RMS-normalized input** | raw cumulative sums grow like `√T ×` the input scale — that saturates gates to 0/1 (dead gradients) and explodes the output; `RMSNorm` before `W_GM` and before `W_K` keeps the gates in their sensitive range at any `T` |
| **the block is an exact identity at init** | zero-initialized LayerScale gammas mean the untrained block reads exactly its input, and the residual stream is never perturbed by a random init |

---

## Tests

> **Status: in progress.** No benchmark numbers are published while the suite
> is running — results, plots and comparison tables will land here as they are
> completed.

The evaluation suite under development covers:

- **Causality fuzzing** — perturbation tests at every stage of the mixer,
  across sequence lengths and dtypes.
- **Numerical stability** — accumulator error growth and gate saturation at
  long context.
- **Scaling behavior** — time, memory and state versus sequence length.
- **Mixing quality** — sequence-mixing benchmarks against strong
  linear-attention baselines.

---

<div align="center">

**GatedCumulativeAttention** — gate it, accumulate it, query it.

</div>

**GatedCumulativeAttention** — gate it, accumulate it, query it.

</div>
