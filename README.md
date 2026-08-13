# Transformer from Scratch (PyTorch)

A complete implementation of the encoder–decoder Transformer from
*Attention Is All You Need* (Vaswani et al., 2017), written from first principles in
PyTorch. No `nn.Transformer`, no `nn.MultiheadAttention` — every component is built
from `nn.Linear`, `nn.LayerNorm`, and tensor ops.

The goal of this repo is to make the architecture **legible**: every tensor shape is
annotated, every design decision is explained, and each module maps directly onto a
section of the paper.

---

## Table of contents

- [Quickstart](#quickstart)
- [Repository structure](#repository-structure)
- [Architecture walkthrough](#architecture-walkthrough)
  - [1. Positional Encoding](#1-positional-encoding)
  - [2. Multi-Head Attention](#2-multi-head-attention)
  - [3. Position-wise Feed-Forward Network](#3-position-wise-feed-forward-network)
  - [4. Encoder Layer](#4-encoder-layer)
  - [5. Decoder Layer](#5-decoder-layer)
  - [6. Masking](#6-masking)
  - [7. The full Transformer](#7-the-full-transformer)
- [Shape reference](#shape-reference)
- [Configuration](#configuration)
- [Results](#results)
- [Known limitations and roadmap](#known-limitations-and-roadmap)
- [References](#references)

---

## Quickstart

```bash
git clone https://github.com/<your-username>/transformer-from-scratch.git
cd transformer-from-scratch
pip install -r requirements.txt
```

```python
import torch
from transformer import Transformer

model = Transformer(
    src_vocab_size=5000,
    tgt_vocab_size=5000,
    d_model=512,
    num_heads=8,
    num_layers=6,
    d_ff=2048,
    max_seq_length=100,
    dropout=0.1,
)

src = torch.randint(1, 5000, (64, 100))   # (batch, src_len)
tgt = torch.randint(1, 5000, (64, 100))   # (batch, tgt_len)

logits = model(src, tgt[:, :-1])          # (64, 99, 5000)
```

Train:

```bash
python train.py --epochs 10 --batch-size 64 --lr 1e-4
```

---

## Repository structure

```
.
├── transformer/
│   ├── __init__.py
│   ├── attention.py           # MultiHeadAttention
│   ├── feed_forward.py        # PositionWiseFeedForward
│   ├── positional_encoding.py # PositionalEncoding
│   ├── layers.py              # EncoderLayer, DecoderLayer
│   └── model.py               # Transformer
├── notebooks/
│   └── Transformer_from_scratch.ipynb  # annotated walkthrough, tests, training run
├── train.py
├── tests/
│   └── test_correctness.py    # equivalence vs nn.MultiheadAttention, mask tests
├── requirements.txt
└── README.md
```

---

## Architecture walkthrough

The model is an **encoder–decoder** stack. The encoder reads the full source sequence
and produces a contextual representation of it; the decoder generates the target
sequence one token at a time, attending both to what it has produced so far
(self-attention) and to the encoder output (cross-attention).

Notation used throughout:

| Symbol | Meaning |
| --- | --- |
| `B` | batch size |
| `S` | source sequence length |
| `T` | target sequence length |
| `d_model` | model / embedding dimension (512) |
| `h` | number of attention heads (8) |
| `d_k` | dimension per head = `d_model / h` (64) |
| `d_ff` | hidden width of the feed-forward network (2048) |

---

### 1. Positional Encoding

**File:** `transformer/positional_encoding.py`

Attention is permutation-invariant: shuffle the tokens and the attention scores are
just shuffled with them. The model has no built-in notion of word order, so position
information has to be injected explicitly.

This uses the fixed sinusoidal scheme from the paper. For position `pos` and embedding
dimension index `i`:

```
PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
```

Even dimensions get a sine, odd dimensions get a cosine, and the wavelength grows
geometrically from `2π` to roughly `10000·2π` across the embedding dimension. Low
dimensions oscillate fast (fine-grained position), high dimensions oscillate slowly
(coarse position) — effectively a continuous, multi-resolution binary encoding of
position.

Two implementation details worth noting:

- The `div_term` is computed as `exp(arange(0, d_model, 2) * -log(10000) / d_model)`
  rather than a direct power. This is mathematically identical but numerically stabler,
  since it avoids raising a large base to a small fractional exponent.
- The table is stored with `register_buffer`, not `nn.Parameter`. Buffers move with
  `.to(device)` and are saved in `state_dict`, but receive no gradients — correct, since
  these encodings are fixed rather than learned.

The forward pass simply adds the table to the embeddings, sliced to the actual sequence
length: `x + self.pe[:, :x.size(1)]`.

**Why sinusoidal instead of learned?** Learned positional embeddings perform comparably
but cannot extrapolate past the maximum length seen in training. The sinusoidal form is
defined for any position, and any offset `k` gives `PE(pos+k)` as a fixed linear
transform of `PE(pos)`, which in principle lets the model learn relative positioning.

---

### 2. Multi-Head Attention

**File:** `transformer/attention.py`

The core of the architecture. Attention lets each token build its own representation as
a weighted average over every other token, where the weights are learned from content
rather than fixed by position.

#### Scaled dot-product attention

```
Attention(Q, K, V) = softmax(QKᵀ / √d_k) · V
```

Read it as a soft dictionary lookup. Every token emits a **query** ("what am I looking
for?"), a **key** ("what do I offer?"), and a **value** ("what do I actually
contribute?"). The dot product of a query with every key scores relevance; softmax turns
those scores into a probability distribution; the output is that distribution applied to
the values.

The `√d_k` divisor is not cosmetic. If the components of `Q` and `K` are roughly
independent with unit variance, the dot product over `d_k` dimensions has variance
`d_k`. At `d_k = 64` the raw scores would have a standard deviation of 8, pushing softmax
into a near-one-hot regime where gradients vanish. Dividing by `√d_k` restores unit
variance and keeps the softmax in a trainable range.

#### Why multiple heads

A single attention distribution forces the model to average all relationship types into
one pattern. Instead, `d_model` is split into `h` heads of size `d_k`, each running
attention independently, and the results are concatenated. Different heads empirically
specialise — syntactic dependency, coreference, positional locality — and the split is
free in compute terms: `h × d_k = d_model`, so total FLOPs match single-head attention
at full width.

#### The mechanics

```python
Q = self.split_heads(self.W_q(Q))   # (B, S, d_model) -> (B, h, S, d_k)
```

`split_heads` reshapes `(B, S, d_model)` into `(B, S, h, d_k)` and transposes to
`(B, h, S, d_k)`, so the head axis sits next to the batch axis and `torch.matmul`
broadcasts attention across all `B × h` head instances in one batched operation.

`combine_heads` reverses this. The `.contiguous()` call before `.view()` is required
because `.transpose()` returns a non-contiguous view — the underlying memory strides no
longer match the logical layout, and `view()` refuses to operate on that.

Note that `W_q`, `W_k`, `W_v` are `d_model → d_model`, not `d_model → d_k` per head. One
wide projection followed by a reshape is mathematically equivalent to `h` separate
per-head projections, but runs as a single GEMM instead of `h` small ones.

`W_o` at the end mixes information back across heads — without it, the concatenated head
outputs would remain in disjoint subspaces.

---

### 3. Position-wise Feed-Forward Network

**File:** `transformer/feed_forward.py`

```
FFN(x) = W₂ · ReLU(W₁x + b₁) + b₂
```

Two linear layers with a ReLU between them, expanding `d_model` → `d_ff` (512 → 2048)
and projecting back down.

"Position-wise" means it is applied to each token independently and identically — it
does no mixing across the sequence. This is the natural division of labour in a
transformer block: **attention mixes information across positions, the FFN transforms
information within a position.** The 4× expansion gives the network the width to do
non-linear feature construction on each token's representation.

Despite its simplicity this is where most of the parameters live: roughly
`2 · d_model · d_ff` ≈ 2.1M per layer, against ~1M for the attention block.

---

### 4. Encoder Layer

**File:** `transformer/layers.py`

Each encoder layer is two sub-layers, each wrapped in a residual connection and layer
normalisation:

```python
x = self.norm1(x + self.dropout(self.self_attn(x, x, x, mask)))
x = self.norm2(x + self.dropout(self.feed_forward(x)))
```

Note `self_attn(x, x, x, ...)` — query, key, and value are all the same tensor. That is
what makes it *self*-attention: every position attends over the same sequence it belongs
to.

**Residual connections** give gradients an identity path back through the stack, which
is what makes 6+ layers trainable at all. **Layer normalisation** standardises each
token's feature vector to zero mean and unit variance (with learned scale and shift).
LayerNorm rather than BatchNorm because normalising over the feature axis is independent
of batch composition and sequence length — essential when sequences are variable-length
and padded.

This is the **post-norm** arrangement of the original paper (`norm(x + sublayer(x))`).
Most modern implementations use **pre-norm** (`x + sublayer(norm(x))`), which is more
stable at depth and usually removes the need for a learning-rate warmup. Post-norm is
retained here for fidelity to the paper; see the roadmap.

---

### 5. Decoder Layer

**File:** `transformer/layers.py`

Three sub-layers instead of two:

```python
x = self.norm1(x + self.dropout(self.self_attn(x, x, x, tgt_mask)))
x = self.norm2(x + self.dropout(self.cross_attn(x, enc_output, enc_output, src_mask)))
x = self.norm3(x + self.dropout(self.feed_forward(x)))
```

1. **Masked self-attention** over the target sequence, with a causal mask so position
   `t` cannot see positions `> t`.
2. **Cross-attention**, where the query comes from the decoder (`x`) but keys and values
   come from the encoder output. This is the only channel through which source
   information reaches the decoder — it is where "translation" actually happens.
3. **Feed-forward**, identical in form to the encoder's.

The asymmetry in the cross-attention call — `(x, enc_output, enc_output)` — is the single
most important line to understand in the decoder. The decoder asks the questions; the
encoder supplies the answers.

---

### 6. Masking

**File:** `transformer/model.py` (`generate_mask`)

Two distinct problems, solved by combining two masks:

**Padding mask.** Batched sequences are padded to equal length with token id `0`. Those
positions carry no information and must be excluded from attention, or the model learns
to attend to padding.

**Causal (look-ahead) mask.** During training the decoder is fed the entire target
sequence at once (teacher forcing) for parallelism. Without a mask, predicting token `t`
would trivially involve reading token `t` itself. `torch.triu(..., diagonal=1)` builds
the strictly upper-triangular matrix of "future" positions, which is inverted to produce
the allowed-attention mask.

The two are combined with a logical AND, broadcasting to `(B, 1, T, T)`. In
`scaled_dot_product_attention`, masked entries are set to `-1e9` **before** the softmax,
so they receive effectively zero probability afterwards.

The singleton dimension at axis 1 is the head axis — the same mask broadcasts across all
`h` heads.

---

### 7. The full Transformer

**File:** `transformer/model.py`

Assembly:

1. Token ids → embeddings via `nn.Embedding` (separate tables for source and target).
2. Add positional encodings, then dropout.
3. Encoder: run through `num_layers` `EncoderLayer`s with the source mask.
4. Decoder: run through `num_layers` `DecoderLayer`s, each consuming the final encoder
   output plus both masks.
5. Project to `tgt_vocab_size` with a final linear layer, producing logits.

Note that the final layer emits **raw logits**, not probabilities. `nn.CrossEntropyLoss`
applies log-softmax internally; adding a softmax before it is a common bug that produces
a silently wrong loss.

Every encoder layer consumes the output of the previous one, but every decoder layer
attends to the **same** final encoder output — the encoder stack runs to completion
before the decoder begins.

---

## Shape reference

For `B=64`, `S=T=100`, `d_model=512`, `h=8`, `d_k=64`:

| Stage | Shape |
| --- | --- |
| Input token ids | `(64, 100)` |
| After embedding | `(64, 100, 512)` |
| After positional encoding | `(64, 100, 512)` |
| Q/K/V after `W_*` projection | `(64, 100, 512)` |
| After `split_heads` | `(64, 8, 100, 64)` |
| Attention scores `QKᵀ` | `(64, 8, 100, 100)` |
| Attention output | `(64, 8, 100, 64)` |
| After `combine_heads` | `(64, 100, 512)` |
| FFN hidden | `(64, 100, 2048)` |
| Encoder output | `(64, 100, 512)` |
| Final logits | `(64, 100, 5000)` |

Attention is `O(S²)` in both memory and compute — the `(64, 8, 100, 100)` score tensor is
the reason long-context transformers are expensive.

---

## Configuration

Base configuration from the paper:

| Hyperparameter | Value |
| --- | --- |
| `d_model` | 512 |
| `num_heads` | 8 |
| `num_layers` | 6 (encoder and decoder) |
| `d_ff` | 2048 |
| `max_seq_length` | 100 |
| `dropout` | 0.1 |
| Optimizer | Adam, `β=(0.9, 0.98)`, `ε=1e-9` |
| Learning rate | 1e-4 |

Total parameters: ~44M at `vocab_size=5000`.

---

## Results

### Correctness

| Test | Result |
| --- | --- |
| `MultiHeadAttention` vs `torch.nn.MultiheadAttention` (weights copied) | max abs diff `0.00e+00` |
| Output logit shapes | pass |
| Causal mask (behavioural: future edits don't leak into past outputs) | pass |
| Padding-mask invariance of encoder output | pass |

### Sequence reversal task

Vocabulary of 23 (PAD/BOS/EOS + 20 symbols), variable source lengths 4–10, target is the
reversed source. `d_model=128`, 4 heads, 2 layers, `d_ff=512`, 932K parameters, 3000 steps
at batch 64 — about 4.5 minutes on CPU.

| Step | Train loss | Val loss | Exact match |
| --- | --- | --- | --- |
| 1 | 7.7143 | 8.0912 | 0.0% |
| 500 | 0.9048 | 0.1888 | 74.6% |
| 1000 | 0.6830 | 0.0954 | 93.8% |
| 2000 | 0.6631 | 0.0817 | 98.0% |
| 3000 | 0.6233 | 0.0757 | 99.6% |
| **final** | — | **0.0753** | **99.8%** |

Exact match is measured under **free-running greedy decoding**, not teacher forcing — the
model consumes its own predictions, so a leaky causal mask would collapse here even if the
teacher-forced loss looked fine. Training loss plateaus near 0.62 because label smoothing
imposes a floor by design; the unsmoothed validation loss keeps falling.

### Learned alignment

Decoder cross-attention converges to an exact anti-diagonal with no supervision on the
attention weights — trained only on next-token cross-entropy, the model recovers the
reversal mapping itself:

```
decoder step : [0, 1, 2, 3, 4, 5, 6, 7, 8]
argmax src   : [8, 7, 6, 5, 4, 3, 2, 1, 0]
```

See `notebooks/Transformer_from_scratch.ipynb` for the per-head attention heatmaps.

---

## Known limitations and roadmap

### Applied

- [x] **Pre-norm residual blocks** (Xiong et al., 2020) — more stable at depth than the
      paper's post-norm.
- [x] **Noam learning-rate warmup** — 400 warmup steps, then inverse-sqrt decay.
- [x] **Attention dropout** on the attention probabilities, per the paper.
- [x] **Embedding scaling by `√d_model`** before adding positional encodings.
- [x] **Weight tying** between the decoder embedding and the output projection.
- [x] **Label smoothing** (`ε = 0.1`).
- [x] **Greedy decoding** via `model.generate()`, with per-sequence EOS handling.
- [x] **`-inf` masking** instead of `-1e9`, for fp16 safety.
- [x] **Gradient clipping** at global norm 1.0.

### Bugs deliberately avoided

Each of these appears in widely-copied tutorial implementations, and none raises an
exception:

| Bug | Consequence |
| --- | --- |
| Target padding mask on the query axis (`unsqueeze(3)`) rather than the key axis | Real tokens attend to padding; broadcasts to the right shape, so nothing crashes |
| Causal mask built on CPU without `device=` | Crashes only on GPU |
| Missing `√d_model` embedding scale | Positional signal dominates embeddings at init |
| `model.eval()` inside the training loop | Dropout silently disabled after the first epoch |
| `-1e9` instead of `-inf` for masked scores | Overflows in fp16 |
| Softmax applied before `nn.CrossEntropyLoss` | Silently wrong loss (log-softmax twice) |
| Training on random tensors | Loss converges to `ln(vocab_size)`; nothing is learned |

### Not yet implemented

- [ ] **Beam search** with length normalisation.
- [ ] **KV caching** in `generate()` — the prefix is currently re-encoded each step,
      making generation `O(T²)` decoder passes instead of `O(T)`.
- [ ] **A real translation dataset** (Multi30k de→en) with BLEU.
- [ ] **Rotary position embeddings (RoPE)** as a drop-in alternative.
- [ ] **Grouped-query attention** to cut inference-time KV memory.
- [ ] **Mixed precision** via `torch.autocast`.

---

## References

- Vaswani et al. (2017), [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762)
- Alammar, [*The Illustrated Transformer*](https://jalammar.github.io/illustrated-transformer/)
- Rush, [*The Annotated Transformer*](https://nlp.seas.harvard.edu/annotated-transformer/)
- Xiong et al. (2020), [*On Layer Normalization in the Transformer Architecture*](https://arxiv.org/abs/2002.04745)

---

## License

MIT
