# Linear attention and state space models

Attention costs $n^2$ for a sequence of length $n$. These models bring the cost down to $n$ by keeping a fixed-size matrix as memory, updated once per token. They are the modern heirs of the [LSTM](recurrent-networks.md), and most new language models mix them with attention. Source: [Lecture 8](11-time-mixing-lstms-attention-ssms.md).

## Moving the parentheses

Let $Q$, $K$ and $V$ hold the queries, keys and values of all $n$ positions, with sizes $d_k$, $d_k$ and $d_v$. Attention computes $\rho(QK^\top)V$ with $\rho$ the softmax. Leave out $\rho$, and matrix multiplication may be regrouped (slide 36, ≈53:32–54:18):

$$(QK^\top)V = Q(K^\top V)$$

The left side costs $n^2 d_k + n^2 d_v$, the right side $2 n d_v d_k$. And $K^\top V$ can be built up one token at a time (slide 37, ≈55:04):

$$S_t = S_{t-1} + k_t v_t^\top, \qquad y_t = q_t^\top S_t$$

So **linear attention is an RNN with a matrix for a state**. The parallel form is used for training and the step-by-step form for generating text (≈55:04–55:51). A tanh RNN or an LSTM cannot do this, because its gates depend on its own previous output (≈24:42).

## The family

Each model changes what happens to the old state $S_{t-1}$ when a new pair arrives. The gates $\gamma_t$ and $\beta_t$ are computed from the input only.

| Model | Update | What happens to old content |
| --- | --- | --- |
| Linear attention | $S_t = S_{t-1} + k_t v_t^\top$ | kept, everything piles up |
| RetNet | $S_t = \gamma S_{t-1} + k_t v_t^\top$ | fades at a fixed rate |
| Mamba-2 | $S_t = \gamma_t S_{t-1} + k_t v_t^\top$ | fades at a rate set by the input |
| DeltaNet | $S_t = (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top$ | erased only along the new key |
| Gated DeltaNet | $S_t = \gamma_t (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top$ | both |

(Slides 37 to 41, ≈56:38–1:00:33. Mamba-2 also adds $v_t^\top D$ to the output, a direct path from the current value. Slides 40, 41 and 55 print the state transposed and write $\alpha_t$ for $\gamma_t$; the DeltaNet row is put into this page's notation.)

![Slide 40 — What happens with mixing in a recurrent model?](../raw/images/11-time-mixing-lstms-attention-ssms/slide-40.png)

*Lecture 8, slide 40 — the state after one write: blue is old content, orange new, brown both on top of each other. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

**What the delta rule does.** $I - \beta_t k_t k_t^\top$ takes out whatever was stored under the new key before the new value goes in, so a value is replaced and not added to. It is the GRU's principle of erasing whatever you overwrite, for one key at a time (≈58:11–59:47). And with $\beta_t = 0$ the token is not written at all.

## What each is good at

- **Mamba-2** must fade everything in order to make room, so it loses items in long contexts: passkey retrieval drops from 99.2 at 1K tokens to 30.4 at 8K.
- **DeltaNet** keeps 98.8 there, but it has to write at every step, and in long, noisy essays its retrieval drops to 45.6 at 2K.
- **Gated DeltaNet** holds 91.8 and 99.8 on those two tests. It still fails at 8K in essays (29.6).

(Slide 41, ≈1:04:27–1:05:12; the full table is on the [lecture page](11-time-mixing-lstms-attention-ssms.md#mixing-compared).) Compared with attention, all of them can do nothing at no cost, and none can look up arbitrary old tokens (slide 42). How much they can hold is the subject of [memory capacity](sequence-memory-capacity.md).

## Hybrids

"Basically everybody" combines the two (≈1:18:19). Qwen3-Next uses three Gated DeltaNet layers for each gated-attention layer, and at 128K tokens of context it generates text about 11 times as fast as Qwen3-32B (slide 54, ≈1:17:34). In a study of hybrids, recall stays near the transformer's for some models at ratios of 3 to 1 and 6 to 1, and tends to fall as attention
gets rarer (slide 55). Hashimoto notes that a hybrid can sometimes even beat pure attention, which he finds surprising (≈1:17:34). There are few controlled comparisons.

![Slide 54 — Sequence mixing in practice – Qwen Next](../raw/images/11-time-mixing-lstms-attention-ssms/slide-54.jpg)

*Lecture 8, slide 54 — left, the Qwen3-Next layer pattern; right, its generation speed (purple) against context length. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

## Related pages

[What sequence models can compute](what-sequence-models-can-compute.md) · [Attention and attention sinks](attention-and-attention-sinks.md) · [Recurrent networks](recurrent-networks.md) · [Memory capacity of sequence models](sequence-memory-capacity.md) · [Signal propagation](signal-propagation.md)
