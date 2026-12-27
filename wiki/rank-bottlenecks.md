# Rank bottlenecks: the softmax and attention

A matrix product can never have a higher rank than its narrowest dimension. A transformer has two places where that bites: the output layer and the attention scores. The first is a serious limit in practice, and the second much less so. Source: [Lecture 9](13-depth-vs-width-transformer-bottlenecks.md), part 3.

## Where they are

For the course's d8 model (slide 35, ≈51:50–52:39):

| Product | Rank at most | Has to fill |
| --- | --- | --- |
| Attention scores $QK^\top$, per head | $d_{\text{head}}$ = 64 | $n \times n$, for $n$ tokens of context |
| Logits $HW^\top$ | $d$ = 512 | one column for each of 4,096 vocabulary entries |

Real models have vocabularies of hundreds of thousands, so the second gap is usually wider (≈52:39). The MLP is no bottleneck, because it expands before it contracts.

![Slide 35 — A closer look at the transformer matmuls](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-35.png)

*Lecture 9, slide 35 — the shapes inside d8, with the two low-rank products marked in red. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

## The output: the softmax bottleneck

With hidden states $H$, output embedding $W$ and normalizers $Z$, the matrix of log-probabilities is $HW^\top - \log Z \thinspace \mathbf{1}^\top$, with rank at most $d + 1$ (slide 36, ≈53:25–54:12). If the true distribution needs more, the model cannot represent it, however large its other layers are. Three things make this place special: there is only one such layer, nothing after it can repair the damage, and
$d$ is far smaller than the vocabulary.

**The gradient is cut as well.** On the way back it is projected onto the same $d$-dimensional subspace. Godey and Artzi (2026) report that 95 to 99% of the gradient's norm is lost there in GPT-2, Pythia, Llama-3 and Qwen-3, so the layers below learn from a small part of the signal (slide 37, ≈54:58–55:45).

**The effect of rank**, in 2B-scale models with the head limited to rank $D$ (slide 38, ≈55:45; values read from the charts):

| Rank $D$ | Validation loss, about 10B tokens | Average score, about 11B tokens |
| --- | --- | --- |
| 32 | ≈ 3.51 | ≈ 41.4 |
| 64 | ≈ 3.28 | ≈ 43.9 |
| 128 | ≈ 3.15 | ≈ 44.9 |
| 512 | ≈ 3.02 | ≈ 47.7 |
| 4096 | ≈ 2.99 | ≈ 49.4 |

![Slide 38 — Impacts of changing the head rank](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-38.jpg)

*Lecture 9, slide 38 — loss (left) and benchmark score (right) for output ranks from 32 (dark) to 4,096 (yellow). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

The loss gains fade quickly. Real language has a limited rank of its own: in most places only a few words make sense, and synonyms go together (≈57:22–58:10).

**A trap when comparing widths.** Widening a model also widens its output layer. An improvement may come from there and not from the added computation, and widening everything is an expensive way to get it (≈56:32).

## Attention: low rank, small harm

A head of size $d_{\text{head}}$ produces scores of rank at most $d_{\text{head}}$. Bhojanapalli et al. (2020) found that when the head size is held at 128 and heads are added, BERT-large's SQuAD score rises from 89.6 to 90.95, while the usual rule, more but smaller heads, lowers it from 90.89 to 90.45. The fixed-size models also grow from 168M to 319M parameters, but the last one
is still smaller than the standard 336M (slide 40, ≈59:44–1:00:30).

The idea has not had much influence on production models (≈1:00:30). The reason seems to be that pointing at one or two positions among 128 takes a head of only 16 to 32 dimensions. Only random, diffuse patterns need a head about as large as the number of keys (slide 41, ≈1:01:15–1:02:01).

![Slide 41 — Understanding the low rank attention bottleneck](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-41.png)

*Lecture 9, slide 41 — how well a head of a given size can match three target patterns; only the diffuse one (green) needs a large head. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

## The method

First list the low-rank products, then ask what each one costs the task at hand (≈1:02:47). The same upper bound can be a hard limit in one place and harmless in another.

## Related pages

[Attention and attention sinks](attention-and-attention-sinks.md) · [Memory capacity of sequence models](sequence-memory-capacity.md), a related limit on recurrent states · [Depth versus width](depth-versus-width.md) · [µP and width scaling](mup-and-width-scaling.md) · [The d8 model](d8-model-organism.md)
