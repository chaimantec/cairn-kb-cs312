# Rank bottlenecks: the softmax and attention

A matrix product can never have a higher rank than its narrowest dimension. A transformer has two places where that bites: the output layer and the attention scores. The first is a serious limit in practice, and the second much less so. Source: [Lecture 9](13-depth-vs-width-transformer-bottlenecks.md), part 3. The measurements of remedies on the course's own model come from the [Quiz 5 review](14-depth-width-looped-transformers-moe-quiz.md), and their citations name it.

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

## Remedies, measured on the course's model

The [Quiz 5 review](14-depth-width-looped-transformers-moe-quiz.md#q3-the-rank-bottleneck-of-the-vocabulary-head) tested three remedies
from Assignment 5: **Sigsoftmax**, which puts a sigmoid into the softmax of the output layer; **MoS-4**, a mixture of four softmaxes;
and **CPLM**, the copy-paste language model, whose copy branch is not limited by the rank (Quiz 5 review, ≈5:26; quiz paper, page 5).
On the course's default model, at output ranks from 32 to 512 (Quiz 5 review, slide 13):

- Sigsoftmax does nothing: "adding a nonlinearity doesn't remove the actual softmax bottleneck from the model" (Quiz 5 review, slide 14).
- MoS-4 helps most at low rank and stops helping where there is no bottleneck: it "can be thought of as an effective rank multiplier"
  (Quiz 5 review, slide 15). Its four softmaxes buy about twice the rank, not four times: at each rank its loss matches plain Softmax at
  about double the rank (Quiz 5 review, slide 20).
- CPLM helps at every rank, so its benefit goes beyond the bottleneck (Quiz 5 review, slide 16).

![Slide 20](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-20.jpg)

*Quiz 5 review, slide 20 — the assignment's chart of loss against output rank, with arrows from each MoS point to the Softmax curve at the same loss: each lands near twice the rank. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

The quiz repeated this on a one-layer model of width 1,280 (Quiz 5 review, slide 12). With a rank-64 bottleneck, MoS-4 improved the loss from
3.6619 to 3.5514, close to plain Softmax at rank 128 (3.5658), and CPLM to 3.3988; at full rank, MoS-4 gave nothing (3.4428 against 3.4325)
and CPLM still gained 0.19 (3.2415). Sigsoftmax was within 0.006 of Softmax at both ranks (Quiz 5 review, slides 12 and 19, and the
quiz's answer key). The review's advice is to use such results diagnostically: a method that helps only when the rank is small is curing
the bottleneck, and one that helps everywhere is doing something else as well (Quiz 5 review, slide 17).

## The method

First list the low-rank products, then ask what each one costs the task at hand (≈1:02:47). The same upper bound can be a hard limit in one place and harmless in another.

## Related pages

[Quiz 5 review](14-depth-width-looped-transformers-moe-quiz.md) · [Attention and attention sinks](attention-and-attention-sinks.md) · [Memory capacity of sequence models](sequence-memory-capacity.md), a related limit on recurrent states · [Depth versus width](depth-versus-width.md) · [µP and width scaling](mup-and-width-scaling.md) · [The d8 model](d8-model-organism.md)
