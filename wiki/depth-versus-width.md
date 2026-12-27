# Depth versus width

Given a budget of parameters or compute, should a network be deep or wide? Theory says depth, by an exponential margin. Experiments say that it hardly matters, as long as you avoid the extremes. This page gives both sides. Source: [Lecture 9](13-depth-vs-width-transformer-bottlenecks.md), part 1.

## What theory says

**One hidden layer can already approximate everything.** This is the universal approximation theorem: with enough hidden units and any activation that is not a polynomial, a network can come as close as you like to any continuous function on a compact set (slide 5, ≈2:25). It does not help you choose an architecture, because the number of units can be
exponential in the input dimension (slide 7, ≈6:16).

**Depth is exponentially more economical for some functions.** Telgarsky (2016) constructs a network of depth $2k^3 + 8$ and width 3 that no network of depth at most $k$ can approximate unless its width is at least $2^k$ (slide 10, ≈10:09–11:42). The reason can be put in one sentence: *each unit of width adds one breakpoint, and each extra fold in depth doubles
them* (slide 11, ≈13:15). A sawtooth made by folding the interval $k$ times has $2^{k-1}$ teeth, and a network with few breakpoints must miss a fixed share of them (slide 12, ≈14:03).

![Slide 11 — Proof: depth allows for ‘high frequency’ constructions](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-11.png)

*Lecture 9, slide 11 — the same small block applied one to four times gives 1, 2, 4 and 8 teeth. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

**Even one layer can make the difference.** Functions that depend only on the distance from the origin are easy for three layers and need exponential width with two (slide 14, ≈16:26–17:13).

## What experiments say

| Setting | Finding | Source |
| --- | --- | --- |
| Language models | loss follows the parameter count; ratios of width to depth from about 10 to 300 perform alike; only 0 or 1 layers are clearly worse | Kaplan et al. 2020 (slide 15, ≈18:46–20:18) |
| Image classification | Wide ResNets with 40 layers beat a 1,001-layer ResNet of similar size | Zagoruyko and Komodakis 2016 (slide 16, ≈21:04) |
| Image classification | scaling depth, width and resolution together (81.1% for EfficientNet-B0) beats scaling only one (78.9 to 79.1%) | Tan and Le 2019 (slide 16, ≈21:52) |
| Tasks after pre-training | depth may matter more than perplexity suggests, on noisy plots | Tay et al. 2022 (slide 17, ≈21:52–22:37) |
| Small on-device models | deep and thin is slightly better; sharing embeddings and repeating layers saves parameters | MobileLLM (slide 18, ≈22:37–23:23) |

![Slide 15 — Depth vs width empirically](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-15.jpg)

*Lecture 9, slide 15 — left, a wide flat basin of aspect ratios; right, loss against parameters, nearly one line for models of two layers and more. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

The course's own model family keeps the ratio fixed: every model on the ladder from d4 to d18 has a width of 64 times its depth ([the d8 model](d8-model-organism.md#default-configuration)).

## Why the two disagree

The deep networks in the proofs are extremely fragile. Any noise is doubled at every fold, so the sawtooth is lost unless the parameters are exact to about one part in $2^k$ (slide 26, ≈32:35–33:21). Real networks have far simpler functions, whose complexity grows with the number of neurons and not with depth. [Realized expressivity](realized-expressivity.md) tells that story.
Depth has a second practical cost that this lecture does not repeat: very deep networks are harder to train ([signal propagation](signal-propagation.md)).

**What to do with it.** Scale depth and width together, and spend effort on the total number of parameters. If you want more parameters at the same compute, use a [mixture of experts](mixture-of-experts.md). If widening helps by more than expected, check whether it relieved the [output layer](rank-bottlenecks.md).

## Related pages

[Realized expressivity](realized-expressivity.md) · [Mixture of experts](mixture-of-experts.md) · [Rank bottlenecks](rank-bottlenecks.md) · [Scaling laws](scaling-laws.md) · [Residual connections](residual-connections.md) · [Signal propagation](signal-propagation.md) · [µP and width scaling](mup-and-width-scaling.md)
