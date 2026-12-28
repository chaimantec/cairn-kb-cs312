# Hyper-connections and attention residuals

[Residual connections](residual-connections.md) work best when nothing is placed on the main path. These two recent designs break that rule and still improve on them, which is why Lecture 7 presents them as the exceptions to its own theory. Source: [Lecture 7](10-signal-propagation-residual-connections.md) unless Lecture 8 is named.

## Hyper-connections: several streams

A hyper-connected network carries several residual streams, $h_1, h_2, \dots$. Learned weights $\alpha$ decide how the streams mix with each other and which mixture each layer reads, and weights $\beta$ decide how much each layer writes to each stream (slide 50, ≈1:12:54). The weights can be plain learned numbers or gates computed from the data.
The network is more expressive, but this is gating on the main path, which He et al. had found to be dangerous.

![Slide 50 — Core idea: have 'more' residual streams](../raw/images/10-signal-propagation-residual-connections/slide-50.jpg)

*Slide 50 — an ordinary residual connection (a) and hyper-connections with two streams (b); α mixes and reads, β writes. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

**So the start is chosen with care** (slide 51, ≈1:13:42):

- the mixing between streams starts as the identity, so each stream passes straight through;
- each layer reads from one stream only, which breaks the symmetry between them;
- each layer writes equally to all streams.

At initialization this is the same as an ordinary pre-norm residual network. During training the matrices are kept close to that start (≈1:14:27).

**Results.** With four streams, an OLMoE mixture-of-experts model ends 0.027 lower in training loss, and reaches the baseline's final loss with 1.8 times fewer tokens. On OLMo-1B, one stream is slightly worse than the baseline, two are better, and four and eight are best and about equal (slide 52, ≈1:15:13).

![Slide 52 — Hyper connections in action](../raw/images/10-signal-propagation-residual-connections/slide-52.jpg)

*Slide 52 — top, a mixture-of-experts model with (blue) and without (red) hyper-connections; bottom, training loss for one to eight streams. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

## mHC: keeping the mixing safe

At DeepSeek's scale the mixing matrices moved away from the identity. For most single layers the gain, meaning how much a matrix amplifies a signal, stays near 1, but over many layers the gains multiply, and the backward gain passes 1,000 (slide 53, ≈1:15:13–1:15:58).

![Slide 53 — But, hyperconnections can be unstable](../raw/images/10-signal-propagation-residual-connections/slide-53.jpg)

*Slide 53 — gain per layer (a) and multiplied over layers (b), on log scales; the gradient gain (blue) in (b) reaches thousands. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

**Manifold-constrained hyper-connections (mHC)** allow only *doubly stochastic* mixing matrices: non-negative entries, with every row and every column summing to 1. Such a matrix always has an eigenvalue equal to 1, and none is larger in size. So the signal cannot blow up, and at least one direction always gets through, although others may fade over many layers
(slide 54, ≈1:15:58). An orthogonal matrix would preserve every direction; the slide mentions a paper that tries this, but mHC does not. The gains now stay between 1 and about 1.7 (slide 55).

![Slide 55 — Manifold hyperconnections propagate signal](../raw/images/10-signal-propagation-residual-connections/slide-55.jpg)

*Slide 55 — the same measurement with the constraint: the forward gain (grey) is flat at 1 and the backward gain (blue) stays below 1.7. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

The loss is about 0.015 to 0.03 lower than the baseline's, or 1 to 1.5%, over the training budgets shown, and DeepSeek-V4 uses mHC (slide 56, ≈1:16:46). A student asked whether these networks flip coins between paths, as in the ensemble view of a ResNet. They do not: they take weighted averages of the streams (≈1:16:46–1:17:35).

## Attention residuals: choosing among all earlier layers

A standard residual stream is the plain sum of everything earlier layers wrote. **Attention residuals** let each layer take its own weighted average of all earlier outputs (slide 57):

$$h_l = \alpha_{0 \to l} \cdot h_1 + \sum_{i=1}^{l-1} \alpha_{i \to l} \cdot f_i(h_i), \qquad \alpha_{i \to l} = \frac{\phi(q_l, k_i)}{\sum_{j=0}^{l-1} \phi(q_l, k_j)}$$

Here $f_i(h_i)$ is the output of layer $i$, $\alpha_{i \to l}$ is the weight that layer $l$ gives it, $q_l$ is a learned query vector for layer $l$, and the key $k_i$ (also used as the value) is that output itself, or $h_1$ for $i = 0$. It is attention along depth instead of along the sequence. The function $\phi$ turns a query and
a key into a score; slide 58 speaks of a softmax. To save work, the block version (slide 57, panel c) attends over groups of layers.

![Slide 57 — Last quick trick: attention residuals](../raw/images/10-signal-propagation-residual-connections/slide-57.jpg)

*Slide 57 — standard residuals (a), attention over every earlier output (b), and the cheaper block version (c). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

**This is far from the identity.** The suggested start is a uniform average over all previous layers, and a softmax could also concentrate on a few layers and leave others dead. In practice it "seems to works well" (slide 58). In a 16-layer model the validation loss is 1.737, against 1.766 for the pre-norm baseline and 1.747 for mHC; the block
version with block size 4 gets 1.746. The size of the layers' outputs also stops growing with depth, and the gradient is no longer concentrated in the first blocks.

![Slide 58 — Details with attention residuals](../raw/images/10-signal-propagation-residual-connections/slide-58.jpg)

*Slide 58 — output size (b) and gradient size (c) by block, for the baseline (blue) and attention residuals (red); right, the ablation table and the effect of block size. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

**What Hashimoto adds in [Lecture 8](11-time-mixing-lstms-attention-ssms.md)** (≈0:52–3:54), where he returns to the topic with the same two figures:

- **The gain** is richer information flow. A layer can read straight from any earlier one, and is no longer limited to one shared stream (Lecture 8, ≈1:37).
- **The risk** is the one that Lecture 7 found for every gate on the main path. If no layer reads from a module, that module gets no gradient and stays dead (Lecture 8, ≈1:37).
- **The block version exists to save memory** during backpropagation, because fewer outputs have to be kept (Lecture 8, ≈2:23–3:08).
- **It is in production:** he says that the large Kimi models use it (Lecture 8, ≈3:54).

**Measured in the [Quiz 4 review](12-architecture-stability-depth-time-quiz.md#q5-residual-designs-across-depth)**, on the assignment's eight-block model with one
router per sublayer (block size 1) at learning rate .006. The final read, just before the output head, spreads its weight over all 17
sources but leans towards the later ones: 23.3% on the last attention output, 11.7% on the last MLP output and 7.6% on the embedding
(Quiz 4 review, slide 29). Every later read does much the same, while the first MLP reads 94.4% from the embedding (slide 30). The slide's
intuition is that "later layers already contain earlier layers" (slide 30), and Suhas Kotha adds that it is "not like exactly well
established why this happened" (≈21:03). Asked what happens without a uniform start, he does not know (≈23:23); asked about a sink across
depth, he thinks one could be added, or a QK-norm on the router's queries and keys (≈21:49).

![Slide 30 — Problem 5: Residual design](../raw/images/12-architecture-stability-depth-time-quiz/slide-30.jpg)

*Quiz 4 review, slide 30 — the learned routing of every read over all earlier outputs; the Final row, outlined in red, leans towards the last few sources. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

**When data is repeated they still help.** In the [Quiz 6 review](17-dropout-learning-rate-schedules-ema-quiz.md), attention residuals lower the loss of the course's model on 30M repeated DNA tokens from 1.2618 to 1.2602, in all three seeds (slide 7 of that review). They hardly add parameters or compute, and such changes "generally transfer" from the compute-limited to the data-limited setting (slide 8 of that review).

## What they have in common

Neither design ignores [signal propagation](signal-propagation.md). Hyper-connections start at the identity and are kept near it, and mHC builds the stability into the matrices. Attention residuals are the harder case for the theory. They are the lecture's reason for calling closeness to the identity a rule of thumb and not a law
(slide 59, ≈1:18:22).

## Related pages

[Mixture of experts](mixture-of-experts.md) · [Residual connections](residual-connections.md) · [Signal propagation](signal-propagation.md) · [Norm placement](normalization-placement.md) · [Attention and attention sinks](attention-and-attention-sinks.md)
