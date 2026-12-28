# Information theory and compression

Why is the training loss a cross-entropy, and what does it count? This page explains codes, entropy, cross-entropy and the KL divergence as
[Lecture 11](16-compression-description-length-generalization.md) presents them, and what they say about learning. Slide numbers and times are Lecture 11's; slide N is PDF page N. The lecture's treatment
is meant as intuition and is openly not rigorous (slide 7, ≈3:57).

## Codes

A **code** $f$ turns each symbol $x$ into a string of bits, its *codeword*, of length $\lvert f(x) \rvert$. If symbols come from a distribution $P$, a good code has a small expected length $\mathbb{E}_ {x \sim P}[\thinspace \lvert f(x) \rvert \thinspace ]$.
Codewords are sent one after another with nothing between them, so the receiver must be able to tell where each ends. A **prefix-free** code guarantees this: no codeword is the beginning of another (slides 10–13, ≈5:29–9:28).

For symbols with probabilities 1/2, 1/4, 1/8 and 1/8:

| Symbol | Probability | Fixed-length code | Prefix-free code | Length of the latter |
| --- | --- | --- | --- | --- |
| A | 1/2 | 00 | 0 | 1 |
| B | 1/4 | 01 | 10 | 2 |
| C | 1/8 | 10 | 110 | 3 |
| D | 1/8 | 11 | 111 | 3 |

The first costs 2 bits per symbol. The second costs $\frac{1}{2} \cdot 1 + \frac{1}{4} \cdot 2 + \frac{1}{8} \cdot 3 + \frac{1}{8} \cdot 3 = 1.75$, because likely symbols get short codewords (slides 11–12).

## Codes and distributions are the same thing

A symbol of probability $p$ should get about $-\log p$ bits (slide 14, ≈10:14). Reading the rule backwards, a prefix-free code with lengths $s_i$ is the best code for one particular distribution, $q_i \propto \exp(-s_i)$ (slide 15, ≈10:59; with lengths in bits the base is 2). So a language model, which assigns
probabilities, is also a compressor, and any compressor is implicitly a model. The rest of Lecture 11 depends on this correspondence, including the [universal distribution](kolmogorov-complexity-and-solomonoff-induction.md).

## Entropy, cross-entropy, KL divergence

| Quantity | Formula | Meaning |
| --- | --- | --- |
| Entropy $H(P)$ | $\mathbb{E}_ {x \sim P}[-\log P(x)]$ | bits per symbol with the best possible code; also how random $P$ is |
| Cross-entropy $H(P, Q)$ | $\mathbb{E}_ {x \sim P}[-\log Q(x)]$ | bits per symbol for data from $P$ with the code that suits $Q$ |
| KL divergence $KL(P \thinspace \Vert \thinspace Q)$ | $H(P, Q) - H(P)$ | the bits wasted by using $Q$ |

**Shannon's source coding theorem** bounds the best code from both sides (slides 16–18, ≈10:59–12:31):

$$H(P) \le \mathbb{E}_ {x \sim P}[\thinspace \lvert f(x) \rvert \thinspace ] \le H(P) + 1$$

where the lower bound holds for every code $f$, and the upper bound is reached by some code. The more random a source, the more it costs to communicate (slide 19, ≈12:31).

**What this says about training.** The loss used all through the course is the cross-entropy between the data and the model. Minimizing it minimizes the expected number of bits needed to describe the data. The entropy is a floor that no model gets below, and the distance to it is the KL divergence
(slides 20–23, ≈13:20–15:41). A fall in validation loss is, literally, better compression of unseen text.

**The order of the arguments matters.** $KL(P \thinspace \Vert \thinspace Q)$ with the data first is the *forward* KL, which supervised training minimizes; it makes the model spread over everything the data does. Swapping the two gives the *reverse* KL, which reinforcement learning roughly minimizes and which lets a model collapse onto one mode ([Lecture 12](18-reinforcement-learning-deep-policy-gradients.md), slide 59, ≈57:24–58:09); see [exploration in RL](exploration-in-rl.md).

## The data processing inequality, and why augmentation seems to break it

The **mutual information** $I(Y, X) = H(Y) - H(Y \mid X)$ measures how much knowing $X$ reduces the uncertainty about $Y$. It is zero when they are independent. Processing $X$ with a deterministic function cannot increase it (slide 86, ≈59:57–1:01:30):

$$X' = f(X) \implies I(Y, X') \le I(Y, X)$$

This suggests that once all data has been collected, transforming it is useless. In practice [data augmentation](data-filtering-and-augmentation.md) helps a great deal. The inequality is about information that is *present*, which an ideal learner would extract completely. Lecture 11's conclusion is that trained models are not optimal compressors, so the way the same
data is presented matters (slide 87, ≈1:01:30–1:02:17).

## Related pages

[Lecture 11](16-compression-description-length-generalization.md) · [Kolmogorov complexity and Solomonoff induction](kolmogorov-complexity-and-solomonoff-induction.md), compression without a distribution · [Minimum description length](minimum-description-length.md) ·
[Data filtering and augmentation](data-filtering-and-augmentation.md) · [Pre-training](pretraining.md), where the loss is introduced
