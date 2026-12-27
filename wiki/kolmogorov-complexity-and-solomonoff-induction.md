# Kolmogorov complexity and Solomonoff induction

What does it mean for data, or for an explanation of data, to be *simple*? Kolmogorov complexity gives an answer that does not depend on any probability model, and Solomonoff induction turns it into an ideal, uncomputable learner. Source: [Lecture 11](16-compression-description-length-generalization.md), slides 24–46, ≈16:28–30:29; slide N is
PDF page N. The lecture leaves out technicalities such as semimeasures and constants (slide 7), and so does this page.

## Kolmogorov complexity

Let $U$ be a universal Turing machine: it takes a program $h$, a string of bits, and produces an output $x$, and it can simulate any other machine. No valid program is the beginning of another (slide 26, ≈17:15). The complexity of a string is the length of its shortest program (slide 27, ≈18:03):

$$K(x) = \min_h \lbrace \lvert h \rvert : U(h) = x \rbrace$$

- 000000… and 010101… are simple: a short loop prints them.
- A randomly generated string is, with high probability, complex: the only program is one that contains the string (slide 28, ≈18:50).

Changing the machine changes $K$ by at most a constant, the length of a simulator (slide 29, ≈18:50–19:37). For a distribution $P$, $K(P)$ is the length of the shortest program that returns $P(x)$ when given $x$ (slide 30, ≈19:37).

## The algorithmic coding theorem

Send every sample as its shortest program. Without using any knowledge of the source $P$, this is almost as good as the best code designed for it (slide 31, ≈20:22–21:52):

$$H(P) \le \mathbb{E}_ {x \sim P}[K(x)] \le H(P) + K(P) + O(1)$$

where $H(P)$ is the [entropy](information-theory-and-compression.md#entropy-cross-entropy-kl-divergence). The proof of the upper bound builds one program for $x$: describe $P$ in $K(P)$ bits, add a fixed code builder in $O(1)$ bits, and encode $x$ under $P$ in $-\log P(x)$ bits (slide 34, ≈22:38–23:25).

![Lecture 11, slide 34 — Algorithmic Coding Theorem](../raw/images/16-compression-description-length-generalization/slide-34.png)

*Lecture 11, slide 34 — a program for x in three parts; its total length bounds K(x). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

As every code implies a distribution, this one implies the **universal distribution**, proportional to $2^{-K(x)}$. Up to constants it is a mixture of all computable distributions $P_i$, weighted towards simple ones (slides 35–36, ≈23:25–24:59):

$$2^{-K(x)} \approx \sum_i 2^{-K(P_i)} \thinspace P_i(x)$$

## Solomonoff induction

To predict the next bit after a sequence $S$, use Bayes' rule with that simplicity prior (slides 40–43, ≈25:45–27:16):

$$P(P_i \mid S) = \frac{P_i(S) \thinspace 2^{-K(P_i)}}{\sum_j P_j(S) \thinspace 2^{-K(P_j)}}, \qquad P(0 \mid S) = \sum_i P_i(0 \mid S) \thinspace P(P_i \mid S)$$

It unites two principles. Occam's razor supplies the prior, which favours short programs; Bayes' rule supplies the evidence, which favours programs that predicted $S$. The idea is Ray Solomonoff's, from 1964 (slide 42).

**How well it learns.** The true $P$ is one term of the mixture, so the cross-entropy is at most $K(P) + H(P)$ (slide 44, ≈28:04). The part above the entropy, at most $K(P)$ bits, does not grow with the number of predictions $n$, so the excess error per prediction falls as $K(P)/n$ (slide 45, ≈28:52).
The slides label the bounded quantity a KL divergence, but it is a cross-entropy, as Kotha remarks at ≈28:04.

**Compared with real training.** The language models of [Lecture 10](15-regularization-fine-tuning-limited-data.md#does-it-hold-at-more-data) improve only as about $D^{-0.23}$ in the number of tokens $D$, towards a floor. In Kotha's words, halving the error takes about 16 times more samples (≈28:52). At a rate of $1/n$, twice as many would do.

## What it is good for

Solomonoff induction cannot be computed (slide 46, ≈29:41). Its value is as a target and a source of ideas. It says that very fast learning from little data is possible in principle, that the ingredient needed is a preference for simple explanations, and that programs should be judged by their length and not by how long they run. The practical descendant is
[minimum description length](minimum-description-length.md), and the last point leads to the lecture's advice on architectures.

One can also restrict programs to a time limit and get similar guarantees, but only relative to functions computable within a limit (a student's question, ≈42:48–43:34).

The same Bayesian picture, inference over hypotheses weighted by a prior, was used in Lecture 10 to explain in-context learning and [fine-tuning](fine-tuning.md).

## Related pages

[Lecture 11](16-compression-description-length-generalization.md) · [Information theory and compression](information-theory-and-compression.md) · [Minimum description length](minimum-description-length.md) · [Scaling laws](scaling-laws.md) · [What sequence models can compute](what-sequence-models-can-compute.md)
