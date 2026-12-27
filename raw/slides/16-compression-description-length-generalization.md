---
title: "Lecture 11 — Compression, Description Length & Generalization (slide deck)"
lecture: 11
catalog_position: 16
slides: 104
source_pdf: https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf
numbering: "slide N = PDF page N (1-104); every page prints its number except 68, 79 and 80"
figure_audit: "Transcribed by Claude Sonnet 5.6 from 1400px page renders and zoomed crops. Claude Opus 5.6 compared 78 pages, including every chart and table, with the renders on contact sheets. A Claude Sonnet 5.6 audit compared slides 45, 51, 57, 60, 63, 64, 76, 77, 79, 83, 84, 88, 92 and 93 with 600 dpi crops: eleven were clean, and slides 60 (a logarithmic axis read as linear), 64 and 93 were corrected. Values not printed on a chart are read by eye and approximate."
provenance: "Claude Opus 5.6 downloaded and rendered the deck, started two Claude Sonnet 5.6 agents, which transcribed the slides, checked their work and wrote this header and the link table."
images: "30 slides are rendered and shown under their headings (10, 26, 34, 53, 55, 57, 58, 60, 62-65, 69-73, 75-77, 84, 88-90, 92, 93, 95, 98, 99 and 101). Not rendered: title, section and text-only slides; slides whose equations or tables are transcribed (11-18, 20-22, 27, 29, 31-33, 35, 36, 41-44, 46-48, 68, 79, 86, 96); slides 9, 52, 97, 100 and 102, build steps of 10, 53, 98 and 101; slide 85, a row of three boxes; slides 6 and 87, whose figures are photographs of a person; and charts and figures already shown for other recordings: 45 and 51 (Lecture 10, slides 72, 24 and 83), 56 and 59 (Quiz 5 review, slides 39 and 40), 67 (Lecture 6, slide 60), 78 (Lecture 6, slide 11) and 83 (Lecture 1, slide 47)."
---

# Lecture 11 — Compression, Description Length & Generalization: slide-by-slide

Text and figures of the Stanford CS312 "Deep Learning Alchemy" (Fall 2026) Lecture 11 deck, "Generalization Lecture 2 — Compression", presented by Suhas Kotha, transcribed from page images of the deck. Cite these as "slide N", which is PDF page N. Diagrams, photographs, screenshots and plots are described in prose since the KB is read as text. Printed typos are kept as printed. Values read by eye from charts are approximate (≈); printed numbers are exact.

Companion pages: [wiki page for this lecture](../../wiki/16-compression-description-length-generalization.md) · [transcript](../transcripts/16-compression-description-length-generalization.md)

## Contents

| Slides | Section |
| ------ | ------- |
| 1–7 | Title; last week and this week; outline; compression concepts |
| 8–23 | 1. Information theory: codes, Shannon's source coding theorem, entropy and cross-entropy |
| 24–36 | 2. Complexity theory: Kolmogorov complexity, the algorithmic coding theorem, the universal distribution |
| 37–48 | 3. Induction: Occam's razor, Bayes' rule, Solomonoff induction, minimum description length, weight decay |
| 49–54 | Architecture: description length against runtime |
| 55–61 | Looping and mixture of experts |
| 62–65 | The sequence dimension: tokenization, pause tokens, chain of thought |
| 66–73 | Optimization: sharpness and its description-length argument |
| 74–80 | Reducing sharpness: batch size, learning rate, sharpness-aware minimization |
| 81–86 | Data: filtering, compressing everything, the data processing inequality |
| 87–93 | Augmentation, mixup, invariant architectures |
| 94–102 | Contrastive learning and spectral clustering |
| 103–104 | Summaries |

## Links printed in the deck

The citations on the slides are links.

| Slide | Citation as printed | Link |
| --- | --- | --- |
| 42 | Solomonoff 1964 | <https://www.sciencedirect.com/science/article/pii/S0019995864902232> |
| 48 | Van Camp and Hinton, 1993 | <https://www.cs.toronto.edu/~hinton/absps/colt93.pdf> |
| 57 | Chen et al, 2026 | <https://arxiv.org/abs/2609.19107> |
| 60 | Jha et al, 2026 | <https://arxiv.org/abs/2609.11917> |
| 63 | Chai, 2026 | <https://wenhaochai.com/blogs/vocab-multi-epoch.html> |
| 63 | Tao et al, 2024 | <https://arxiv.org/abs/2407.13623> |
| 64 | Goyal et al, 2024 | <https://arxiv.org/abs/2310.02226> |
| 65 | Zelikman et al, 2024 | <https://arxiv.org/abs/2403.09629> |
| 67 | Keskar et al, 2016 | <https://arxiv.org/abs/1609.04836> |
| 68 | Jiang et al, 2019 | <https://arxiv.org/abs/1912.02178> |
| 69 | Hochreiter and Schmidhuber, 1997 | <https://www.bioinf.jku.at/publications/older/3304.pdf> |
| 76 | LeCun et al, 1998 | <http://yann.lecun.com/exdb/publis/pdf/lecun-98b.pdf> |
| 76 | Keskar et al, 2016 | <https://arxiv.org/abs/1609.04836> |
| 77 | Marek et al, 2025 | <https://arxiv.org/abs/2507.07101> |
| 79 | Wen et al, 2022 | <https://arxiv.org/abs/2211.05729> |
| 80 | Dinh et al, 2017 | <https://arxiv.org/abs/1703.04933> |
| 80 | Andriuschchenko et al, 2023 | <https://arxiv.org/abs/2302.07011> |
| 84 | Goyal et al, 2025 | <https://arxiv.org/abs/2404.07177> |
| 84 | Mohri et al, 2026 | <https://arxiv.org/abs/2605.19407> |
| 89 | Zhang et al, 2018 | <https://arxiv.org/abs/1710.09412> |
| 90 | Cubuk et al, 2018 | <https://arxiv.org/abs/1805.09501> |
| 92 | Ngo et al, 2025 | <https://arxiv.org/abs/2510.09768> |
| 93 | Tai et al, 2019 | <https://arxiv.org/abs/1901.11399> |
| 94 | HaoChen et al, 2022 | <https://arxiv.org/abs/2106.04156> |
| 96 | Chen et al, 2020 | <https://arxiv.org/abs/2002.05709> |
| 101 | HaoChen et al, 2022 | <https://arxiv.org/abs/2106.04156> |

**Notes.** Slide 77 also cites "Min, 2026" without a link. Slides 94 and 101 link to the same paper.

## Slide 1 — Generalization Lecture 2

Title page:

Generalization Lecture 2
Compression

## Slide 2 — Last week

**Last week**

From many experiments over history, we have developed a few principles for how we can extract value from limited data

1. <u>**Regularization (statistics)**</u>
2. Sharpness (optimization)
3. Description length (architecture)
4. <u>**Conditioning on less related data (fine-tuning, in-context learning)**</u>
5. Procuring more data (augmentation, filtering)

## Slide 3 — This week

**This week**

From many experiments over history, we have developed a few principles for how we can extract value from limited data

1. Regularization (statistics)
2. <u>**Sharpness (optimization)**</u>
3. <u>**Description length (architecture)**</u>
4. Conditioning on less related data (fine-tuning, in-context learning)
5. <u>**Procuring more data (augmentation, filtering)**</u>

## Slide 4 — Outline

**Outline**

- Algorithmic Information Theory
- Application 1: Description length in architecture
- Application 2: Sharpness in optimization
- Application 3: Exploiting inefficiencies via data (filtering, augmentation)

## Slide 5 — Compression concepts

Section title page: Compression concepts

## Slide 6 — Compression (the talk)

**Compression**

Information theory and Kolmogorov complexity serve as a strong source of inspiration for how to design methods that generalize (watch this talk for more)

**Figure:** a screenshot of a YouTube video. The video frame shows a speaker in a grey T-shirt with a bird print standing at a wooden lectern with a laptop, beside a projected slide that reads:

> Significance of result
>
> - Good old fashioned Kolmogorov compression (no need to do anything special to "condition" on a dataset) makes "the best use possible" of unlabelled data in its midst
> - That is "the solution" to unsupervised learning

Below the frame: the video title "An Observation on Generalization", the channel "Simons Institute for the Theory of Computing" with "77.7K subscribers", a "Subscribe" button, a like count of 4.5K, and dislike, share and more buttons.

## Slide 7 — Compression (crash course topics)

**Compression**

The math powering these intuitions is actually quite simple. We will go over a crash course in the following topics

1. Information theory
2. Complexity theory
3. What predictors should we use?
   - Solomonoff Induction
   - Minimum Description Length principle

Warning: Our treatment will not be rigorous (ignore semimeasures, constants, etc)

## Slide 8 — 1. Information Theory

Section title page: 1. Information Theory

## Slide 9 — Information Theory Primer (Shannon's motivation)

**Information Theory Primer**

Information theory was developed by Claude Shannon in 1948 when he was working at Bell Labs

Original motivation: How many bits does it take to communicate symbols across as a channel?

**Figure:** a diagram. A purple box "A" on the left, labelled above with “Hey, how are you?”, sends along a white arrow, labelled 011100110000111, to a purple box "B" on the right, labelled above with “Hey, how are you?”.

**Printed slip:** "across as a channel" (for "across a channel").

## Slide 10 — Information Theory Primer (four-symbol example)

![Slide 10 — Information Theory Primer (four-symbol example)](../images/16-compression-description-length-generalization/slide-10.png)

**Information Theory Primer**

Simple example: Suppose we have distribution P with four symbols (apple, banana, cherry, durian) each with probability 1/2, 1/4, 1/8, 1/8.

What code f can we develop to communicate these symbols with lowest expected length $\mathbb{E}_ {x \sim P}[\thinspace \lvert f(x) \rvert \thinspace ]$?

**Figure:** the same diagram as slide 9 with new labels: box "A" is labelled “ABACD”, box "B" is labelled “???”, and the arrow still carries 011100110000111.

## Slide 11 — Information Theory Primer (fixed-length code)

**Information Theory Primer**

One possible code: assign length 2 string to each symbol. This gets expected code length 2. Can you come up with a shorter code?

| Symbol | Probability | Codeword | Length |
| --- | --- | --- | --- |
| A | 1/2 | 00 | 2 |
| B | 1/4 | 01 | 2 |
| C | 1/8 | 10 | 2 |
| D | 1/8 | 11 | 2 |

## Slide 12 — Information Theory Primer (variable-length code)

**Information Theory Primer**

A different code which gives shorter codewords to higher likelihood symbols gets 1.75 bits per symbol instead.

| Symbol | Probability | Codeword | Length |
| --- | --- | --- | --- |
| A | 1/2 | 0 | 1 |
| B | 1/4 | 10 | 2 |
| C | 1/8 | 110 | 3 |
| D | 1/8 | 111 | 3 |

## Slide 13 — Information Theory Primer (prefix-free)

**Information Theory Primer**

A different code which gives shorter codewords to higher likelihood symbols gets 1.75 bits per symbol instead. Safe to communicate because it is **prefix-free**

| Symbol | Probability | Codeword | Length |
| --- | --- | --- | --- |
| A | 1/2 | 0 | 1 |
| B | 1/4 | 10 | 2 |
| C | 1/8 | 110 | 3 |
| D | 1/8 | 111 | 3 |

## Slide 14 — Information Theory Primer (general strategy)

**Information Theory Primer**

General strategy: Given symbols with arbitrary probabilities, assign lengths proportional to negative log likelihood of symbol

| Symbol | Probability | Length |
| --- | --- | --- |
| A | $p_1$ | $- \log \lceil p_1 \rceil$ |
| B | $p_2$ | $- \log \lceil p_2 \rceil$ |
| C | $p_3$ | $- \log \lceil p_3 \rceil$ |
| D | $p_4$ | $- \log \lceil p_4 \rceil$ |

**Printed slip:** the Length column puts the ceiling around the probability, $- \log \lceil p_i \rceil$, where the ceiling of the code length, $\lceil - \log p_i \rceil$, is evidently meant.

## Slide 15 — Information Theory Primer (codes imply distributions)

**Information Theory Primer**

Inverse: When one specifies a prefix-free code, it implicitly maps back to a distribution

| Symbol | Probability | Length |
| --- | --- | --- |
| A | $\propto \exp(- s_1)$ | $s_1$ |
| B | $\propto \exp(- s_2)$ | $s_2$ |
| C | $\propto \exp(- s_3)$ | $s_3$ |
| D | $\propto \exp(- s_4)$ | $s_4$ |

## Slide 16 — Shannon source coding theorem

**Shannon source coding theorem**

Shannon source coding theorem: Given a distribution with probabilities $p_i$, the optimal compressor for f has expected code length at least $\mathbb{E}_ {x \sim P}[- \log P(x)]$. Furthermore, there exists f that achieves this compression up to 1 bit.

$$\mathbb{E}_ {x \sim P}[- \log P(x)] \thinspace \le \thinspace \mathbb{E}_ {x \sim P}[\thinspace \lvert f(x) \rvert \thinspace ] \thinspace \le \thinspace \mathbb{E}_ {x \sim P}[- \log P(x)] + 1$$

## Slide 17 — Shannon source coding theorem (entropy labelled)

**Shannon source coding theorem**

Shannon source coding theorem: Given a distribution with probabilities $p_i$, the optimal compressor for f has expected code length at least $\mathbb{E}_ {x \sim P}[- \log P(x)]$. Furthermore, there exists f that achieves this compression up to 1 bit.

$$\mathbb{E}_ {x \sim P}[- \log P(x)] \thinspace \le \thinspace \mathbb{E}_ {x \sim P}[\thinspace \lvert f(x) \rvert \thinspace ] \thinspace \le \thinspace \mathbb{E}_ {x \sim P}[- \log P(x)] + 1$$

The terms $\mathbb{E}_ {x \sim P}[- \log P(x)]$, in the sentence and on both sides of the inequality, are now coloured cyan, and a cyan label under the left one reads: entropy H(P)

## Slide 18 — Shannon source coding theorem (written with H)

**Shannon source coding theorem**

Shannon source coding theorem: Given a distribution with probabilities $p_i$, the optimal compressor for f has expected code length at least H(P). Furthermore, there exists f that achieves this compression up to 1 bit.

$$H(P) \le \mathbb{E}_ {x \sim P}[\thinspace \lvert f(x) \rvert \thinspace ] \le H(P) + 1$$

## Slide 19 — Entropy

**Entropy**

Entropy H(P) connects two aspects

- The inherent “randomness” in a distribution (a coin flip has maximal entropy)
- The difficulty of communicating/compressing samples from a distribution

## Slide 20 — Measuring error (suboptimal code)

**Measuring error**

How do we measure the error of a suboptimal code?

As described earlier, specifying a suboptimal code f with maps the code lengths $s_i$ to an implicit distribution $q_i \propto \exp(- s_i)$. Therefore, a suboptimal code f gets expected description length

$$\mathbb{E}_ {x \sim P}[- \log Q(x)]$$

**Printed slip:** "a suboptimal code f with maps the code lengths" (the word "with" is stray).

## Slide 21 — Measuring error (cross-entropy labelled)

**Measuring error**

How do we measure the error of a suboptimal code?

As described earlier, specifying a suboptimal code f with maps the code lengths $s_i$ to an implicit distribution $q_i \propto \exp(- s_i)$. Therefore, a suboptimal code f gets expected description length

$$\mathbb{E}_ {x \sim P}[- \log Q(x)]$$

The expression is now coloured cyan, with a cyan label under it: cross-entropy H(P, Q)

**Printed slip:** "a suboptimal code f with maps the code lengths" (the word "with" is stray).

## Slide 22 — Connecting entropy and cross-entropy

**Connecting entropy and cross-entropy**

Shannon’s source coding theorem is the same as “cross-entropy > entropy”

We can connect both quantities more explicitly

$$H(P, Q) - H(P)$$

$$= \mathbb{E}_ {x \sim P}[- \log Q(x)] - \mathbb{E}_ {x \sim P}[- \log P(x)]$$

$$= \mathbb{E}_ {x \sim P}[\log P(x) - \log Q(x)]$$

$$= KL(P \thinspace \Vert \thinspace Q)$$

Therefore, minimizing cross-entropy (our standard loss) minimizes KL divergence

## Slide 23 — Summary (information theory)

**Summary**

The difficulty of compressing a distribution to communicate samples from it is equivalent to the entropy

Minimizing cross-entropy loss is the same as minimizing the number of bits used in compressing the distribution. It is also the same minimizing the KL divergence

**Printed slip:** "the same minimizing the KL divergence" (for "the same as minimizing").

## Slide 24 — 2. Complexity Theory

Section title page: 2. Complexity Theory

## Slide 25 — Complexity Theory Primer (algorithmic perspective)

**Complexity Theory Primer**

So far, we’ve discussed how to optimally compress samples from a distribution

Now, we will take a different algorithmic perspective on compression: the complexity of a sample/distribution is the length of the program necessary to implement it

## Slide 26 — Complexity Theory Primer (Turing machines)

![Slide 26 — Complexity Theory Primer (Turing machines)](../images/16-compression-description-length-generalization/slide-26.png)

**Complexity Theory Primer**

Setup: Define a Turing machine T as a function that accepts valid programs h as bitstrings and outputs bitstrings x if the program halts.

- Prefix-free Turing machines have a prefix-free domain (no input program is a prefix of another valid program)
- Universal Turing machines U can simulate other Turing machines T given the description T as input

**Figure:** a diagram. The text "program h" feeds through a white arrow into a teal box "U", and a second white arrow leads from the box to "output x".

## Slide 27 — Sample level complexity (definition)

**Sample level complexity**

Definition: The Kolmogorov complexity of a string x is the length of the shorter program h that produces x under prefix-free, universal Turing machine U

$$K(x) = \min_h \lbrace \lvert h \rvert : U(h) = x \rbrace$$

**Printed slip:** "the shorter program" (for "the shortest program").

## Slide 28 — Sample level complexity (examples)

**Sample level complexity**

Examples:

000000……000000 has low Kolmogorov complexity: a short for loop can emit arbitrary 0’s

010101……010101 has low complexity for similar reasons

010110……110101 (randomly generated) has high complexity w.h.p. (provably)

## Slide 29 — Sample level complexity (universality)

**Sample level complexity**

$$K(x) = \min_h \lbrace \lvert h \rvert : U(h) = x \rbrace$$

One concern is that this definition is specific to the choice of Turing machine U

However, if there was a different Turing machine U’ that got short description length $K_ {U'}(x)$, U can encode this with $K_U(x) \le K_ {U'}(x) + \lvert U' \rvert$ by universality.

Therefore, Kolmogorov complexity is universal up to constants

## Slide 30 — Distributional complexity (definition)

**Distributional complexity**

We can also measure complexity of distributions rather than samples

Definition: The Kolmogorov complexity of a distribution P is the length of the shortest program that can implement likelihood evaluation (i.e. given x, output P(x))

## Slide 31 — Algorithmic Coding Theorem (statement)

**Algorithmic Coding Theorem**

We will now connect our information-theoretic notions of compression with our complexity-theoretic notions

$$H(P) \le \mathbb{E}_ {x \sim P}[K(x)] \le H(P) + K(P) + O(1)$$

Intuitively: compressing samples x by assigning them their shortest program achieves near optimal compression

## Slide 32 — Algorithmic Coding Theorem (lower bound)

**Algorithmic Coding Theorem**

Lower bound: Simple consequence of Shannon’s source coding theorem, no code can beat entropy for compression

$$H(P) \le \mathbb{E}_ {x \sim P}[\thinspace \lvert f(x) \rvert \thinspace ]$$

## Slide 33 — Algorithmic Coding Theorem (upper bound lemma)

**Algorithmic Coding Theorem**

Upper bound: We need to provide one program h that achieves compression H(P) + K(P) + O(1)

Lemma: For a sample x and for any distribution P, we have

$$K(x) \le - \log P(x) + K(P) + O(1)$$

## Slide 34 — Algorithmic Coding Theorem (proof of the lemma)

![Slide 34 — Algorithmic Coding Theorem (proof of the lemma)](../images/16-compression-description-length-generalization/slide-34.png)

**Algorithmic Coding Theorem**

$$K(x) \le - \log P(x) + K(P) + O(1)$$

Proof: We need to show one program h that achieves this bound

1. encode the distribution P
2. construct a prefix code
3. encode x as a sample from P (using Shannon encoding)

**Figure:** a diagram of the program as three adjacent boxes, left to right, each with its length written below: a teal box "distribution P" (K(P) bits), a purple box "prefix code builder" (O(1) bits) and a wider blue box "encode x as sample from P" (- log P(x) bits).

## Slide 35 — Algorithmic Coding Theorem (universal distribution)

**Algorithmic Coding Theorem**

By taking the expectation over P, we get the original theorem statement

$$H(P) \le \mathbb{E}_ {x \sim P}[K(x)] \le H(P) + K(P) + O(1)$$

K(x) achieves optimal compression

K(x) as a compressor maps to $\propto 2^{-K(x)}$, the **universal distribution**

## Slide 36 — Universal distribution as a mixture

**Universal distribution as a mixture**

There are multiple representations of $2^{-K(x)}$ equivalent up to constants

One important representation is as a mixture of all computable hypotheses $P_i$ weighted by distributional complexity

$$2^{-K(x)} \le \Sigma_i \thinspace 2^{-K(Pi)} \thinspace P_i(x) + O(1)$$

## Slide 37 — 3. Induction

Section title page: 3. Induction

## Slide 38 — Induction

**Induction**

So far, we’ve discussed how to compress samples from a distribution

However, what we’re interested is in **induction**, or “given observations, how can we infer what process generated them?”

**Printed slip:** "what we’re interested is in induction" (for "what we’re interested in is induction").

## Slide 39 — Simple formulation

**Simple formulation**

Suppose there was an unknown program h producing a stream of bits

0010111010110101011110001 _

Given sequence S, how can we predict the next bit? There are many classical principles surrounding how we should proceed

## Slide 40 — Occam’s razor

**Occam’s razor**

*“Entities should not be multiplied beyond necessity”*

or

*“Among the theories that are consistent with the observed phenomena, one should select the simplest theory”*

For the bitstrings, what is the simplest theory? What does simple even mean?

## Slide 41 — Bayes’ Rule

**Bayes’ Rule**

*“The probability of a hypothesis H being true is proportional to the learner’s initial belief in H (the prior probability) multiplies by the conditional probability of data D given H”*

This is frequently used in Bayes’ rule

$$P(H_i \mid D) = \frac{P(D \mid H_i) \thinspace P(H_i)}{\Sigma_j \thinspace P(D \mid H_j) \thinspace P(H_j)}$$

**Printed slip:** "multiplies by the conditional probability" (for "multiplied by").

## Slide 42 — Solomonoff Induction (the prior)

**Solomonoff Induction**

Ray Solomonoff outlined an approach to induction using Kolmogorov complexity (which he concurrently defined) [Solomonoff 1964]

Algorithm: Suppose you were given a sequence of bits S produced by an unknown distribution P with program h. Solomonoff induction predicts the next bit using the Solomonoff prior

$$\Sigma_i \thinspace 2^{-K(Pi)} \thinspace P_i(x)$$

## Slide 43 — Solomonoff Induction (as Bayesian inference)

**Solomonoff Induction**

Using this prediction rule is equivalent to performing Bayesian inference over all possible programs weighted by a prior on simplicity. In this sense, Solomonoff Induction combines Occam’s razor with Bayes rule with a universal notion of complexity

$$P(P_i \mid S) = \frac{P_i(S) \thinspace 2^{-K(Hi)}}{\Sigma_j \thinspace P_j(S) \thinspace 2^{-K(Hj)}}$$

$$P(0 \mid S) = \Sigma_i \thinspace P_i(0 \mid S) \thinspace P(P_i \mid S)$$

**Printed slip:** the exponents read K(Hi) and K(Hj), where the hypotheses on this slide are written $P_i$ and $P_j$.

## Slide 44 — Solomonoff Induction error bound (derivation)

**Solomonoff Induction error bound**

Suppose we had to make n predictions for bits drawn from distribution P. How much error do we incur?

$$KL(P, \Sigma_i \thinspace 2^{-K(Pi)} \thinspace P_i(x))$$

$$= \mathbb{E}_ {x \sim P}[- \log (\Sigma_i \thinspace 2^{-K(Pi)} \thinspace P_i(x))]$$

$$\le \mathbb{E}_ {x \sim P}[- \log (2^{-K(P)} \thinspace P(x))]$$

$$= K(P) + H(P)$$

(up to constants)

**Printed slip:** the first equality equates the KL divergence with what is the cross-entropy; by slide 22's definition the KL divergence also subtracts H(P).

## Slide 45 — Solomonoff Induction error bound (compared with measured rates)

**Solomonoff Induction error bound**

$$KL(P, \Sigma_i \thinspace 2^{-K(Pi)} \thinspace P_i(x)) \le K(P) + H(P)$$

Though entropy likely scales in sequence length, K(P) does not, implying constant horizon-dependent error

For n samples, loss decreases at a rate K(P) / n, faster than our last measured rate of $n^{0.23}$

**Figure:** a line chart titled "Varying seed token count D". x "Seed token count D", logarithmic (evenly spaced ticks 209M, 419M, 839M, 1.67B, each double the last). y "Loss", linear, ticks 2.6 to 3.8. Three series, each a dashed fit through four markers (circle, triangle, square, cross at the four x positions):

- Red, "Standard recipe (Fit: 1.30/D^0.23 + 1.89)": ≈3.75, ≈3.48, ≈3.25, ≈3.05.
- Purple, "Regularized asymptotes (Fit: 1.03/D^0.23 + 1.96)": ≈3.43, ≈3.22, ≈3.03, ≈2.88.
- Gold, "Ensemble asymptotes (Fit: 0.88/D^0.24 + 1.90)": ≈3.17, ≈2.98, ≈2.81, ≈2.68.

**Printed slip:** "rate of $n^{0.23}$" for a loss that falls; the chart's fits have the form $1/D^{0.23}$.

## Slide 46 — Minimum Description Length

**Minimum Description Length**

Unfortunately, Solomonoff Induction is incomputable and does NOT yield feasible algorithms. However, we can reformulate the algorithm as an objective

Instead of optimizing for loss of $Q_h$, also minimize description length

$$\text{MDL}(h) = \min_h \lbrace H(P, Q_h) + K(Q_h) \rbrace$$

For example, Solomonoff Induction shows that $\text{MDL}(h) \le H(P) + K(P)$

## Slide 47 — MDL as regularization

**MDL as regularization**

$$\text{MDL}(h) = H(P, Q_h) + K(Q_h)$$

Our formulation of MDL is equivalent to last week’s presentation on regularization: Instead of simply minimizing train loss, also explicitly minimize the description length.

Different definition of description length give different methods

**Printed slip:** "Different definition of description length give" (for "Different definitions").

## Slide 48 — MDL Application: Weight Decay

**MDL Application: Weight Decay**

One notion of description length is parameter norm. In fact, one of the original interpretations of weight decay [Van Camp and Hinton, 1993]

$$L(\theta) = H(P, Q_\theta) + \theta^2 / 2$$

A pasted paragraph from a paper:

> This is just the standard “weight-decay” method. The fact that weight-decay improves generalization (Hinton, 1987) can therefore be viewed as a vindication of this crude MDL approach in which the standard deviations of the gaussians used for coding the data misfits and the weights are both fixed in advance.²

We will now apply MDL to architecture and optimization

## Slide 49 — Architecture: Description Length

Section title page: Architecture: Description Length

## Slide 50 — Motivating description length (the question)

**Motivating description length**

Suppose we take Minimum Description Length principle seriously. How do we minimize description length of our architectures?

**Printed slip:** "we take Minimum Description Length principle" (for "we take the Minimum Description Length principle").

## Slide 51 — Motivating description length (parameter count is a poor notion)

**Motivating description length**

Unfortunately, parameter count is a poor notion of description length. As we saw last lecture, overparameterized models can generalize. Furthermore, large models can be distilled into small models, suggesting that capacity isn’t saturated

**Figure:** two pasted charts side by side.

Left, titled "Latent-space regression with ridge", with the line "Objective: $\Vert X\beta - y \Vert^2 / n + \lambda \Vert \beta \Vert^2$". x "p/n", logarithmic (ticks 0.1, 0.2, 0.5, 1, 2, 5, 10). y "Test loss (MSE)", linear, ticks 0.0 to 20.0. A grey dashed vertical line marks p/n = 1. Six series of dots joined by lines; approximate values near p/n = 0.1, 0.2, 0.5, 1, 2, 5, 10:

- Purple, "Min-norm (unregularized)": ≈17.8, 15.4, 7.2, off the top of the chart, 3.3, 2.1, 1.8. It dips to ≈6.9 near 0.6 before spiking.
- Blue, "Ridge λ = 0.01": ≈17.8, 15.4, 7.1, a peak of ≈11.7, 3.3, 2.1, 1.8. It dips to ≈6.7 near 0.65 before the peak.
- Teal, "Ridge λ = 0.1": ≈17.7, 15.3, 6.6, 4.9, 3.0, 2.0, 1.8.
- Green, "Ridge λ = 1": ≈17.6, 15.0, 6.0, 3.0, 2.4, 1.9, 1.8. The lowest series through the middle of the range.
- Orange, "Ridge λ = 10": ≈17.5, 15.2, 8.8, 4.6, 2.7, 1.9, 1.8.
- Red, "Ridge λ = 100": ≈19.5, 18.6, 15.4, 12.2, 8.7, 4.7, 3.0.

Right, titled "Distilling a 300M student (200M seed tokens)". x "Total parameter count (billions)", logarithmic (ticks 150M, 300M, 600M, 1.4B). y "DCLM Loss", linear, ticks 3.3 to 3.7. A grey dotted vertical line marks 300M. Two series with dashed fits:

- Purple, "Regularized recipe (Fit: 0.05/N^1.02 + 3.43)": ≈3.75 at 150M, ≈3.59 at 300M, ≈3.51 at 600M, ≈3.46 at 1.4B.
- Teal, "300M ensembles (Fit: 0.44/K^1.03 + 3.27)": eight points from ≈3.71 at 300M through ≈3.49 (600M), ≈3.41 (900M), ≈3.38 (1.2B), ≈3.36 (1.5B), ≈3.34 (1.8B), ≈3.33 (2.1B) to ≈3.32 (2.4B).

Arrows, keyed "Distilling from teacher to student": a green curved arrow runs from the single 300M model (≈3.71) down to a green star at 300M, "Self-distill: 3.43"; a pink arrow runs from the eight-member ensemble (≈3.32 at 2.4B) to a pink star at 300M, "8-ensemble distill: 3.36".

## Slide 52 — Motivating description length (runtime and description)

**Motivating description length**

Important intuition (credit to Minhak): Specifying a parameter count corresponds to a description length *and* a program runtime.

**Figure:** a schematic bar diagram with no numbers. Three pairs of vertical bars, a purple one labelled "runtime" and a teal one labelled "description". The two bars in a pair are equally tall, and the pairs grow taller from left to right. A white arrow beneath them, labelled "scaling axis", points right.

## Slide 53 — Motivating description length (runtime and description)

![Slide 53 — Motivating description length (runtime and description)](../images/16-compression-description-length-generalization/slide-53.png)

**Motivating description length**

Instead of minimizing description length, we should maximize runtime subject to description length.

**Figure:** two groups of paired vertical bars, each pair a purple bar "runtime" and a teal bar "description", each group above a white arrow labelled "scaling axis". No numeric axes; the bars have three heights.

- Left group: across the three pairs, runtime and description grow together (short, medium, tall; both bars of a pair equal).
- Right group: runtime grows (short, medium, tall) while description stays short in all three pairs.

## Slide 54 — Motivating description length (architectures we will consider)

**Motivating description length**

Architectures we will consider

1. Depth: Looping
2. Width: MoE
3. Sequence: Tokenization and CoT

## Slide 55 — Looping (diagram)

![Slide 55 — Looping (diagram)](../images/16-compression-description-length-generalization/slide-55.png)

**Looping**

Conceptually, looping allows us to express models with high program runtime while restricting the description length

**Figure:** two stacks of six boxes each. The left stack reads, from bottom to top, "Layer 1", "Layer 2", "Layer 3", "Layer 4", "Layer 5", "Layer 6", each a different shade of purple (darkest at the bottom, palest at the top). The right stack has six identical purple boxes, each labelled "Layer". No arrows.

## Slide 56 — Looping (Capacity results)

**Looping**

In Capacity, you identified that choosing looped layers over unique layers always hurt performance in our 1 pass regime. Consistent with prior literature

**Figure:** two charts side by side, both with linear axes.

Left: a scatter plot, x "Distinct parameters (M)" (15 to 35), y "Validation NLL" (ticks 2.94 to 3.06). Four single points, one per legend entry:

- Blue, "Unique d8": ≈34.6M, ≈2.932.
- Purple, "3-block core ×2": ≈23.2M, ≈2.972.
- Green, "2-block core ×3": ≈19.4M, ≈2.998.
- Orange, "1-block core ×6": ≈15.6M, ≈3.062.

The fewer the distinct parameters, the higher the validation NLL.

Right: a bar chart, y "NLL penalty vs unique d8" (0.00 to 0.12), x categories "Unique", "R=2", "R=3", "R=6":

- Unique: 0 (no visible bar).
- R=2 (purple): ≈0.040.
- R=3 (green): ≈0.066.
- R=6 (orange): ≈0.130.

## Slide 57 — Looping (data-efficient regime)

![Slide 57 — Looping (data-efficient regime)](../images/16-compression-description-length-generalization/slide-57.jpg)

**Looping**

Interestingly, in the data-efficient regime, the conclusion changes and looping can be more effective than scaling unique parameters [Chen et al, 2026]

**Figure:** two stacked line charts sharing the x axis "Compute (FLOPs)", logarithmic (ticks $5 \times 10^{17}$, $10^{18}$, $2 \times 10^{18}$, $5 \times 10^{18}$, $10^{19}$); y "Loss", linear.

Top, titled "Multi-Epoch" (y ticks 3.40 to 3.70), legend "Loop count", seven series of points joined by lines:

- 1 (near black): ≈3.64 at $4.8 \times 10^{17}$, ≈3.53 at $9 \times 10^{17}$, ≈3.485 at $1.6 \times 10^{18}$, minimum ≈3.47 around $2.5$ to $3.8 \times 10^{18}$, then rising to ≈3.51 at $7.6 \times 10^{18}$.
- 2 (indigo): from ≈3.61 at $5.7 \times 10^{17}$ to ≈3.49 at $1.15 \times 10^{18}$, minimum ≈3.425 at $5 \times 10^{18}$, ≈3.43 at $7.4 \times 10^{18}$.
- 3 (purple): from ≈3.59 at $6.5 \times 10^{17}$, ≈3.415 at $2.6 \times 10^{18}$, minimum ≈3.40 at $6 \times 10^{18}$, ≈3.41 at $9 \times 10^{18}$.
- 4 (plum): from ≈3.575 at $7.4 \times 10^{17}$, ≈3.405 at $3.1 \times 10^{18}$, ≈3.39 at $7.3 \times 10^{18}$.
- 6 (rose): from ≈3.71 at $4.4 \times 10^{17}$ (the highest point) and ≈3.555 at $9 \times 10^{17}$, down to ≈3.38 at $9.7 \times 10^{18}$.
- 8 (salmon): from ≈3.445 at $2.5 \times 10^{18}$ to ≈3.38 at $7.3 \times 10^{18}$.
- 12 (light orange): from ≈3.44 at $3.5 \times 10^{18}$ to ≈3.375 at $10^{19}$.

Bottom (y ticks 3.35 to 3.65), three legend entries:

- "Operator-1" (near black, points and line): ≈3.64 at $4.8 \times 10^{17}$, ≈3.535 at $9 \times 10^{17}$, ≈3.48 at $1.6 \times 10^{18}$, ≈3.45 at $2.5 \times 10^{18}$, ≈3.43 at $3.8 \times 10^{18}$, ≈3.415 at $5.5 \times 10^{18}$, ≈3.40 at $7.6 \times 10^{18}$.
- "Scale Loop Count" (one line whose colour changes from dark to light orange along it): ≈3.64 at $4.8 \times 10^{17}$, ≈3.49 at $1.15 \times 10^{18}$, ≈3.46 at $1.6 \times 10^{18}$, ≈3.415 at $2.6 \times 10^{18}$, ≈3.395 at $4 \times 10^{18}$, ≈3.385 at $5.9 \times 10^{18}$, ≈3.375 at $10^{19}$.
- "Scale Loop Count, tuned WD" (grey dashed): slightly below the previous line at the low-compute end, and ≈3.36 at $10^{19}$.

A double-headed horizontal arrow at loss ≈3.40, from a grey cross at about $3.4 \times 10^{18}$ on the loop-count curve to the last Operator-1 point, is annotated "2.2× compute efficiency gain".

## Slide 58 — Mixture of Experts (activated and total)

![Slide 58 — Mixture of Experts (activated and total)](../images/16-compression-description-length-generalization/slide-58.png)

**Mixture of Experts**

On the other hand, Mixture of Experts follows the opposite idea: For a fixed program runtime, increase the description length.

**Figure:** on the left, one tall purple box labelled "Activated". On the right, a box of the same size labelled "Activated" in front of a wider dark indigo box that extends on both sides of it, each side labelled "Total".

## Slide 59 — Mixture of Experts (Capacity results)

**Mixture of Experts**

In Capacity, you identified that using multiple experts while only activating one improved performance in our 1 pass regime. Consistent with prior literature

**Figure:** two charts side by side.

Left, "Loss and stored parameters": x "Stored parameters (M)", logarithmic by its minor tick spacing, labelled at 34.6 and 100.7; y "Validation NLL", linear (2.88 to 2.94). Two points:

- Blue, "Dense d8": 2.9318 at 34.6M.
- Red, "4-expert plain learned": 2.8916 at 100.7M.

Right, "Final-loss regret (lower is better)": y "Final NLL minus dense d8", linear (−0.05 to 0.01). "Dense d8" is a blue point at zero labelled +0.0000; "4-expert top-1" is a red bar downward labelled -0.0401.

Text under the charts:

LR .003, seed 42, 614.4M training positions; full 1000-sequence validation set.
MoE: four full-size experts in all eight MLPs, top-1 dispatch, native 4p combine weights; approximately dense active FLOPs.

## Slide 60 — Mixture of Experts (data repetition)

![Slide 60 — Mixture of Experts (data repetition)](../images/16-compression-description-length-generalization/slide-60.jpg)

**Mixture of Experts**

On the other hand, (limited) evidence that MoE’s tolerate less epochs and generalize worse than dense models [Jha et al, 2026].

**Figure:** a pasted paper figure with two panels, "No Dropout" and "Dropout = 0.4". x "Repetition Rate" at 1, 2, 4, 8, 16, 32 (evenly spaced doublings, so logarithmic); y "Common Crawl CE (↓)", ticks 5, 6, 7, logarithmic (the gap from 5 to 6 is about 1.18 times that from 6 to 7). Legend "Sparsity (k/n)" with seven entries, from dark purple to light green; "1 (Dense)" is solid, the rest dashed. Values at repetition rates 1, 2, 4, 8, 16, 32:

No Dropout:

- 1 (Dense), dark purple: ≈4.93, 4.91, 4.91, 4.93, 5.01, 5.29.
- 2 (MoE 8 x 1/4), purple: ≈4.84, 4.85, 4.85, 4.88, 4.94, 5.29.
- 4 (MoE 16 x 1/4), indigo: ≈4.77, 4.77, 4.79, 4.81, 4.88, 5.33.
- 8 (MoE 32 x 1/4), blue: ≈4.69, 4.68, 4.69, 4.73, 4.87, 5.60.
- 16 (MoE 64 x 1/4), teal: ≈4.60, 4.60, 4.62, 4.67, 4.87, 6.04.
- 32 (MoE 128 x 1/4), green: ≈4.54, 4.56, 4.57, 4.64, 4.97, 7.02.
- 64 (MoE 256 x 1/4), light green: ≈4.49, 4.49, 4.52, 4.61; no points at 16 or 32.

Dropout = 0.4 (six series are visible; there is no 64 line):

- 1 (Dense): ≈5.30, 5.27, 5.29, 5.29, 5.32, 5.45.
- 2: ≈5.17, 5.18, 5.18, 5.18, 5.23, 5.32.
- 4: ≈5.06, 5.07, 5.07, 5.08, 5.09; no point at 32.
- 8: ≈5.00, 5.01, 5.01, 5.02, 5.05, 5.20.
- 16: ≈4.90, 4.91, 4.92, 4.92, 4.97, 5.11.
- 32: ≈4.86, 4.87, 4.87, 4.87, 4.92, 5.04.

> Figure 1: **Sparser MoEs degrade more with data repetition (left), but regularization may ameliorate the effect (right).** Matching compute via total data and active parameters, we find that higher repetition of fewer unique tokens results in performance degradation. This phenomenon increases in severity with MoE sparsity, and thus depends on *total* rather than active parameters (§3.1). Patterns are consistent across data mixes, total tokens, and other configuration details (§3.1-3.4). However, sufficiently strong regularization may substantially decrease overfitting (§4).

**Printed slip:** "less epochs" for "fewer epochs"; "MoE’s" used as a plural.

## Slide 61 — Assignment

**Assignment**

In the assignment, you will revisit looping and MoE’s with a fresh eye for data efficiency. How do conclusions for MoE and looping change?

## Slide 62 — Sequence dimension

![Slide 62 — Sequence dimension](../images/16-compression-description-length-generalization/slide-62.png)

**Sequence dimension**

Instead of increasing program runtime in the depth and width dimensions, we can also increase it along the sequence dimension.

**Figure:** two rows of three purple boxes, "Token 1", "Token 2", "Token 3", joined left to right by white arrows. The top row has short arrows; the bottom row has much longer arrows, so its tokens are spread further apart.

## Slide 63 — Method #1: Tokenization

![Slide 63 — Method #1: Tokenization](../images/16-compression-description-length-generalization/slide-63.jpg)

**Method #1: Tokenization**

Prediction: Use smaller vocab size with less data, supported by Chai, 2026

Contrasts literature in compute-efficient tokenization which suggests growing vocab size with compute [Tao et al, 2024]

**Figure:** two line charts titled "Validation loss vs. unique pre-training data", subtitle "Fixed 300M model · MuonH · 4,096-token context · ~28.5B training bytes". x "Unique training data *D* (billion UTF-8 bytes)", logarithmic (0.89, 1.78, 3.56, 7.12, 14.25, 28.50, evenly spaced doublings); y "Paloma validation loss (bits / byte)", linear. Legend "Vocabulary": 16K (teal, circles), 32K (purple, squares), 64K (gold, triangles), 128K (red, diamonds), all dashed.

Left panel, "All measured data budgets" (y 1.4 to 2.2); right panel, "Detail: 1–8 passes" (y 1.38 to 1.48, x from 3.56 to 28.50). Approximate values:

- 16K: ≈1.467 at 3.56, ≈1.423 at 28.50.
- 32K: ≈1.955 at 0.89, ≈1.58 at 1.78, ≈1.461 at 3.56, ≈1.427 at 7.12, ≈1.402 at 28.50.
- 64K: ≈1.466 at 3.56, ≈1.391 at 28.50.
- 128K: ≈2.14 at 0.89, ≈1.66 at 1.78, ≈1.465 at 3.56, ≈1.412 at 7.12, ≈1.383 at 28.50.

Text under the charts:

Lower is better. Dashed segments connect measured budgets; 16K and 64K have only 1- and 8-pass measurements.
*Visual style adapted from “Pre-training under infinite compute”; curves are not infinite-compute asymptotes.*

## Slide 64 — Method #2: Pause tokens

![Slide 64 — Method #2: Pause tokens](../images/16-compression-description-length-generalization/slide-64.jpg)

**Method #2: Pause tokens**

Can increase program runtime by insert placeholder pause tokens. Qualitatively similar to looping, initial experiments in Goyal et al, 2024. Open research problem for pre-training!

**Figure:** a pasted two-part diagram and a bar chart.

Diagram (a), "Standard inference and finetuning": four columns with rows labelled "Inputs", "Layer 1", "Layer 2", "Targets". Inputs are "5²+", "4 is", "25 +", "4 is"; targets are "25+", "4 is", "29" above columns 2 to 4, with "Ignore Output" over column 1. Lines run from the second input up through the first two Layer 1 boxes to the second Layer 2 box, which gives the target "25+".

Diagram (b), "Pause-inference and finetuning": seven columns. Inputs are "5²+", "4=", three orange "<pause>" tokens, "25+", "4 is". "Ignore Output" spans column 1 (black) and columns 2 to 4 (orange); targets "25+", "4 is", "29" sit above columns 5 to 7. The "4=" input feeds the first five Layer 1 boxes (the three pause columns in orange), and all five feed the fifth Layer 2 box, which gives "25+".

Bar chart, captioned "Filler Tokens as Pause", with two panels, linear y axes that do not start at zero, error bars, and legend "StdPT_StdFT" (gold), "FillerToken" (brown), "PausePT_PauseFT" (blue):

- "GSM8K", y "Accuracy" (ticks 7, 8): StdPT_StdFT ≈7.5 (error bar 7 to 8), FillerToken ≈7.0 (upper end ≈7.4; lower end runs off the panel), PausePT_PauseFT ≈8.5 (lower end ≈7.6; upper end runs off the panel).
- "SQuAD V1", y "EM" (ticks 36, 42, 48, 54): StdPT_StdFT ≈36.4 (≈34 to 39), FillerToken ≈35.7 (≈34 to 38), PausePT_PauseFT ≈56 (≈55 to 57). The legend covers the upper part of this panel.

**Printed slip:** "by insert placeholder pause tokens" for "by inserting placeholder pause tokens".

## Slide 65 — Method #3: Chain of Thought

![Slide 65 — Method #3: Chain of Thought](../images/16-compression-description-length-generalization/slide-65.jpg)

**Method #3: Chain of Thought**

More sophisticated variant: allow the model to decide which tokens to use. Similar to Chain of Thought (wildly successful for RL)

Quiet-STaR [Zelikman et al, 2024] offers initial explorations along this direction. Open research problem for pre-training!

**Figure:** a pasted Quiet-STaR diagram. The top row, "Original Text", is a chain of tokens "4", "2", "+", "1", "2", "=", "5", "4", "\n" joined by arrows marked "LM", with a bracket under each adjacent pair labelled $\text{Thought}_ 0$ to $\text{Thought}_ 7$ ($\text{Thought}_ 6$ is the expanded one, between "5" and "4"). Step "1) Think" branches from "5" into two boxes labelled "Sampled Thought": "START", "2", "+", "2", "END" and "START", "4", "+", "1", "END". Step "2) Talk" returns from the END tokens to predict the next token "4". The first thought is marked with a green tick, "Helps Prediction", with an arrow "Reward" to a robot icon marked "LM" under "3) Learn"; the second with a red cross, "Harms Prediction", with an arrow "Discard" to a rubbish-bin icon.

## Slide 66 — Optimization: Sharpness

Section title page: Optimization: Sharpness

## Slide 67 — Motivating sharpness (flat and sharp minima)

**Motivating sharpness**

There is a folklore intuition that solutions with flatter minima correspond to higher generalization [Keskar et al, 2016]

**Figure:** a conceptual sketch with y $f(x)$ and no numbers. A solid black curve, "Training Function", has a wide bowl labelled "Flat Minimum" and a narrow spike-shaped well labelled "Sharp Minimum". A red dashed curve, "Testing Function", is the same shape shifted to the right. At the flat minimum's position the shifted test curve is still close to the bottom; at the sharp minimum's position it is far above its own minimum.

> Figure 1: A Conceptual Sketch of Flat and Sharp Minima. The Y-axis indicates value of the loss function and the X-axis the variables (parameters)

## Slide 68 — Motivating sharpness (generalization measures)

**Motivating sharpness**

As discussed during optimization, Jiang et al, 2019 studies how well various generalization measures correlate with performance. Most measures correlate poorly, with sharpness being a promising contender

The table has no header row.

|  |  |
| --- | --- |
| 1/α′ sharpness mag | 0.516 |
| sum-of-fro/margin | 0.381 |
| pacbayes-orig | 0.360 |
| path-norm/margin | 0.305 |
| grad-noise-final | 0.292 |
| fro/spec | 0.243 |
| cross-entropy | 0.147 |
| # params | −0.15 |

## Slide 69 — Motivating sharpness - MDL (Hochreiter and Schmidhuber)

![Slide 69 — Motivating sharpness - MDL (Hochreiter and Schmidhuber)](../images/16-compression-description-length-generalization/slide-69.jpg)

**Motivating sharpness - MDL**

There are many arguments for why lower sharpness is good for generalization. We will start with Hochreiter and Schmidhuber, 1997 which argues that flatter minima are easier to compress

**Figure:** two pasted wireframe surface drawings, each a mesh inside a box, with no axis labels. The left one is a broad, flat-bottomed valley; the right one has a deep, narrow dip. Captions: "Figure 1: Example of a “flat” minimum." and "Figure 2: Example of a “sharp” minimum."

## Slide 70 — Motivating sharpness - MDL (specifying weights)

![Slide 70 — Motivating sharpness - MDL (specifying weights)](../images/16-compression-description-length-generalization/slide-70.png)

**Motivating sharpness - MDL**

High-level argument: Flatter solutions have lower description length than sharper solutions

Suppose have to specify the exact weights. We can represent the value in each dimension by iteratively cutting up the hypothesis class

**Figure:** a wide purple bar "possible weights" with four teal bars stacked below it, each half the width of the one above and lying within it: "0" (left half), "1" (right half of that), "0" (left half of that), "0" (left half of that).

**Printed slip:** "Suppose have to specify" for "Suppose we have to specify".

## Slide 71 — Motivating sharpness - MDL (flat versus sharp)

![Slide 71 — Motivating sharpness - MDL (flat versus sharp)](../images/16-compression-description-length-generalization/slide-71.jpg)

**Motivating sharpness - MDL**

Flatter solutions use less bits to specify the same solution up to an error threshold

**Figure:** two columns, each a crop of the slide 67 sketch (solid black training curve, red dashed test curve) above a "possible weights" bar with teal halving bars below, and a dark vertical line running from the plot down through the bars.

- Left, the flat minimum: two bars, "0" and "1"; the line ends at the second.
- Right, the sharp minimum: five bars, "0", "1", "1" and two smaller unlabelled ones; the line ends after the fourth, and the fifth extends to the bottom edge of the slide.

**Printed slip:** "less bits" for "fewer bits".

## Slide 72 — Motivating sharpness - MDL (quantization)

![Slide 72 — Motivating sharpness - MDL (quantization)](../images/16-compression-description-length-generalization/slide-72.jpg)

**Motivating sharpness - MDL**

Conceptual counterpart to quantization: functions intuitively have shorter description length if their loss is less sensitive to quantization to lower precision

**Figure:** a pasted quantization illustration. A bell curve with nine purple dots on it, labelled "FP32", with an arrow down to "INT4". Dashed arrows map the dots into a row of eight small pink squares, five of which (the first, second, fourth, fifth and sixth) hold a red dot.

## Slide 73 — Motivating sharpness - MDL (description length against error tolerance)

![Slide 73 — Motivating sharpness - MDL (description length against error tolerance)](../images/16-compression-description-length-generalization/slide-73.png)

**Motivating sharpness - MDL**

Since flatter solutions require less bits at every error threshold, they have lower minimum description length

**Figure:** a hand-drawn schematic, x "error tolerance", y "description length", no numbers. Two falling curves: "sharp minima" (violet), the upper one, starting high, and "flat minima" (cyan), lying below it everywhere and starting much lower. Each curve carries one yellow star; the star on the flat curve is at a smaller error tolerance and slightly lower than the star on the sharp curve.

**Printed slip:** "less bits" for "fewer bits".

## Slide 74 — Empirically reducing sharpness

**Empirically reducing sharpness**

If we believe in the sharpness mental model, we can think about how we can control it via optimization

1. Low batch size
2. High learning rate (peak or schedule)
3. Sharpness Aware Minimization

## Slide 75 — Batch size and learning rate

![Slide 75 — Batch size and learning rate](../images/16-compression-description-length-generalization/slide-75.png)

**Batch size and learning rate**

Recall from optimization that lower batch size and higher learning rates correspond to flatter solutions

Intuition: when training is more stochastic, gradient descent will oscillate out of sharp local minima and instead seek flat local minima

**Figure:** two white bowls with arrows showing steps. In the narrow, steep bowl on the left the arrows zigzag from wall to wall and climb upward. In the wide bowl on the right the first arrow descends from near the top and the following arrows zigzag near the bottom, getting shorter.

## Slide 76 — Batch size empirics

![Slide 76 — Batch size empirics](../images/16-compression-description-length-generalization/slide-76.jpg)

**Batch size empirics**

Well-known in earlier experiments that higher batch size did worse with limited data [LeCun et al, 1998]. Keskar et al, 2016 provide a cleaner analysis of this phenomenon

**Figure:** two pasted line charts, x "Epoch" (0 to 100), y "Accuracy", linear. Four series in each: "SB - Training" (blue dashed), "SB - Testing" (blue solid), "LB - Training" (red dashed), "LB - Testing" (red solid).

(a) Network $F_2$ (y 10 to 100), approximate values at epochs 20, 40, 60, 80, 100:

- SB training: 86, 93, 96, 97, 97.
- SB testing: 63, 64, 64, 64, 65.
- LB training: 62, 74, 83, 90, 94.
- LB testing: 55, 59, 60, 61, 61.

(b) Network $C_1$ (y 20 to 100):

- SB training: 92, 97, 98, 98, 99.
- SB testing: about 80 from epoch 20 onward.
- LB training: 80, 93, 97, 98, 99.
- LB testing: about 77 from epoch 20 onward.

> Figure 2: Training and testing accuracy for SB and LB methods as a function of epochs.

## Slide 77 — Batch size empirics (one pass and infinite compute)

![Slide 77 — Batch size empirics (one pass and infinite compute)](../images/16-compression-description-length-generalization/slide-77.jpg)

**Batch size empirics**

More recently, the same phenomenon has been shown for 1 pass training [Marek et al, 2025] and infinite compute pre-training [Min, 2026]. Important to tune $\beta_2$!

**Figure:** two pasted line charts.

Left: x "Batch size", logarithmic (1, 4, 16, 64, 256, 1024, 4096); y "FineWeb Edu loss", linear (3.6 to 5.0). Four series, values at those batch sizes:

- SGD (blue): ≈3.80, 4.14, 4.60, 5.05, then off the top of the chart.
- Adafactor (orange): ≈3.69, 3.70, 3.75, 3.79, 3.95, 4.56, then off the top.
- Adam (green): ≈3.70, 3.72, 3.75, 3.75, 3.76, 3.99, 5.10.
- Muon (red): ≈3.66, 3.67, 3.69, 3.69, 3.73, 3.82, 4.32.

Right, titled "153M": x "Global batch (sequences)", logarithmic (16 to 512); y linear (3.30 to 3.44), with no axis label. One series (blue): ≈3.350 at 32, 3.332 at 64, ≈3.341 at 128, ≈3.360 at 256, ≈3.416 at 512. The minimum is marked with an orange star and labelled "3.332 (E112)".

## Slide 78 — Learning rate empirics

**Learning rate empirics**

We know that other ways of inducing high sharpness involve higher learning rates (either higher peak learning rate or learning rate schedules that don’t decay).

**Figure:** two pasted line charts, x "step" (0 to 8000), y linear; legend $\eta = 0.02$ (blue) and $\eta = 0.01$ (orange).

- Left, "train loss" (ticks 0.1 to 0.4): the blue curve falls from ≈0.35 to ≈0.03. From about step 1800 it has many upward spikes (the first and largest reaches ≈0.40).
- Right, "top Hessian eigenvalue (sharpness)" (ticks 50 to 200): the blue curve rises from ≈38 to ≈100 by about step 1700, then oscillates around ≈100 to 110. A blue dotted horizontal line is at 100 and an orange dotted one at 200.

The orange run appears only as a tiny segment at step 0 in both panels: this is an early frame of the animation of Lecture 6, slide 11, whose [slide file](08-sharpness-edge-of-stability-flat-minima.md) describes both runs in full.

In the assignment, you will explore whether such interventions improve generalization

**Printed slip:** "inducing high sharpness" by higher learning rates; slide 75 says higher learning rates correspond to flatter solutions, so "low sharpness" (or "reducing sharpness") appears to be meant.

## Slide 79 — Sharpness Aware Minimization

**Sharpness Aware Minimization**

Recall from Sharpness lecture that explicitly reducing sharpness via SAM improves generalization (especially for label noise)

Note that it might be minimizing a different notion of sharpness (average-case instead of worst-case perturbation) [Wen et al, 2022]

A pasted table of label-noise results:

| Method | Noise rate 20% | Noise rate 40% | Noise rate 60% | Noise rate 80% |
| --- | --- | --- | --- | --- |
| Sanchez et al. (2019) | 94.0 | 92.8 | 90.3 | 74.1 |
| Zhang & Sabuncu (2018) | 89.7 | 87.6 | 82.7 | 67.9 |
| Lee et al. (2019) | 87.1 | 81.8 | 75.4 | - |
| Chen et al. (2019) | 89.7 | - | - | 52.3 |
| Huang et al. (2019) | 92.6 | 90.3 | 43.4 | - |
| MentorNet (2017) | 92.0 | 91.2 | 74.2 | 60.0 |
| Mixup (2017) | 94.0 | 91.5 | 86.8 | 76.9 |
| MentorMix (2019) | **95.6** | **94.2** | 91.3 | **81.0** |
| SGD | 84.8 | 68.8 | 48.2 | 26.2 |
| Mixup | 93.0 | 90.0 | 83.8 | 70.2 |
| Bootstrap + Mixup | 93.3 | 92.0 | 87.6 | 72.0 |
| SAM | 95.1 | 93.4 | 90.5 | 77.9 |
| Bootstrap + SAM | 95.4 | **94.2** | **91.8** | 79.9 |

> Table 4: Test accuracy on the clean test set for models trained on CIFAR-10 with noisy labels. Lower block is our implementation, upper block gives scores from the literature, per Jiang et al. (2019).

A second pasted table, cut off below its third row:

| Model | Augmentation | CIFAR-10 SAM | CIFAR-10 SGD | CIFAR-100 SAM | CIFAR-100 SGD |
| --- | --- | --- | --- | --- | --- |
| WRN-28-10 (200 epochs) | Basic | **2.7** ±0.1 | 3.5 ±0.1 | **16.5** ±0.2 | 18.8 ±0.2 |
| WRN-28-10 (200 epochs) | Cutout | **2.3** ±0.1 | 2.6 ±0.1 | **14.9** ±0.2 | 16.9 ±0.1 |
| WRN-28-10 (200 epochs) | AA | **2.1** ±\<0.1 | 2.3 ±0.1 | **13.6** ±0.2 | 15.8 ±0.2 |

## Slide 80 — Summary (sharpness)

**Summary**

We can reason about sharpness resulting in lower description length solutions

Empirically, reducing sharpness (implicitly via batch size or explicitly via SAM) may improve generalization

Note: not every intervention that decreases sharpness results in improved generalization. For example, Dinh et al, 2017 show parameterization dependence and Andriuschchenko et al, 2023 find negative correlations

**Printed slip:** "sharpness resulting in lower description length solutions", where the argument of slides 70-73 is that flatness (lower sharpness) gives lower description length; "Andriuschchenko" is probably a misspelling of "Andriushchenko".

## Slide 81 — Data

Section title page: Data

## Slide 82 — Overview (data)

**Overview**

How should we process our data when we are limited? Intuitively, we want more data points

1. Filter less
2. Generate more

## Slide 83 — Filtering (DCLM pipeline)

**Filtering**

In standard pre-training pipeline, due to costs, it is typical to filter data to keep only high quality data. Does this make sense when constrained by data?

**Figure:** a pasted flow (Sankey) diagram. It starts at a bar "DCLM-Pool (CommonCrawl)" and flows left to right through three stages, with grey branches for what each filter removes.

- "Heuristic cleaning (Sections 4.1 & 4.2) (Reproduction of RefinedWeb)": removes URL filter 0.8%, English filter 50.8%, Other filters (e.g., Word-length, Ellipsis count, Stop words) 9.0%, Page length filter 7.9%, Repetition filter 9.6%, Word removal ratio filter 2.0%; 19.9% continues.
- "Deduplication (4.3)": Bloom filter dedup removes 6.2%; 13.7% continues.
- "Model-based filtering (4.4)": FastText filter removes 12.3%; 1.4% remains as "DCLM-Baseline".

> Figure 4: **Construction of DCLM-BASELINE from DCLM-POOL.** Before this pipeline, we extracted DCLM-Pool from Common Crawl with `resiliparse`. Percentages are based on the total number of original documents.

## Slide 84 — Filtering (unfiltered data wins)

![Slide 84 — Filtering (unfiltered data wins)](../images/16-compression-description-length-generalization/slide-84.jpg)

**Filtering**

When constrained by data, better to compress everything. Goyal et al, 2025 shows this for multimodal CLIP models, Mohri et al, 2026 show this for language models

**Figure:** two pasted paper figures.

Left: x "Total Training Compute (Millions of Samples Seen)", 0 to 640, linear; y "Average Accuracy on 18 tasks", 0 to 40, linear. Two series:

- No Filtering (blue, circles): ≈0 at 0, ≈20 at 100, ≈24 at 200, ≈28 at 300, ≈31 at 400, ≈36 at 500, ≈39.5 at 600, ≈40 at 640.
- LAION Filtering (green, triangles): ≈0 at 0, ≈28 at 100, ≈30 at 200, ≈31.5 at 300, ≈33 at 400, ≈34 at 500, ≈36 at 600, ≈36.5 at 640.

The curves cross at about 450M samples.

> Figure 2. Given an initial data pool of 128M samples, we train ViT-B/32 CLIP models for a total of 640M samples. As we train for longer, the accuracy gains using the LAION-filtering subset that filters the common crawl to 10% of its initial size plateau. Surprisingly, even no-filtering of the common crawl is better than the popular LAION-filtering after seeing more than 450M samples.

Right: four panels, "15M model", "80M model", "330M model", "1B model". x "Total Tokens", logarithmic (ticks $10^9$ to $10^{11}$ in the first two panels, to $10^{10}$ in the last two); shared y "Avg NLL (C4, Cosmo, FineWel" (the label is cut off in the image), linear, ticks 3.5 to 5.0. Six series: Pool (CC) (black circles), RefinedWeb (RW, orange squares), English (EN, green triangles), Repetition (RP, pink diamonds), Stop Words (SW, yellow stars), DCLM-Baseline (D-B, blue down-triangles). A grey dashed line in each panel marks the lowest value. Each panel's legend prints one value per series:

| Series | 15M | 80M | 330M | 1B |
| --- | --- | --- | --- | --- |
| CC | 4.44 | 3.75 | 3.45 | 3.37 |
| RW | 4.23 | 3.88 | 3.92 | 3.93 |
| EN | 4.15 | 3.68 | 3.56 | 3.59 |
| RP | 4.40 | 3.82 | 3.61 | 3.58 |
| SW | 4.27 | 3.68 | 3.47 | 3.46 |
| D-B | 5.22 | 5.06 | 5.20 | 5.29 |

Curve shapes, with approximate values from the first point (about $3.3 \times 10^8$ tokens) to the last:

- 15M: all but D-B fall and flatten. CC ≈5.33 to 4.44 (the highest of the five besides D-B), RP ≈5.25 to 4.40, SW ≈5.05 to 4.27, RW ≈4.83 to 4.23, EN ≈4.86 to 4.15 (lowest).
- 80M: CC ≈4.64 to 3.75, RP ≈4.53 to 3.84, SW ≈4.38 to 3.69, EN ≈4.22 to 3.69, RW ≈4.18 to 3.88 at $8 \times 10^8$ and then ≈3.92 to 3.94.
- 330M: CC falls from ≈4.38 to a minimum ≈3.45 near $1.3 \times 10^{10}$, then ≈3.54. SW ≈4.12 to ≈3.47 minimum, then 3.54. EN ≈3.98 to ≈3.56 to 3.60. RP ≈4.27 to ≈3.61, then 3.68. RW stays ≈3.92 to 3.97.
- 1B: CC falls from ≈4.30 to ≈3.37 near $6.5 \times 10^9$, then ≈3.41. SW ≈4.05 to ≈3.46, then 3.51. EN ≈3.92 to ≈3.61. RP ≈4.16 to ≈3.60. RW rises from ≈3.93 to ≈4.27.
- D-B stays between ≈5.06 and 5.34 in every panel and is shown only for the smaller token counts.

> Figure 1: Comparison of models on 670M token CC pool and five filtered subsets. For sufficiently large models (330M+), the unfiltered pool (black) outperforms all five filters (colors) after sufficiently many optimization steps (x-axis, tokens under multiple epochs).

## Slide 85 — Compressing everything (are we done)

**Compressing everything**

Now that we’re compressing all the data points, are we done?

**Figure:** three teal boxes joined left to right by white arrows: "Data", "Algorithm", "Parameters".

## Slide 86 — Compressing everything (Data Processing Inequality)

**Compressing everything**

Common intuition from Data Processing Inequality: No deterministic transformation of a random variable can increase mutual information

$$\text{If } X' = f(X), \text{ then } I(Y, X') \le I(Y, X)$$

where

$$I(Y, X) = H(Y) - H(Y \mid X)$$

## Slide 87 — Augmentation (perturbed images)

**Augmentation**

Interestingly, data augmentation (perturbation of the images) can further improve performance. Suggests that models are not optimal compressors of real data

**Figure:** a photograph of a person in glasses and a blue jacket in front of a tiled wall, with four white arrows to four altered copies: one tinted purple, one rotated onto its side, one cropped and zoomed so that only part of the head shows against the wall, and one with a yellow cartoon cap bearing a purple "W" added on the head.

## Slide 88 — Augmentation (training for longer)

![Slide 88 — Augmentation (training for longer)](../images/16-compression-description-length-generalization/slide-88.jpg)

**Augmentation**

Data augmentation has been absolutely critical for modern ML performance.

When training with data augmentations, we can continue training for much longer than typical training

**Figure:** two pasted charts.

Left: x "Training Epoch" (0 to 200), y "Test Accuracy" (30 to 80), linear. Three series of dotted points with shaded bands:

- No Augmentation (blue): ≈37 at epoch 0, ≈71 at 25, ≈72 at 50, ≈73 at 100, ≈74 at 150 and 200.
- Horizontal Flip (orange): ≈37 at 0, ≈77 at 25, ≈77.5 at 50, ≈78 at 100, ≈78.5 at 150 and 200.
- Random Crop + Horizontal Flip (green): ≈33 at 0, ≈79 at 25, ≈81 at 50, ≈82 at 100, ≈82.5 at 150, ≈83 at 200.

Right, titled "Quality Self-Improvement": x "Total Tokens", logarithmic ($10^6$, $10^7$, $10^8$); y "Test Overall Accuracy", linear (0.375 to 0.575). Two series, plus two reference lines: "Base Model" (horizontal dashed, ≈0.384) and "Dataset size: 1.5M tokens" (vertical dotted).

- Standard training (black): ≈0.405 at $7.4 \times 10^5$, 0.415 at $1.5 \times 10^6$, 0.419 at $3 \times 10^6$, 0.404 at $5.9 \times 10^6$, 0.391 at $1.2 \times 10^7$, 0.415 at $2.4 \times 10^7$, 0.400 at $9.4 \times 10^7$, 0.389 at $3.8 \times 10^8$.
- 8b generator (purple): ≈0.409 at $7.4 \times 10^5$, 0.437 at $1.5 \times 10^6$, 0.455 at $3 \times 10^6$, 0.467 at $5.9 \times 10^6$, 0.483 at $1.2 \times 10^7$, 0.490 at $2.4 \times 10^7$, 0.506 at $4.7 \times 10^7$, 0.521 at $9.4 \times 10^7$, 0.528 at $1.9 \times 10^8$, 0.545 at $3.8 \times 10^8$, 0.550 at $7.5 \times 10^8$.

## Slide 89 — Augmentation (mixup)

![Slide 89 — Augmentation (mixup)](../images/16-compression-description-length-generalization/slide-89.jpg)

**Augmentation**

Some augmentations are quite cursed. For example, one of the most effective is mixup [Zhang et al, 2018] which interpolates multiple input output pairs

**Figure:** three photographs side by side: a red panda in the fork of a tree (left), a koala on a branch being offered leaves by a hand (right), and between them the two images blended semi-transparently over each other.

## Slide 90 — Augmentation (AutoAugment)

![Slide 90 — Augmentation (AutoAugment)](../images/16-compression-description-length-generalization/slide-90.jpg)

**Augmentation**

Since augmentations are domain-specific, some work try to automatically discover these augmentations (e.g. AutoAugment [Cubuk et al, 2018]). Open research question to remove domain dependence in a more satisfactory way

**Figure:** two pasted figures.

Left, a loop of four boxes: "The controller (RNN)" leads to "Sample a strategy S (Operation type, probability and magnitude)", then "Train a child network with strategy S to get validation accuracy R", then "Use R to update the controller", and back to the controller.

Right, a grid of one photograph of a stone building with a bell gable against a cloudy sky. Rows "Batch 1", "Batch 2", "Batch 3"; columns "Original" and "Sub-policy 1" to "Sub-policy 5", showing rotations and colour changes that differ from batch to batch. Under each sub-policy column are its two operations:

| Sub-policy 1 | Sub-policy 2 | Sub-policy 3 | Sub-policy 4 | Sub-policy 5 |
| --- | --- | --- | --- | --- |
| Equalize, 0.4, 4 | Solarize, 0.6, 3 | Posterize, 0.8, 5 | Rotate, 0.2, 3 | Equalize, 0.6, 8 |
| Rotate, 0.8, 8 | Equalize, 0.6, 7 | Equalize, 1.0, 2 | Solarize, 0.6, 8 | Posterize, 0.4, 6 |

**Printed slip:** "some work try" for "some works try" or "some work tries".

## Slide 91 — Augmentation (invariances)

**Augmentation**

If our models are compressing the original data, why does augmentation help?

One perspective is that augmentations give additional invariances that the compressor hasn’t inferred from the data

(for example, the class does not change when the label flips)

**Printed slip:** "when the label flips"; "when the image flips" appears to be meant.

## Slide 92 — Augmentation (invariant architectures)

![Slide 92 — Augmentation (invariant architectures)](../images/16-compression-description-length-generalization/slide-92.jpg)

**Augmentation**

Architectures can be designed to explicitly enforce this invariance. For example, common protein/molecule model architectures enforce invariance to 3D translation, 3D rotation, and permutation [Ngo et al, 2025].

**Figure:** two pasted charts and a diagram.

Charts: both axes logarithmic, y "Val Loss (log)"; x "PFLOPs (C)" (left, ticks $10^{-1}$, $10^1$, $10^3$) and "GPU Hours (H)" (right, ticks $10^{-1}$, $10^1$). Four series, points with dashed fitted lines, under a shared legend: Unconstrained MPNN (purple), EGNN (orange), GemNet-OC (blue triangles), eSEN (red). Further legends: "Body Order $\nu$" (circle $\nu = 2$, triangle $\nu \ge 3$) and "Tensor Order $\ell$" (blue $\ell_ {max} = 0$, orange $\ell_ {max} = 1$, red $\ell_ {max} = 4$). All series fall as straight lines; the printed fits are:

| Series | Fit against PFLOPs | Fit against GPU hours |
| --- | --- | --- |
| Unconstrained MPNN | $L(C) = 0.93 C^{-0.14}$ | $L(H) = 0.75 H^{-0.21}$ |
| EGNN | $L(C) = 0.78 C^{-0.17}$ | $L(H) = 0.69 H^{-0.27}$ |
| GemNet-OC | $L(C) = 0.49 C^{-0.25}$ | $L(H) = 0.36 H^{-0.33}$ |
| eSEN | $L(C) = 0.70 C^{-0.40}$ | $L(H) = 0.36 H^{-0.45}$ |

The eSEN line is the steepest and ends lowest (≈0.05).

Diagram: a central red node $\mathbf{x}_ 0$ and four blue nodes $\mathbf{x}_ 1$, $\mathbf{x}_ 2$, $\mathbf{x}_ 3$, $\mathbf{x}_ 4$ at the corners. Each corner node sends a dotted arrow to its own green node $\psi(\cdot)$, which also receives a dotted arrow from $\mathbf{x}_ 0$ and sends a solid arrow into $\mathbf{x}_ 0$.

## Slide 93 — Augmentation (rotation equivariance)

![Slide 93 — Augmentation (rotation equivariance)](../images/16-compression-description-length-generalization/slide-93.jpg)

**Augmentation**

In vision, we can design creative architectures that enforce invariances of interest such as ignoring image angle [Tai et al, 2019]

**Figure:** a pasted paper figure. On the left, "input ($\theta = \pi/2$)", a rotated handwritten digit. Then three plots of predicted angle $\hat{\theta}$ (y) against true angle (x), both from $-\pi$ to $\pi$, linear, each with a dotted diagonal and one blue curve:

- (a) "standard CNN (10k)": nearly flat just below 0, with a dip to about $-5\pi/8$ near $-\pi/2$ and a smaller dip near $\pi/2$.
- (b) "standard CNN (50k)": follows the diagonal roughly between $-\pi/4$ and $\pi/2$; elsewhere it departs from it.
- (c) "equivariant CNN (10k)": runs parallel to the diagonal, offset above it, wrapping from $\pi$ to $-\pi$.

> *Figure 1.* **Sample complexity for predicting rotations.** Predicted rotation angles vs. true angles for a rotated MNIST digit (left). The predictions of a self-consistent pose predictor will be parallel to the diagonal (dotted line). **(a)** After training with 10k rotated examples, a pose prediction CNN is not self-consistent; **(b)** with 50k rotated examples, it is only self-consistent over a limited range of angles. In contrast, **(c)** a rotationally-equivariant CNN outputs self-consistent predictions after 10k examples (with small error due to interpolation and boundary effects). There is a nonzero bias in $\hat{\theta}$ since the pose labels are latent and there is no preferred image orientation.

## Slide 94 — Augmentation as spectral clustering

**Augmentation as spectral clustering**

Data augmentation can induce these invariances/equivariances more conveniently without modifying the architecture, objective, or optimizer

When we use a data augmentation, what structure is the model learning?

One perspective from contrastive learning: representations are implicitly performing spectral clustering [HaoChen et al, 2022]

## Slide 95 — Detour: contrastive learning (diagram)

![Slide 95 — Detour: contrastive learning (diagram)](../images/16-compression-description-length-generalization/slide-95.jpg)

**Detour: contrastive learning**

Contrastive learning is an unsupervised algorithm to learn meaningful representations for downstream tasks. These embeddings can then be used for downstream tasks with relatively limited labels (self-supervised learning)

**Figure:** a two-part diagram split by a dashed line.

- Top: one image of a lightning bolt goes through "augmentations" into two altered copies; each passes through $f$ to an "embedding"; a green arc joins the two embeddings, "push embeddings closer".
- Bottom: a lightning-bolt image and a cloud image each go through "augmentations", then $f$, to an "embedding"; a red arc joins them, "push embeddings farther".

## Slide 96 — Detour: contrastive learning (spectral contrastive loss)

**Detour: contrastive learning**

Dominant algorithm is SimCLR [Chen et al, 2020]. A modified version of SimCLR minimizes the following spectral contrastive loss: upweight similarity from same class, downweight similarity from different classes

$$\mathcal{L}(f) = -2 \cdot \mathbb{E}_ {x, x^{+}} \left[ f(x)^{\top} f(x^{+}) \right] + \mathbb{E}_ {x, x^{-}} \left[ \left( f(x)^{\top} f(x^{-}) \right)^{2} \right],$$

## Slide 97 — Spectral clustering (similarity graph)

**Spectral clustering**

What embeddings does self-supervised learning find? To understand this, we first build a similarity graph between all possible data points

**Figure:** an empty 6 by 6 grid, with the first three columns and the first three rows labelled $x_1$, $x_2$, $x_3$.

## Slide 98 — Spectral clustering (similarity from augmentation)

![Slide 98 — Spectral clustering (similarity from augmentation)](../images/16-compression-description-length-generalization/slide-98.png)

**Spectral clustering**

We will define a similarity metric between points as a function of the data augmentation: what is the likelihood the augmentation generated both points?

**Figure:** the grid of slide 97 with a white callout pointing at one cell (row $x_3$, between the first and third columns, about column $x_2$) and containing:

$$w_{xx'} := \mathbb{E}_ {\bar{x} \sim \mathcal{P}_ {\overline{\mathcal{X}}}} \left[ \mathcal{A}(x \mid \bar{x}) \mathcal{A}(x' \mid \bar{x}) \right]$$

## Slide 99 — Spectral clustering (high-dimensional embeddings)

![Slide 99 — Spectral clustering (high-dimensional embeddings)](../images/16-compression-description-length-generalization/slide-99.png)

**Spectral clustering**

After we define this relationship, we get an embedding for each point. However, this embedding can be very high dimensional (even infinite-dimensional)

**Figure:** the same labelled grid, with three white horizontal bars over the rows $x_1$, $x_2$, $x_3$, each extending past the right edge of the grid.

## Slide 100 — Spectral clustering (low-rank approximation)

**Spectral clustering**

Therefore, for each point we would like to perform a low-rank approximation to keep low-dimensional embeddings per point.

**Figure:** the grid is now 6 rows by 3 columns, with no column labels; the white bars over rows $x_1$, $x_2$, $x_3$ span only the three columns.

## Slide 101 — Spectral clustering (core theorem)

![Slide 101 — Spectral clustering (core theorem)](../images/16-compression-description-length-generalization/slide-101.jpg)

**Spectral clustering**

Core theorem: Up to normalization, the loss minimizer of the spectral contrastive loss outputs embeddings equivalent to the low-rank approximation of the similarity graph [HaoChen et al, 2022]

$$\mathcal{L}(f) = -2 \cdot \mathbb{E}_ {x, x^{+}} \left[ f(x)^{\top} f(x^{+}) \right] + \mathbb{E}_ {x, x^{-}} \left[ \left( f(x)^{\top} f(x^{-}) \right)^{2} \right],$$

$$w_{xx'} := \mathbb{E}_ {\bar{x} \sim \mathcal{P}_ {\overline{\mathcal{X}}}} \left[ \mathcal{A}(x \mid \bar{x}) \mathcal{A}(x' \mid \bar{x}) \right]$$

**Figure:** beside the two equations, the 6 by 3 grid of slide 100.

## Slide 102 — Spectral clustering (new relationship structure)

**Spectral clustering**

Therefore, we can reason about data augmentation implicitly defining a new relationship structure over the data points.

$$\mathcal{L}(f) = -2 \cdot \mathbb{E}_ {x, x^{+}} \left[ f(x)^{\top} f(x^{+}) \right] + \mathbb{E}_ {x, x^{-}} \left[ \left( f(x)^{\top} f(x^{-}) \right)^{2} \right],$$

$$w_{xx'} := \mathbb{E}_ {\bar{x} \sim \mathcal{P}_ {\overline{\mathcal{X}}}} \left[ \mathcal{A}(x \mid \bar{x}) \mathcal{A}(x' \mid \bar{x}) \right]$$

**Figure:** the same grid and equations as slide 101.

## Slide 103 — Summary (data)

**Summary**

When constrained by data, we should keep around as much data as we can

Since models are not optimal compressors, we can generate meaningful data with domain-specific data augmentations that introduce additional information

## Slide 104 — Overall summary

**Overall summary**

Algorithmic Information Theory gives us useful intuitions for designing algorithms (even if the actual suggestions are not practical)

We can (sometimes) improve optimization through minimizing sharpness

We can (sometimes) improve architecture through maximizing expressivity with fixed description length

We can (sometimes) improve data through filtering less and generating more
