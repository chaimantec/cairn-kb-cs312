# Lecture 11 — Compression, Description Length & Generalization

Suhas Kotha, Stanford CS312, Fall 2026 (Tuesday, November 17) ·
[video](https://www.youtube.com/watch?v=OonbF37KGXA) (75 min) ·
[slides (PDF)](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf) ·
[slide-by-slide text](../raw/slides/16-compression-description-length-generalization.md) ·
[transcript](../raw/transcripts/16-compression-description-length-generalization.md)

**What this lecture establishes.** The second generalization lecture offers one mental model for learning from limited data:
*learning is compression*. A crash course in information theory shows that the cross-entropy loss is the number of bits a model needs to
describe the data. Kolmogorov complexity then measures how simple a string or a distribution is, and combining it with Bayes' rule gives
Solomonoff induction, a predictor that would learn far faster than our models do but cannot be computed. What survives in practice is the
minimum description length principle: minimize the loss plus the length of the model's own description. The second half uses this as a source
of ideas. In architecture, spend more computation without lengthening the description (looping, smaller vocabularies, pause tokens). In
optimization, prefer flat minima, which take fewer bits to write down (small batches, high learning rates, SAM). In data, keep everything
instead of filtering, and augment, because real models are not optimal compressors. The theory is for inspiration, not proof.

This is the course's Lecture 11 and the sixteenth recording in the catalog. The deck is titled "Generalization Lecture 2 — Compression".
Slide N is PDF page N. Timestamps (≈M:SS) point into the video and the
[transcript](../raw/transcripts/16-compression-description-length-generalization.md). Most results are from papers shown on the slides; the
papers themselves were not read for this page.

## Contents

1. [Three ideas left over from last week](#three-ideas-left-over-from-last-week)
2. [Information theory: codes and distributions](#information-theory-codes-and-distributions)
3. [Entropy, cross-entropy and the training loss](#entropy-cross-entropy-and-the-training-loss)
4. [Kolmogorov complexity](#kolmogorov-complexity)
5. [The shortest program is a near-optimal code](#the-shortest-program-is-a-near-optimal-code)
6. [Solomonoff induction](#solomonoff-induction)
7. [Minimum description length](#minimum-description-length)
8. [Architecture: runtime against description](#architecture-runtime-against-description)
9. [Looping and mixtures of experts](#looping-and-mixtures-of-experts)
10. [More compute per token](#more-compute-per-token)
11. [Optimization: why flat minima are short](#optimization-why-flat-minima-are-short)
12. [Lowering sharpness in practice](#lowering-sharpness-in-practice)
13. [Data: filter less](#data-filter-less)
14. [Data: augment](#data-augment)
15. [Why augmentation helps](#why-augmentation-helps)
16. [What contrastive learning learns](#what-contrastive-learning-learns)
17. [Summary](#summary)
18. [Questions from the class](#questions-from-the-class)

## Three ideas left over from last week

[Lecture 10](15-regularization-fine-tuning-limited-data.md) listed five ways to extract value from limited data and covered two of them,
regularization and fine-tuning. This lecture takes the other three: sharpness (optimization), description length (architecture), and
procuring more data by filtering and augmentation (slides 2–3, ≈0:05–0:51). All three hang on one theme, compression, which has two branches
of mathematics behind it: information theory, the statistical view, and Kolmogorov complexity, the algorithmic view (≈1:36–2:21).

Kotha is clear about the status of what follows. These fields "don't literally give you the exact correct algorithm to run, but they often
give very good inspiration" (≈2:21). Ilya Sutskever's talk "An Observation on Generalization" is recommended as a more high-level version of the
same story (slide 6, ≈3:08). And the mathematics is deliberately loose: semimeasures, computability and constants are ignored (slide 7, ≈3:57).

## Information theory: codes and distributions

Claude Shannon developed information theory at Bell Labs in 1948 to answer a practical question: how many bits does it take to send a
message from A to B (slide 9, ≈4:43–5:29)?

![Slide 10 — Information Theory Primer](../raw/images/16-compression-description-length-generalization/slide-10.png)

*Slide 10 — the setting: A turns the symbols ABACD into a string of bits, and B must recover them without any marks between the symbols. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

Take a distribution $P$ over four symbols A, B, C, D with probabilities 1/2, 1/4, 1/8 and 1/8. A *code* $f$ maps each symbol to a string of
bits, its codeword, and the aim is the smallest expected length $\mathbb{E}_ {x \sim P}[\thinspace \lvert f(x) \rvert \thinspace ]$, with no
separators between codewords (slide 10, ≈5:29–6:17). The class works towards the answer (≈7:05–9:28):

| Symbol | Probability | Fixed length (slide 11) | A student's first try | Prefix-free (slide 13) |
| --- | --- | --- | --- | --- |
| A | 1/2 | 00 | 0 | 0 |
| B | 1/4 | 01 | 1 | 10 |
| C | 1/8 | 10 | 10 | 110 |
| D | 1/8 | 11 | 11 | 111 |
| Expected length | | 2 bits | cannot be decoded | 1.75 bits |

The first try fails because "10" could mean BA or C (≈7:55–8:42). The last code works because it is **prefix-free**: no codeword is the start of
another, so B always knows where a symbol ends (slide 13, ≈9:28).

The lengths follow a rule. A symbol of probability $p$ gets about $-\log p$ bits: 1 bit for 1/2, 3 bits for 1/8 (slide 14, ≈10:14). The rule
also runs backwards, and this is the idea the rest of the lecture rests on. *Any* prefix-free code with lengths $s_i$ implies a distribution, the
one for which those lengths would be best (slide 15, ≈10:59):

$$q_i \propto \exp(-s_i)$$

So choosing a code and choosing a probability model are the same act. (The slide writes $\exp$; for lengths in bits the base is 2, as in
the $2^{-K(x)}$ used later. Slide 14 also prints the length as $-\log \lceil p_i \rceil$, where rounding up the length,
$\lceil -\log p_i \rceil$, is evidently meant.)

## Entropy, cross-entropy and the training loss

**Shannon's source coding theorem** says how good a code can be (slides 16–18, ≈10:59–12:31):

$$H(P) \le \mathbb{E}_ {x \sim P}[\thinspace \lvert f(x) \rvert \thinspace ] \le H(P) + 1, \qquad H(P) = \mathbb{E}_ {x \sim P}[-\log P(x)]$$

The left inequality holds for every code: nobody beats the *entropy* $H(P)$. The right one says that some code comes within one bit of it. Entropy
therefore ties together two things, how random a distribution is and how hard its samples are to compress (slide 19, ≈12:31).

What if the code is not the best one? It implies some other distribution $Q$, and its expected length is the *cross-entropy*
$H(P, Q) = \mathbb{E}_ {x \sim P}[-\log Q(x)]$ (slides 20–21, ≈13:20–14:08). That is the loss trained in every assignment so far: minimizing it means
minimizing "the amount of expected bits it takes to describe the data" (≈14:08). The excess over the best possible is the KL divergence
(slide 22, ≈14:55–15:41):

$$H(P, Q) - H(P) = \mathbb{E}_ {x \sim P}[\log P(x) - \log Q(x)] = KL(P \thinspace \Vert \thinspace Q)$$

Since $H(P)$ does not depend on the model, lowering the cross-entropy, lowering the KL divergence and compressing the data better are one and
the same (slide 23). See [information theory and compression](information-theory-and-compression.md).

## Kolmogorov complexity

Shannon's view needs a distribution. The algorithmic view asks how far a *single* string can be compressed, wherever it came from (slide 25, ≈16:28).
Let a Turing machine be a function that takes a program $h$, itself a string of bits, and outputs a string $x$; think of the Python
interpreter. Valid programs are prefix-free, and a *universal* machine $U$ can simulate any other machine given its description (slide 26, ≈17:15).

![Slide 26 — Complexity Theory Primer](../raw/images/16-compression-description-length-generalization/slide-26.png)

*Slide 26 — all the lecture needs from a Turing machine: a program h goes in, an output x comes out. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

The **Kolmogorov complexity** of $x$ is the length of the shortest program that produces it (slide 27, ≈18:03):

$$K(x) = \min_h \lbrace \lvert h \rvert : U(h) = x \rbrace$$

A long run of zeros, or 010101…, has low complexity, because a short loop prints it. A randomly generated string almost always has high
complexity: there is no pattern to exploit, so the program has to contain the string itself (slide 28, ≈18:03–18:50).

Does the answer depend on the machine? Only by a constant. If another machine $U'$ has a shorter program for $x$, then $U$ can simulate $U'$,
so $K_U(x) \le K_ {U'}(x) + \lvert U' \rvert$ (slide 29, ≈18:50–19:37). The machine can be ignored from here on.

A distribution has a complexity too: $K(P)$ is the length of the shortest program that evaluates its likelihood, taking $x$ and returning $P(x)$
(slide 30, ≈19:37–20:22).

## The shortest program is a near-optimal code

Now the two views meet. Suppose we send each sample as its shortest program, without ever asking which distribution it came from. How many bits
does that cost on average? The **algorithmic coding theorem** answers (slide 31, ≈20:22–21:52):

$$H(P) \le \mathbb{E}_ {x \sim P}[K(x)] \le H(P) + K(P) + O(1)$$

The lower bound is Shannon's: no code beats the entropy (slide 32). The upper bound is the surprise. The price of not knowing $P$ is at most
$K(P)$ bits, a constant however many bits the samples themselves need. In that sense the shortest program is a *universal compressor*.

The proof needs one program that is short enough (slides 33–34, ≈22:38–23:25). Write down $P$, which takes $K(P)$ bits; add a fixed routine that builds
the prefix-free code for $P$, which takes $O(1)$ bits; then encode $x$ with that code, which takes $-\log P(x)$ bits. The shortest program can only be shorter:

$$K(x) \le -\log P(x) + K(P) + O(1)$$

Averaging over $x$ gives the theorem (slide 35).

![Slide 34 — Algorithmic Coding Theorem](../raw/images/16-compression-description-length-generalization/slide-34.png)

*Slide 34 — the whole proof in one bar: describe the distribution, add a fixed code builder, then encode the sample under it. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

By the code–distribution correspondence, this code implies a distribution proportional to $2^{-K(x)}$, the **universal distribution** (slide 35, ≈23:25). It can
also be written, up to constants, as a mixture over every computable distribution $P_i$, each weighted by its simplicity (slide 36, ≈24:13):

$$2^{-K(x)} \approx \sum_i 2^{-K(P_i)} \thinspace P_i(x)$$

(Slide 36 prints this as an upper bound with an added $O(1)$, and says that the representations are "equivalent up to constants"; the $\approx$ here stands for that
phrase.) The weights form a prior that favours simple distributions over complex ones (≈24:59).

## Solomonoff induction

Learning is not compressing past data but predicting the next item: having seen a sequence of bits $S$ from an unknown program, what comes next (slides 38–39, ≈24:59)?
Two old principles apply. **Occam's razor** says to pick the simplest theory consistent with the observations (slide 40). **Bayes' rule** says to
weigh each hypothesis by its prior times how likely it makes the data (slide 41, ≈25:45). *Solomonoff induction*, from 1964, combines them. The hypotheses are all possible
programs, and the prior is $2^{-K}$ (slides 42–43, ≈25:45–27:16):

$$P(P_i \mid S) = \frac{P_i(S) \thinspace 2^{-K(P_i)}}{\sum_j P_j(S) \thinspace 2^{-K(P_j)}}, \qquad P(0 \mid S) = \sum_i P_i(0 \mid S) \thinspace P(P_i \mid S)$$

The first formula scores each hypothesis by evidence and simplicity; the second averages their predictions for the next bit. (Slide 43 prints
$K(H_i)$ in the exponents, for the same hypotheses.)

How good is it? The true $P$ is one of the terms in the mixture, and dropping all the others can only raise the loss (slide 44, ≈27:16–28:04):

$$\mathbb{E}_ {x \sim P}\left[-\log \sum_i 2^{-K(P_i)} P_i(x)\right] \le \mathbb{E}_ {x \sim P}\left[-\log \left(2^{-K(P)} P(x)\right)\right] = K(P) + H(P)$$

No predictor gets below $H(P)$, so the avoidable error is at most $K(P)$ bits *in total*, however many predictions are made. Over $n$ predictions that is $K(P)/n$ each
(slide 45, ≈28:52). (Slides 44–45 label the left side as a KL divergence; as Kotha says while presenting it, it is a cross-entropy, ≈28:04. The KL divergence of slide 22 would subtract $H(P)$ and
leave $K(P)$.)

Compare that with real training. Last week's three recipes have losses that fall like $D^{-0.23}$ or $D^{-0.24}$ towards an asymptote as the number of tokens $D$ grows (slide 45;
[Lecture 10](15-regularization-fine-tuning-limited-data.md#does-it-hold-at-more-data) shows the chart). In Kotha's words, to halve the error "you have to 16x your samples" (≈28:52), where a $1/n$ rate would
need only twice as many.

## Minimum description length

Solomonoff induction is "by definition incomputable" (≈29:41). But its idea can be turned into an objective. For a model $h$ with distribution $Q_h$, minimize
the loss and the description together (slides 46–47, ≈29:41–30:29):

$$\text{MDL}(h) = H(P, Q_h) + K(Q_h)$$

This is the **minimum description length** (MDL) principle. Solomonoff induction shows that the best value is at most $H(P) + K(P)$ (slide 46). A student notes that
this looks like regularization, and it is: training loss plus a penalty on complexity. What is new is where the penalty comes from. Last week regularizers seemed "pulled
out of thin air"; here there is "a very concrete prescription" for them: minimize the description length of the function (≈30:29–31:16). Each way of measuring description length gives a different regularizer,
to be tried empirically.

**Weight decay** is the first example. If the length of the description is measured by the norm of the parameters $\theta$, the objective becomes (slide 48, ≈31:16–32:03)

$$L(\theta) = H(P, Q_\theta) + \theta^2 / 2$$

Van Camp and Hinton (1993), quoted on the slide, show that this is the cost of encoding the weights and the data misfits with Gaussians of fixed
width, and call the success of weight decay "a vindication of this crude MDL approach". See
[minimum description length](minimum-description-length.md) and [weight decay and the effective learning rate](weight-decay-and-effective-learning-rate.md).

## Architecture: runtime against description

Take the principle literally: how should one shorten the description of an architecture (slide 50, ≈32:50)? The obvious measure, the parameter count, is a poor one, for two reasons seen
last week (slide 51, ≈32:50–33:37). Larger models keep generalizing better, both in ridge regression and in language models. And an ensemble of
eight 300M models can be [distilled](15-regularization-fine-tuning-limited-data.md#distillation) into a single 300M model that keeps almost all of the gain, so the function it computed was much simpler than its 2.4 billion parameters suggest.

An observation credited to Minhak separates two things that the parameter count mixes up. More parameters mean a longer *description* and also a longer
*runtime*: more computation at inference (slide 52, ≈33:37–34:23). Solomonoff induction charges for the first and lets programs run as long as they like. So the goal becomes
"maximize runtime subject to description length" (slide 53): high-capacity architectures with a short description (≈34:23–35:09).

![Slide 53 — Motivating description length](../raw/images/16-compression-description-length-generalization/slide-53.png)

*Slide 53 — left, adding parameters raises runtime and description together; right, the axis we want, where only the runtime grows. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

The framework then makes predictions along three axes: depth, width and sequence length (slide 54, ≈35:09).

## Looping and mixtures of experts

**Looping** runs the same layer several times, so the description stays that of one layer while the runtime grows (slide 55, ≈35:09).

![Slide 55 — Looping](../raw/images/16-compression-description-length-generalization/slide-55.png)

*Slide 55 — six different layers (left) against one layer used six times (right): the same runtime, a sixth of the description. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

In one-pass training it always hurt: on the course's model, looped cores lost about 0.04, 0.07 and 0.13 at two, three and six passes (slide 56, the chart of the
[Quiz 5 review](14-depth-width-looped-transformers-moe-quiz.md)). When data is repeated, the conclusion changes. In Chen et al. (2026), the model without looping is as good as any at low compute, but it overfits
first: its loss stops falling near 3.47 and rises again, while models with more loops keep improving, to about 3.38. The best loop count rises with the compute budget, and at a loss of
about 3.40 scaling the loop count reaches the same loss with 2.2 times less compute (slide 57, ≈35:54–36:40).

![Slide 57 — Looping](../raw/images/16-compression-description-length-generalization/slide-57.jpg)

*Slide 57 — with repeated data: top, one loop (black) turns back up first, while higher loop counts (lighter) keep falling; bottom, choosing the loop count at each budget beats never looping. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

**Mixture of experts** (MoE) is the opposite trade: a fixed runtime and a longer description, since only some of the stored parameters are active for each token (slide 58, ≈36:40–37:27).

![Slide 58 — Mixture of Experts](../raw/images/16-compression-description-length-generalization/slide-58.png)

*Slide 58 — both models activate the same amount per token; the MoE stores far more (dark). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

Again the one-pass result points the other way: four experts improve the course's model from 2.9318 to 2.8916 (slide 59). But there is "(limited) evidence" that MoEs tolerate fewer repetitions
(slide 60, ≈37:27). In Jha et al. (2026), with compute and active parameters matched, sparser models are better when data is seen once or a few times, but at 32 repetitions the order flips: the
sparsest model measured there has a loss near 7.0, against about 5.3 for the dense one. With dropout of 0.4 the ranking no longer flips: sparser stays better throughout. Kotha is cautious about that panel, since dropout seems to hurt the dense model as well, "so I don't know how meaningful this is" (≈38:13).

![Slide 60 — Mixture of Experts](../raw/images/16-compression-description-length-generalization/slide-60.jpg)

*Slide 60 — left, without dropout, the sparser models (green) go from best to worst as data is repeated up to 32 times; right, with dropout 0.4 the order holds, but every model starts from a higher loss. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

The assignment revisits both ideas with data efficiency in mind, and "It's not necessarily going to be the exact same as the slides" (slide 61, ≈38:13–38:59).

## More compute per token

The third axis is the sequence: spend more computation on each token of text (slide 62, ≈38:59). The lecture lists three "kind of naive" ways.

![Slide 62 — Sequence dimension](../raw/images/16-compression-description-length-generalization/slide-62.png)

*Slide 62 — the same three tokens, with more computation (longer arrows) between them. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

**1. A smaller vocabulary.** With smaller tokens the same text takes more forward passes, so more compute goes into the same number of bits (≈39:45–40:30). A blog post by Chai (2026) trains a fixed 300M model for the
same total number of bytes on varying amounts of unique text (slide 63). In a single pass the largest vocabulary, 128K, is best. At about eight passes all four sizes tie. With still less unique data, a 32K vocabulary beats 128K:
about 1.96 against 2.14 bits per byte at the smallest dataset. (Only those two sizes were measured there.) Work on compute-efficient training says the reverse, that vocabularies should grow with compute. Kotha finds the experiments not "very rigorous" (≈38:59–39:45).

![Slide 63 — Method #1: Tokenization](../raw/images/16-compression-description-length-generalization/slide-63.jpg)

*Slide 63 — left, with little unique data (left end) the 32K vocabulary (purple) beats 128K (red); right, a close-up of 1 to 8 passes, where the order reverses. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

**2. Pause tokens.** Insert placeholder tokens that give the model extra steps before it must answer, much like looping (slide 64, ≈41:17). Goyal et al. (2024) report gains when a model is both pre-trained and fine-tuned with them; whether it helps
pre-training itself is open.

![Slide 64 — Method #2: Pause tokens](../raw/images/16-compression-description-length-generalization/slide-64.jpg)

*Slide 64 — left and middle, ordinary inference against inference with three pause tokens (orange) whose outputs are ignored; right, accuracy on two tasks, highest when pauses are used in pre-training and fine-tuning (blue). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

**3. Chain of thought.** Let the model choose the extra tokens itself. Quiet-STaR (Zelikman et al. 2024) samples a short thought before a prediction and rewards it if it makes the real next text more likely (slide 65, ≈42:02).
The idea is "wildly successful for reinforcement learning and post-training", and again open for pre-training.

![Slide 65 — Method #3: Chain of Thought](../raw/images/16-compression-description-length-generalization/slide-65.jpg)

*Slide 65 — Quiet-STaR: two sampled thoughts after "4 2 + 1 2 ="; the one that helps predict the next token is rewarded, the other discarded. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

## Optimization: why flat minima are short

[Lecture 6](08-sharpness-edge-of-stability-flat-minima.md) presented the folklore that flat minima generalize better, and sharpness as one of the few complexity measures that correlate with generalization (slides 67–68, ≈46:40–47:25).
Description length gives a reason. It is in fact the original one: Hochreiter and Schmidhuber argued for flat minima in 1997 from an MDL perspective (slide 69, ≈47:25–48:10).

![Slide 69 — Motivating sharpness - MDL](../raw/images/16-compression-description-length-generalization/slide-69.jpg)

*Slide 69 — the 1997 paper's own drawings of a flat and a sharp minimum. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

Describe a weight by repeatedly halving the range of possible values: bit 0 for the lower half, bit 1 for the upper, and so on. Stop as soon as every value left in the interval gives a low loss (slide 70, ≈48:10–48:57).

![Slide 70 — Motivating sharpness - MDL](../raw/images/16-compression-description-length-generalization/slide-70.png)

*Slide 70 — each further bit (0, 1, 0, 0) halves the range that the weight can lie in. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

A wide valley is hit after a few bits. A narrow one needs many, because being off by a little lands you at a high loss (slide 71, ≈48:57–49:42). So of two models with the same parameter count, the flatter has the shorter description.

![Slide 71 — Motivating sharpness - MDL](../raw/images/16-compression-description-length-generalization/slide-71.jpg)

*Slide 71 — two bits place the weight inside the flat valley (left); the sharp one (right) takes five. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

**Quantization** is the practical counterpart: a function is simpler if its weights can be stored at lower precision, say INT4 instead of FP32, with little added error (slide 72, ≈49:42–50:27).

![Slide 72 — Motivating sharpness - MDL](../raw/images/16-compression-description-length-generalization/slide-72.jpg)

*Slide 72 — quantization rounds precise weights (purple, FP32) to a few levels (red, INT4). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

For every tolerated error, then, a flat minimum needs fewer bits. If the goal is the smallest sum of error and description length, "flatter solutions are always going to dominate" (slide 73, ≈50:27).

![Slide 73 — Motivating sharpness - MDL](../raw/images/16-compression-description-length-generalization/slide-73.png)

*Slide 73 — description length against tolerated error: the flat minimum's curve (cyan) lies below the sharp one's (purple) throughout; the stars mark a trade-off chosen on each. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

## Lowering sharpness in practice

Three tools are considered: small batches, high learning rates and sharpness-aware minimization (slide 74, ≈51:14). The first two work through noise: a noisier, more oscillating optimizer bounces out of narrow valleys and settles in wide
ones (slide 75, ≈51:14–51:59).

![Slide 75 — Batch size and learning rate](../raw/images/16-compression-description-length-generalization/slide-75.png)

*Slide 75 — the same large steps climb out of a sharp valley (left) but settle in a flat one (right). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

**Batch size.** Keskar et al. (2016) compare small and large batches over 100 epochs. Large batches train more slowly but largely catch up on training accuracy. On test accuracy they never do (slide 76, ≈51:59–52:45).

![Slide 76 — Batch size empirics](../raw/images/16-compression-description-length-generalization/slide-76.jpg)

*Slide 76 — training accuracy (dashed) converges for small (blue) and large (red) batches; test accuracy (solid) keeps a gap in favour of small ones. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

Small batches also win in recent language-model runs (slide 77, ≈52:45–53:32). In one-pass training, Marek et al. (2025) find the lowest loss at batch size 1 for all four optimizers tested. That is not a data-limited setting. In the
infinite-compute setting, Min (2026) finds an optimum instead, a loss of 3.332 at a batch of 64 sequences, with smaller batches worse again. Kotha suspects part of that is Adam's $\beta_2$, which has to be re-tuned when the batch size changes.

![Slide 77 — Batch size empirics](../raw/images/16-compression-description-length-generalization/slide-77.jpg)

*Slide 77 — left, one pass: loss rises with batch size for every optimizer, fastest for SGD and slowest for Muon; right, repeated data: a U with its bottom at 64. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

**Learning rate.** Sharpness settles near $2/\eta$, where $\eta$ is the learning rate, so a higher peak rate means a flatter solution; see [edge of stability](edge-of-stability.md). The schedule matters too, for instance not decaying (slide 78, ≈54:23). (The slide says these
induce "high sharpness"; by this argument and the spoken explanation, they lower it.) How schedules affect generalization is left to the assignment.

**Sharpness-aware minimization** (SAM) lowers sharpness directly, and helps most with noisy labels (slide 79, ≈55:15); the results are on
[flat minima and SAM](flat-minima-and-sam.md). There is more than one sharpness: the worst case over small perturbations, which corresponds to the top Hessian eigenvalue, or the average case. Wen et al. (2022) argue that SAM
may be minimizing a different one from the one it was designed for (slide 79). Which to prefer is an empirical question.

**A caveat.** Sharpness is "not the end all, be all": it depends on how the model is parametrized (Dinh et al. 2017), and it can correlate *negatively* with generalization (Andriushchenko et al. 2023) (slide 80, ≈56:06).

## Data: filter less

If data is limited, throw none away, and make more (slide 82, ≈56:54). Standard practice does the opposite. DCLM, the data used in this course, starts from the raw web and removes non-English pages, repeated text and whatever a quality classifier scores low, until about 1.4% of the
documents remain (slide 83, ≈56:54–57:41); the diagram is on [the d8 model page](d8-model-organism.md#data).

That suits a compute-limited run, which will see each document at most once and may as well see the best. When data is the limit, it is "better to compress everything" (slide 84, ≈57:41–59:12):

- **CLIP** (Goyal et al. 2025). From a pool of 128M samples, training on the filtered tenth is better early on. After about 450M samples seen, that is, after enough repetition, the unfiltered pool overtakes it. (Kotha describes the sizes a little
  differently at ≈57:41–58:26; these are from the caption on the slide.)
- **Language models** (Mohri et al. 2026). On a pool of 670M Common Crawl tokens and five filtered subsets, filtering wins for small models even with repetition. For models of 330M parameters and more, the unfiltered pool reaches the lowest loss after enough steps,
  even when measured on high-quality text.

![Slide 84 — Filtering](../raw/images/16-compression-description-length-generalization/slide-84.jpg)

*Slide 84 — left, CLIP accuracy: no filtering (blue) passes the filtered set (green) late in training; right, the unfiltered pool (black) is among the worst for a 15M model and reaches the lowest loss at 330M and 1B. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

The compression view explains it: an optimal compressor cannot be hurt by extra data points. It takes whatever useful bits they contain (≈59:12).

## Data: augment

Is that all? If the algorithm compresses everything it is given, further processing should be pointless (slide 85, ≈59:57). This is the **data processing inequality**. With *mutual information* $I(Y, X) = H(Y) - H(Y \mid X)$, which measures how much
knowing $X$ helps to predict $Y$, no deterministic function $f$ of the data can add any (slide 86, ≈59:57–1:01:30):

$$X' = f(X) \implies I(Y, X') \le I(Y, X)$$

"But empirically, this is just completely violated" (≈1:01:30). Recolour, rotate or crop the images, and models do better (slide 87). The inequality itself still holds. What fails is the assumption behind the intuition: our models "are not optimal compressors", so the
same information in another form can still teach them something (≈1:01:30–1:02:17).

Augmentation is one of the most popular tricks on image benchmarks. On the slide's example, random flips raise test accuracy, and random crops raise it further. It also changes how long one can train. On real data alone, a model levels off or overfits; with augmentation, it can go on improving (slide 88, ≈1:02:17–1:03:04).

![Slide 88 — Augmentation](../raw/images/16-compression-description-length-generalization/slide-88.jpg)

*Slide 88 — left, test accuracy with no augmentation (blue), flips (orange) and crops plus flips (green); right, on a dataset of 1.5M tokens, accuracy with an "8b generator" (purple) keeps rising as training goes on, where standard training (black) stalls. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

Some augmentations are, in Kotha's word, "cursed". *Mixup* averages two images of different classes, and averages their labels too, so that the target becomes half one class and half the other. It makes no visual sense, and it is among the most effective of all
(slide 89, ≈1:03:04–1:04:35).

![Slide 89 — Augmentation](../raw/images/16-compression-description-length-generalization/slide-89.jpg)

*Slide 89 — mixup: a red panda and a koala, and between them their average, trained on as half of each. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

The weakness is that good augmentations are specific to a domain, and even to a task: jittering for images, rephrasing for text. Nothing here works out of the box the way transformers do (≈1:04:35–1:05:21). AutoAugment (Cubuk et al. 2018) trains a controller to search for good
policies, but in Kotha's view hand-made ones "still do pretty well", and a method that needs no domain knowledge remains an open problem (slide 90, ≈1:05:21–1:06:07).

![Slide 90 — Augmentation](../raw/images/16-compression-description-length-generalization/slide-90.jpg)

*Slide 90 — AutoAugment: a controller proposes a strategy, a small network is trained with it, and its accuracy updates the controller; right, examples of the policies it found. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

## Why augmentation helps

It is often called a form of regularization, which is true but not specific (≈1:06:07). A sharper answer is that an augmentation tells the model an *invariance* it has not worked out from the data, such as that flipping an image does not change its class
(slide 91, ≈1:06:07–1:06:53).

The same knowledge can be built into the architecture. Models of molecules and proteins can be made invariant to moving, rotating and renumbering the atoms, and scale better for it, even though a general model could in principle learn this from data (slide 92, ≈1:06:53–1:07:40).

![Slide 92 — Augmentation](../raw/images/16-compression-description-length-generalization/slide-92.jpg)

*Slide 92 — validation loss against training compute for four molecular models: the unconstrained network (purple) improves most slowly, with exponent −0.14, and eSEN (red) fastest, with −0.40. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

In vision, a network can be designed so that rotating the input provably rotates the prediction (slide 93, ≈1:07:40).

![Slide 93 — Augmentation](../raw/images/16-compression-description-length-generalization/slide-93.jpg)

*Slide 93 — predicted against true rotation of a digit: a standard CNN is wrong after 10k examples (a) and only partly right after 50k (b), while a rotation-equivariant one follows the diagonal after 10k (c). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

Such designs are "really involved". Augmentation gives the same kind of invariance without touching the architecture, the objective or the optimizer, which is why people like it (slide 94, ≈1:07:40–1:08:26).

## What contrastive learning learns

One setting makes the role of augmentation exact. *Contrastive learning* learns embeddings without labels: two augmentations of the same image should land close together, and augmentations of two different images far apart (slide 95, ≈1:08:26–1:09:12). The embeddings then serve downstream
tasks that have few labels (≈1:09:59).

![Slide 95 — Detour: contrastive learning](../raw/images/16-compression-description-length-generalization/slide-95.jpg)

*Slide 95 — top, two augmentations of one image pass through the same network f and are pulled together; bottom, two different images are pushed apart. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

The dominant algorithm is SimCLR. A variant that is easier to analyze minimizes the *spectral contrastive loss* (slide 96):

$$\mathcal{L}(f) = -2 \cdot \mathbb{E}_ {x, x^+}\left[f(x)^\top f(x^+)\right] + \mathbb{E}_ {x, x^-}\left[\left(f(x)^\top f(x^-)\right)^2\right]$$

where $f(x)$ is the embedding of $x$, $x^+$ is another augmentation of the same image and $x^-$ an augmentation of an unrelated one. (Slide 96 says "same class" and "different classes"; the talk explains the pairs as the same or a different image, ≈1:09:12.)

What does its minimizer look like? Imagine a table with a row and a column for every possible image. Fill it with the similarity that the augmentation defines: how likely is it that $x$ and $x'$ were both generated from the same real image $\bar{x}$ (slides 97–98, ≈1:09:59–1:11:33)?

$$w_{xx'} := \mathbb{E}_ {\bar{x}}\left[\mathcal{A}(x \mid \bar{x}) \thinspace \mathcal{A}(x' \mid \bar{x})\right]$$

where $\mathcal{A}(x \mid \bar{x})$ is the probability that augmenting $\bar{x}$ gives $x$.

![Slide 98 — Spectral clustering](../raw/images/16-compression-description-length-generalization/slide-98.png)

*Slide 98 — each cell of the infinite table holds the chance that both images are augmentations of one original. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

Each row is already a description of an image, by its relation to all the others, and would solve many downstream tasks, but it is infinitely long (slide 99, ≈1:12:19). So keep only a low-rank approximation, a few numbers per row (slide 100, ≈1:13:05). The theorem of HaoChen et al. is that, up to normalization, this is
exactly what the loss above finds: its minimizer is the low-rank approximation of the similarity table (slide 101, ≈1:13:05).

![Slide 101 — Spectral clustering](../raw/images/16-compression-description-length-generalization/slide-101.jpg)

*Slide 101 — the result: minimizing the contrastive loss (top formula) gives the truncated rows (left) of the similarity table defined by the augmentation (bottom formula). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

So the augmentation function really does add information. It says which data points are related, and "Without that augmentation function, this similarity graph doesn't exist" (slide 102, ≈1:13:51). See
[data filtering and augmentation](data-filtering-and-augmentation.md).

## Summary

- **Information theory.** The cross-entropy loss counts bits, and no model gets below the entropy.
- **Simplicity as a prior.** Weighting hypotheses by $2^{-K}$ would learn at a $1/n$ rate, but it cannot be computed. MDL, loss plus description length, is the usable form.
- **Architecture.** Increase runtime without increasing description. Looping, poor in one-pass training, can help when data repeats; for MoE there is limited evidence of the reverse.
- **Optimization.** Flat minima have shorter descriptions. Small batches, high learning rates and SAM all reach for them, with caveats.
- **Data.** Keep as much as possible, and present it in more than one form, because models are not optimal compressors (slides 103–104, ≈1:13:51–1:14:38).

## Questions from the class

- **Is minimizing description length just a form of regularization?** Yes, "exactly". What it adds is a principled way to *design* regularizers (≈30:29–31:16).
- **Is there a theory that also charges for runtime?** Yes: one can restrict all programs to a time bound and get similar results, but universal only over functions computable within a (smaller) bound. In practice both quantities go to infinity as models grow, and Kotha suggests thinking about their ratio: for a given
  description length, one wants the most runtime (≈42:48–44:19).
- **Why are pause tokens and chain of thought still open for pre-training? Have people not tried?** Papers often evaluate them on downstream benchmarks such as math, where chain of thought is known to help, which mixes up post-training gains with better pre-training. A clear win on held-out validation loss would be much more convincing (≈44:19–45:06).
- **Don't these architectures just use more test-time compute?** Yes, that is one way to see it (≈45:06). A student objects that nobody wants to pay for that when serving. The large compute may be needed only in training: afterwards the model can be distilled into a small one, and when data is the constraint this is close to a "free lunch" (≈45:06–46:40).
- **Is mixup's target half one class and half the other?** Yes: the two one-hot labels are averaged to 0.5 and 0.5 (≈1:03:50–1:04:35).
- **A question about the similarity table**, partly inaudible: it seems to ask whether the table is related to mutual information. Kotha thinks it is slightly different, though such a measure could be used instead (≈1:11:33).

## Related pages

[Information theory and compression](information-theory-and-compression.md) · [Kolmogorov complexity and Solomonoff induction](kolmogorov-complexity-and-solomonoff-induction.md) ·
[Minimum description length](minimum-description-length.md) · [Data filtering and augmentation](data-filtering-and-augmentation.md) · [Pre-training with limited data](data-constrained-pretraining.md) ·
[Flat minima and SAM](flat-minima-and-sam.md) · [Mixture of experts](mixture-of-experts.md) · [Depth versus width](depth-versus-width.md) ·
[Lecture 10](15-regularization-fine-tuning-limited-data.md), the session before · [Quiz 6 review](17-dropout-learning-rate-schedules-ema-quiz.md), the session after, which tests this material
