# Lecture 10 — Regularization & Fine-Tuning with Limited Data

Suhas Kotha, Stanford CS312, Fall 2026 (Thursday, November 12) ·
[video](https://www.youtube.com/watch?v=cCh44Igvlro) (77 min) ·
[slides (PDF)](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf) ·
[slide-by-slide text](../raw/slides/15-regularization-fine-tuning-limited-data.md) ·
[transcript](../raw/transcripts/15-regularization-fine-tuning-limited-data.md)

**What this lecture establishes.** Until now the course trained in a world of unlimited fresh data, where training loss and test loss
are the same thing. This lecture opens the generalization unit by taking the data away: what should you do when data is fixed and
compute is plentiful? Classical statistics answers with regularization, and its linear-regression toy shows both the old
bias-variance worry and why it fades (double descent, and ridge regression). The empirical half follows the paper *Pre-training
under infinite compute*, of which Kotha is an author: on 200M tokens, repeating data and adding parameters soon stop helping, but a
weight decay about 30 times the usual value turns parameter count into a clean power law, ensembles of independently trained models do
better still, the two combine, and together they are worth about five times more data. The functions these big models learn turn
out to be simple enough to distill into one small model. The last part turns to fine-tuning, the reason pre-training exists at all:
how much a pre-trained start is worth, how to hand over between the two stages, why forgetting is avoidable, and why diverse
pre-training is almost the only thing that improves out-of-distribution robustness.

This is the course's Lecture 10 and the fifteenth recording in the catalog. The deck is titled "Generalization Lecture 1 — Regularization
and fine-tuning". Every page prints its slide number, and it equals the PDF page, so "slide N" means page N. Timestamps (≈M:SS) point
into the video and the [transcript](../raw/transcripts/15-regularization-fine-tuning-limited-data.md). The experiments are on
language models of 150M to 1.4B parameters trained on 200M tokens of DCLM text, not on the course's own
[d8 model](d8-model-organism.md), and most come from papers by Kotha and others shown on the slides; the papers themselves were not read for this page.

> **Provenance flag.** Claude Opus 5.6 began this build: it downloaded the deck, fetched the captions, wrote the transcript edit and
> rendered the slide images, and started two Claude Sonnet 5.6 agents on the slides. Partway through, the session's model changed to
> Claude Opus 5.5; no notice text was shown. Claude Opus 5.5 checked the slide transcription and wrote this page and the topic pages
> built from it. The full record is in [BUILD_LOG.md](../BUILD_LOG.md).

## Contents

1. [Compute is growing, data is not](#compute-is-growing-data-is-not)
2. [Five ways to get more from limited data](#five-ways-to-get-more-from-limited-data)
3. [The statistician's view: bias and variance](#the-statisticians-view-bias-and-variance)
4. [Double descent](#double-descent)
5. [Explicit regularization: ridge](#explicit-regularization-ridge)
6. [The experiments: 200M tokens and infinite compute](#the-experiments-200m-tokens-and-infinite-compute)
7. [Repeating data and adding parameters](#repeating-data-and-adding-parameters)
8. [Regularized parameter scaling](#regularized-parameter-scaling)
9. [Is weight decay really regularization?](#is-weight-decay-really-regularization)
10. [Ensembles](#ensembles)
11. [Composing the recipes](#composing-the-recipes)
12. [Does it hold at more data?](#does-it-hold-at-more-data)
13. [Distillation](#distillation)
14. [Does validation loss carry over?](#does-validation-loss-carry-over)
15. [From pre-training to fine-tuning](#from-pre-training-to-fine-tuning)
16. [How much pre-training is worth](#how-much-pre-training-is-worth)
17. [Handing over between stages](#handing-over-between-stages)
18. [Catastrophic forgetting](#catastrophic-forgetting)
19. [Out-of-distribution robustness](#out-of-distribution-robustness)
20. [Summary and next week](#summary-and-next-week)
21. [Questions from the class](#questions-from-the-class)

## Compute is growing, data is not

Pre-training is expensive, so people usually ask for the best model at a fixed *compute* budget (slides 2–5, ≈0:05–1:37). Three
examples: Chinchilla's rule sets parameters $N$ and tokens $D$ in a 1:20 ratio, about 20 tokens per parameter, with no data repeated
(slide 3); a model meant to be cheap to serve is over-trained, at around 1:2000 (slide 4); and this course fixes both the model, at 30M
parameters, and the training budget, at 600M tokens (slide 5).

![Slide 3 — Compute-efficient pre-training, example 1](../raw/images/15-regularization-fine-tuning-limited-data/slide-3.jpg)

*Slide 3 — Chinchilla's curves: at each compute budget, loss against model size is a U, and the bottom of the U moves to larger models as compute grows. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

![Slide 4 — Compute-efficient pre-training, example 2](../raw/images/15-regularization-fine-tuning-limited-data/slide-4.jpg)

*Slide 4 — to reach the same loss, a smaller model (7B) needs a little more training compute than the compute-optimal 13B, and is then cheaper to serve. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

All of this assumes unlimited data. Every sample is fresh, so training loss *is* test loss and overfitting is impossible: one just
drives the loss down as fast as possible (slide 6, ≈1:37). Many domains do not work like that. Finance, personalization, agents and
robotics have few samples, and so does DNA, the setting of this unit's assignment (slide 7, ≈2:26). Even text runs short: the stock of
web text grows only about 3% a year (slide 8), while the compute spent on frontier pre-training grows about five times a year (slide 9,
≈3:11). Hence the unit's question: how should one train when constrained by data and willing to spend compute (slide 10, ≈3:59)?

![Slide 9 — Observation: compute continues to increase](../raw/images/15-regularization-fine-tuning-limited-data/slide-9.jpg)

*Slide 9 — left, projected dataset sizes (blue) meet the stock of web text (teal) around 2028; right, frontier training compute rising 6.7 times a year until 2018 and 4.2 times since. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

## Five ways to get more from limited data

Machine learning before the language-model era lived in this regime: MNIST and the Penn Treebank are small. Those papers lacked the
empirical rigor of scaling studies; they tried "a bajillion different algorithms" and reported tables of losses (slide 11, ≈3:59–4:46).
The field's accumulated principles are five (slide 12, ≈4:46–7:04):

1. **Regularization**, from statistics: a model that is too complex overfits limited data.
2. **Sharpness**, from optimization: the folklore that flatter minima generalize better, which "works kind of and not perfectly"; see [flat minima and SAM](flat-minima-and-sam.md).
3. **Description length**, from architecture: find the shortest explanation that fits the data.
4. **Conditioning on less related data**: fine-tuning and in-context learning.
5. **Procuring more related data**: augmentation and filtering, generating as much data as possible.

This lecture covers the first and the fourth; [Lecture 11](16-compression-description-length-generalization.md) takes the second, third and fifth (slide 13).

![Slide 11 — Classical machine learning](../raw/images/15-regularization-fine-tuning-limited-data/slide-11.jpg)

*Slide 11 — the small datasets of the old regime, MNIST digits and a Penn Treebank parse, next to a typical results table of that era: rows of perplexities, no scaling curves. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

## The statistician's view: bias and variance

Statistics analyzes regularization by writing down the data distribution and asking how each algorithm fares on it. The favourite toy
is linear regression (slide 15, ≈8:41–10:13). There are $n$ data points and $p$ parameters, drawn as

$$x^{(i)} \sim N(0, I_p), \quad \varepsilon^{(i)} \sim N(0, \sigma^2), \quad y^{(i)} = w^T x^{(i)} + \varepsilon^{(i)}$$

where $w$ is an arbitrary vector in $\mathbb{R}^p$ to be recovered, $x^{(i)}$ the inputs, $\varepsilon^{(i)}$ noise of variance
$\sigma^2$ and $y^{(i)}$ the labels. With fewer parameters than data points, $p \lt n$, the least-squares solution is
*ordinary least squares*, $w^\ast = (X^T X)^{-1} X^T y$, where the rows of $X$ are the inputs and $y$ stacks the labels. Kotha's point is
not the formula but that it exists in closed form (≈10:13).

With more parameters than data points, $p \gt n$, many solutions fit the training set exactly, and the question is which one
generalizes (slide 16, ≈10:59). With no other information, pick the simplest, and in linear regression the natural measure is the norm:
choose the smallest-norm solution that fits (≈11:45). Remarkably, nobody has to ask for it. Gradient descent started from zero converges
to exactly this minimum-norm interpolator, because its iterates never leave the row space of $X$ (slide 17, ≈11:45–12:31):

$$\hat{\beta} = \arg\min \left\lbrace \Vert b \Vert_2 : b \text{ minimizes } \Vert y - Xb \Vert_2^2 \right\rbrace = (X^T X)^{+} X^T y$$

where $(X^T X)^{+}$ is the pseudo-inverse. The algorithm, not the objective, chooses the solution. This is called *inductive bias* or
*implicit regularization*, and it is "a pretty important idea for deep learning" (≈12:31).

To vary the number of parameters without changing the problem itself, the lecture switches to a *latent space model*: a latent
$z^{(i)} \sim N(0, I_d)$ of fixed dimension $d$ generates both the input, $x^{(i)} \sim W z^{(i)}$ plus Gaussian noise in $\mathbb{R}^p$,
and the label, $y^{(i)} \sim \theta z^{(i)}$ plus Gaussian noise in $\mathbb{R}^1$ (slide 18, ≈13:17–14:02). The regression is still
from $x$ to $y$; a larger $p$ means more features to regress on.

Plot test loss against $p/n$ and it first falls and then rises steeply (slide 19, ≈14:02–14:48). On the left the model is too small to
represent the target. On the right, as $p$ approaches $n$, the model can fit anything, including the noise in the training set; at
$p = n$ exactly, the loss can be shown to be infinite (≈14:48–15:33). This is the **bias–variance trade-off**: error splits into
bias squared, how well the class can fit at all, and variance, the gap between test and training loss. More expressive models lower the
first and raise the second (slide 20, ≈15:33). The classical prescription is to choose a middle-sized model, with complexity measured by
PAC learning, VC dimension or Rademacher complexity (slide 21, ≈16:19).

![Slide 20 — Perspective from statistics - Bias Variance](../raw/images/15-regularization-fine-tuning-limited-data/slide-20.jpg)

*Slide 20 — left, the latent-space test loss falling and then shooting up as p approaches n; right, the textbook picture: bias² falls and variance rises with complexity, so total error is a U. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

## Double descent

"This is where you could stop as a statistician" (≈16:19). But keep increasing $p$ past $n$ and the loss comes down again, in this
same linear regression (slide 22, ≈16:19–17:06). The phenomenon is *double descent*. Past the threshold many solutions fit the data and
gradient descent picks the minimum-norm one, which generalizes better than the single solution forced on a model exactly at the
threshold. In the lecture's chart, test loss is about 7 at its first minimum near $p/n = 0.6$, off the chart at $p/n = 1$, and down to
about 2 at $p/n = 10$ (slide 22). Around 2018 to 2020 this was taken as the explanation of why deep learning can keep making models
larger (≈17:06–17:53).

![Slide 22 — Perspective from statistics - Double Descent](../raw/images/15-regularization-fine-tuning-limited-data/slide-22.jpg)

*Slide 22 — double descent: the loss spikes at p/n = 1 (dashed line) and then keeps falling, ending lower than the classical minimum on the left. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

## Explicit regularization: ridge

Implicit regularization is what the algorithm does unasked. If you know something about the problem, you can impose regularization
explicitly (≈17:53). Suppose the weights are believed small, drawn as $w \sim N(0, \tau^2 I_p)$. The optimal solution becomes
*ridge regression* (slide 23, ≈18:38):

$$w^\ast = (X^T X + (\sigma^2/\tau^2) I_p)^{-1} X^T y$$

If $\tau^2$ is small, the belief in small weights dominates; if it is large compared with the label noise, the penalty vanishes, and
$\tau^2 \to \infty$ is a flat prior (≈19:24). Unlike least squares, ridge has a unique solution for every $p$, so no implicit choice is
left to the algorithm (≈19:24–20:10).

Tune the ridge strength $\lambda$ at each size and "all of this double descent nonsense, it just goes away": the loss falls
monotonically in $p$, and at every size a tuned penalty beats none (slide 24, ≈20:10). Too much hurts too: the strongest penalty,
$\lambda = 100$, is worse than the rest almost everywhere. The two lessons for deep learning, where the right complexity measure is
unknown (slide 25, ≈20:56–21:43): training may carry an inductive bias that already minimizes the right kind of complexity, and one
should look for explicit regularizers that improve both performance and the cleanness of scaling. See
[bias, variance and double descent](bias-variance-and-double-descent.md).

![Slide 24 — Perspective from statistics - Explicit Regularization](../raw/images/15-regularization-fine-tuning-limited-data/slide-24.jpg)

*Slide 24 — ridge at several strengths: the unregularized curve (purple) spikes at p/n = 1, while λ = 0.1 to 10 fall smoothly; λ = 100 (red) over-regularizes. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

## The experiments: 200M tokens and infinite compute

The empirical half follows *Pre-training under infinite compute* ("which I heard some cool people worked on", ≈21:43; Kotha later says
"I wrote this paper", ≈28:37). Its question is what the best loss is on a fixed amount of data as compute grows without limit, and it
answers with scaling laws whose **asymptotes** are the best possible losses (slide 27).

The setting (slide 28, ≈22:29–23:15): at most 200M tokens of DCLM, a held-out validation set, a recipe like the class's (transformer,
AdamW), and models much larger than usual, 300M parameters by default, which the slide calls 30 times larger than Chinchilla would
choose. The assignment does the same with DNA instead of text, training the course's 30M-parameter model on 30M tokens; DNA is noisier,
so its plots will be too (≈23:15).

![Slide 27 — Empirical investigation of regularization](../raw/images/15-regularization-fine-tuning-limited-data/slide-27.jpg)

*Slide 27 — the whole lecture in one chart: the standard recipe (red) flat near 3.75, regularized scaling (purple) heading to 3.43, ensembles (cyan) to 3.34, and both together to 3.17 (gold). The right axis turns each floor into data efficiency: 1.00, 2.29, 3.03 and 5.17 times. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

## Repeating data and adding parameters

The two standard recipes for limited data are to repeat it, as in Muennighoff et al. 2023: in its chart's words, "Up to ≈ 4 epochs repeating is almost as good as new data", and "At ≈ 40
epochs, repeating is worthless", and to add parameters (slide 30, ≈23:15–24:02).

![Slide 30 — 1. Current recipes](../raw/images/15-regularization-fine-tuning-limited-data/slide-30.jpg)

*Slide 30 — left, returns on repeated data shrink after about 4 epochs and vanish by about 40; right, with little data (dark purple) adding parameters soon stops lowering the loss. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

**Epoching** with the learning rate tuned at each point, a 300M model's loss is about 4.99 after one epoch, about 3.82 at 4, about 3.79 at
8, and back up to about 4.97 at 128: too many repeats and the model memorizes the training set (slide 31, ≈24:02). **Adding
parameters** on top, with learning rate and epoch count tuned at each size, helps little: about 3.84 at 150M, 3.79 at 300M, 3.75 at
600M and 3.76 at 1.4B (slide 32, ≈24:48). Leaning on deep learning's implicit bias alone "seems like it's going to hit a floor"
(≈24:48), here about 3.75 (slide 33).

![Slide 32 — 1b. Current recipes: epoching + parameter scaling](../raw/images/15-regularization-fine-tuning-limited-data/slide-32.jpg)

*Slide 32 — left, loss against epochs is a U with its bottom at 4 to 8; right, the best epoched loss barely moves from 150M to 1.4B parameters. The tables give the tuned learning rate and epoch count. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

## Regularized parameter scaling

Ridge regression suggests regularizing the norm, and the pre-training analogue is weight decay (slide 35, ≈25:34). Tuning weight decay
jointly with learning rate and epoch count at each size (slide 37) gives these settings:

| Tuned | 150M | 300M | 600M | 1.4B |
| --- | --- | --- | --- | --- |
| Learning rate | 3e-3 | 3e-3 | 1e-3 | 1e-3 |
| Epoch count | 16 | 16 | 8 | 8 |
| Weight decay | 0.8 | 1.6 | 3.2 | 3.2 |

The best weight decay is "over 30 times higher than standard practice of 0.1", likely because the models are now larger than the data
and the data is repeated (slide 38, ≈26:19). With it, loss falls monotonically and follows a clean power law in the parameter count $N$
(slide 39, ≈26:19–27:04):

$$L = 0.05 / N^{1.02} + 3.43$$

The losses are about 3.75, 3.59, 3.51 and 3.46 from 150M to 1.4B, against the red points' 3.84 to 3.76, a gain that grows with model
size (slide 39).

![Slide 39 — 2. Regularized parameter scaling](../raw/images/15-regularization-fine-tuning-limited-data/slide-39.jpg)

*Slide 39 — the same four sizes with weight decay tuned (purple) and pinned at 0.1 (red): tuning turns a flat line into a power law. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

**The exponent is 1**, much faster than Chinchilla's 0.34 in parameters (slides 40–41, ≈27:04). One-pass scaling laws, of the kind the
class has fit, usually have exponents nearer 0.3 or 0.4. The theory of Bahri et al. 2021 ("Explaining Neural Scaling Laws") predicts
this: when one resource is finite, scaling the other gives exponent 1, and when both are unlimited the exponent is something else
(slide 42, ≈27:52).

![Slide 42 — 2. Exponent scaling intuition](../raw/images/15-regularization-fine-tuning-limited-data/slide-42.jpg)

*Slide 42 — Bahri et al.'s four regimes: the two "variance-limited" panels, where one resource is finite, have fitted exponents near 1; the two "resolution-limited" panels have exponents between about 0.26 and 0.62. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

**The asymptote is the payoff.** Letting $N \to \infty$ in the fit gives the best loss reachable by this recipe at 200M tokens: 3.43,
against the 3.76 of the unregularized recipe (slide 43, ≈28:37; the charts put that floor nearer 3.75). The fit is robust: two more
random seeds give $0.03/N^{1.14} + 3.44$ and $0.04/N^{1.09} + 3.43$, and the next model size up lands on the extrapolated curve (slide
44, not discussed in the recording).

![Slide 44 — Sensitivity analysis + Extrapolation](../raw/images/15-regularization-fine-tuning-limited-data/slide-44.jpg)

*Slide 44 — left, three seeds' power laws nearly coincide; right, the stars are larger models trained afterwards, and they land on the purple extrapolation (and, for the epoched recipe, near its flat line). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

## Is weight decay really regularization?

Kotha wrote the paper before taking this course, he says, and did not know then that weight decay mainly sets the effective learning
rate (≈28:37; see [weight decay and the effective learning rate](weight-decay-and-effective-learning-rate.md)). In one-pass training,
learning rate and weight decay can be traded against each other. Whether the same holds with repeated data, he does not know, so the
assignment asks it: map loss over learning rate and weight decay in the epoched regime, and test whether [Hyperball](hyperball.md),
which fixes the weight norm instead of shrinking it, works there too (slide 45, ≈29:23). If Hyperball works, it "rebukes the
intuition" that weight decay is regularization: it would be one more way to speed up optimization, which happens to matter more when data
is limited (≈29:23–30:09).

![Slide 45 — 2. What is weight decay doing?](../raw/images/15-regularization-fine-tuning-limited-data/slide-45.jpg)

*Slide 45 — a loss contour plot over peak learning rate and weight decay at 0.6144B tokens: the valley runs diagonally, and the dashed line through the best point (star) is a line of trade-off between the two. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

## Ensembles

A second regularizer takes a different limit. Instead of one model five times larger, train five separate models of the same size,
independently, and average their logits at inference (slide 47; the talk says "average their weights" at ≈30:09, but the slide and
the later description, "averaging those independent copies at inference time" at ≈30:55, are about predictions). At the same total
parameter count, an ensemble of 300M models beats a single larger model (slide 48, ≈30:55). It does not hold for small members: ensembles
of 150M models only match the purple curve, so ensembling pays only past some compute budget (≈31:40–32:26).

Ensembles also follow a power law in the number of members $K$, again with an exponent near 1, but with a lower asymptote: 3.34 for
300M members, against 3.43 for infinitely large single models (slide 49, ≈32:26).

![Slide 48 — 3. Ensemble member scaling: better asymptotes](../raw/images/15-regularization-fine-tuning-limited-data/slide-48.jpg)

*Slide 48 — at the same total parameter count, ensembles of 300M models (cyan) sit below single models (purple) from 600M on, and level off lower. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

**Why ensembles win.** Allen-Zhu and Li (2023) suggest that natural data is "multi-view": several different features each classify the
training data perfectly, but generalize differently, and the best predictor uses them all. Implicit bias leads one model to one view;
independent runs find different views, and the ensemble combines them (slide 50, ≈32:26–33:13).

![Slide 50 — 3. Ensemble member scaling: why are ensembles better?](../raw/images/15-regularization-fine-tuning-limited-data/slide-50.jpg)

*Slide 50 — the multi-view picture: a car can be recognized by its window, its headlight or its wheel, and also by a misleading "cat eye"; one model may latch onto one of these features alone. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

**Tune for the asymptote, not the member.** The hyperparameters best for one model are not best for an infinite ensemble of them (slide
51, ≈33:13–34:02). Over a grid of epochs and weight decay for 300M members:

| | Best single model | Best infinite-ensemble asymptote |
| --- | --- | --- |
| Setting | 16 epochs, weight decay 1.6 | 32 epochs, weight decay 0.8 |
| Single member's loss | 3.587 | 3.710 |
| Asymptote of the ensemble | 3.336 | 3.271 |

The asymptote prefers more epochs and less regularization: each member should overfit, in its own way (slide 51). This is the evidence
for the multi-view picture.

![Slide 51 — 3. Ensemble member scaling: why are ensembles better?](../raw/images/15-regularization-fine-tuning-limited-data/slide-51.jpg)

*Slide 51 — middle, the loss of one model over epochs and weight decay; right, the infinite-ensemble asymptote over the same grid. The best cells (boxed) differ: the asymptote wants more epochs and less weight decay. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

**One source of randomness is enough.** Ensemble members can differ in their data order (data seed), their initialization (training
seed) or both. Varying either one gives most of the benefit, and the data seed almost all of it: the fitted asymptotes are 3.38 for the
training seed only, 3.34 for the data seed only and 3.32 for both (slide 52, ≈34:48). This echoes the course's first experiments, where
varying one seed gave almost all the run-to-run variance (≈34:48–35:34); see [training stochasticity](training-stochasticity.md).

![Slide 52 — 3. Seed science](../raw/images/15-regularization-fine-tuning-limited-data/slide-52.jpg)

*Slide 52 — ensembles whose members differ only in data order (green) nearly match those that differ in both seeds (light blue); differing only in initialization (purple) does a little worse. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

**Dropout** imitates an ensemble inside one run: at each training step a random fraction of the activations, say 20% or 40%, is set to
zero, so that different parts of the network learn different features, and all are used at inference (slide 53, ≈35:34–36:21). The
assignment compares it with ensembling. To test whether two methods give the *same* benefit, combine them: if the combination beats
both, the benefits are distinct (≈36:21–37:08).

![Slide 53 — 3. Dropout](../raw/images/15-regularization-fine-tuning-limited-data/slide-53.jpg)

*Slide 53 — dropout: the same network with some units crossed out for one training step. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

## Composing the recipes

The same test applies to ensembling and parameter scaling. Estimate the loss of an infinite ensemble of infinitely large models, the
double limit (slide 56, ≈37:08):

$$\hat{\mathcal{L}}_ D = \lim_{N \to \infty} \lim_{K \to \infty} \min_{H} \mathcal{L} \left( \mathcal{E}_ {\mathcal{A}} \left( D, N, K, H \right) \right)$$

where $D$ is the number of tokens, $N$ the parameters per member, $K$ the number of members, $H$ the hyperparameters (weight decay,
learning rate, epochs) and $\mathcal{E}_ {\mathcal{A}}$ the ensemble trained by algorithm $\mathcal{A}$. In practice: fit a law in $K$
for each member size, take each asymptote, and fit a second law through those asymptotes in $N$ (slides 57–58, ≈37:55). The asymptotes are about
3.49, 3.27, 3.21 and 3.17 for members of 150M to 1.4B, and the second law, $0.01/N^{1.62} + 3.17$, gives a double limit of
**3.17**, below either recipe alone (slide 58). So the two benefits are distinct: "an infinite ensemble of infinitely-sized models" beats
one very large model (≈37:55–38:49).

![Slide 58 — 4. Composing both ensemble and parameter scaling](../raw/images/15-regularization-fine-tuning-limited-data/slide-58.jpg)

*Slide 58 — left, ensemble curves for four member sizes, each with its fitted floor; right, those floors against member size, fitted again and heading to 3.17, below the regularized asymptote (purple dashed). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

In sum, at 200M tokens: the current recipes overfit; regularization gives a scaling law and an asymptote; ensembling gives a lower
asymptote; and the recipes compose (slide 60, ≈38:49). In data-efficiency terms, read off slide 27's right axis, regularized
scaling is worth about 2.29 times the data, ensembling 3.03 times and the combination 5.17 times.

## Does it hold at more data?

To check that these are not small-scale artifacts, the whole procedure is repeated at four data sizes, 209M, 419M, 839M and 1.67B tokens
(slides 62–72; skipped over in the recording, ≈39:35). The best loss of each recipe then follows its own law in $D$ (slide 72, the
right panel; the values are read by eye):

| Recipe (fit, $D$ in billions) | 209M | 419M | 839M | 1.67B |
| --- | --- | --- | --- | --- |
| Standard: $1.30/D^{0.23} + 1.89$ | ≈3.75 | ≈3.48 | ≈3.25 | ≈3.05 |
| Regularized asymptote: $1.03/D^{0.23} + 1.96$ | ≈3.43 | ≈3.22 | ≈3.03 | ≈2.88 |
| Ensemble asymptote: $0.88/D^{0.24} + 1.90$ | ≈3.17 | ≈2.98 | ≈2.81 | ≈2.68 |

![Slide 72 — 5. Scaling seed token count](../raw/images/15-regularization-fine-tuning-limited-data/slide-72.jpg)

*Slide 72 — the double limit at four data sizes: ensemble curves (left), their floors against member size (middle), and the resulting best losses against tokens (right), where the gold ensemble line stays a constant step below the others. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

![Slide 67 — 5. Scaling seed token count](../raw/images/15-regularization-fine-tuning-limited-data/slide-67.jpg)

*Slide 67 — the regularized recipe at each data size: four parameter-scaling laws (left), each sending its floor to the purple line on the right. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

Two things follow (slides 74–75, ≈40:24–41:56). The standard recipe needs about **five times more data** to match the ensembles at
200M tokens. And the three laws have nearly the same exponent and nearly the same asymptote as $D \to \infty$ (1.89, 1.96 and 1.90),
as they should, since with unlimited data and compute every reasonable method should approach the entropy of text. Similar exponents
mean the fivefold saving holds at every data size, not just at the small one. Kotha's broader point is that careful small-scale
experiments, with scaling laws to tie them together, transfer across scale. All of the paper's experiments were run in the course's own
d8 alchemy repository, and they look much the same at 30M or 50M tokens (≈41:10–41:56).

## Distillation

Are the huge models needed for their *capacity*, because the target function is complicated, or only for their implicit
regularization while training (slide 77, ≈41:56–42:42)? Distillation separates the two. The lecture uses the simplest form, Sequence
KD (Kim and Rush 2016; slide 78, ≈42:42–43:28):

1. Train a teacher model $M'$ on the $D$ real tokens.
2. Sample from $M'$ unconditionally, with no prompt, to generate $D'$ synthetic tokens.
3. Train a student $M$ from scratch on a mixture of $D$ and $D'$.

The real data never grows; in these experiments the mixture is one part real to three parts synthetic, and the real data is repeated a
fixed number of times (≈49:38).

**Ensemble distillation.** An ensemble of eight 300M models distilled into one 300M student reaches **3.36**, keeping most of the
ensemble's gain and beating every single model in the parameter-scaling curve, including the 1.4B one at about 3.46 (slide 79,
≈43:28). So the benefit of large models and ensembles comes from "optimization dynamics rather than limited expressivity" (slide
80): the functions they learn are simple enough for a small model, which cannot find them by training on the real data directly
(≈44:14).

**Self-distillation.** Stranger still: make the teacher the same 300M model as the student. Papers warn that training on a model's own
generations leads to collapse (slide 81), yet the student reaches **3.43** and beats its teacher, about 3.71 (slides 82–83,
≈44:14–45:47). Allen-Zhu and Li read this as implicit ensembling: the student imitates the teacher's view of the data and forms a fresh
view of its own, so it distils a two-model ensemble into one (slide 84, ≈45:47–46:32). Indeed its loss is close to a two-model
ensemble's (≈50:24).

![Slide 83 — 6b. Self-distillation](../raw/images/15-regularization-fine-tuning-limited-data/slide-83.jpg)

*Slide 83 — a single 300M student (on the dotted line) distilled from an 8-ensemble (pink star, 3.36) or from a copy of itself (green star, 3.43): both beat the 300M model trained only on real data (top of the cyan curve) and every larger single model (purple). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

A follow-up paper (Kim et al. 2026) tests the prediction by ensembling several independently self-distilled models. At a fixed ensemble
size they are better, but their asymptote is no better than plain ensembling (3.32 against 3.31): self-distillation and ensembling are
the *same* benefit (slide 85, ≈46:32–47:18). Synthetic data made by rephrasing the real data is different: its ensembles level off
lower, about 3.18 to 3.19 (slide 85, ≈47:18; rephrasing is next week's topic).

![Slide 85 — 6b. Self-distillation](../raw/images/15-regularization-fine-tuning-limited-data/slide-85.jpg)

*Slide 85 — ensembles of real-data models (teal) and of self-distilled models (green) converge to the same floor, while the three rephrasing methods (blue, orange, navy) settle about 0.13 lower. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

## Does validation loss carry over?

Everything so far measured loss on held-out text from the training distribution. Does it carry over to other tasks (slide 87,
≈51:10–51:55)? A long line of work tried explicit regularizers for out-of-distribution robustness. Kotha's mental model of how it
turned out: across most algorithms and datasets, out-of-distribution accuracy is a nearly linear function of in-distribution accuracy,
below the diagonal. On ImageNet against the later-collected ImageNetV2, with a different camera and different subjects, every model
lands on one line (slide 88, Recht et al. 2019 and Miller et al. 2021, ≈51:55–53:27). So improving in-distribution performance is
"sufficient to get you the out-of-distribution performance". The trend "breaks like many times, but I think it's a mental model that
holds reasonably well" (≈54:13). The figure is shown below, with its one exception highlighted, under
[out-of-distribution robustness](#out-of-distribution-robustness).

In this setting, lower validation loss means lower average error on three small-model benchmarks, ARC Easy, PiQA and SciQ (slide 89,
≈53:27). The ranking holds even where the two diverge: a student points out that validation loss levels off while benchmark error keeps
falling. Kotha suggests error may behave like a sigmoid where loss is a power law, and argues that what matters is that loss predicts
the *ranking* of interventions (≈54:13–55:00).

![Slide 89 — 7: Validation loss translates to downstream benchmarks](../raw/images/15-regularization-fine-tuning-limited-data/slide-89.jpg)

*Slide 89 — the recipes' validation losses (left) and average benchmark errors (right): the order is largely the same, with the epoched recipe worst on both and the large ensembles best. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

**Summary of the first part** (slide 90, ≈55:47–56:32): limited epochs, regularized parameter scaling and ensembling compose, and
each lowers the loss on limited data. Much of what was built for compute-efficient training may need rethinking for the data-efficient
setting, which the next lecture takes up.

## From pre-training to fine-tuning

The course has called its training "pre-training" without ever training on anything afterwards (slide 92, ≈56:32–57:19). The name
means it precedes training on a target domain, and "the greatest data efficiency intervention of all time" is to find a pre-training
task for your target, pre-train on it, then train on the target (≈57:19). The question now is fine-tuning data efficiency: with few
samples for the target task, what is the best model you can get? See [fine-tuning](fine-tuning.md).

**In-context learning** is the simplest case. GPT-3 (2020) showed that a large pre-trained model, given $(x, y)$ pairs in its prompt,
picks up the function relating them and applies it to a new $x$ (slide 93, ≈58:05).

![Slide 93 — In-context learning](../raw/images/15-regularization-fine-tuning-limited-data/slide-93.jpg)

*Slide 93 — the outer loop is pre-training by gradient descent; each inner loop is one sequence of examples (sums, unscrambled words, English to French) that the model learns from within its context. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

One theory treats it as Bayesian inference (Xie et al. 2021; slide 94, ≈58:50–59:36):

$$p(\text{output} \vert \text{prompt}) = \int_{\text{concept}} p(\text{output} \vert \text{concept}, \text{prompt}) \thinspace p(\text{concept} \vert \text{prompt}) \thinspace d(\text{concept})$$

Given "Albert Einstein was German, Mahatma Gandhi was Indian", the model must infer the concept, nationality, and then use it. The
model does not literally compute this integral (≈59:36–1:00:23). The useful part of the picture is the split: inferring *which* task
is wanted takes very few examples, while learning the capability to solve it takes a great deal of data and compute (slide 95,
≈1:00:23).

![Slide 94 — In-context learning](../raw/images/15-regularization-fine-tuning-limited-data/slide-94.jpg)

*Slide 94 — pre-training documents share latent concepts (a biography); a prompt of examples sharing one concept (name → nationality) lets the model infer it and answer "Polish" for Marie Curie. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

**Fine-tuning** can be seen the same way, with gradient descent doing the inference. Think of the pre-trained model as a mixture of
capabilities (slide 96, ≈1:01:09):

$$f_{\text{PT}}(y \vert x) = \Sigma_i \thinspace \alpha_i(x) \thinspace f_i(y \vert x)$$

where each $f_i$ is a capability (coding, writing, poetry) and $\alpha_i(x)$ the inferred weight of capability $i$ for input $x$. Pre-training on
broad data builds many $f_i$. Fine-tuning can then improve the loss quickly just by reweighting the $\alpha_i$ toward the target task,
while the other capabilities stay in the model, and it can go on to develop the relevant $f_i$ further (slide 97, ≈1:01:54–1:02:40).
This picture raises three questions: how well fine-tuning does in distribution, whether it keeps the general capabilities, and how it
does out of distribution (≈1:02:40–1:03:25).

## How much pre-training is worth

**Pre-training is worth orders of magnitude of data.** In "Scaling Laws for Transfer" (the slide cites it as Kaplan et al. 2021), models
pre-trained on text and then trained on Python are compared with models trained on Python from scratch. With little Python, the
pre-trained model behaves as if it had seen about 1,000 times more Python data; as the Python budget grows, the advantage disappears
(slide 99, ≈1:03:25–1:04:55). The chart's axis counts Python characters.

![Slide 99 — Fine-tuning increases effective samples](../raw/images/15-regularization-fine-tuning-limited-data/slide-99.jpg)

*Slide 99 — test loss on Python against Python data: the pre-trained model (blue) starts far lower than training from scratch (orange); the horizontal arrow is the "effective data transferred", and the curves meet above about 10⁹ characters. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

**Better pre-training makes fine-tuning better, not just better off.** In Han et al. 2026, Qwen3 models of 1.7B to 14B are fine-tuned on
growing amounts of synthetic data for a reading task: larger base models not only start higher but also improve faster per doubling of
data (the slide reports more than 100 times data efficiency). In chess, Shen et al. 2026 find that better pre-trained models also have
steeper reinforcement-learning curves (slide 100, ≈1:04:55–1:06:30).

![Slide 100 — Better pre-training leads to better fine-tuning](../raw/images/15-regularization-fine-tuning-limited-data/slide-100.jpg)

*Slide 100 — left, QuaLITY accuracy against fine-tuning tokens for four Qwen3 sizes: bigger bases have steeper slopes; right, chess RL runs launched from better pre-trained checkpoints climb faster. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

**The pre-training tricks transfer.** Continued pre-training of Llama 3B on 4B tokens of math data with the data-efficiency recipes —
smaller batches, epoching and $K$-ensembles — beats the standard recipe on 73B tokens: an average of 40.58 for an 8-ensemble against
39.23, from a base of 24.25 (slide 101, ≈1:06:30–1:07:16). The slide calls this 17.5 times data efficiency, and the talk "almost like
20x"; the slide's link goes to the same paper as *Pre-training under infinite compute*. The table, as printed:

| Benchmark | Llama 3B | 4B: default | 4B: lower batch | 4B: epoching | $K = 2$ | $K = 4$ | $K = 8$ | 73B tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GSM8K (8-shot) | 28.23 | 38.44 | 44.50 | 44.05 | 49.28 | 51.80 | 52.99 | 49.51 |
| MATH (4-shot) | 6.90 | 14.38 | 17.64 | 19.74 | 21.84 | 23.04 | 23.50 | 23.40 |
| MATHQA (8-shot) | 35.07 | 38.96 | 41.31 | 42.58 | 45.12 | 46.06 | 45.26 | 44.79 |
| Average | 24.25 | 30.59 | 34.48 | 35.82 | 38.79 | 40.35 | 40.58 | 39.23 |

In four columns the printed average differs slightly from the mean of the three rows, most in the first, where the mean is 23.40; the
slide file lists them.

## Handing over between stages

Fine-tuning has three problems of its own: transferring what pre-training learned, keeping it, and doing well out of distribution
(slide 102, ≈1:07:16–1:08:02).

**The learning-rate schedule.** Run pre-training and fine-tuning under one decaying schedule and the fine-tuning data arrives when the
learning rate is near zero, "when loss is changing the least" (slide 103, ≈1:08:02–1:08:50). A student gets it: the most important data
then gets the fewest updates. With such a schedule it could even be better to put the target data at the *start* (≈1:08:50). The ideal
is a warmup-stable-decay (WSD) schedule, flat through pre-training and decaying during fine-tuning: WSD's loss drops sharply in the
final decay, so that is where the high-quality data should go (slide 104, ≈1:09:37). A student connects this to the "micro-annealing" of
an MAI report, and Kotha agrees. Released models, though, are usually fully decayed and come without optimizer state, so in practice one
re-warms the learning rate and decays it again, paying a small price for the reset optimizer; that is still much better than a joint
schedule (slide 105, ≈1:10:22). See [warmup and learning-rate schedules](warmup-and-schedules.md).

![Slide 103 — 1. Transferring pre-trained performance](../raw/images/15-regularization-fine-tuning-limited-data/slide-103.jpg)

*Slide 103 — one schedule over both stages: by the time Stage 2 (fine-tuning) starts, the learning rate has almost decayed away. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

![Slide 104 — 1. Transferring pre-trained performance](../raw/images/15-regularization-fine-tuning-limited-data/slide-104.jpg)

*Slide 104 — the ideal: hold the rate flat through Stage 1 and decay it during Stage 2, where WSD makes most of its progress. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

![Slide 105 — 1. Transferring pre-trained performance](../raw/images/15-regularization-fine-tuning-limited-data/slide-105.jpg)

*Slide 105 — the usual compromise: the released model is fully decayed (red cross), so fine-tuning re-warms to a lower peak and decays again. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

**Pre-training loss does not predict fine-tunability** (≈1:11:08–1:11:53). Watts et al. 2026 find that the pre-training learning
rate with the best pre-training loss is not the one that fine-tunes best: higher learning rates, which end in flatter regions, give
worse base models but lower fine-tuning loss (slide 106). Li et al. 2026 find that Muon can beat AdamW in pre-training and still be the
harder model to fine-tune (slide 107, ≈1:11:53). How to predict which base model will fine-tune best is unsolved. See
[flat minima and SAM](flat-minima-and-sam.md#flat-pre-training-helps-fine-tuning) and [Muon](muon.md).

![Slide 106 — 1. Transferring pre-trained performance](../raw/images/15-regularization-fine-tuning-limited-data/slide-106.jpg)

*Slide 106 — (a) pre-training loss is lowest at learning rate 3e-4, but (b) after fine-tuning, the highest learning rates (light orange) give the lowest fine-tuning loss and the lowest (dark purple) the highest. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

![Slide 107 — 1. Transferring pre-trained performance](../raw/images/15-regularization-fine-tuning-limited-data/slide-107.jpg)

*Slide 107 — fine-tuning loss against forgetting at four pre-training budgets: at 2.4B tokens Muon (pink) has the better trade-off, but at 9.6B and beyond AdamW (blue) lies below it over most of the range. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

## Catastrophic forgetting

Training on a new task can wipe out an old one, "catastrophic forgetting" (McCloskey and Cohen 1989; slide 108, ≈1:11:53–1:12:38).
It is largely avoidable by **replay**: mix some of the original task's data into fine-tuning (Schaul et al. 2015). In Marek et al. 2026
the replayed data is generated by the current model itself, and with it a small model trained on four arithmetic tasks in turn keeps all
four at 100% accuracy, where without it each earlier task collapses (slide 109, ≈1:12:38–1:13:24).

![Slide 108 — 2. Catastrophic forgetting](../raw/images/15-regularization-fine-tuning-limited-data/slide-108.jpg)

*Slide 108 — the textbook picture: performance on the first task (orange) falls as soon as training switches to the second (blue). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

![Slide 109 — 2. Catastrophic forgetting](../raw/images/15-regularization-fine-tuning-limited-data/slide-109.jpg)

*Slide 109 — four tasks learned in turn: without replay (left) each earlier task's accuracy collapses; with self-generated replay (right) all four stay at 100%. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

The same paper locates the cause in **capacity**: forgetting is most prevalent during pre-training and least prevalent when fine-tuning
a model that has not seen many tokens (slide 110). Pre-training on a mix of English and Spanish trades one language's loss against the
other's. Fine-tuning a Chinchilla-sized model (20 tokens per parameter) on Spanish lowers its Spanish loss with almost no damage to
English; an over-trained model (17K tokens per parameter), with much more packed into its weights, forgets more, though far more mildly
than in pre-training (≈1:13:24–1:14:13). In the talk Kotha says in passing that forgetting happens less for capacity reasons than for
optimization reasons (≈1:13:24), which the slide and the rest of his explanation contradict; this page follows the slide. His
conclusion: "Forgetting is not really an issue if you're careful about it" (≈1:16:30).

![Slide 110 — 2. Catastrophic forgetting](../raw/images/15-regularization-fine-tuning-limited-data/slide-110.jpg)

*Slide 110 — left, pre-training on mixed text: each mix ends on a frontier trading Spanish loss against English; right, fine-tuning on Spanish: the Chinchilla-sized model's path (from the upper cross) is nearly flat in English loss, while the over-trained model's paths (from the lower cross) rise in English loss as regularization weakens. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

## Out-of-distribution robustness

Back to the line relating in- and out-of-distribution accuracy (slides 111–112): is there an exception? A student finds it: on
iWildCam, ImageNet-pre-trained networks follow a different, much steeper line than networks trained from scratch (slide 113,
≈1:14:59). It is almost the only reported way to move off the line. More generally, after many attempts, "the most robust intervention
is pre-training on more diverse data" (Fang et al. 2022, slide 114): CLIP models trained on diverse image–text data sit well above the
line of ImageNet classifiers, and what matters is the diversity of the data more than its size (≈1:15:44).

![Slide 113 — 3. Out-of-distribution generalization](../raw/images/15-regularization-fine-tuning-limited-data/slide-113.jpg)

*Slide 113 — left, ImageNetV2 accuracy against ImageNet accuracy: every model on one line below the diagonal; right, the same pattern on eight datasets, with the exception boxed: on iWildCam the pre-trained networks (teal) follow a steeper line. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

![Slide 114 — 3. Out-of-distribution generalization](../raw/images/15-regularization-fine-tuning-limited-data/slide-114.jpg)

*Slide 114 — robustness under distribution shift: CLIP zero-shot models (purple stars) lie on a much steeper line than ImageNet classifiers (blue). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

## Summary and next week

Treating a task as fine-tuning of a pre-trained model improves performance; care at the hand-over between stages adds more; forgetting
can usually be mitigated; and pre-training can improve out-of-distribution performance in a way nothing else does (slide 115,
≈1:15:44–1:16:30). Next week revisits every choice in the stack for data efficiency rather than compute efficiency: optimizers
(minimize sharpness?), architectures (minimize description length?) and data (keep it and make more?) (slide 116, ≈1:16:30). [Lecture 11](16-compression-description-length-generalization.md) takes them up.

## Questions from the class

- **What does description length mean here?** Naively, the number of parameters, how complex the model is to describe. It is not a
  perfect definition, and the way the course operationalizes it is "very strange", saved for the architecture discussion (≈7:04–7:51).
- **What does conditioning on less related data mean?** Having little data for the target task, say DNA modeling, but a lot of loosely
  related data, and designing an algorithm that uses both to do well on the target (≈7:51).
- **How do ensemble members come to learn different things?** Nothing extra is done: they are trained with different seeds. Ensembling
  also only pays for large enough members; ensembles of 150M models merely match the single-model curve (≈30:55–32:26).
- **Can self-distillation be repeated?** Kotha got about three rounds to help, perhaps without tuning the hyperparameters well, and it
  never beat the ensemble asymptote. Repeating it amounts to distilling a larger ensemble, so one might as well distil the ensemble
  directly (≈45:47, ≈50:24–51:10).
- **Why distil from sampled text instead of the teacher's logits?** Hard samples keep it simple, and that self-distillation works
  without logits suggests the usual explanation, a smoothing of labels, is flawed. Adding logits to the samples would probably help a
  little. Logits on the *real* data are worse, because that keeps the problem data-limited, whereas the teacher can be sampled without
  end (≈47:18–48:51).
- **Is the real data still fixed?** Yes. The student sees more tokens, but all of them are grounded in the same real data; the ratio is
  one part real to three parts synthetic, and the real data is repeated a fixed number of times (≈48:51–49:38).
- **Why does the self-distilled student beat its teacher?** It imitates the teacher and also forms a fresh view of the real data, so it
  is effectively a two-model ensemble distilled into one; two views beat one, as the ensemble results show (≈49:38–50:24).
- **Validation loss levels off, but benchmark error does not. Why?** Error may behave more like a sigmoid and loss like a power law.
  What matters is that validation loss ranks the interventions correctly (≈54:13).
- **Why do ensembles look better on the benchmarks than their losses suggest?** Benchmarks favour a few more epochs than validation
  loss does, and the ensemble members are over-epoched (≈55:00–55:47).

## Related pages

[Pre-training with limited data](data-constrained-pretraining.md) · [Bias, variance and double descent](bias-variance-and-double-descent.md) · [Fine-tuning](fine-tuning.md) ·
[Weight decay and the effective learning rate](weight-decay-and-effective-learning-rate.md) · [Scaling laws](scaling-laws.md) · [Training stochasticity](training-stochasticity.md) ·
[Warmup and learning-rate schedules](warmup-and-schedules.md) · [Flat minima and SAM](flat-minima-and-sam.md) · [Weight averaging and basins](weight-averaging-and-basins.md) ·
[Pre-training](pretraining.md) · [Quiz 5 review](14-depth-width-looped-transformers-moe-quiz.md), the session before · [Quiz 6 review](17-dropout-learning-rate-schedules-ema-quiz.md), which tests this material
