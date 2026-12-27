# Lecture 5 — Loss Landscapes: Basins, River Valleys & Saddle Points

Suhas Kotha, Stanford CS312, Fall 2026 (Tuesday, October 13) ·
[video](https://www.youtube.com/watch?v=yYdwC786e1A) (75 min) ·
[slides (PDF)](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf) ·
[slide-by-slide text](../raw/slides/07-loss-landscapes-basins-river-valleys-saddle-points.md) ·
[transcript](../raw/transcripts/07-loss-landscapes-basins-river-valleys-saddle-points.md)

**What this lecture establishes.** Nobody can picture a loss function of millions of parameters, so practitioners use partial pictures that each
explain some experiments. This lecture presents three. **Basins**: fine-tuned copies of one model often land in the same bowl, so averaging their
weights gives a better model, while two models pre-trained from scratch do not. **River valley**: at a high learning rate, training bounces
between steep walls while drifting along a gently sloping river, and the progress shows up only when the learning rate is lowered or the weights are
averaged. **Critical points**: in high dimensions, bad local minima are rare and gradient descent does not get stuck at saddle points. In between comes a short
tutorial on the **Hessian**, the matrix of curvatures behind the last two pictures. The three run from mostly empirical to mostly theoretical.

This is the course's Lecture 5 and the seventh recording in the catalog. It opens the second optimization unit, and [Lecture 6](08-sharpness-edge-of-stability-flat-minima.md) continues it. The deck prints no slide
numbers, so "slide N" means PDF page N. Timestamps (≈M:SS) point into the video and the
[transcript](../raw/transcripts/07-loss-landscapes-basins-river-valleys-saddle-points.md). Most results are from published papers with other models;
those run on the course's own model are marked.

## Contents

1. [Why a landscape is hard to picture](#why-a-landscape-is-hard-to-picture)
2. [Three mental models](#three-mental-models)
3. [Basins: when can you average two models?](#basins-when-can-you-average-two-models)
4. [Averaging fine-tuned models](#averaging-fine-tuned-models)
5. [Averaging a fine-tune with its starting point](#averaging-a-fine-tune-with-its-starting-point)
6. [Task vectors](#task-vectors)
7. [Why pre-training is different](#why-pre-training-is-different)
8. [The Hessian](#the-hessian)
9. [Second-order optimizers](#second-order-optimizers)
10. [What real spectra look like](#what-real-spectra-look-like)
11. [The river valley](#the-river-valley)
12. [What it predicts for schedules](#what-it-predicts-for-schedules)
13. [What it predicts for averaging, and where it disagrees with basins](#what-it-predicts-for-averaging-and-where-it-disagrees-with-basins)
14. [Case study: many token horizons from one run](#case-study-many-token-horizons-from-one-run)
15. [Critical points: why not to worry](#critical-points-why-not-to-worry)
16. [Summary](#summary)
17. [Questions from the class](#questions-from-the-class)

## Why a landscape is hard to picture

The usual cartoon puts one parameter on the x axis and the loss on the y axis, and gradient descent steps downhill along the local slope (slide 3, ≈0:05–0:52).

![Slide 3 — Loss landscapes](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-3.png)

*Slide 3 — the one-parameter cartoon: two minima, one hill, and a gradient step from the current point. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

It leaves the important questions open (slide 3, ≈0:52–2:24). How non-convex is the landscape? Do models get stuck? Do two runs end
in the same minimum? How sharp or flat is it?

The real object is more complicated for two reasons (≈2:24). First, it **depends on the architecture**: adding skip connections turns a jagged surface into a smooth
bowl (slide 4, Li et al. 2018). Second, **nothing about it is guaranteed in advance**. One paper optimizes the landscape itself and draws a bat, a skull, a cow and a
planet in it (slide 5). The hope is only that ordinary training behaves nicely.

![Slide 4 — Loss landscapes](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-4.jpg)

*Slide 4 — the same kind of network's loss surface without skip connections (left, jagged) and with them (right, one smooth bowl). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

![Slide 5 — Loss landscapes](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-5.jpg)

*Slide 5 — loss surfaces built on purpose to look like cartoons: a landscape has no guaranteed shape. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

So people work with slices, projections, low-dimensional toy examples and summary statistics (slide 6, ≈3:11–3:58). Kotha quotes Geoffrey Hinton's advice for a
14-dimensional space: visualize three dimensions and say "fourteen" to yourself very loudly.

## Three mental models

**Basins** (slide 7, ≈4:44). In some training regimes the loss is effectively convex. If two models lie in one bowl, the average of their weights is nearer the bottom than
either. This also gives a test: average two models, and if the result beats both, they share a basin.

![Slide 7 — Loss landscape geometry](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-7.png)

*Slide 7 — the basin picture: models A and B sit on two sides of one bowl, and their weight average sits at the bottom. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

**River valley** (slide 8, ≈4:44–6:17). Split the directions into two kinds. Along the *river*, the loss falls gently, and that is where real progress happens. Across
the *valley*, the walls are steep. You might expect training to slide smoothly down a wall. In fact it bounces from wall to wall while moving downstream, and this can be faster than going straight
down.

![Slide 8 — Loss landscape geometry](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-8.jpg)

*Slide 8 — the river-valley picture: the red path slides smoothly down one wall; the green path, which is closer to what training does, bounces between the walls while moving along the river. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

**Critical points** (slide 9, ≈6:17–7:03). Where the gradient is zero, gradient descent stops. That can be the global minimum, a worse local minimum, or a *saddle point*, which
opens upward in some directions and downward in others. Does training get stuck at the last two?

![Slide 9 — Loss landscape geometry](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-9.jpg)

*Slide 9 — a saddle: the middle has zero gradient, yet the surface rises one way and falls the other. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

## Basins: when can you average two models?

There is reason to expect that averaging fails. Changing one seed, or even one token, is enough to give the full run-to-run variation (slide 11, ≈7:03–7:51; see
[training stochasticity](training-stochasticity.md)). If the landscape is that chaotic, two runs should end in different places.

On the course's own model, they do. Two default [d8 models](d8-model-organism.md) were trained with seeds 42 and 43, reaching losses of 2.942 and 2.939. Their mixture
$\theta_\alpha = (1-\alpha)\theta_{42} + \alpha\theta_{43}$ is worse at every intermediate $\alpha$, and the 50/50 average has a loss of 7.795 (slide 12, ≈7:51–8:38). Random guessing is about 8 here, so
the average is "basically nonsensical".

![Slide 12 — Most simple example fails](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-12.jpg)

*Slide 12 — on the course's model: loss along the straight line between two seeds. Both ends are near 2.94; the 50/50 average is 7.795, close to random guessing. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

But many settings do allow averaging, and the clearest is fine-tuning (slide 13, ≈8:38).

## Averaging fine-tuned models

**Model soups** (Wortsman et al. 2022; slide 17, ≈8:38–12:29). Start from one pre-trained model such as CLIP, fine-tune it on ImageNet many times with different
hyperparameters, then combine the results. For models $\theta_1, \dots, \theta_k$ with outputs $f(x, \theta_i)$, the slide compares:

| Method | What it computes | Inference cost |
| --- | --- | --- |
| Best on validation set | $f(x, \theta_i)$ for the best single $i$ | $O(1)$ |
| Ensemble | $\frac{1}{k}\sum_i f(x, \theta_i)$, the average of the *predictions* | $O(k)$ |
| Uniform soup | $f(x, \frac{1}{k}\sum_i \theta_i)$, the average of the *weights* | $O(1)$ |
| Greedy soup | sort models by validation accuracy, and add each one only if the soup does not get worse | $O(1)$ |

(The slide also lists a "learned soup", which is not discussed.) An ensemble of 20 models needs 20 forward passes; a soup is one model.

![Slide 17 — Averaging fine-tuning runs](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-17.jpg)

*Slide 17 — the methods compared (left), and accuracy on ImageNet against accuracy on shifted test sets (right). The greedy soup (star) is better than every single fine-tune (green) on both axes. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

The greedy soup reaches about 81.0% on ImageNet, against about 80.4% for the best single model, and beats all of them on the shifted test sets too. The
uniform soup is slightly below the best single model on ImageNet and is the best of all on the shifted sets (read off the chart).

**The cleaner experiment** changes only the seed (slide 18, ≈11:43–13:15). Five fine-tunes of a CLIP model with identical settings each score about 80.3–80.5%. Souping or ensembling two already helps, and five
reach about 81%. On ImageNet the ensemble is slightly ahead, and on the shifted test sets the soup is. With a different pre-trained model (IN-22k), the gains are much smaller. That is visible on the slide and not discussed.

![Slide 18 — Averaging fine-tuning runs](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-18.jpg)

*Slide 18 — fine-tunes that differ only in their seed. For CLIP, soups (red) and ensembles (brown) pull away from single models (orange) as models are added. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

**The geometric picture** (slide 19, ≈15:32–16:18). Take the plane through the starting point and two fine-tunes. Test error forms a bowl, the fine-tunes sit on its rim, and
the average falls nearer the bottom. The two endpoints can have similar loss and still leave something to gain. The *training* loss does not have this shape: it is flat and low around the top row's fine-tunes.

![Slide 19 — Averaging fine-tuning runs](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-19.jpg)

*Slide 19 — the plane through the initialization (star) and two fine-tunes. Test error (middle and right columns) has its minimum between the solutions, not at them. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

**More different is better** (slide 20, ≈16:18–17:03). Measure the angle $\phi$ between two fine-tunes, as seen from their common starting point. The larger it is, the more accuracy averaging adds: almost nothing at 20–30 degrees,
and four to five points at 75–80. Changing the learning rate or the data augmentation gives larger angles than changing the seed.

![Slide 20 — Averaging fine-tuning runs](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-20.jpg)

*Slide 20 — each point is a pair of models: the wider the angle between them, the larger the gain from averaging. Augmentation (green) gives the widest angles. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

**Many varied models** (slide 21, ≈17:03–18:33). Over 72 fine-tunes with different hyperparameters, the ensemble ends highest on ImageNet (about 81.2%), then the greedy soup (80.8%), the best single model (80.4%) and the
uniform soup (80.0%). On the shifted test sets, both soups end near 51.4% and beat the ensemble (50.8%) and the best single model (47.8%). Some of these
fine-tunes are poor, and the greedy rule protects the soup from them.

![Slide 21 — Averaging fine-tuning runs](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-21.jpg)

*Slide 21 — accuracy as models are added. On ImageNet (left) the uniform soup (blue) stays below the best single model (brown), while the greedy soup (purple) does not. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

## Averaging a fine-tune with its starting point

Slides 14 to 16 were not presented, although Kotha returns to the idea at slide 47. This section is from the slides, except for the times given.

**WiSE-FT** (Wortsman, Ilharco et al. 2021) averages a fine-tuned model with the pre-trained model it came from. As the mixing weight moves from one to the other, accuracy traces a curve that bulges beyond both ends.
On three large models the middle of the curve is far better than the fine-tune on shifted test sets, at almost the same ImageNet accuracy, or slightly higher for some mixtures (slide 14).

![Slide 14 — Averaging fine-tuning with initialization](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-14.jpg)

*Slide 14 — mixing a fine-tuned model (orange) with its zero-shot starting point: for three models the curve goes up and out, beyond both endpoints on shifted test sets. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

The curve also beats what you get by tuning learning rate, epochs, weight decay or stopping time (slide 15). And the trick transfers to other trade-offs: for reasoning language models, mixing an early
and a late checkpoint improves both $\text{Pass@}1$ (one attempt) and $\text{Pass@}K$ (any of $K$ attempts) (slide 16, Dang et al. 2025).

![Slide 15 — Averaging fine-tuning with initialization](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-15.jpg)

*Slide 15 — the mixing curve (pink) encloses the results of tuning epochs, learning rate, optimizer and stopping time. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

![Slide 16 — Averaging fine-tuning with initialization](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-16.jpg)

*Slide 16 — the same trick for reasoning models: mixtures of an early and a late checkpoint improve single-attempt accuracy and coverage together. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

## Task vectors

Around a fine-tuned model, the weight space behaves almost linearly. Define a *task vector* as the change made by fine-tuning, $\tau = \theta_{\text{ft}} - \theta_{\text{pre}}$. You can then do arithmetic with it (slide 22, ≈17:48–18:33, Ilharco et al. 2022):
subtract it to remove a skill, add two to get both, or form analogies such as $\tau_C + (\tau_B - \tau_A)$.

![Slide 22 — Averaging fine-tuning tasks](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-22.jpg)

*Slide 22 — task arithmetic: the vector from pre-trained to fine-tuned weights can be negated, added and combined in analogies. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

The table on slide 23 shows forgetting by negation (≈18:33). Target accuracy is the skill to remove (lower is better); control accuracy is on ImageNet and should be preserved.

| Method, ViT-L/14 | Target (↓) | Control (↑) |
| --- | --- | --- |
| Pre-trained | 64.8 | 75.5 |
| Fine-tuned | 94.0 | 72.6 |
| Gradient ascent | 3.93 | 16.3 |
| Random vector | 60.9 | 72.9 |
| **Negative task vector** | **19.0** | **72.9** |

Gradient ascent also removes the skill, and destroys the model with it. One use is safety: fine-tune on unsafe data, then apply the vector in reverse (≈19:19).

## Why pre-training is different

**Hypothesis 1: the same basin, up to relabelling.** The hidden units of an MLP can be permuted without changing the function, as long as the incoming and outgoing weights are permuted together.
Two trained networks might then be the same solution with their neurons in a different order. Match the neurons first, and averaging might work (slide 25, ≈19:19–20:04).

![Slide 25 — Averaging two separate pre-training runs](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-25.jpg)

*Slide 25 — left: permuting hidden neurons leaves the function unchanged. Right: Git Re-Basin permutes model B so that it lands in model A's basin. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

Git Re-Basin (Ainsworth et al. 2022) and Model Fusion via OT (Singh and Jaggi 2019) test this. Kotha calls the evidence "somewhat mixed" (slide 26, ≈20:49–22:21). Two models were trained on different datasets:

- Plain averaging fails, with a test loss of about 5 in the middle against about 2.1 at the ends.
- After matching weights, the average is slightly *better* than the ends, at about 1.8.
- Averaging the two models' *predictions* gives about 1.3, and training one model on all the data about 1.2.

So matching explains part of the barrier, but not all of it, or else a better matching method is needed.

![Slide 26 — Averaging two separate pre-training runs](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-26.jpg)

*Slide 26 — test loss between two models trained on different data. Weight matching (green) removes the barrier of plain averaging (grey), but predictions averaged (purple) are still much better. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

**Hypothesis 2: share the start of training.** Train one model, then *fork* it into two runs with different randomness, and average those (slide 28, ≈22:21–23:51, Fort et al. 2020). Forking at the start is the same as two separate runs.
Forking at the end is like fine-tuning. The error barrier between the two children falls almost to zero when the fork comes only a few epochs into a 160-epoch run. There seems to be a short chaotic phase that
decides the basin, and models that share it can be averaged. Assignment 3 asks how much training has to be shared on the course's model.

![Slide 28 — Averaging two forked pre-training runs](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-28.jpg)

*Slide 28 — right panel: the barrier between two children of one run, against the epoch of the fork. It falls to about zero within the first few epochs. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

**Within one run** (slide 27, not presented): Lucas et al. (2021) follow the straight line from the initial weights to the final ones. With SGD the training loss falls steadily along it. With Adam it often rises first, sometimes far
above its starting value.

![Slide 27 — Averaging pre-training with initialization](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-27.jpg)

*Slide 27 — loss along the straight line from initial to final weights: a steady fall with SGD (blue), and often a hump with Adam (red). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

The section's summary (slide 29, ≈23:51): fine-tunes often share a basin. Separate pre-training runs do not, but they can be made to. More on [weight averaging and basins](weight-averaging-and-basins.md).

## The Hessian

The next two pictures are about curvature. The *Hessian* $H$ is the matrix of second derivatives of the loss. With $p$ parameters it is $p \times p$, and entry $(i, j)$ is
$\partial^2 L / \partial\theta_i \partial\theta_j$ (slide 31, ≈26:14). It is best read through its eigenvalues, one for each of its eigenvector directions (slide 32, ≈26:14–28:33):

- The **size** of an eigenvalue says how sharp (large) or flat (small) the loss is in that direction.
- The **sign** says whether the loss curves up (positive) or down (negative).

| Eigenvalues | Name | Shape |
| --- | --- | --- |
| all positive | positive definite | bowl; a minimum if the gradient is zero |
| all negative | negative definite | dome; a maximum |
| mixed signs | indefinite | saddle |
| some zero, others of one sign | semi-definite | a trough with a flat direction |

![Slide 32 — Hessian](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-32.jpg)

*Slide 32 — the four shapes: bowl, dome, saddle, and a trough with one flat direction. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

For large models the eigenvalues are typically estimated by Lanczos iterations (slide 32). See [the Hessian and curvature](hessian-and-curvature.md).

## Second-order optimizers

If you knew $H$, you could rescale every direction by its curvature. That is **Newton's method** (slide 33, ≈28:33):

$$\theta_{t+1} = \theta_t - H^{-1} \nabla_\theta L(\theta)$$

The slide gives the convergence rates of convex theory: an error of $O(1/T)$ after $T$ steps for gradient descent and $O(1/T^2)$ for Newton's method. The obstacle is size. Squaring the number of parameters "does not sound very appealing" (≈29:18).

The [noisy quadratic model](noisy-quadratic-model.md) shows both the gain and the price (slide 34, ≈29:18–30:05). With learning rate $\alpha$, batch size $B$, eigenvalues $h_i$, gradient noise $c_i$, and a preconditioner of strength $p$:

$$\mathbb{E}[\mathcal{L}(\theta(t))] \le \sum_{i=1}^{d} \left(1 - \alpha h_i^{(1-p)}\right)^{2t} \mathbb{E}[\ell(\theta_i(0))] + \sum_{i=1}^{d} \frac{\alpha c_i h_i^{-p}}{2B(2 - \alpha h_i^{1-p})}$$

With $p = 0$, plain descent, the largest eigenvalue limits the learning rate. With $p = 1$, every $h_i^{1-p}$ becomes 1 and all directions converge at the same speed. The second sum, the steady-state risk, may grow (slide 34).

**Negative eigenvalues break it.** A quadratic that curves downward promises infinite progress in that direction (≈30:53). The usual fix is the **Gauss–Newton matrix**, the first term of an exact
decomposition of the Hessian (slide 35), where $f(\theta)$ is the model's output and $z$ its pre-softmax values, with $a$ running over output dimensions:

$$\nabla^2_\theta \mathcal{L}(\theta) = \underbrace{\nabla_\theta f(\theta)^\top \thinspace \nabla^2_z \mathcal{L}(\theta) \thinspace \nabla_\theta f(\theta)}_ {\text{Gauss–Newton matrix}} + \sum_a \frac{\delta \mathcal{L}}{\delta z_a} \nabla^2_\theta [f(\theta)]_ a$$

It keeps the curvature of the loss with respect to the *outputs* and drops the curvature of the network itself. Its eigenvalues are never negative, and it agrees with the Hessian at the minima (slide 35).

**How much could it help?** Abreu et al. (2025) ran the full, very expensive method (slide 37, ≈33:13–33:58). Steps needed to reach a loss of 3.25, read off the chart:

| Optimizer | Steps |
| --- | --- |
| Gauss–Newton | about 50 |
| Layerwise Gauss–Newton | about 80 |
| SOAP | about 300 |
| Muon | about 900 |
| AdamW | a little over 3,000 |

![Slide 37 — Second-order optimizers using the Hessian](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-37.jpg)

*Slide 37 — loss against steps on a logarithmic axis: Gauss–Newton (green) needs about 50 steps where AdamW (yellow) needs over 3,000. Each of its steps costs far more. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

Two cautions. The comparison counts steps, not compute, and per step Gauss–Newton costs "way, way more than AdamW" (≈33:13). And Kotha asks the class not to take the plot too seriously: he finds it "extremely suspicious" that SOAP would be ten times faster than AdamW (≈37:06).

## What real spectra look like

Meterez et al. (2026) estimated the eigenvalues of both matrices for transformers trained with Adam at batch sizes 1, 64 and 1024 (slide 36, ≈31:39–33:13). The chart sorts the eigenvalues from largest to smallest.

![Slide 36 — Empirical spectra](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-36.jpg)

*Slide 36 — top row: sorted eigenvalues of the Hessian (red) and Gauss–Newton matrix (blue) at three batch sizes. Only the Hessian goes below zero, at the far right. The dotted line marks the vocabulary size. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

- **Two parts.** A dominant part of large eigenvalues ends at about the transformer's *vocabulary size* (the dotted line). A long tail or *bulk* of smaller ones follows (≈32:26).
- **The Hessian has many negative eigenvalues**, at the far end. They look few because the axis is logarithmic (≈31:39–32:26).
- **The Gauss–Newton matrix has none**, and the two agree closely in the dominant part.

## The river valley

**Theory first.** For a single direction of the noisy quadratic model (slide 40, ≈38:41):

$$\mathbb{E}[\ell(\theta_i(t))] = \underbrace{(1 - \alpha h_i)^{2t}}_ {\text{convergence rate}} \mathbb{E}[\ell(\theta_i(0))] + \left(1 - (1 - \alpha h_i)^{2t}\right) \underbrace{\frac{\alpha c_i}{2B(2 - \alpha h_i)}}_ {\text{steady state risk}}$$

At a constant learning rate, the second term never goes away, however long you train. An enormous batch would shrink it. Otherwise there are two classical cures, both from Polyak (slide 41, ≈38:41–40:13):

1. **Lower the learning rate** during training. The steady-state term shrinks with $\alpha$.
2. **Average the weights** along the way. For $B = 1$, $h_i = 1$ and noise variance $\sigma^2$, the average $\bar{w}_ T = \frac{1}{T}\sum_{t=1}^{T} w_t$ satisfies

$$\mathbb{E}[f(\bar{w}_ T)] - f^\ast \le \frac{f(w_0) - f^\ast}{\alpha^2 T^2} + \frac{\sigma^2}{2T}$$

where $f^\ast$ is the lowest possible loss. Both terms vanish as $T$ grows, with no change to the learning rate. If the iterates bounce around the minimum, their mean sits near it.

![Slide 41 — Theoretical intuition for gradient descent](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-41.jpg)

*Slide 41 — iterates that jump from side to side of a bowl: their average is close to the bottom even though none of them is. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

**Does training really oscillate?** "A Walk with SGD" (Xing et al. 2018) measured the cosine similarity between successive gradients (slide 43, ≈40:13–41:46). In full-batch gradient descent it starts near 1, falls after about 14 iterations, and settles near −0.9: each step
almost reverses the last. Yet the distance from the starting weights keeps growing. With SGD the value is only slightly negative, because the random part of two gradients is uncorrelated and hides the effect.

![Slide 43 — Averaging within a pre-training run](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-43.jpg)

*Slide 43 — full-batch descent (left) and SGD (right). Top: successive gradients become nearly opposite under full-batch descent. Bottom: the weights keep moving away from their start anyway. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

## What it predicts for schedules

**Hidden progress** (slide 44, ≈41:46–43:17). With a cosine or linear decay the loss falls smoothly. With a warmup-stable-decay (WSD) schedule it stays high, then plunges once the decay starts. In the river-valley picture, the
high learning rate was moving downstream all along, but bouncing high on the walls. Lowering the rate lets the iterate settle to the river, and the progress becomes visible.

![Slide 44 — Implications for learning rate schedule](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-44.jpg)

*Slide 44 — cosine runs (reds) against a constant rate with cooldowns (blues): the constant-rate curve looks worse until each cooldown, then reaches the same perplexity. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

A student objects that a noisy quadratic would show the same drop (≈43:17). Kotha agrees: a river valley is what you get from a quadratic with one sharp and one flat direction, and Polyak's results are proved on just such quadratics (≈43:17–44:03).

**Rewarming** (slide 45, ≈44:03–45:35). If the picture is right, you can raise the learning rate again after a decay, climb back up the walls, go on making hidden progress, and decay once more at little cost. In Wen et al. (2024), a WSD-S schedule with three cycles matches three separate cosine
runs at 12,500, 25,000 and 50,000 steps. Assignment 3 tests whether this is really free.

![Slide 45 — Implications for learning rate schedule](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-45.jpg)

*Slide 45 — one run whose learning rate drops and rewarms (blue, right) reaches about the same loss as three separate cosine runs (stars, left). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

## What it predicts for averaging, and where it disagrees with basins

If the iterates bounce across the river, their average should lie near it (slide 46, ≈45:35). In practice people use an equal average (Polyak) or an *exponential moving average* (EMA) that favours recent weights. Whether that recovers everything a decay would give is left to the assignment.

![Slide 46 — Implications for model averaging](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-46.jpg)

*Slide 46 — averaging iterates on both walls (white arrows to the purple dot) estimates a point on the river; decaying the learning rate (teal) goes there directly. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

It is tempting to treat basins and river valleys as one idea, since both say averaging helps. An experiment in the WiSE-FT paper separates them (slide 47, ≈46:21–47:08, ≈1:12:39–1:14:11):

- An EMA of the fine-tuning run beats the plain fine-tune, on ImageNet and on shifted test sets. The river valley predicts that.
- Averaging the fine-tune with its *starting point* helps much more on the shifted sets, reaching about 53% where the EMA model has about 47%.
- The path of the EMA during training does not match that curve. But averaging the *EMA* model with the starting point does as well again.

So the EMA does not use up the gain from basins. The two pictures overlap without being the same.

![Slide 47 — Disagreement with basins](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-47.jpg)

*Slide 47 — the bottom end of the pink curve is the plain fine-tune, the blue dot an EMA. The solid curves average each with the pre-trained model (star); the dashed line is the EMA during training, well below them. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

Kotha draws a general method from this (≈47:08–47:55). To find out whether two explanations are the same, **stack the two interventions**. If together they do no better than separately, they are probably one effect. If the gains add, something is different.

## Case study: many token horizons from one run

Often you want the final loss at many token budgets. Each budget normally needs its own run, because each needs its own learning-rate schedule. In the middle of a run the learning rate is still high, so the loss you see is not the loss you would get (slide 48, ≈47:55–48:40).
The river valley suggests three ways to do it with one main run:

1. **One long stable phase with short cooldowns** (slide 49, ≈49:27). MiniCPM (Hu et al. 2024) trains at a constant rate and branches off a brief decay at each budget. The branch ends trace the frontier. The weakness is that the best learning rate depends on the horizon, as Assignment 2 finds, and here all budgets share one peak.
2. **Horizon-free schedules** (slide 50, ≈50:14). WSqD lowers the stable rate as the inverse square root of the step count, so that it stays near the best peak for each budget, and still ends with a sharp decay. Its final loss is lower than WSD's at every horizon shown, by 0.003 at 15,000 iterations and 0.02 at 60,000 (from the insets). Cyclic schedules, which rewarm after each decay, are another option.
3. **Polyak averaging** (slide 51, ≈50:14–51:02), to estimate the loss at the bottom of the river without any decay. The lecture gives no result; it is something you "can estimate yourself".

![Slide 49 — Case study: multiple token horizons](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-49.jpg)

*Slide 49 — MiniCPM: short decays branch off one constant-rate run (greens), and the dashed line joins their ends. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

![Slide 50 — Case study: multiple token horizons](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-50.jpg)

*Slide 50 — WSD against WSqD: the schedules (left) and four horizons (right). WSqD (reds) is lower throughout, and the gap at the end of each cooldown is small. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

The classical theory of convex optimization turns out to predict well why schedules and averaging are needed (slide 52, ≈51:02). See [the river valley](river-valley.md) and [warmup and learning-rate schedules](warmup-and-schedules.md).

## Critical points: why not to worry

People in deep learning used to be "really, really scared" of local minima and saddle points (slide 54, ≈54:05). Yet nothing in today's training stack tries explicitly to avoid them (≈54:51). The rest of the lecture is a set of folklore arguments for why that is fine (slide 55, ≈54:51–56:25):

1. There are many more saddle points than local minima.
2. Local minima, if there are any, have a loss close to the global minimum.
3. Gradient descent almost always avoids saddle points.

![Slide 54 — Fear of local minima and saddle points](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-54.jpg)

*Slide 54 — the two worries: a second, worse minimum (left), and a saddle, drawn as an actual saddle in Andrew Ng's course (right). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

They are mostly theoretical, and they show how badly low-dimensional intuition can fail. A one-dimensional sketch almost always has local minima and almost never a saddle (≈56:25).

### Random landscapes

Bray and Dean (2006) study random Gaussian functions, the same style of argument that the course used for [µP](mup-and-width-scaling.md) (slide 56, ≈56:25–57:59). They compare two quantities at each critical point: the error $\epsilon$, its loss above the global minimum, and the *index* $\alpha$, the fraction of negative Hessian eigenvalues.
(This $\alpha$ is not the learning rate.) The two rise and fall together. Two things follow (slide 57, ≈57:59–59:30):

- A critical point with **high error** has many negative eigenvalues, so it is a saddle.
- A **local minimum** has $\alpha = 0$, so its error must be low.

The reason comes from random matrices (slide 58, ≈59:30–1:01:47). The eigenvalues of a random Gaussian matrix follow *Wigner's semicircle law*, centred on zero, so each is positive or negative with probability 1/2. At a critical point the Hessian's eigenvalues have the same shape, shifted by an amount that depends on
$\epsilon$. Near the global minimum it is shifted so far right that all are positive. At high error it is shifted left, and most are negative.

![Slide 58 — Statistical physics intuition](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-58.jpg)

*Slide 58 — Wigner's semicircle (top right): eigenvalues of a random matrix are spread symmetrically around zero. The error of a critical point shifts the whole shape right or left. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

Dimension does the rest. For a minimum, *every* eigenvalue has to be positive. In one dimension that is easy, and an exact saddle has probability zero. As the number of parameters grows, minima become exponentially rarer relative to saddles (≈1:01:01–1:01:47).

**Real networks agree, roughly.** Dauphin et al. (2014) measured error and index at critical points of networks trained on MNIST and CIFAR-10 (slide 59, ≈1:03:25). Both show the predicted rise. On MNIST, training error goes from about 0% at an index near 0 to 28% at about 0.23.

![Slide 59 — Statistical physics intuition](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-59.jpg)

*Slide 59 — panels (a) and (c): the more negative curvature at a critical point, the higher its training error, on MNIST and CIFAR-10. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

### Problems with no bad minima at all

For some non-convex problems it can be proved that every local minimum is global (slide 60, ≈1:04:10–1:04:55). Ge et al. (2016) prove it for matrix completion (the slide's text says "matrix multiplication"; its citation and the talk say completion). Baldi and Hornik (1989) prove it for a one-layer MLP, whose only other critical points are saddles. It is not universal: Yun et al. (2018) give examples
where local minima do exist.

![Slide 60 — No local minima in theory](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-60.jpg)

*Slide 60 — Baldi and Hornik's sketch of a landscape with one minimum, whose other flat spots are all saddle points. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

### Escaping saddles

That leaves saddles. One family of methods adds noise to push the parameters off (slide 61, ≈1:05:40, Jin et al. 2017). The region from which descent would get stuck is a thin band, so a small random nudge almost surely leaves it.

![Slide 61 — Fear of saddle points](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-61.jpg)

*Slide 61 — the "stuck region" near a saddle (green) is thin: a random point in the ball is very unlikely to fall in it. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

Even that may be unnecessary. Lee et al. (2016, 2017) prove that gradient descent almost always converges to a **local** minimum when all saddles are "strict" (slide 62, ≈1:05:40–1:06:28). Two notes on the slide: it prints "global minima", which Kotha corrects aloud to local; and it glosses "strict" as
having nonzero eigenvalues, while the usual definition is at least one *negative* eigenvalue (our note, not from the lecture). The result says nothing about speed, and saddles can still slow training down.

In **deep linear networks**, which have no activation functions but still have complicated training dynamics, training provably goes from the neighbourhood of one saddle to the next until it reaches a minimum (slide 63, ≈1:06:28–1:07:15). The loss shows a plateau at each saddle and a drop after it.

![Slide 63 — Saddle-to-Saddle](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-63.jpg)

*Slide 63 — middle panel: three plateaus in the training loss, one for each saddle visited, with sharp drops between them. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

**Synthesis** (slide 64, ≈1:07:15–1:08:00). Bad local minima are rare, the ones that exist are good, and gradient descent reaches one of them. So "chill out when doing gradient descent". Kotha adds that this theory grew up partly to explain why practitioners had never needed to care (≈1:11:06). More on [critical points](critical-points.md).

## Summary

Slide 65 (≈1:10:19–1:11:06):

- **Basins**: under the right conditions, averaged models beat their endpoints.
- **River valley**: optimization proceeds by noisy oscillation, so it needs a learning-rate decay or weight averaging within the run.
- **Critical points**: local minima and saddles are less scary than intuition suggests.

Lecture 6 is about *sharpness*, the largest eigenvalue of the Hessian: how it changes during training, and how training stays stable. (The slide says "Next week"; the lecture was two days later.) See [Lecture 6](08-sharpness-edge-of-stability-flat-minima.md).

## Questions from the class

**Does averaging weights help in general?** (≈13:15) No. It helped in fine-tuning and failed in plain pre-training. Knowing when it works is knowing when you are in the basin regime.

**How was the number of models chosen?** (≈13:15–14:00) Five seeds, probably just to make the plot. With more compute, train more; with little, two or three give most of the benefit.

**Does a better ensemble also mean a shared basin?** (≈14:00–14:46) No. Ensembling almost always helps, even for models in different basins. Only weight averaging tests for a shared one.

**A student's intuition for the difference** (≈14:46–15:32, partly inaudible). Early in pre-training, small discrepancies send runs to very different places. A converged model sits in a region full of good nearby models, so fine-tuning cannot move it far. Kotha calls this consistent with the experiments.

**Why does the greedy soup beat the best single model while the uniform one does not?** (≈24:38–25:25) Many of the fine-tunes on slide 21 are poor, and the greedy soup leaves them out. In other regimes a uniform soup could win.

**Would normalizing the weights first make averaging work?** (≈25:25) Possibly. It is in the spirit of Git Re-Basin: with the right parametrization, models might be averageable.

**How does layerwise Gauss–Newton differ from the full one?** (≈33:58–34:44) It treats each layer separately, one block of the matrix per layer, instead of the full $p \times p$ matrix.

**Doesn't Adam already estimate the Hessian?** (≈35:30) You can think of Adam as a *diagonal* approximation, or a diagonal preconditioner.

**Is that plot about fewer steps or a better optimum?** (≈36:18–37:06) With unlimited data the two are the same question. Steps are what matter if you can parallelize each step.

**Why should the river get deeper while you bounce around the top?** (≈51:02–53:20) Kotha offers a picture, a river that slopes down between level walls, and says the real explanation is for the next lecture ([Lecture 6](08-sharpness-edge-of-stability-flat-minima.md), on the central flow).

**Do odd things happen beyond two dimensions?** (≈53:20–54:05) The noisy quadratic model is already high-dimensional, since you can add as many independent directions as you like. In general such intuition is hard to build.

**What would a saddle be in one dimension?** (≈1:01:47–1:02:39) A point where the curve flattens but goes on in the same direction, so the second derivative is zero.

**What is random here, in practice?** (≈1:02:39–1:03:25) In the theory, the objective itself. In practice nothing: you measure $\epsilon$ and $\alpha$ on real models and check that they move together.

**Then why does training level off?** (≈1:08:00–1:08:45) It may not have: train longer, and the loss probably still improves. The number of parameters also limits you, and may make the landscape worse. The broader belief is that a bigger model with a reasonable optimizer can fit any well-behaved function.

**Does SGD's noise help escape saddles?** (≈1:08:45–1:09:31) A reasonable belief. You could test it by comparing the index under full-batch and stochastic training. Slide 36 has three batch sizes, but its negative eigenvalues do not settle the matter.

**Is a real language model a basin, a river valley or a set of critical points?** (≈1:11:53–1:12:39) A mixture. The many small eigenvalues of slide 36 may be river-like, and the few large ones valley-like, but there is no one-to-one mapping.

## Related pages

[Weight averaging and basins](weight-averaging-and-basins.md) · [The river valley](river-valley.md) · [The Hessian and curvature](hessian-and-curvature.md) ·
[Critical points](critical-points.md) · [Edge of stability](edge-of-stability.md) · [Noisy quadratic model](noisy-quadratic-model.md) · [Warmup and learning-rate schedules](warmup-and-schedules.md) ·
[Training stochasticity](training-stochasticity.md) · [Optimizers](optimizers.md)
