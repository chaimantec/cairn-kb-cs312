# Lecture 3 — The Noisy Quadratic Model, Momentum & Weight Decay

Tatsunori Hashimoto, Stanford CS312, Fall 2026 (Thursday, October 1) ·
[video](https://www.youtube.com/watch?v=wdjnAOrS7f8) (79 min) ·
[slides (PDF)](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf) ·
[slides (PowerPoint, with animations)](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pptx) ·
[slide-by-slide text](../raw/slides/04-noisy-quadratic-model-momentum-weight-decay.md) ·
[transcript](../raw/transcripts/04-noisy-quadratic-model-momentum-weight-decay.md)

**What this lecture establishes.** Two simple models explain a good deal of how optimizers behave on real networks.
The first is the **noisy quadratic model**: gradient descent on a quadratic bowl with noisy gradients.
It predicts that the best learning rate rises with batch size up to a limit, and that momentum and preconditioning pay
off only at large batch sizes. The second is a **scale-invariant loss**. Layer norms make a
transformer nearly indifferent to the size of its weights, so the weights drift outwards during training, and
that silently shrinks the learning rate. Weight decay counteracts the drift, so its main job in one-pass
pre-training is to control the learning rate. *Hyperball* optimizers take the idea to its end and hold the weight norm fixed.

This is the course's Lecture 3 and the fourth recording in the catalog, since a quiz comes between. The deck prints no
slide numbers, so "slide N" means PDF page N. Timestamps (≈M:SS) point into the video and the
[transcript](../raw/transcripts/04-noisy-quadratic-model-momentum-weight-decay.md). Eleven slides are
animations of which the PDF shows only the first frame; the images here show the finished
animation from the PowerPoint file (for slide 12, which loops, a frame from partway through).

## Contents

1. [Why spend four lectures on optimization](#why-spend-four-lectures-on-optimization)
2. [The parts of an optimizer](#the-parts-of-an-optimizer)
3. [AdamW](#adamw)
4. [Why deep learning optimizers are different](#why-deep-learning-optimizers-are-different)
5. [Part 1: the noisy quadratic model](#part-1-the-noisy-quadratic-model)
6. [Batch size against learning rate](#batch-size-against-learning-rate)
7. [What momentum buys](#what-momentum-buys)
8. [What preconditioning buys](#what-preconditioning-buys)
9. [Where the quadratic picture ends](#where-the-quadratic-picture-ends)
10. [Part 2: why weight norms grow](#part-2-why-weight-norms-grow)
11. [Why a growing norm matters](#why-a-growing-norm-matters)
12. [Weight decay as learning-rate control](#weight-decay-as-learning-rate-control)
13. [Hyperball: hold the norm fixed](#hyperball-hold-the-norm-fixed)
14. [Questions from the class](#questions-from-the-class)

## Why spend four lectures on optimization

The optimizer is what makes the loss go down, so it decides how much compute a model costs, and it also
affects how well the model generalizes (≈0:05–0:53). SGD to Adam and Adam to Muon each brought a
significant gain in the compute needed for large models (slide 3, ≈0:53). There is a deep theory of first-order convex
optimization, with provably optimal algorithms. The course ignores nearly all of it, because "very practical but very ugly"
variations on minibatch SGD work much better on neural networks (≈1:40–2:26).

![Slide 3 — Optimization is central to training](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-3.jpg)

*Slide 3 — better optimizers save compute: Adam against SGD (left), and Muon against AdamW (right). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

## The parts of an optimizer

All of them start from stochastic gradient descent, which steps against a gradient estimated on a sample of the data (≈3:14).
The rest are variations, and each visibly changes the path even on a two-dimensional quadratic (slide 5, ≈4:01).

![Slide 5 — Different parts of an optimizer](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-5.jpg)

*Slide 5 — the finished animation: five optimizers from the same start on one quadratic, each taking a very different path. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

- **Learning rate and batch size** (slide 6, ≈4:49–5:37). Too large a rate diverges, a tiny one crawls, and a
  small batch jitters around the minimum.
- **Preconditioning** (slide 7, ≈5:37–7:11). Multiply the gradient by a matrix. This gives each parameter its own rate, or
  rotates and rescales a narrow valley into a round bowl. Plain descent bounces between the valley's walls;
  preconditioned descent goes nearly straight. Practical optimizers learn the matrix from past gradients as they go.
- **Momentum** (slide 8, ≈7:57–8:44). Keep a running sum of gradients, like a heavy ball rolling downhill. In convex theory, Nesterov's
  version improves the convergence rate from $1/t$ to $1/t^2$; deep learning mostly uses the simpler heavy-ball form.

![Slide 6 — Learning rate and Batching](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-6.jpg)

*Slide 6 — learning rate and batch size: too large a rate diverges, too small a one crawls, and batch 1 (orange) jitters. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

![Slide 7 — Preconditioning](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-7.jpg)

*Slide 7 — preconditioning (teal) goes smoothly to the minimum where gradient descent (dashed) zig-zags. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

![Slide 8 — Momentum](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-8.jpg)

*Slide 8 — momentum (purple) swings wide and overshoots the minimum before returning. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

This lecture asks how batch size interacts with the last two, and what the learning rate even means once norms are
involved. Per-layer learning rates and Muon are left for the next lecture (slide 9, ≈9:32–11:04), [Lecture 4](05-mup-muon-scaling-optimizers.md).

## AdamW

AdamW combines momentum and preconditioning (slide 10, ≈11:04–12:37). It keeps two running averages of the
gradient $g_t$, one of its value, $m_t$ (momentum), and one of its square, $v_t$ (the preconditioner), with
decay rates $\beta_1$ and $\beta_2$. After bias correction (the hats), weights $W_t$ are updated with
learning rate $\eta_t$, weight decay $\lambda$ and a small constant $\epsilon$:

$$m_{t+1} = \beta_1 m_t + (1 - \beta_1) g_t, \qquad v_{t+1} = \beta_2 v_t + (1 - \beta_2) g_t^2$$

$$W_{t+1} = W_t - \eta_t \frac{\widehat{m}_ {t+1}}{\sqrt{\widehat{v}_ {t+1}} + \epsilon} - \eta_t \lambda W_t$$

The slide leaves out the square root, which Hashimoto notes aloud (≈11:51). It also prints $\beta_1$ in the bias correction
of $v$, where $\beta_2$ is meant.

Two remarks explain its behaviour. If the gradient were constant, numerator and denominator would
cancel, leaving only its sign, so AdamW acts somewhat like **sign descent**: the step size does not depend on the size of the gradient.
And the "W" means *decoupled* weight decay: the decay term is applied directly to the weights,
instead of being added to the loss and passing through the momentum machinery (≈12:37).

## Why deep learning optimizers are different

**They want loose solutions fast.** Operations research drives the optimization error towards zero. In machine
learning, the finite sample already leaves uncertainty about the best model, so what counts is
reaching the statistically indistinguishable region as quickly as possible (slide 11, ≈14:09–14:57).

**They only have to work on neural networks**, and the network can be changed to suit them. Architecture and
optimizer have co-evolved: residual connections and layer norm make the loss easier to optimize, and optimizers
in turn exploit the structure that creates (slide 13, ≈14:57–15:43, ≈18:01–18:47).

![Slide 13 — Implications for optimizer architecture codesign](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-13.jpg)

*Slide 13 — co-design: architectures that make losses easy to optimize (top), and optimizers that exploit the structure (bottom). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

Adam's convergence proof shows the difference in priorities. The proof was wrong: for any fixed $\beta$ values there is a
convex function on which Adam never settles, because near the minimum the gradients shrink, the
denominator shrinks with them, and the step stays large (slide 12, ≈16:30–17:16). Hashimoto thinks this hardly mattered. Nobody trains a language model to a stationary point, and
Adam was made to be good on deep networks, not on every convex function (≈17:16–18:01).

![Slide 12 — Does adam converge?](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-12.jpg)

*Slide 12 — a convex function on which SGD and Nesterov settle while Adam keeps moving. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

So the working attitude is to understand the **macroscopic** behaviour first (what a learning rate or batch size does
to the loss curve), and to go down to individual update steps from there (slide 14, ≈19:32–20:20).

## Part 1: the noisy quadratic model

This part follows a paper by Guodong Zhang, Roger Grosse and others, "Which Algorithmic Choices Matter at Which Batch
Sizes?" (slide 16, ≈22:37). Why trust something so simple? On real networks it gets two patterns right (slide 17,
≈23:24–24:55). At small batches the best learning rate grows linearly with batch size, then stops, and keeps growing for
longer with momentum. And the number of steps to reach a target falls as batches grow, up to a
*critical batch size* beyond which the returns diminish.

![Slide 17 — Why NQM?](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-17.jpg)

*Slide 17 — what the model gets right: learning rate rising with batch size (left), and steps falling until a critical batch (right). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

The model is a quadratic loss with noisy gradients (slide 18, ≈24:55–26:30). Rotate the coordinates so that the axes line up with the
bowl's. For coordinate $\theta_i$ with curvature $h_i$, the loss is $\tfrac{1}{2} h_i \theta_i^2$ and the gradient is $h_i \theta_i$ plus Gaussian noise of
variance $c_i / B$, where $B$ is the batch size. (The slide's second expression for the loss omits the $\tfrac{1}{2}$.) The key simplification is that the noise shares the bowl's
axes, so every coordinate evolves independently. With learning rate $\alpha$, the expected loss in one coordinate is

$$\mathbb{E}[\ell(\theta_i(t))] = (1 - \alpha h_i)^{2t} \thinspace \mathbb{E}[\ell(\theta_i(0))] + \left(1 - (1 - \alpha h_i)^{2t}\right) \frac{\alpha c_i}{2B(2 - \alpha h_i)}$$

The first term is the starting error, which decays exponentially. The second is a **steady-state loss**: the noise keeps
kicking the parameters, so they hover around the minimum instead of reaching it (slide 19, ≈28:00). A higher learning rate speeds up the decay and
raises the steady state; a bigger batch lowers the steady state. Almost everything that follows is this one trade-off.
Hashimoto stresses that the aim is not to solve the quadratic well, for which better algorithms exist. It is to
study the *simple* algorithms on it, since that turns out to give useful intuition (≈23:24, ≈28:48).

![Slide 19 — Dynamics under the NQM](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-19.jpg)

*Slide 19 — particles hover around the minimum; the steep direction settles fast at a high loss, the flat one slowly at a lower loss. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

The derivations and predictions are collected on [the noisy quadratic model](noisy-quadratic-model.md).

## Batch size against learning rate

Suppose we want to reach a target loss in as few steps as possible. With a small batch, the noise caps the learning rate: any
higher and the steady state sits above the target. Slide 20 calls this the *noise wall*. Doubling the batch halves the noise, which
allows roughly double the learning rate and half the steps. That is the linear regime (≈28:48–29:34).

![Slide 20 — Batch size vs learning rate dynamics](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-20.jpg)

*Slide 20 — left, the noise wall has moved up to the stability wall; right, steps fall in proportion to batch size and then level off. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

It ends at the *stability wall*. Even without noise, gradient descent on a quadratic diverges once $\alpha$ exceeds $2/h$, where
$h$ is the largest curvature. When the batch is big enough for the noise wall to reach it, a bigger batch cannot
buy a bigger learning rate, and the curve of steps against batch size goes flat (slide 20, ≈29:34–30:20).

## What momentum buys

Momentum SGD keeps a running sum $m_i$ with decay $\beta$ and steps along it, which also accumulates noise (slide 21, ≈30:20–31:07).
Its expected loss again splits into a decaying term and a steady state, and the steady state gets worse as $\beta$ approaches 1.

What the decaying term does depends on the **damping** (slide 22, ≈31:53–32:39). At low $\beta$ a coordinate is *overdamped*: it slides smoothly into the
minimum. At high $\beta$ it is *underdamped*: it overshoots and oscillates. Slide 23 sweeps $\beta$ on a single coordinate (≈34:12–35:45), and shows four things.

![Slide 22 — Understanding momentum dynamics in NQM](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-22.jpg)

*Slide 22 — overdamped and underdamped paths, and distance to the minimum over time in a steep and a flat direction. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

![Slide 23 — Damping, momentum, and convergence rates](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-23.jpg)

*Slide 23 — momentum (orange) is fastest at the damping transition; SGD at the matching rate (blue) overtakes it soon after, then collapses as it nears its limit, 2/h. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

- **Overdamped, momentum is just SGD with a larger learning rate.** A sum of gradients decaying by $\beta$ multiplies a steady push by $1/(1-\beta)$, so
  the *effective learning rate* is $\alpha/(1-\beta)$. At small $\beta$, SGD run at that rate follows nearly the same path; close to the transition, momentum pulls ahead.
- **Convergence is fastest exactly at the transition** between the two regimes.
- **Underdamped, momentum gets slower**, because oscillating wastes time.
- **SGD's rate has a ceiling, $2/h$, and momentum's effective rate can go beyond it.** That is where the real gain lies (≈35:45, ≈37:16).

With several coordinates sharing one $\beta$, the slowest coordinate sets the pace, and that is the flat, overdamped one. In
the lecture's two-coordinate example, SGD at the effective rate matches momentum along it, so momentum adds nothing (slide 24, ≈39:38).

![Slide 24 — Overdamped dynamics control the convergence](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-24.jpg)

*Slide 24 — momentum and matched SGD: different in the steep direction, almost identical in the flat one, which decides the pace. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

> **A heading to read with care.** Slide 22 says "Rate limiting by high curvature directions", and Hashimoto says something similar at
> ≈33:25 before calling the overdamped direction the slowest. The slide's own plots, slide 24 and the explanation at
> ≈39:38 all show the *flat* direction limiting progress, while high curvature sets the ceiling on the learning rate. The answer at ≈38:04 has the same
> slip: as $\beta$ is lowered, it is the flat direction that becomes overdamped first, not the high-curvature one.

Put together with noise, this gives the prediction (slide 25, ≈40:26–41:11). **With small batches**, noise already forces a small learning
rate, so a method for reaching larger ones is no help. **With large batches**, noise is low, SGD is pinned
against its stability limit, and momentum can go past it.

**The evidence.** In the paper's transformer and CIFAR-10 experiments, plain SGD and heavy ball take the same number of steps at small
batches and separate as the batch grows (slide 26, ≈41:11–42:45). A later paper by Marek and
others makes the point at scale: SGD with batch size 1 and no momentum roughly matched the original GPT-3 AdamW
settings when training a 1.3B model (slide 27, ≈43:32–44:17). One way to see modern optimizers is that they
**extend the range of usable batch sizes**, which matters because big batches are what can be spread over many accelerators (≈43:32).

![Slide 26 — Empirical support for the large-batch-momentum view](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-26.jpg)

*Slide 26 — steps to target against batch size: SGD, momentum and Adam nearly agree at small batches and fan out at large ones; K-FAC (red) is ahead throughout on CIFAR-10. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

![Slide 27 — Other papers on momentum and batch size](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-27.jpg)

*Slide 27 — at batch size 1 even SGD is competitive (left), and it matches AdamW's GPT-3 settings on a 1.3B model (right). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

## What preconditioning buys

The same argument runs again (slide 28, ≈45:48–48:09). Precondition with $P = H^p$, a power of the true curvature matrix $H$: $p = 0$ does nothing and
$p = 1$ is ideal. Stronger preconditioning speeds up the decaying term. It also stretches the flat directions along with
their noise, which raises the steady state. So with small batches, preconditioning cannot be turned up, and with
large ones it pays off. The measured curves agree for Adam, which pulls away from SGD only at larger batch
sizes (slide 29, ≈48:09–48:57). K-FAC, a stronger preconditioner, is ahead even at the smallest batches on CIFAR-10, and Hashimoto asks the class to ignore it for the moment (≈42:45). See [momentum and preconditioning](momentum-and-preconditioning.md).

(At ≈46:34 Hashimoto says that preconditioning would "blow up the skinny dimension", and the noise with it. By the formula on slide 28, noise in coordinate $i$ is multiplied by
$h_i^{-p}$, so the dimension meant must be one where $H$ is small: a low-curvature direction, which is a wide axis of the bowl and not a narrow one.)

## Where the quadratic picture ends

The model has even improved scaling laws, by adding batch size to them (slide 30, ≈48:57). But full-batch training at a high learning
rate breaks it: the loss falls fast while spiking all the way (slide 31, ≈49:44–50:29). A quadratic cannot do that. Without momentum it either converges cleanly or
blows up. Later optimization lectures take up why. The skill is knowing when to trust the model:
it is "like mental math" for limits and for how hyperparameters depend on each other (≈51:16).

![Slide 30 — Other NQM stuff.](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-30.jpg)

*Slide 30 — a law built on the noisy quadratic model follows the loss across batch sizes, where a Chinchilla-style law predicts flat lines. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

![Slide 31 — Limits of convex, quadratics](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-31.jpg)

*Slide 31 — where the quadratic picture fails: full-batch training that spikes at high learning rates and still makes fast progress. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

## Part 2: why weight norms grow

Quiz 1 asked students to predict the total parameter norm during training. Without intervention it keeps growing (slide 33, ≈55:04).
Two questions follow: why, and who cares?

![Slide 33 — Part 2: Norms, weight decay, hyperball](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-33.jpg)

*Slide 33 — the total parameter norm in four of the course's runs: green grows throughout, blue levels off, and purple turns down. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

**Why.** Layer norm rescales its input to a fixed size, so multiplying a weight matrix $A$ in
$\text{Loss}(\text{Norm}(Ax))$ by a constant changes nothing (slide 34, ≈56:37). The loss is *scale-invariant* in $A$. If the size
of the weights does not affect the loss, the gradient has no component along the weights: it is **tangent** to the sphere they sit
on. A step along a tangent always ends slightly outside the sphere, so every update pushes the norm up. Weight decay pulls back
towards the centre, and the two balance at an equilibrium norm (slide 35, ≈57:23).

![Slide 34 — Preliminaries: Norm invariance in transformers](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-34.jpg)

*Slide 34 — where layer norm sits in post-norm (left) and pre-norm (right) blocks. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

![Slide 35 — Norm drift in norm invariant models](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-35.png)

*Slide 35 — the update is tangent to the sphere and pushes the weights out, weight decay pulls them in, and the norm settles where the two balance. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

Slide 36 shows it on a two-dimensional toy loss (≈58:10–58:56). Two runs with the same weight decay, one starting with a large norm and one
with a small one, meet at

![Slide 36 — Norm drift in the toy case](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-36.jpg)

*Slide 36 — two runs with weight decay meet at the same norm from above and below; without it (orange) the norm keeps growing. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

$$r^\ast = \left( \frac{\eta G^2}{2 \lambda} \right)^{1/4}$$

where $\eta$ is the learning rate, $\lambda$ the weight decay and $G$ the size of the gradient (the slide does not define it further). A third run without decay just keeps
growing. A real transformer is not fully scale-invariant, the output layer being the main exception, but its normalized
parts behave this way.

## Why a growing norm matters

The loss does not care about the norm, but the *updates* do. For scale-invariant weights the size of a step is best
measured as an angle, and for plain SGD that angle is governed by an **effective learning rate**
$\eta / \Vert \theta \Vert_2^2$, where $\theta$ are the weights (slide 37, ≈59:43). As the norm grows, learning slows down without anybody having asked for it.
The course's own runs show the first half of this: the runs whose norms grow most have the smallest gradients. Since tuning the learning rate is so
important, losing control over it is the real problem (≈1:00:32).

![Slide 37 — Do we care if the norm drifts?](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-37.jpg)

*Slide 37 — larger norm, smaller gradient: the order of the four runs on the left is reversed on the right. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

The toy example with a realistic schedule shows how untidy it gets (slide 38, ≈1:01:17). The equilibrium moves
whenever the learning rate does, and the norm follows late. During the decay the norm is too large, so the effective rate runs below the one that was
set.

![Slide 38 — Back to our toy case](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-38.jpg)

*Slide 38 — with a schedule the norm lags behind its target, so the effective learning rate misses the intended one (dashed). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

## Weight decay as learning-rate control

If weight decay sets the norm and the norm sets the effective rate, then weight decay is a learning-rate control. Defazio
(2025) uses it as one, making the decay proportional to the current learning rate, $\lambda_t = \lambda \alpha_t / \alpha_{\max}$, so that the ratio
of gradient to weight stays constant (slide 39, ≈1:05:11–1:05:58).

![Slide 39 — Revisiting weight decay](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-39.jpg)

*Slide 39 — Defazio's view: the ratio of gradient to weight converges to a steady state set by weight decay and learning rate. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

The evidence goes back to 2017 (slide 40, ≈1:06:44–1:08:17). The most direct is an experiment by D'Angelo and others. They record the effective
learning rate of a run *with* weight decay, then replay it in a run with *none*. The loss curves
nearly coincide, so in that setting the effective learning rate accounts for what the decay did.
Weight decay has other effects too, which the lecture leaves for later.

![Slide 40 — Evidence for this view](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-40.jpg)

*Slide 40 — three pieces of evidence; on the right, runs without decay that copy the effective learning rate also copy the loss. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

*(Slide 40's heading says that weight decay "improves loss in one pass SGD". On its chart the run without decay has the lowest loss until about iteration 36,000. The decayed runs
come out ahead only near the end, and by little: all three settings finish between about 3.28 and 3.30.)*

The mechanism, formulas and caveats are on
[weight decay and the effective learning rate](weight-decay-and-effective-learning-rate.md).

## Hyperball: hold the norm fixed

Instead of steering the norm indirectly, why not fix it? Roger Grosse's lecture notes suggested normalizing the weights
explicitly, remarking that it was "not common practice" (slide 41, ≈1:09:03). It does work, with care about *which* weights (slide 42, ≈1:09:03–1:09:49). Leave the output layer
alone, because its norm expresses confidence. Leave the norm layers' own gains alone, since they set the scale of each layer. Leave the embedding
alone, because its norms may carry information such as word frequency. Normalize the internal matrices: attention and MLP.

![Slide 42 — Subtleties](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-42.jpg)

*Slide 42 — weights to leave alone: the output layer, the norm gains and the embeddings. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

**Hyperball** wraps any base optimizer (slide 43, ≈1:10:34–1:11:23). Take the update it proposes, normalize it, step by $\eta_t R$ in that direction,
and project the weights back to the sphere of radius $R$, by default the Frobenius norm of the initial matrix. MuonH and AdamH are the wrapped
versions of Muon and AdamW. It is one of several related ideas found at about the same time (slide 44, ≈1:11:23–1:12:54).

- **Loss.** Both wrapped versions beat their originals at every size from 130M to 1.2B, by small margins that Hashimoto expects are
  significant. In an 8B run the norm stays flat, and MuonH overtakes AdamW late in training (slide 45, ≈1:12:54–1:13:39).
- **Transfer.** With norms fixed, the best learning rate moves about 1.4x as depth goes from 4 to 512 layers, against 2–4x without
  (slide 46, ≈1:13:39–1:14:26). The class tests this on its own model.
- **Replication.** A group at EPFL reproduced the core gains while proposing a variant of their own (slide 47, ≈1:14:26–1:15:11).

![Slide 45 — How does it work?](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-45.jpg)

*Slide 45 — Hyperball versions reach lower loss (left), keep the norm flat (middle), and overtake AdamW late in training (right). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

![Slide 46 — Hyperparameter transfer](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-46.jpg)

*Slide 46 — the best learning rate (stars) at depths from 4 to 512: it wanders for AdamW, drops fourfold for MuonW after 8 layers, and stays nearly put for AdamH and MuonH. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

![Slide 47 — Some corroborating evidence](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-47.jpg)

*Slide 47 — EPFL's replication: optimizers on the sphere against their originals (left), compute savings (middle) and width transfer (right). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

More is on [hyperball](hyperball.md). It is also the lecture's example of co-design (slide 48, ≈1:15:58): a dull-looking question about the
shape of a norm curve led to an optimizer that would make no sense outside deep learning. The closing point, borrowed from Grosse, is that the hard part of
such a science is knowing which observations are worth explaining (slide 50, ≈1:17:30).

![Slide 48 — Optimizer architecture codesign](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-48.jpg)

*Slide 48 — the co-design cycle: dynamics suggest constraints on the model, and those constraints shape the optimizer. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

## Questions from the class

- **Do these predictions hold for language models?** The concrete ones about batch size, momentum and preconditioning do, even at
  large scale. Hashimoto would bet much less on the detailed damping diagrams (≈36:31).
- **Why not give each direction its own $\beta$?** That would be like preconditioning. If you knew the curvatures you could do many cleverer things; here the
  algorithm is kept simple on purpose (≈38:50).
- **Is batch size 1 a good idea?** It generalizes better, which helps when data is limited, but it is terrible for systems, where
  big batches are needed (≈45:02).
- **Should you ever add noise so that larger batches stay useful?** No. Noise only raises the steady state. The wall at
  large batches comes from stability, and noise does not move it (≈51:16–53:34).
- **If only the steady state stops you, why not lower the learning rate at the end?** That is exactly the intuition behind learning-rate schedules
  (≈53:34–54:19).
- **Is the transformer really invariant to its weights' size?** Mostly. Normalized queries, keys and residual inputs are; the output head is not
  (≈1:02:50–1:03:35).
- **Why divide by the norm squared?** Looking only at the angular part of the update, one factor of the norm comes from each of two places
  (≈1:04:24). The recorded answer is brief and partly unclear.

## Related pages

[Noisy quadratic model](noisy-quadratic-model.md) · [Momentum and preconditioning](momentum-and-preconditioning.md) ·
[Weight decay and the effective learning rate](weight-decay-and-effective-learning-rate.md) · [Hyperball](hyperball.md) ·
[Learning-rate sweeps](learning-rate-sweeps.md) · [Lecture 2](02-hyperparameter-tuning-scaling-laws-debugging.md)
