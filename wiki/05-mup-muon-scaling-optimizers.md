# Lecture 4 — µP & Muon: Scaling Optimizers to Infinite Width

Tatsunori Hashimoto, Stanford CS312, Fall 2026 (Tuesday, October 6) ·
[video](https://www.youtube.com/watch?v=bZCbIoeY1fQ) (69 min) ·
[slides (PDF)](https://deep-learning-alchemy.github.io/assets/slides/lecture_04.pdf) ·
[slide-by-slide text](../raw/slides/05-mup-muon-scaling-optimizers.md) ·
[transcript](../raw/transcripts/05-mup-muon-scaling-optimizers.md)

**What this lecture establishes.** A sensible optimizer should keep working however large the model gets. The first half
takes that literally. It sends the width of a simple network to infinity and asks which output scales, initializations and
learning rates keep the activations stable while the network still learns. Counting powers of the width is enough to
answer, and the answer is a family of rules that includes **µP** (written muP on the slides). One practical message is that different
layers need different learning rates. The second half reaches the same goal by another route: choose the *update* so
that it cannot move the activations too far. That leads to **Muon**, which replaces the gradient matrix by one whose singular
values are all equal. The lecture ends with evidence that this neat story is only partly right.

This is the course's Lecture 4 and the fifth recording in the catalog. The deck prints no slide numbers, so "slide N" means
PDF page N. Timestamps (≈M:SS) point into the video and the [transcript](../raw/transcripts/05-mup-muon-scaling-optimizers.md).
The recording begins after the class logistics; what those slides say is on [course logistics](course-logistics.md#quizzes).

## Contents

1. [Why take a model to infinity](#why-take-a-model-to-infinity)
2. [The toy model and the two goals](#the-toy-model-and-the-two-goals)
3. [Stable is not enough: the NTK](#stable-is-not-enough-the-ntk)
4. [Three knobs: the abc parametrization](#three-knobs-the-abc-parametrization)
5. [Stability at initialization](#stability-at-initialization)
6. [Gradients and optimizer steps](#gradients-and-optimizer-steps)
7. [Stability during training](#stability-during-training)
8. [What is being swept under the rug](#what-is-being-swept-under-the-rug)
9. [The resulting recipes](#the-resulting-recipes)
10. [Does it work?](#does-it-work)
11. [From muP to Muon](#from-mup-to-muon)
12. [Practical Muon and Newton–Schulz](#practical-muon-and-newtonschulz)
13. [Muon at scale](#muon-at-scale)
14. [Why does Muon work?](#why-does-muon-work)
15. [Lessons from the optimization unit](#lessons-from-the-optimization-unit)
16. [Questions from the class](#questions-from-the-class)

## Why take a model to infinity

Models keep growing and each large run costs more, so training has to be stable and efficient at sizes nobody has tried
before (slide 7, ≈0:05). Until now the course handled this with fitted
[scaling laws](scaling-laws.md): measure the best learning rate or batch size at several sizes, fit a power law, extrapolate. This lecture
asks *why* the learning rate has to change with model size at all (slide 9, ≈1:40–2:25).

![Slide 7 — Pushing things to the limit](../raw/images/05-mup-muon-scaling-optimizers/slide-7.jpg)

*Slide 7 — why scaling matters: open models' parameter counts step upwards within a year (top), and training cost grows about 2.7x a year (bottom left). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_04.pdf)*

![Slide 9 — Scaling limits of learning rates](../raw/images/05-mup-muon-scaling-optimizers/slide-9.jpg)

*Slide 9 — the best batch size rises and the best learning rate falls with training compute (top); the best learning rate by depth for four optimizers (bottom, from Lecture 3). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_04.pdf)*

The method is to take a limit. If an optimizer is sane, it should behave sensibly for an arbitrarily large model
(≈0:53). There are two questions, and they correspond to the two halves of the lecture: what is the largest step
we can take, and what kind of step should we take (slide 8)?

![Slide 8 — Advanced topics in scaling and norms](../raw/images/05-mup-muon-scaling-optimizers/slide-8.jpg)

*Slide 8 — the two questions: the largest step in the infinite-width limit (top), and the right notion of distance for a step (bottom). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_04.pdf)*

The plan for the first half is to write down a simple model, list the knobs, study how the model behaves as it grows, and carry
the rules back to transformers (slide 10, ≈2:25–3:12). The exposition follows Everett et al., "Scaling Exponents Across
Parameterizations and Optimizers". Hashimoto recommends its appendix (Appendix B) for the careful version of the arithmetic (≈3:12, ≈23:17). A second
paper by Greg Yang and others, "A Spectral Condition for Feature Learning", is recommended as easy to follow.

## The toy model and the two goals

The model is a stack of matrix multiplications and nonlinearities (slide 11, ≈4:01–5:33):

$$z_1 = \phi(n^{-a_1} W_1 \cdot x), \qquad z_l = \phi(n^{-a_l} W_l \cdot z_{l-1}) \ \text{ for } l \in [2, L], \qquad z_{L+1} = n^{-a_{L+1}} W_{L+1} \cdot z_L$$

Here $x$ is the input, $W_l$ the weights of layer $l$, $\phi$ the nonlinearity, $z_l$ the activations, $z_{L+1}$ the logits, and
$n$ the **width**. Each layer also has a scalar multiplier $n^{-a_l}$. Only $n$ goes to infinity. Depth, the number of steps, the
size of the inputs and the loss gradients all stay fixed. The input and output sizes $d$ are fixed too, so $W_1$ is $n \times d$, $W_{L+1}$ is $d \times n$, and the
hidden matrices are $n \times n$ (slide 16).

A full description of training is out of reach even for this model, so the lecture asks for only two properties (slide 12, ≈6:19–7:52):

- **Stable.** Activations keep a constant scale, $z^t = \Theta(1)$, and logits stay $O(1)$, throughout training. ($O$ is an upper
  bound on growth with $n$; $\Theta$ means exactly that order; $\Omega$ is a lower bound.)
- **Nontrivial.** The logits change by at least a constant amount, $\Delta z = \Omega(1)$, at some step. Without this,
  a zero learning rate or a zero initialization would count as a success.

## Stable is not enough: the NTK

The **neural tangent kernel** (NTK) limit is stable and still useless (slide 13, ≈7:52–9:25). Take a two-layer network with
$m$ hidden units, output $\frac{1}{\sqrt{m}} \sum_i a_i \phi(w_i^\top x)$, weights of constant size and a constant learning rate. As
$m$ grows, each weight moves only $O(m^{-1/2})$. The network never leaves the neighbourhood of its initialization, so it can be
replaced by its Taylor expansion there: a regression whose features are the gradients $\nabla_\theta f(x)$.

![Slide 13 — Aside: feature learning (and why we care)](../raw/images/05-mup-muon-scaling-optimizers/slide-13.jpg)

*Slide 13 — the two-layer network of the NTK example: with many hidden units, each weight barely moves. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_04.pdf)*

That made the network analysable, which excited theorists. But if the weights hardly move, the features never change, and learning features is
the point of a neural network (≈10:12). In the word-embedding experiment on slide 14, the NTK scores 0.0 on word analogies, against 43.31
and 56.45 for µP on the two datasets, and its embeddings leave cities and states mixed together. "There are stable limits that are not
useful at all" (≈10:58).

![Slide 14 — Aside 2: we don’t want the NTK limit](../raw/images/05-mup-muon-scaling-optimizers/slide-14.jpg)

*Slide 14 — word embeddings: cities and states stay mixed under the NTK (first panel) and separate with feature learning (third); the NTK scores 0.0 on analogies. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_04.pdf)*

## Three knobs: the abc parametrization

Three choices were made silently in the NTK example: the output scale of each layer, the initialization scale, and the learning
rate (slide 15, ≈10:58–11:45). The **abc parametrization** makes each of them a power of the width, separately for every layer (slide 16, ≈14:05–15:36):

| Knob | Form | Meaning |
| --- | --- | --- |
| $a_l$ | multiplier $n^{-a_l}$ | scales the layer's output |
| $b_l$ | $W_l \sim N(0, n^{-2b_l})$ | scales the initialization; the standard deviation is $n^{-b_l}$ |
| $c_l$ | learning rate proportional to $n^{-c_l}$ | scales the layer's step, on top of one shared base learning rate |

The question is then precise: which $(a, b, c)$ give a limit that is both stable and nontrivial? Two motives were given in
class. The physicist's is that natural quantities should not blow up when a size goes to infinity. The engineer's is **hyperparameter
transfer**: with the right exponents hidden underneath, you can tune one base learning rate on a small model and reuse it on a large
one (≈12:32–13:18).

## Stability at initialization

This is the warm-up, and Hashimoto asks students to understand it well (≈16:24). Sizes are measured by the **RMS norm**, the
typical size of one entry, and the nonlinearity is ignored because it changes sizes by roughly a constant.

**First layer** (slide 17, ≈16:24–17:56). Each entry of $W_1 x$ is a sum of $d$ products. Since $d$ is fixed, its size is just that of the weights,
$n^{-b_1}$. With the multiplier, $z_1 = O(n^{-a_1 - b_1})$. (The slide's list drops the minus signs in these exponents; its headline formula has them.)

**Hidden layers** (slide 18, ≈19:28–20:14). Now each entry is a sum of $n$ random products, and the sum grows as $\sqrt{n}$.
That adds one half to the exponent: $z_l = O(n^{-a_l - b_l + \frac{1}{2}})$. If the layer below is stable, this one is too, provided the exponent is zero. So stability at initialization requires

$$a_1 + b_1 = 0, \qquad a_l + b_l = \tfrac{1}{2}, \qquad a_{L+1} + b_{L+1} \ge \tfrac{1}{2}$$

The last is an inequality because the logits are allowed to shrink (≈21:00).

**Familiar special case.** He (Kaiming) initialization uses no multiplier, $a_l = 0$, and weights of standard deviation proportional
to $1/\sqrt{n}$, so $b_l = 1/2$. That satisfies the hidden and last-layer conditions (slide 19, ≈21:46–22:31). It is the same idea as Xavier
initialization in [Lecture 2](02-hyperparameter-tuning-scaling-laws-debugging.md), derived by counting exponents.

![Slide 19 — Warmup: kaiming init and activation stability](../raw/images/05-mup-muon-scaling-optimizers/slide-19.jpg)

*Slide 19 — activations by layer: they collapse towards zero with the old initialization (top) and keep one shape with the normalized one (bottom). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_04.pdf)*

## Gradients and optimizer steps

Initialization is the easy part. What remains is stability *throughout* training, and nontriviality (slide 20, ≈22:31–23:17).
Both depend on updates, so gradients come first.

**Gradients** (slide 21, ≈23:17–25:35). Back-propagation multiplies by the same matrices transposed, so the same counting works backwards. Writing the gradient's size as
$n^{-g_l}$, assuming the loss itself does not blow up with width:

$$g_l = a_{L+1} + b_{L+1} + \sum_{i=l+1}^{L} \left(a_i + b_i - \tfrac{1}{2}\right) + a_l$$

The sum vanishes when initialization is stable, leaving $g_l = a_l + a_{L+1} + b_{L+1}$, and $g_{L+1} = a_{L+1}$ for the last layer. (The
slide states the assumption as $\partial L / \partial W_{L+1} = \Theta(1)$. By the slide's own chain rule and its $g_{L+1} = a_{L+1}$, the derivative with
respect to the logits $z_{L+1}$ must be meant. The slide also omits the upper limit of the sum.)

**Optimizers** (slide 22, ≈25:35–27:06). Both are simplified drastically. An SGD step is the gradient times the learning rate, so it has size
$n^{-g_l - c_l}$. Adam behaves roughly like sign descent: it normalizes the gradient away, so its step has
size $n^{-c_l}$, set by the learning rate alone. The rest of the derivation uses Adam.

## Stability during training

After some training, the weights have moved by $\Delta W_l$ and the activations below by $\Delta z_{l-1}$. Expanding the product gives four
terms (slide 23, ≈27:52–28:40):

$$z_l = n^{-a_l} \left( W_l z_{l-1} + W_l \Delta z_{l-1} + \Delta W_l z_{l-1} + \Delta W_l \Delta z_{l-1} \right)$$

The first is the activation at initialization and is already controlled. The other three are matrix–vector products whose size
depends on how well the two factors line up, which nobody knows in advance. So the lecture gives each an unknown **alignment exponent**, which measures how
much larger the product is than the sizes of its factors suggest (≈29:27–30:13):

| Exponent | Product | Reading |
| --- | --- | --- |
| $\omega_l$ | $W_l \Delta z_{l-1}$ | initial weights with the change in activations |
| $\alpha_l$ | $\Delta W_l z_{l-1}$ | weight update with the initial activations |
| $u_l$ | $\Delta W_l \Delta z_{l-1}$ | weight update with the change in activations |

If the factors are independent, a sum of $n$ random terms grows as $\sqrt{n}$, so the exponent is $1/2$. If they point the same way, it grows as
$n$, so the exponent is 1. Real values should lie between (≈36:21–37:07; the captions have "1 over n" for the
aligned case, but an exponent of 1 means $n$). A fourth symbol, $r_l$, is a placeholder for how much the activations move: $\Delta z_l \sim n^{-r_l}$. We want $r_l = 0$, movement that
neither explodes nor fades with width (≈35:36–36:21).

Requiring every term to stay $O(1)$ under Adam gives (≈31:47–34:50):

| Layer | Constraints | Slide |
| --- | --- | --- |
| First | $a_1 + c_1 \ge 0$ | slide 24 |
| Hidden | $\frac{1}{2} + r_{l-1} - \omega_l \ge 0$, $a_l + c_l - \alpha_l \ge 0$, $a_l + c_l + r_{l-1} - u_l \ge 0$ | slide 25 |
| Logits | $a_{L+1} + b_{L+1} + r_L - \omega_{L+1} \ge 0$, $a_{L+1} + c_{L+1} - \alpha_{L+1} \ge 0$, $a_{L+1} + c_{L+1} + r_L - u_{L+1} \ge 0$ | slide 26 |

**Nontriviality** then costs almost nothing: make at least one of the three logit constraints an equality, so that this term is $\Theta(1)$ and the logits really move
(slide 28, ≈38:42–39:28).

## What is being swept under the rug

Hashimoto is open about the shortcuts.

- **No cancellation of leading terms.** The argument treats $\Theta(n) - O(n)$ as $\Theta(n)$. But $(n + \log n) - n$ is only $O(\log n)$. The
  derivation assumes the terms are "orthogonal enough" not to cancel, because working out the constants is basically impossible
  (slide 27, ≈37:56–38:42). Some areas of physics make the same bet.
- **Alignment is assumed, not derived,** and it changes during training (below).
- **Nonlinearities are ignored.** For the two-sided $\Theta(1)$ bounds they do matter (≈18:43–19:28).
- **Only the second step is worked out.** Later steps add bookkeeping, which is left to the paper's appendix (≈31:47).

The payoff is a calculation that "is probably intractable" done exactly (≈38:42), and answers that turn out to be useful in practice.

## The resulting recipes

Slide 29 collects every constraint for SGD, Adam and Adafactor (≈39:28). Choose the alignment exponents, set $r_l$ to zero to get feature learning, and any
$(a, b, c)$ that satisfies the list is a valid way to scale. Slide 30 lists four named families: standard, NTK, µP and mean-field (≈40:14). This is the part of the table for
**Adam**, each entry being the factor by which a quantity scales with the width $n$:

| Family | Layer | Init variance | Multiplier | Adam LR, full alignment | Adam LR, no alignment |
| --- | --- | --- | --- | --- | --- |
| Standard | embedding | $1$ | $1$ | $1$ | $1$ |
| | hidden | $1/n$ | $1$ | $1/n$ | $1/\sqrt{n}$ |
| | readout | $1/n$ | $1$ | $1/n$ | $1/\sqrt{n}$ |
| NTK | embedding | $1$ | $1$ | $1$ | $1$ |
| | hidden | $1$ | $1/\sqrt{n}$ | $1/\sqrt{n}$ | $1$ |
| | readout | $1$ | $1/\sqrt{n}$ | $1/\sqrt{n}$ | $1$ |
| µP | embedding | $1/n$ | $\sqrt{n}$ | $1/\sqrt{n}$ | $1/\sqrt{n}$ |
| | hidden | $1/n$ | $1$ | $1/n$ | $1/\sqrt{n}$ |
| | readout | $1/n$ | $1/\sqrt{n}$ | $1/\sqrt{n}$ | $1$ |
| Mean-field | embedding | $1$ | $1$ | $1$ | $1$ |
| | hidden | $1$ | $1/\sqrt{n}$ | $1/\sqrt{n}$ | $1$ |
| | readout | $1$ | $1/n$ | $1$ | $\sqrt{n}$ |

"Full alignment" means $\alpha_l = u_l = 1$ and "no alignment" means $\alpha_l = u_l = 1/2$; $\omega_l$ is $1/2$ in both. The table answers the
opening question. In the standard parametrization, a hidden layer's Adam learning rate has to fall as the width grows, by up to $1/n$, while the embedding's should not
change at all. One global learning rate cannot do both. [µP and width scaling](mup-and-width-scaling.md) shows how to check an
entry against the constraints.

## Does it work?

**The original µP paper** ("Tensor Programs V", Greg Yang and others; slide 31, ≈43:21–44:07). With standard practice, the best learning rate moves
from about $2^{-10}$ at width 128 to about $2^{-16}$ at width 8192, and widths above 2048 bring no lower loss. With µP, the best rate stays near $2^{-10}$ to
$2^{-9.5}$ at every width, and wider networks keep improving. The left panels track the first four steps. The change in logits and attention logits
grows with width in the standard parametrization and stays flat in µP. (Word embeddings are flat in both.)

![Slide 31 — Results from original muP](../raw/images/05-mup-muon-scaling-optimizers/slide-31.jpg)

*Slide 31 — left: the change in logits grows with width in the standard parametrization (top row) and not in µP (bottom row). Right: the best learning rate shifts with width in standard practice and stays put with µP. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_04.pdf)*

**Alignment, measured** (slide 32, ≈41:00–42:33). In 1.9B-parameter models the exponent starts at 0.5, as it must with random weights, and rises
during warmup as gradients correlate the weights with the activations. Hidden layers reach about 0.6 to 0.8. The readout layer goes higher, up to about 0.98 in µP. Most curves peak near
the end of warmup and then settle or fall back. So neither assumption is right for the whole run. Hashimoto finds this unfortunate: which
alignment to choose is unclear, and adjusting it during training has, as far as he knows, not really been done.

![Slide 32 — Alignment in practice](../raw/images/05-mup-muon-scaling-optimizers/slide-32.jpg)

*Slide 32 — measured alignment over training for four families: every curve starts at 0.5, and the readout layer (orange) rises highest during warmup. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_04.pdf)*

**Per-layer learning rates, tested** (slide 33, ≈44:07–44:53). Everett et al. trained models up to 27B parameters. With per-layer rates, the best
*base* learning rate barely moves with width for the standard, NTK and µP families (fitted exponents of −0.05, −0.02 and −0.06). It had been believed that the standard parametrization's rate must drift.
Mean-field is the exception, at 0.26.

![Slide 33 — Per-layer LRs](../raw/images/05-mup-muon-scaling-optimizers/slide-33.jpg)

*Slide 33 — top: loss against model size, where per-layer learning rates bring the families together. Bottom: the best base learning rate (orange) stays put across widths, except for mean-field. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_04.pdf)*

The table on slide 34 gives the resulting losses (≈44:53–45:41). The Adam rows are the 27B points of slide 33:

| Adam | Global LR | Per-layer (full), default constants | Per-layer (full), tuned constants | Per-layer (none), tuned constants |
| --- | --- | --- | --- | --- |
| Standard | 2.625 | 2.576 | **2.572** | 2.575 |
| NTK | 2.592 | 2.615 | 2.591 | **2.581** |
| µP | 2.727 | 2.646 | 2.599 | **2.590** |
| Mean-field | 2.638 | **2.630** | 2.633 | 2.638 |

Per-layer rates help most families, and with tuned constants the first three end up within about 0.03 of each other. The gain is not uniform: NTK gets worse at
the first step, and mean-field hardly changes. Note also that µP is *not* the best parametrization here; with one global
rate it is the worst. The lesson is to respect the exponents, not that one family wins (≈47:12–47:58).

## From muP to Muon

µP picks scalings so that the activations move by a constant amount, $\Delta z_l = \Theta(1)$. The alternative is to pick updates from a set that
guarantees it (slide 36, ≈48:44–49:30).

![Slide 36 — From muP to muon](../raw/images/05-mup-muon-scaling-optimizers/slide-36.jpg)

*Slide 36 — gradient descent as a step inside a ball: move to the point of the ball that is lowest on the linear approximation. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_04.pdf)*

Start from an odd way of writing gradient descent (slide 37, ≈50:16). With gradient $g_t$ and learning rate $\eta$,

$$\theta_t = \theta_{t-1} + \arg\min_{\Delta\theta} \left( \langle g_t, \Delta\theta \rangle + \frac{1}{2\eta} \Vert \Delta\theta \Vert_2^2 \right)$$

It follows a linear approximation of the loss, and a penalty keeps the step near the current point. The penalty is the
squared Euclidean length. Nothing says that Euclidean distance in parameter space is the right notion of "near".

µP suggests a better one (slide 38, ≈51:02–51:49). Of the terms that change a layer's output, one is directly under the optimizer's control:
$n^{-a_l} \Delta W_l z_{l-1}$. If $\Delta W_l$ is an **isometry**, with all singular values equal to 1, that term is exactly as long as $z_{l-1}$, up to the multiplier.
(The slide writes $z_l$ for the incoming activations.) So limit the update by its **operator norm**, the most it can stretch any vector:

$$\Delta W^t = \arg\min_{\Vert \Delta W \Vert_{op} \le \rho} \langle G, \Delta W \rangle_F$$

With $G$ the gradient matrix, $G = U \Sigma V^\top$ its singular value decomposition and $\rho$ the radius, the solution is (slide 39, ≈52:35–53:23)

$$\Delta W^t = -\rho \thinspace U V^\top$$

In words: decompose the gradient, throw away the singular values, keep the directions, and step a fixed amount along all of them. Hashimoto
calls this **idealized Muon**. Parameters that are not matrices, such as norm gains, still use an ordinary optimizer (≈53:23–54:10).

## Practical Muon and Newton–Schulz

The real algorithm makes three changes (slide 40, ≈54:10–54:55): it orthogonalizes the momentum instead of the raw gradient, it replaces the SVD by a fast approximation,
and it uses AdamW for the non-matrix parameters. With momentum coefficient $\mu$, buffer $B_t$ and learning rate $\eta$:

$$B_t = \mu B_{t-1} + G_t, \qquad O_t = \text{NewtonSchulz5}(B_t), \qquad \theta_t = \theta_{t-1} - \eta \thinspace O_t$$

**Newton–Schulz** (several slides spell it "Schultz") avoids the SVD, which is far too slow to run at every step (slide 41, ≈55:40–58:02). The trick is that
$G (G^\top G)^{-1/2} = U V^\top$: each singular value $\sigma$ becomes $\sigma / \sqrt{\sigma^2} = 1$. The inverse square root is the fixed point of an iteration that uses only matrix multiplications, which GPUs do very fast:

$$Y_{k+1} = \tfrac{1}{2} Y_k \left(3I - (G^\top G) Y_k^2\right)$$

Multiply the result by $G$ once at the end. This third-order version is for explanation. Muon runs a fifth-order one, with coefficients that are deliberately "wrong", as shown [below](#why-does-muon-work).

## Muon at scale

**Small runs** (slide 42, ≈58:50–59:37). In Keller Jordan's NanoGPT speedrun comparison, Muon costs 142 ms per step against Adam's 139, and reaches a given loss first in wall-clock time. SOAP, which needs 301 ms per step, takes about twice as long as
Muon to reach the same loss. In the version scaled up to 1.5B parameters, Muon ends below tuned AdamW, or matches it with 25% fewer tokens. Many sophisticated optimizers lose their
gains to their own overhead, and this one does not.

![Slide 42 — From nanoGPT to scale](../raw/images/05-mup-muon-scaling-optimizers/slide-42.jpg)

*Slide 42 — Muon (purple, left) is lowest at every wall-clock time in the NanoGPT speedrun; at 1.5B parameters (right) it matches AdamW with 25% fewer tokens. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_04.pdf)*

**Large runs** (slide 43, ≈59:37). In "Muon is Scalable for LLM Training", from Moonshot AI (the makers of Kimi), Muon reaches the same loss as AdamW with 0.519 times the FLOPs. Later models such as Kimi K2 use it.

![Slide 43 — Muon in the wild](../raw/images/05-mup-muon-scaling-optimizers/slide-43.jpg)

*Slide 43 — Muon's loss-against-compute line lies below AdamW's (left); Moonlight models trained with it on the MMLU frontier (right). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_04.pdf)*

**Patches needed at scale** (slide 44, ≈1:00:25–1:01:13):

![Slide 44 — Stability patches for muon (kimi)](../raw/images/05-mup-muon-scaling-optimizers/slide-44.jpg)

*Slide 44 — the patches for large runs: Muon without weight decay (red) leads early and is overtaken by the version with decay (blue). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_04.pdf)*

- **Weight decay.** Norms still have to be controlled (see [Lecture 3](04-noisy-quadratic-model-momentum-weight-decay.md)). On the slide, Muon without decay is ahead for
  roughly the first 49,000 iterations and behind by 0.017 at the end.
- **Matched step sizes.** Muon and AdamW run side by side on different parameters, so their updates should be of similar size. Kimi scales Muon's
  by $\sqrt{\max(A, B)}$ for an $A \times B$ matrix and multiplies by 0.2, a "sort of magic number". Validation loss goes from 2.812 to 2.789.
- **QK-clip**, which the slide names from the K2 report. The lecture only says that more stabilizing measures were added there.

## Why does Muon work?

The derivation above is close to the theoretical account, by Bernstein and Newhouse. Keller Jordan's own explanation is empirical (slide 45, ≈1:01:13–1:02:45). The updates of SGD-momentum and Adam are
nearly low-rank, dominated by a few directions. Orthogonalizing raises the rare directions, which are small in the update but may matter for learning.

Three observations suggest that exact orthogonality is not the point.

1. **Muon does not converge to orthogonal updates** (slide 46, ≈1:02:45–1:05:08). The classical iteration moves every singular value towards 1, but slowly: one that starts at 0.01 is still below 0.1 after five steps.
   Muon's polynomial has no fixed point at 1. It shoots small values up and then bounces: after five steps, all the examples sit between about 0.7 and 1.1. Speed on small singular values matters more than precision.
2. **Other powers work as well or better** (slide 47, left, ≈1:05:08–1:05:53). Raise the singular values to a power $p$ instead of removing them, which is $p = 0$. On AdamW-normalized updates, $p = 1/2$ gave the lowest loss, 2.870, against 2.879 for
   $p = 0$. The differences are small, and with plain momentum the best was $p = 1/4$ while $p = 1/2$ was worse than $p = 0$.
3. **Random or inverted spectra work too** (slide 47, right, ≈1:05:53). *Kaon* randomizes the singular values, and *Freon* makes the small ones large. Both train almost as well as Muon.

![Slide 46 — Impact of netwon schultz](../raw/images/05-mup-muon-scaling-optimizers/slide-46.jpg)

*Slide 46 — left: Muon's map (red) misses the fixed point at 1 that the classical map (green) has. Right: it lifts small singular values within a few steps, then oscillates, while the classical version (dashed) is slow. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_04.pdf)*

![Slide 47 — Questioning muon](../raw/images/05-mup-muon-scaling-optimizers/slide-47.jpg)

*Slide 47 — left: different powers of the singular values give nearly the same loss. Right: random (Kaon) and reshaped (Freon) spectra train almost like Muon. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_04.pdf)*

What survives is that the neglected directions with small singular values should be boosted. An operator-norm step of exactly 1 is not essential (≈1:06:39).

## Lessons from the optimization unit

µP's constraints lead naturally to an optimizer that works on the spectrum of a matrix, and Newton–Schulz makes it practical (slide 48, ≈1:06:39). But Hashimoto warns against overfitting to any
story in this lecture; each is broadly accurate and none is 100% right (≈1:07:28). Lectures 3 and 4 share a pattern (slide 49, ≈1:07:28–1:08:14):

1. Find the **core phenomenon**: weight norms, batch noise, feature movement, singular values.
2. Find the **right abstraction**: the [noisy quadratic model](noisy-quadratic-model.md), a scale-invariant loss, a scaling limit.
3. Find **where it breaks**. The noisy quadratic model would never have suggested Muon.

## Questions from the class

**Should we not care about constant factors, with hundreds of layers?** (≈18:43) They do affect stability, but not as a function of $n$, the only quantity taken to a limit.

**Does the choice of nonlinearity matter, since tanh is bounded?** (≈19:28) Yes. For upper bounds it hardly does, but where exact order $\Theta(1)$ is claimed, it does. This is one of the simplifications.

**Do you have to assume that $W$ and $W^\top$ are independent?** (≈30:13–31:01) Hashimoto did not think the gradient calculation needs it, and promised to check. The dynamics part does make independence assumptions that are "slightly concerning".

**What are $\omega$ and $\alpha$ in one sentence?** (≈35:36–37:07) Assumptions about how aligned two factors are: 1/2 when unrelated, 1 when they point the same way.

**Which alignment should we pick?** (≈41:00–42:33) It is unclear. 0.5 is right at initialization, and wrong later.

**Is there a trade-off, such as slower training, for transferability?** (≈47:12–47:58) µP is not always better. But with per-layer rates, most families perform similarly, and mostly better than with one global rate.

**Why is cancellation catastrophic?** (≈47:58–48:44) For stability it is mostly harmless. For nontriviality it is not: a term believed to be $\Theta(1)$ could shrink with width, and the network would stop learning.

## Related pages

[µP and width scaling](mup-and-width-scaling.md) · [Muon](muon.md) · [Optimizers](optimizers.md) · [Hyperball](hyperball.md) ·
[Hyperparameter tuning](hyperparameter-tuning.md) · [Debugging training](debugging-training.md) ·
[Lecture 3](04-noisy-quadratic-model-momentum-weight-decay.md)
