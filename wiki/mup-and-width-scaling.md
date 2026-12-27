# µP and width scaling (the abc parametrization)

How to choose output multipliers, initialization scales and per-layer learning rates so that a network behaves the same way at every width. Also
written *muP* or *mu P*. (The letters stand for "maximal update parametrization", which the lecture does not spell out.) Sources: [Lecture 4](05-mup-muon-scaling-optimizers.md), ≈0:05–48:44, and the [Quiz 2 review](06-optimization-hyperparameter-invariants-quiz.md), questions 1 and 5; slide numbers are PDF pages of each deck.
The derivation follows Everett et al., "Scaling Exponents Across Parameterizations and Optimizers"; µP itself is from Greg Yang and others.

## The problem

A learning rate tuned on a small model is wrong for a large one. One remedy is to fit a [scaling law](scaling-laws.md) to the best learning rates. The other is to find out what breaks as the model grows, and build
the correction into the model, so that one base learning rate works at every size. That is **hyperparameter transfer**, and it is the practical reason for µP (≈12:32–13:18).

Width scaling is only one version. Here the width $n$ goes to infinity while depth, number of steps, input size and loss gradients stay fixed (Lecture 4, slide 11).

## The three knobs

For layer $l$ with weights $W_l$ and incoming activations $z_{l-1}$, the layer computes $z_l = \phi(n^{-a_l} W_l z_{l-1})$, where $\phi$ is the nonlinearity (Lecture 4, slide 16):

- $a_l$ sets the **multiplier** $n^{-a_l}$ on the layer's output;
- $b_l$ sets the **initialization**, $W_l \sim N(0, n^{-2b_l})$, so entries have standard deviation $n^{-b_l}$;
- $c_l$ sets the **learning rate**, proportional to $n^{-c_l}$, on top of a shared base rate.

A larger exponent means that the quantity shrinks faster with width.

## What we ask for

- **Stability:** activations stay $\Theta(1)$ and logits stay $O(1)$ during training.
- **Nontriviality:** the logits change by at least a constant amount at some step.

Both are needed. The **neural tangent kernel** (NTK) limit is stable, but its weights move only $O(m^{-1/2})$ for $m$ hidden units, so its features stay as they were at initialization. It
becomes a regression on fixed features and learns nothing useful in the word-embedding test on slide 14 of Lecture 4 (≈7:52–10:58).

## The rule behind every step

All the arithmetic rests on one fact about a sum of $n$ products (≈20:14, ≈36:21–37:07):

- if the two factors are **independent and random**, the sum grows as $n^{1/2}$;
- if they are **fully aligned**, it grows as $n^{1}$.

At initialization the weights are random, so the exponent is $1/2$. During training the updates are correlated with the activations, and the exponent is somewhere between. The lecture calls it the
**alignment exponent**: $\alpha_l$ for (weight update) × (initial activation), $\omega_l$ for (initial weights) × (activation change), and $u_l$ for (weight update) × (activation change) (Lecture 4, slide 23).

## The constraints for Adam

Adam's step has size $n^{-c_l}$ whatever the gradient's size, because it acts roughly like sign descent (Lecture 4, slide 22, ≈26:20–27:06). With $r_l$ defined by $\Delta z_l \sim n^{-r_l}$, the conditions are (slides 18 and 24–28 of Lecture 4):

| Requirement | First layer | Hidden layers | Readout |
| --- | --- | --- | --- |
| Stable at initialization | $a_1 + b_1 = 0$ | $a_l + b_l = \frac{1}{2}$ | $a_{L+1} + b_{L+1} \ge \frac{1}{2}$ |
| Stable in training | $a_1 + c_1 \ge 0$ | $a_l + c_l \ge \alpha_l$ | $a_{L+1} + c_{L+1} \ge \alpha_{L+1}$ |
| | | $a_l + c_l + r_{l-1} \ge u_l$ | $a_{L+1} + c_{L+1} + r_L \ge u_{L+1}$ |
| | | $\frac{1}{2} + r_{l-1} \ge \omega_l$ | $a_{L+1} + b_{L+1} + r_L \ge \omega_{L+1}$ |
| Nontrivial | | | at least one of the three above is an equality |

Set $r_l = 0$ to ask for as much feature learning as stability allows. SGD's constraints also contain the gradient exponents; slide 29 of Lecture 4 has the full table for SGD, Adam and Adafactor.

### Checking a table entry

This check is ours, made from the constraints above, to show how the published table arises. Take a hidden layer with no multiplier ($a_l = 0$), full alignment ($\alpha_l = u_l = 1$) and $r_{l-1} = 0$.

1. Stability at initialization needs $b_l = 1/2$, a variance of $1/n$. This is He initialization.
2. Stability in training needs $a_l + c_l \ge 1$, so $c_l \ge 1$. The largest allowed learning rate falls as $1/n$.
3. With no alignment ($\alpha_l = u_l = 1/2$), the same line gives $c_l \ge 1/2$, a learning rate falling as $1/\sqrt{n}$.

These are the entries slide 30 prints for the hidden layers of both the standard parametrization and µP. The first layer needs only $a_1 + c_1 \ge 0$, so with $a_1 = 0$ its rate should not fall at all. That is the case for **per-layer learning rates**: no single rate fits both.

## µP and its relatives

The slide's four families for Adam under full alignment. Entries show how each quantity scales with $n$ (Lecture 4, slide 30, ≈40:14):

| Family | Multiplier (embedding / hidden / readout) | Init variance | Adam learning rate |
| --- | --- | --- | --- |
| Standard | $1$ / $1$ / $1$ | $1$ / $1/n$ / $1/n$ | $1$ / $1/n$ / $1/n$ |
| NTK | $1$ / $1/\sqrt{n}$ / $1/\sqrt{n}$ | $1$ / $1$ / $1$ | $1$ / $1/\sqrt{n}$ / $1/\sqrt{n}$ |
| µP | $\sqrt{n}$ / $1$ / $1/\sqrt{n}$ | $1/n$ / $1/n$ / $1/n$ | $1/\sqrt{n}$ / $1/n$ / $1/\sqrt{n}$ |
| Mean-field | $1$ / $1/\sqrt{n}$ / $1/n$ | $1$ / $1$ / $1$ | $1$ / $1/\sqrt{n}$ / $1$ |

The NTK row is a *parametrization*. With these per-layer learning rates it is meant to learn features, unlike the NTK *limit* above, which keeps the learning rate constant.

## Evidence

**Transfer across width.** In the µP paper, the best learning rate under standard practice falls about 64-fold between widths 128 and 8192, and stays nearly put under µP. The widest standard models are also
no better than the 2048-wide one, while µP models keep improving (Lecture 4, slide 31, ≈43:21; values read from the chart).

![Lecture 4, slide 31 — Results from original muP](../raw/images/05-mup-muon-scaling-optimizers/slide-31.jpg)

*Lecture 4, slide 31 — left: the change in logits grows with width in the standard parametrization (top row) and not in µP (bottom row). Right: the best learning rate shifts with width in standard practice and stays put with µP. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_04.pdf)*

**Per-layer rates are what matters.** Everett et al. find that the standard and NTK parametrizations transfer about as well as µP once per-layer rates are used. At 27B parameters with Adam, the loss of the standard parametrization falls from 2.625 to
2.576 on switching from one global rate to per-layer rates, and µP's falls from 2.727 to 2.646 (Lecture 4, slides 33 and 34, ≈44:07–45:41). Tuning a constant factor per layer brings standard, NTK and µP to within about 0.03 of each other.
NTK is a partial exception: per-layer rates alone make it slightly worse, 2.592 to 2.615.

**Alignment moves.** Measured exponents start at 0.5, rise during warmup and settle in between, differently in each layer and family (Lecture 4, slide 32, ≈41:48). So both columns of the published table are approximations.

![Lecture 4, slide 32 — Alignment in practice](../raw/images/05-mup-muon-scaling-optimizers/slide-32.jpg)

*Lecture 4, slide 32 — measured alignment over training for four families: every curve starts at 0.5, and the readout layer (orange) rises highest during warmup. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_04.pdf)*

## Depth and the readout, on the course's model

The [Quiz 2 review](06-optimization-hyperparameter-invariants-quiz.md) uses Assignment 2's version of these ideas. Its µP, for width
multiplier $m = n/512$, initializes the embedding as $G/512$ instead of $G/n$ and the readout as $G/\sqrt{512}$, multiplies the readout by
$1/m$ and gives hidden matrices the learning rate $\eta/m$, where $G$ is a fixed Gaussian matrix (quiz paper, Q5).

**Width.** On the course model at 153.6M tokens, the baseline's best learning rate falls roughly as one over the width while µP's stays flat
(Quiz 2 review, slides 26 and 30). Fitted across widths 128 to 1024, the baseline's exponent is −0.96 (Quiz 2 review, slide 31).

**The readout.** *Almost-µP* takes µP but keeps the baseline's readout initialization and multiplier. At width 1024 its best learning rate
is 0.87 times the width-512 one, against 0.96 for µP and 0.44 for the baseline, and reusing the width-512 rate costs 0.0175 in loss against
µP's 0.0135 (Quiz 2 review, slides 27 and 28). "The readout is actually a very small contribution relative to the rest of the network" (Quiz 2 review, ≈11:41).

**Depth.** Assignment 2's depth stress test multiplies each residual branch by $c_L$ and scales the blocks' learning rate and Adam
$\epsilon$ with the depth ratio $r = L/2$: *depth-µP* uses $r^{-1/2}$ for all three, *CompleteP* uses $r^{-1}$ for the multiplier and
$\epsilon$ and leaves the learning rate alone (quiz paper, Q1). The choice is the alignment question of
[the rule behind every step](#the-rule-behind-every-step), counted over depth. Independent random blocks add like random terms, which
depth-µP's square root corrects; one block copied at every depth is fully aligned, which CompleteP's $1/r$ corrects (Quiz 2 review, ≈3:11–3:58). The
evidence agrees: with independent blocks depth-µP had the lowest loss after five updates at depths 100 and 1,000, and CompleteP
"overcorrected" (Quiz 2 review, slides 5 and 9); with one shared block, CompleteP beat standard µP at all eight seeds tested (Quiz 2 review, slide 10).

## How far to trust it

- It counts orders of growth and assumes that leading terms do not cancel, which is not proved (Lecture 4, slide 27, ≈37:56–38:42).
- It ignores constant factors and nonlinearities, and treats Adam as sign descent.
- It covers width only. The lecture does not derive rules for depth or training length; the Quiz 2 review uses depth rules from the assignment (above). Lecture 7 uses the same kind of calculation for depth, asking which initializations can be trained and not which learning rate to use: see [signal propagation](signal-propagation.md).
- µP is not the best performer in every comparison (≈47:12).

Hashimoto's summary is that rough order-of-magnitude calculation is the right tool here, for the same reason as in the [noisy quadratic model](noisy-quadratic-model.md): the aim is the large-scale behaviour of the system (Lecture 4, slide 35, ≈46:26).

## Related pages

[Depth versus width](depth-versus-width.md) asks what shape to scale. Widening a model also widens its output layer, which can help for a separate reason ([rank bottlenecks](rank-bottlenecks.md)). [Muon](muon.md) reaches the same goal by constraining the update. [Hyperball](hyperball.md) gets better transfer by fixing the weight norm. See also [hyperparameter tuning](hyperparameter-tuning.md),
[learning-rate sweeps](learning-rate-sweeps.md) and [debugging training](debugging-training.md), which covers Xavier initialization, and [signal propagation](signal-propagation.md), its counterpart for depth. The [Quiz 2 review](06-optimization-hyperparameter-invariants-quiz.md) works through these questions on the course's model.
