# Lecture 2 — Hyperparameter Tuning, Scaling Laws & Debugging

Tatsunori Hashimoto, Stanford CS312, Fall 2026 (Thursday, September 24) ·
[video](https://www.youtube.com/watch?v=tc5AVfyWkVs) (78 min) ·
[slides (PDF)](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf) ·
[slide-by-slide text](../raw/slides/02-hyperparameter-tuning-scaling-laws-debugging.md) ·
[transcript](../raw/transcripts/02-hyperparameter-tuning-scaling-laws-debugging.md)

**What this lecture establishes.** Deep learning is an experimental science, so before optimizers and
architectures come the skills of running experiments well. There are four, matching the four parts of
Assignment 1: **tune hyperparameters** so that a result can be attributed to your idea, **scale down** so that
you can afford many experiments, **know your run-to-run noise** so that you can tell a real difference from a
lucky seed, and **look inside the model** when something goes wrong. The examples come mostly from published
papers, and Hashimoto warns that not everything papers report shows up in the course's own small system, so
the assignment is where you find out what holds there (≈0:05–0:52).

The deck prints no slide numbers, so "slide N" below means PDF page N. Timestamps (≈M:SS) point into the
video and the [transcript](../raw/transcripts/02-hyperparameter-tuning-scaling-laws-debugging.md).

## Contents

1. [Deep learning as an experimental science](#deep-learning-as-an-experimental-science)
2. [Part 1: hyperparameters](#part-1-hyperparameters)
3. [Three cases of not tuning enough](#three-cases-of-not-tuning-enough)
4. [Why search is possible at all](#why-search-is-possible-at-all)
5. [A worked investigation: learning rate and batch size](#a-worked-investigation-learning-rate-and-batch-size)
6. [Part 2: scaling](#part-2-scaling)
7. [How scaling laws fail](#how-scaling-laws-fail)
8. [Part 3: stochasticity](#part-3-stochasticity)
9. [Is the difference real?](#is-the-difference-real)
10. [Part 4: debugging](#part-4-debugging)
11. [What loss curves tell you](#what-loss-curves-tell-you)
12. [Looking inside the model](#looking-inside-the-model)
13. [Knowing what is normal](#knowing-what-is-normal)
14. [A live example from Marin](#a-live-example-from-marin)

## Deep learning as an experimental science

Papers from before the labs stopped publishing show the style of the field: try many changes to a
transformer, and report each loss with its standard deviation (≈1:37). The driver is a loop. A researcher has an idea, implements it, runs the experiment, and learns
from the result (slide 4, ≈2:26). The loop has to be tight, each experiment has to be worth its cost in
time and compute, and you have to extract the right lesson from what comes out. Hashimoto calls this much
closer to biology than to computer science (≈2:26–3:59). The skills are "almost like craftsman-y skills":
nobody can hand you an algorithm for them (≈4:46).

![Slide 4 — Experimental sciences have universal skills](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-4.jpg)

*Slide 4 — the experiment loop: implement, run, learn, repeat. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

## Part 1: hyperparameters

A hyperparameter is anything you choose rather than learn from data: the optimizer, the learning rate, the
architecture, even the experimental setting (slide 6, ≈5:33). This matters because of an **attribution
problem**. A run is a bundle of choices with a single readout. If the loss blows up, you know that at least
one choice was bad, but not which one (≈6:20). Only when everything else is well tuned can you
credit or blame the one thing you changed (≈7:06).

![Slide 6 — Hyperparameters](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-6.png)

*Slide 6 — many choices go into the black box and one outcome comes out, so a failure cannot be traced to a single choice. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

Hyperparameters are not equally important (slide 7, ≈7:06–7:52):

![Slide 7 — Common (and important?) hyperparameters](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-7.jpg)

*Slide 7 — learning rate, model size and number of steps; only the first leaves the compute budget unchanged. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

- **The learning rate comes first.** If you can tune only one thing, tune that. Hashimoto knows of no
  theoretical reason why it should be the sensitive one.
- **Momentum parameters**, such as those in Adam, look as if they should matter and usually do not.
- **Model size and number of steps** matter, but they change the compute cost. When people talk about
  tuning they usually mean *iso-compute* choices, which leave the budget fixed.

The general method is on [hyperparameter tuning](hyperparameter-tuning.md).

## Three cases of not tuning enough

Hashimoto picked these from his own and the other instructors' work, to show that skipping the tuning can
change a conclusion and not just a number (≈8:38).

**Differentially private training.** The obvious algorithm, DP-SGD, was thought not to work for language
models, so people looked for more sophisticated ones. A student tried a hyperparameter sweep instead. At
ordinary settings, such as a batch size of 32 and a learning rate of $10^{-3}$, the score is junk; with
batches of 512 and up and learning rates around $10^{-3}$ to $2 \times 10^{-3}$, the same algorithm works
(slide 9, ≈9:24–10:56). A good BLEU score on this benchmark is about 50 or 60. In the heatmap, batch 32 at $10^{-3}$ scores
12.79, and batch 512 at $2 \times 10^{-3}$ scores 63.77. The slide's own "typical hyperparameters" arrow points lower still, at a learning rate of $10^{-3}/2^8$, where small batches score 17 to 21. Its summary is that naive choices were
"almost 100x off".

![Slide 9 — Doing the “obvious” thing (DP-SGD)](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-9.jpg)

*Slide 9 — BLEU for DP-SGD over learning rate and batch size: the typical settings (lower left) fail and the upper right block works. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

**Repeating data.** With the standard recipe, repeating a small dataset helps for a few epochs and then
hurts, and a bigger model stops helping too (slide 10, ≈10:56–11:43). For a 200M-token dataset the loss is best at
8 epochs (about 3.79) and is back near 5.0 at 128. Kotha's paper then tuned the regularization, mainly by using much larger weight
decay, between 0.8 and 3.2. Loss now keeps falling as the model grows, from about 3.75 at
150M parameters to 3.46 at 1.4B (slide 11, ≈11:43). The curve has a different *shape*, so anyone
theorizing from the untuned one would have been explaining an artifact.

![Slide 10 — Case study 2: repeating data](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-10.jpg)

*Slide 10 — repeating data with the standard recipe: loss is lowest at 8 epochs, and larger models stop helping at 600M parameters. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

![Slide 11 — Case study 2: repeating data](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-11.jpg)

*Slide 11 — the same experiment with tuned regularization (purple): loss now keeps falling with model size. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

**Optimizers that beat AdamW.** Mars looks far better than AdamW at AdamW's default learning rate of
$6 \times 10^{-4}$. Retune AdamW to $8 \times 10^{-3}$ and the two match, a 2x speedup from
tuning alone. Lion, too, was reported to beat AdamW, and Hashimoto says it looks better at a high weight decay. But AdamW at its own best weight decay (0.1)
beats Lion at its best (about 0.6) (slide 12, ≈12:30–13:17). The slide plots AdamW only up to a weight decay of 0.2, and it is ahead of Lion at every value
plotted for both, so the high-decay comparison is not shown. Different optimizers can need different
hyperparameters, so a shared setting is not a fair comparison.

![Slide 12 — Case Study 3: AdamW alternatives](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-12.jpg)

*Slide 12 — left, AdamW with a tuned learning rate (red) matches Mars (blue); right, AdamW and Lion each have their own best weight decay. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

## Why search is possible at all

Assignment 1 lists 21 settings of the [d8 model](d8-model-organism.md) (slide 13). If loss were an arbitrary function of all of them, the search would be hopeless. Two facts rescue it
(≈14:52–15:39). Years of work have produced **good defaults**. And hyperparameters **mostly decouple**:
changing the learning rate may mean revisiting the batch size, but not everything else.

## A worked investigation: learning rate and batch size

The *Step Law* paper from StepFun asks how to set learning rate and batch size as models grow, with enough
compute to map the answer directly (≈16:27).

**One slice at a time.** Fix the batch size and plot final loss against learning rate. On a log axis the
result is roughly a parabola: smooth, convex, somewhat lopsided (slide 15, ≈17:13). That is why spacing
learning rates by a constant factor works; see [learning-rate sweeps](learning-rate-sweeps.md). The best learning rate shifts as the batch size changes,
so the two are not independent (≈17:58). And $10^{-3}$, AdamW's usual default, is never disastrous. AdamW is forgiving, which Hashimoto suspects is one reason
people keep using it, but the gap to the optimum is large enough to reverse a close comparison (≈18:44).

![Slide 15 — First step: how does performance change with LR and BS?](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-15.jpg)

*Slide 15 — slices through the loss surface: every one is a U, and its lowest point shifts from panel to panel. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

**Both at once.** The two-dimensional surface is a tilted bowl. Because the contours are not circles, learning rate and
batch size should be moved together (slide 16, ≈19:29).

![Slide 16 — A 2d version of this surface](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-16.jpg)

*Slide 16 — the full surface as contours: a tilted bowl, with several published rules marked against the true minimum. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

**Across model and data size.** Repeating the search for each model size $N$ and dataset size $D$ shows the
optimum moving (slide 17, ≈20:18). In this study the best learning rate depends on both, while the best batch size depends only on
$D$. Hashimoto says not to memorize that detail. The lesson is that optimal hyperparameters move
with scale, so in the worst case every new model needs a new search, which is unaffordable for the largest
runs (≈21:04).

![Slide 17 — How does this change with model size / data size?](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-17.jpg)

*Slide 17 — left, the best learning rate depends on data size and model size (colour); right, the best batch size depends on data size only. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

**A trick for grids of small models.** Small models waste a GPU on launching kernels. Runs that differ only in a value such as the learning rate, with the same matrix
shapes, can be fused with `vmap` in JAX or PyTorch, so each kernel launches once for all of
them (slide 19, ≈22:35–23:20).

![Slide 19 — One final trick: vmapping](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-19.png)

*Slide 19 — kernel launch overhead between short kernels, and vmap running one function over many inputs at once. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

Hashimoto closes the part by calling tuning unglamorous and essential. Many false results come from people
who ran out of compute, or vigilance, for it. When in doubt, run at a smaller scale where you can afford to
tune (≈24:07–24:55).

## Part 2: scaling

Learning is partly a numbers game: whoever goes round the experiment loop faster learns more. Of
its three steps, the one that can be taught mechanically is running experiments cheaply (≈25:41–26:27). Large runs are
not cheap. The cost chart shows the most expensive training runs growing about 2.7x a year (slide 23,
≈27:13).

![Slide 23 — Dealing with expensive experiments in ML](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-23.png)

*Slide 23 — the cost of training notable models, on a log scale, growing about 2.7x a year. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

Biology has long had the same problem. New drugs go through a ladder of models, from cells to animals to
people (slide 24, ≈28:00). Machine learning is better off, because nobody knows how similar a yeast cell
is to a human, whereas a large model can be shrunk layer by layer, with a continuous path between the cheap version
and the real one (≈28:45).

![Slide 24 — Cheap proxies to expensive realities](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-24.jpg)

*Slide 24 — biology's version of the problem: the drug pipeline, and a ladder of model systems. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

**Scaling laws** are the regularities along that path. In Kaplan et al.'s plot, test loss falls along nearly
straight lines on log-log axes as models grow, for transformers of different depths (slide 25,
≈29:30). Nothing says they *must* be straight. That they usually are is "a very nice coincidence for us"
(≈30:16). The history goes back further than most people expect:

![Slide 25 — Scaling laws as ‘cheap proxies’](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-25.jpg)

*Slide 25 — test loss against parameters for transformers of different depths: nearly one straight line on log-log axes, except for one layer. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

- **1993.** Cortes, Vapnik and colleagues at Bell Labs train classifiers on small datasets and extrapolate to big ones, to avoid
  paying for the big ones (slide 26, ≈31:04).
- **2012.** Kolachina et al. fit several curve families to translation quality against data size (slide 27,
  ≈31:04–31:50). Among them is the power law $y = c - a x^{-\alpha}$, the form used today.
- **2017.** Hestness et al. see the larger implication: if error falls predictably, keep adding data and
  parameters (slide 28, ≈31:50–32:36).

![Slide 26 — Earliest (data) scaling law paper – 1993](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-26.jpg)

*Slide 26 — the 1993 Bell Labs paper: test and training error approach a common limit as the training set grows. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

![Slide 27 — Early history of scaling laws – data scaling](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-27.jpg)

*Slide 27 — translation quality against data size with six fitted curve families, one of them the power law used today. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

![Slide 28 — Hestness et al 2017](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-28.jpg)

*Slide 28 — Hestness et al.: measured learning curves, and at the right the three regions of an idealized one. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

The picture to keep is Hestness's three regions. With almost no data the model can only guess, then error
falls as a power law, then it flattens at an error the model class cannot go below (slide 28, ≈32:36–33:21).
Laws can also be fitted jointly in data and model size, which answers questions such as "more data or a bigger
model?" (slide 29, ≈34:09). The formulas and their uses are on [scaling laws](scaling-laws.md).

![Slide 29 — One important use of scaling laws](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-29.jpg)

*Slide 29 — joint laws: loss against data for several model sizes, and an error surface over data and model size. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

## How scaling laws fail

"Scaling laws are engineered", and through a lot of pain (≈34:54). Hashimoto tells the story in one plot from Marin, an open
language-model project at Stanford. The fit up to $3 \times 10^{20}$ FLOPs looks perfect. The first larger run is
0.8% worse than predicted and the next 2.5% worse, which still seems acceptable. The big one, at $10^{23}$,
diverges (slide 30, ≈35:41). The team changed several things afterwards and hit the prediction the next time (≈35:41).

![Slide 30 — Pitfalls with scaling laws](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-30.jpg)

*Slide 30 — Marin's scaling law: a perfect fit on the left of the dotted line, then 0.8% worse, 2.5% worse, and a diverged run. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

Two quieter ways to go wrong are on slide 31 (≈36:28–37:15):

![Slide 31 — What are all the things that could fail when scaling?](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-31.jpg)

*Slide 31 — two ways to go wrong: the best batch size and learning rate drift with compute (top), and exponents depend on which parameters count (bottom). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

- **The hyperparameters have to scale too.** The best batch size rises and the best learning rate falls with
  compute. DeepSeek's fits for these are noisy, and an error there bends the scaling law itself.
- **Counting.** Is an embedding lookup a FLOP? Are embeddings parameters? The disagreement between the Kaplan
  and Chinchilla laws comes partly from this choice. On the slide, one set of curves gives an exponent of 0.51 counting total parameters and
  0.78 counting only non-embedding ones.

Several groups have published rules for scaling the learning rate and batch size, and slide 32 shows that they
disagree with each other. If the course can find rules that work, or make the optimum stop moving, one small search
serves every scale; that is the subject of the optimizer lectures (≈38:47–39:33).

## Part 3: stochasticity

Suppose the tuning and the scale are right, and two losses come out close. In Lecture 1's quiz, no RoPE and no
prenorm differed by about 0.009 (slide 34, ≈40:29–41:14). Is that a difference?

![Slide 34 — How do we know if methods are better or worse?](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-34.jpg)

*Slide 34 — the quiz ablation: is the small gap between no prenorm (red) and no RoPE (blue) real? [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

Training is random by nature. Mini-batches are sampled (slide 35, ≈42:00). Weights must start random, because zero is a saddle point with
zero gradient, and something has to break the symmetry (≈42:46). Dropout or data augmentation adds a third source, though this course seldom uses
it (≈43:34).

![Slide 35 — Modern deep learning is a random process](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-35.jpg)

*Slide 35 — full-batch, mini-batch and single-example descent: the smaller the batch, the noisier the path. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

**The sources do not add up.** Keller Jordan trained thousands of CIFAR-10 classifiers, varying one source at a
time. Initialization alone, data order alone and augmentation alone give nearly the same spread, and all three together only slightly more
(slide 38, ≈44:20–45:06). For one-epoch runs the standard deviation of accuracy is 1.33% with all three; after 64
epochs, one source gives as much as all of them.

![Slide 38 — Decomposing sources of randomness](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-38.jpg)

*Slide 38 — spread of CIFAR-10 accuracy when one source of randomness varies, or all three (red): the curves merge as training gets longer. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

This rules out two comfortable pictures. If training were gradient descent plus noise, data order would dominate a
one-time difference in starting weights. If it were Brownian motion, a small early perturbation would stay
small (slide 39, ≈45:53). The better analogy is a **chaotic system**, like weather or a double pendulum. Two
trajectories that are identical until a tiny nudge drift apart until each looks like a fresh random draw (slide 40,
≈46:40–47:26). The size of the nudge hardly matters.

![Slide 39 — Mental models of deep learning randomness](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-39.jpg)

*Slide 39 — three mental models of SGD; in the first two small perturbations stay small, in the third they grow. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

![Slide 40 — Chaotic systems](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-40.jpg)

*Slide 40 — a chaotic system: a tiny nudge at the red line; the two trajectories stay together for a while, then have nothing in common. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

**Even deterministic training can look random.** The red curve on slide 41 is full-batch gradient descent at a small
learning rate, and it falls smoothly but for a few small bumps. Raise the rate and, with no sampling at all, the
loss develops irregular spikes (≈48:11–48:58). The course returns to this in its later optimization lectures. More is on
[training stochasticity](training-stochasticity.md).

![Slide 41 — Slight spoilers: ‘stochastic’ behavior in deterministic training](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-41.jpg)

*Slide 41 — full-batch training with no randomness at all: smooth at a small learning rate (red), spiky at a large one (blue). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

## Is the difference real?

**Know your system's standard deviation.** Shazeer's GLU paper reports losses that all look alike, about 1.94 to 2.00,
but gives standard errors of 0.003 to 0.010, so the gains are significant (slide 42, ≈49:44–50:30). They have also stood the test of time: gated
units are now standard. For the course's d8 model, Hashimoto declines to give the number,
because measuring it is part of the assignment (≈49:44).

**Compare in pairs.** Overlapping error bars do not mean there is no difference. Most of the spread in an evaluation comes
from some test problems being harder than others, and both methods face the same problems. Take the difference
problem by problem and that shared variation cancels (slide 43, ≈51:21–53:40). This matters most for downstream evaluations such as agentic benchmarks with few problems, and less for
log loss.

![Slide 43 — Minor tip: paired significance tests](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-43.jpg)

*Slide 43 — paired comparison: left, different subjects before and after; right, the same subjects, so that each one's own change is visible. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

The advice is balanced (≈54:25). Treat everything as somewhat random, since even the GPU is not deterministic. But once you know the
rough size of the noise you seldom need a formal test, and noise is often not your biggest problem (slide 44).

## Part 4: debugging

Hashimoto spent months asking strong researchers how they debug networks, and mostly heard that they look at
things and fix what looks wrong (≈55:10). This part tries to make that systematic. Runs disappoint in three ways: they blow up, they train too
slowly, or they turn out no better than the baseline (slide 45, ≈55:57).

![Slide 45 — What do we do when things don’t work?](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-45.jpg)

*Slide 45 — three kinds of trouble: a run that blows up, runs that are slow, and changes that make less difference than hoped. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

What can you watch? (Slide 46, ≈56:44–58:16.)

- **External observables:** loss curves and the model's predictions.
- **Activations and gradients:** a snapshot of the forward and backward computation. They help locate *which layer*
  is failing.
- **Parameters and optimizer state:** everything there is to know about training at that moment. They are useful for following how
  a problem develops *over time* (slide 47).

![Slide 47 — When are internal diagnostics useful?](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-47.jpg)

*Slide 47 — internal diagnostics can isolate a failing component (top) or follow dynamics over time (bottom). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

## What loss curves tell you

The loss curve is the thermometer: the first thing you check (≈59:02). Pre-training is an easy place to learn to read one, because its curves are low-noise.
In reinforcement learning, a curve that wanders up and down may be perfectly normal (slide 48, ≈59:49).

![Slide 48 — Learning rate scheduling / loss curves](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-48.jpg)

*Slide 48 — left, clean pre-training loss curves; right, a reinforcement-learning reward curve that wanders and is still normal. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

One cause of odd shapes is so reliable that it is worth learning first: **the learning-rate schedule leaves its
imprint on the loss** (slide 49, ≈1:00:35–1:02:06). Decay the rate linearly and the loss drops at the end; decay it more
aggressively, as one minus a square root, and the loss drops faster. A slow cosine decay gives a slow decline. In
a cyclic schedule that raises the rate again, the loss goes back *up* each time. So if a curve plunges near the end, first
ask whether that is where the rate was annealed.

![Slide 49 — What can change loss curves?](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-49.jpg)

*Slide 49 — the schedule's imprint: a cyclic schedule makes the loss rise and fall (top), and faster annealing makes it drop faster (bottom). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

## Looking inside the model

Three papers show internal statistics leading to a fix.

**Activations and cotangents: Xavier initialization.** Glorot and Bengio noticed that with the standard
initialization, activations collapse towards zero in higher layers, and worked out the scale that keeps
them even (slide 50, ≈1:02:54–1:03:39). The quantities passed *backwards* through the network, which the paper calls
back-propagated gradients, are the **cotangents**. They are distinct from the gradients, which belong to parameters. Activations are how
the network predicts and cotangents are how it learns, so both should keep a stable scale across depth
(≈1:03:39–1:04:26).

![Slide 50 — Activation / cotangent tracking](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-50.jpg)

*Slide 50 — activations (left) and back-propagated gradients (right) by layer, with standard initialization (top) and normalized (bottom). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

**Gradients: pre-norm.** With layer norm placed after each block, on the residual stream, gradients at initialization
grow with depth. With the norm moved to the front of each block they are roughly flat (slide 51, ≈1:05:12–1:05:57).
The principle is general: we want deep and wide networks, so nothing should grow or shrink
uncontrollably with depth or width (≈1:06:43). Lecture 7 explains why the placement matters: see [norm placement](normalization-placement.md).

![Slide 51 — Pre-norm layer norms](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-51.jpg)

*Slide 51 — gradient size by layer: post-norm (orange) grows with depth at initialization, pre-norm (blue) stays roughly flat. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

**Tracking over time: QK norm.** In Google's 22-billion-parameter vision transformer paper, an 8B model without
normalized queries and keys trains well and then diverges (slide 52, ≈1:07:29–1:08:59). The gradient norm only starts to rise when
the loss does, so it adds nothing. The largest attention weight is the useful signal. Hashimoto says that it blows up "way before" the loss shows anything. On the
slide it climbs steeply from about step 1,000 and reaches its maximum of 1.0 between about steps 1,700 and 2,200, depending on the layer; the loss turns at about 2,200. That does not prove a cause, but it tells you where to look, and
normalizing queries and keys keeps it bounded.

![Slide 52 — QK norm](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-52.jpg)

*Slide 52 — an 8B model with QK norm (green) and without (red): the maximum attention weight climbs to 1.0 just before the loss turns. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

> **A mismatch to know about.** Hashimoto describes the no-norm model's parameter norm as "exponentially
> increasing" (≈1:08:14). On slide 52 the two models' norms rise together until about step 2,600. After that it is the model *with* QK norm whose parameter norm keeps climbing, to about 3.72k,
> while the no-norm one flattens near 3.64k. The attention and logit panels do show what is described.

## Knowing what is normal

A statistic means something only against an expectation (slide 53, ≈1:09:48–1:12:08).

1. **Learn what normal looks like** in your setting: how many spikes to expect, whether a norm should grow, and how fast.
2. **Know your invariances.** With layer norms everywhere, weights can grow without changing
   what the model computes, so a rising parameter norm may be harmless. Lecture 3 shows why it still
   matters for the *learning rate*; see
   [weight decay and the effective learning rate](weight-decay-and-effective-learning-rate.md).
3. **Keep a known good control**, such as a slightly smaller model that trains well, and compare statistics side by side.

Two further habits do more than any diagnostic (slide 56, ≈1:15:14–1:16:00). **Change one thing at a time**, or you
will not know which change helped. And **interpolate**: walk step by step from a working
transformer towards your broken idea, or back, until the behaviour flips. Hashimoto says this was the most
consistent advice from all those conversations. The full method is on
[debugging training](debugging-training.md).

## A live example from Marin

During Marin's large run, someone noticed that the norm of the *attention gate* parameters (part of an architecture
variant called gated attention) was climbing steeply, past 200, while the smaller runs in the scaling ladder stayed
below about 30 (slide 54, ≈1:12:54). Those runs were the known good controls.

![Slide 54 — ”Live” example from the Marin training process](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-54.png)

*Slide 54 — Marin's attention-gate norm: the large run (blue) climbs off the chart while the smaller runs stay flat. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

Next came a snapshot of the model's insides. In layer 0, 98.3% of the gates were nearly shut, so the early layers
contributed very little to the residual stream (slide 55, ≈1:13:42). Then the question of whether it was fatal.
With layer norms throughout, later layers can still pick up and amplify small signals, so there was
no immediate harm, only a worry about overflow if the growth went on. The team added **light weight
decay** to bring the norms back, and nothing more drastic (≈1:14:27).

![Slide 55 — Debugging steps.](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-55.jpg)

*Slide 55 — inside the large run: nearly all layer-0 gates are shut, and early layers contribute little to the residual stream. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

The whole lecture fits in its last lines (slide 57, ≈1:16:47): be paranoid about your
system, be efficient, and draw every conclusion from a comparison with a matched control.

## Related pages

[Hyperparameter tuning](hyperparameter-tuning.md) · [Scaling laws](scaling-laws.md) ·
[Training stochasticity](training-stochasticity.md) · [Debugging training](debugging-training.md) ·
[Lecture 1](01-intro-deep-learning-by-prediction.md) ·
[Lecture 3](04-noisy-quadratic-model-momentum-weight-decay.md)
