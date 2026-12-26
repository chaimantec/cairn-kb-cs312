# Prediction as understanding

The idea the whole course rests on: **you understand deep learning to the extent that you can predict the
outcome of an experiment before running it.** This page collects the argument for it and what it means in
practice. Source: [Lecture 1](01-intro-deep-learning-by-prediction.md) unless another
lecture is named; slide numbers are PDF pages.

## The problem it answers

Deep learning has no general theory yet, and the partial theories mislead. The bias-variance trade-off
says over-parameterized models should overfit, and they do not. Double descent was offered as the
correction, and it too can vanish when hyperparameters are tuned (Lecture 1, slides 4–5, ≈3:07–4:40; Lecture 2 returns to this
experiment, see [hyperparameter tuning](hyperparameter-tuning.md)).
Convex pictures of gradient descent do not resemble real training, where parameters jump across the walls
of a valley until the learning rate drops (Lecture 1, slide 6, ≈5:27–6:15).

![Slide 4 — On the unreasonable effectiveness of deep learning](../raw/images/01-intro-deep-learning-by-prediction/slide-4.jpg)

*Slide 4 — left, the classical U-shaped error curve with one optimum; right, double descent, where test risk falls again past the interpolation threshold. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

![Slide 5 — … and these phenomena are brittle!](../raw/images/01-intro-deep-learning-by-prediction/slide-5.jpg)

*Slide 5 — loss against parameter count: the epoched recipe (red) gets worse at 1.4B parameters, the regularized recipe (purple) keeps improving. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

![Slide 6 — Other examples of “new” intuitions..](../raw/images/01-intro-deep-learning-by-prediction/slide-6.jpg)

*Slide 6 — left, the convex picture of learning rates; right, training that bounces between valley walls until the learning rate decays. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

If theories cannot be trusted, and individual phenomena change from one setting to the next, then neither
teaching theory nor memorizing papers builds usable knowledge (≈8:35).

## Why prediction is the test

Before a science has a theory, prediction is how it sorts good ideas from bad ones. Hashimoto's examples
are elliptical orbits, which predicted eclipses better than circles, and Eddington's observation of
starlight bending during an eclipse, which tested relativity (Lecture 1, slide 11, ≈11:41).

![Slide 11 — Why prediction?](../raw/images/01-intro-deep-learning-by-prediction/slide-11.jpg)

*Slide 11 — prediction in science: Kepler, and starlight bent by the Sun as observed in the 1919 eclipse. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

Machine learning already works this way. Models are judged on held-out examples, and language models learn
everything they know by predicting. The course applies the same recipe to people: running assignments is
your pre-training, and a quiz asks for predictions on experiments you have not seen (Lecture 1, slide 12,
≈12:27–13:14).

![Slide 12 — Why prediction?](../raw/images/01-intro-deep-learning-by-prediction/slide-12.jpg)

*Slide 12 — prediction in machine learning: an ImageNet leaderboard and next-word prediction. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

## A world model of a black box

The target is a *world model*. Deep learning is a box that takes in an optimizer, an architecture, data and
a loss, and puts out two kinds of result (Lecture 1, slide 13, ≈13:14–14:00):

![Slide 13 — What do we predict?](../raw/images/01-intro-deep-learning-by-prediction/slide-13.jpg)

*Slide 13 — deep learning as a black box: choices go in, and loss and internal metrics come out. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

- **Performance**: is the loss better, worse or the same after a change?
- **Internal metrics**: what happens to activations or gradient norms? These let you reason about *why*.

Someone who could predict the outputs for arbitrary inputs would, in some ways, have "a complete model of
how deep learning works" (≈14:00). The course mentions theories as aids to thinking and commits to none.

## Predictions worth making

A prediction can be well defined and still pointless, such as the fourth digit of a loss. The useful ones
are those that decisions depend on: is method A better than B, what shape will the curve have, will A still
win at scale? Slide 20 of Lecture 1 shows three from everyday research: whether a run is stable, whether one method
will overtake another at greater depth, and whether a baseline's loss is reasonable (≈23:15–24:49).

![Slide 20 — Logistics (Quizzes)](../raw/images/01-intro-deep-learning-by-prediction/slide-20.jpg)

*Slide 20 — three practical predictions: whether a run is stable, whether orange will beat blue at greater depth, and whether a baseline is reasonable. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

## How to build the world model

- **Write the prediction down first.** The sample assignment asks for a prediction before each comparison
  (Lecture 1, slide 50).
- **Run a broad range of experiments** and digest them, rather than collecting output (≈22:30).
- **Visualize everything.** Plots are how results get internalized; let a model write the plotting code
  (≈55:31).
- **Probe with a question in mind.** To learn how sensitive a component is, add noise to it and see (≈57:03).
- **Follow up on surprises.** An unexpected flip in a table is a reason to design the next run (≈58:36).
- **Do not overfit to the setting.** The aim is "a process and mindset", not the loss values of one small
  model (Lecture 1, slide 20).

The sample quiz shows the idea working. Nobody had run the mixed-residual experiment, but someone who had
seen that [residual connections](residual-connections.md) tolerate heavy noise could predict that mixing
them would change almost nothing (≈1:07:05).

## Two worked examples from later lectures

- **From a simple model.** The [noisy quadratic model](noisy-quadratic-model.md) predicts that momentum helps only at large batch sizes, and
  experiments on real networks agree (Lecture 3, slides 25–26, ≈40:26–42:45).
- **From a mechanism.** Knowing that layer norm makes the loss ignore weight size is enough to predict that parameter norms grow without
  [weight decay](weight-decay-and-effective-learning-rate.md), which was a question on Quiz 1 (Lecture 3, slides 33–36, ≈55:04–58:56).

## Related pages

[The d8 model organism](d8-model-organism.md) · [Learning-rate sweeps](learning-rate-sweeps.md) ·
[Component ablations](component-ablations.md) · [Course logistics](course-logistics.md) ·
[Transcript](../raw/transcripts/01-intro-deep-learning-by-prediction.md)
