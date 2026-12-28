# Weight averaging, ensembling and basins

When can you add up the weights of two trained networks, divide by two, and get a *better* network? The answer says something about the shape of
the loss. Source: [Lecture 5](07-loss-landscapes-basins-river-valleys-saddle-points.md); slide numbers are PDF pages. The [Quiz 3 review](09-optimization-loss-landscapes-quiz.md) adds measurements on the course's model, always labelled "Quiz 3 review", and the [Quiz 6 review](17-dropout-learning-rate-schedules-ema-quiz.md) measurements with repeated data, labelled "Quiz 6 review"; other slides and times are Lecture 5's.

## Two ways to combine models

- An **ensemble** averages the models' *predictions*. With $k$ models it costs $k$ forward passes. It almost always helps, even when the models have
  nothing to do with each other (Lecture 5, ≈14:00–14:46). With limited data, ensembles of independently trained models beat single larger models and reach a lower loss floor ([Lecture 10](15-regularization-fine-tuning-limited-data.md), slides 48–52); see [pre-training with limited data](data-constrained-pretraining.md).
- A **soup**, or weight average, averages the *parameters*. The result is one model with the cost of one. It works only in some regimes.

The difference makes weight averaging a **test**. If the average of two models beats both, the loss is convex between them, and they are said to share a *basin* (Lecture 5, slide 7, ≈4:44). If the average is
far worse, there is a barrier between them. A good ensemble proves nothing of the kind.

![Lecture 5, slide 7 — Loss landscape geometry](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-7.png)

*Lecture 5, slide 7 — the basin picture: A and B sit on two sides of one bowl, and their average is at the bottom. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

## Where it works and where it fails

| Models being averaged | Result | Source (Lecture 5) |
| --- | --- | --- |
| Two default [d8](d8-model-organism.md) runs, seeds 42 and 43 | fails: 2.942 and 2.939 average to 7.795, about random guessing | slide 12, ≈7:51 |
| Fine-tunes of one CLIP model, different seeds | works: about 80.4% each, about 81% for a soup of five | slide 18, ≈12:29 |
| Fine-tunes with different hyperparameters | works, best with a greedy rule that skips models that hurt | slides 17 and 21, ≈11:43, ≈17:48 |
| A fine-tune and its own starting point | works: much better on shifted test sets at similar ImageNet accuracy | slides 14 and 47, ≈1:12:39 |
| Two models pre-trained on different datasets | fails, unless their neurons are matched first | slide 26, ≈20:49 |
| Two forks of one pre-training run | works if they share the first few epochs | slide 28, ≈22:21 |

![Lecture 5, slide 12 — Most simple example fails](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-12.jpg)

*Lecture 5, slide 12 — on the course's model: loss along the line between two seeds. The middle is close to random guessing. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

The pattern is **shared history**. Models that start from the same well-trained point stay in one basin. Models that go through the early, chaotic part of training separately do not.
This fits what the course measured about [training stochasticity](training-stochasticity.md): tiny differences early in training grow until two runs are as different as independent ones.

![Lecture 5, slide 28 — Averaging two forked pre-training runs](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-28.jpg)

*Lecture 5, slide 28 — right panel: how large the barrier between two forks is, against when they were forked. A few shared epochs remove it. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

## Getting more out of an average

- **Diverse models help more.** The gain grows with the angle between two fine-tunes seen from their common start: close to zero at 20–30 degrees, four to five points at 75–80. Varying the learning rate or the augmentation gives wider
  angles than varying the seed (Lecture 5, slide 20, ≈16:18–17:03).
- **Filter bad ones.** A *greedy soup* sorts the models by validation accuracy and keeps each only if the soup does not get worse. Over 72 varied fine-tunes it reached 80.8% on ImageNet, against 80.0% for the uniform soup and 80.4% for the best
  single model (Lecture 5, slide 21).
- **Soup or ensemble?** In the model-soups paper, ensembles are slightly better on the training distribution and soups slightly better on shifted data (Lecture 5, slides 18 and 21, ≈12:29, ≈17:48).

![Lecture 5, slide 20 — Averaging fine-tuning runs](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-20.jpg)

*Lecture 5, slide 20 — gain from averaging against the angle between the two models. More different models gain more. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

## Arithmetic on weights

Around a fine-tuned model the space is regular enough for *task vectors*, $\tau = \theta_{\text{ft}} - \theta_{\text{pre}}$. Subtracting one removes a skill: on ViT-L/14, average accuracy on the target tasks fell from 64.8% to 19.0%, while ImageNet accuracy
fell only from 75.5% to 72.9% (Lecture 5, slide 23, ≈18:33). Adding two is meant to combine skills (Lecture 5, slide 22).

## Can separate pre-training runs be made to share a basin?

One hypothesis is that they already do, *up to a permutation* of hidden neurons, which changes the weights but not the function. Matching neurons before averaging (Git Re-Basin) removes the barrier: the test loss in the middle drops from about 4.9 to
about 1.85, a little better than the two ends at 2.1. But ensembling the same two models gives about 1.3. So matching explains some of the discrepancy and not all of it (Lecture 5, slides 25–26, ≈19:19–22:21).

![Lecture 5, slide 26 — Averaging two separate pre-training runs](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-26.jpg)

*Lecture 5, slide 26 — weight matching (green) removes the barrier of plain averaging (grey), and still falls short of averaging predictions (purple). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

## Averaging along one run is a different effect

Averaging the iterates of a *single* run (Polyak averaging or EMA) also helps, and the [river valley](river-valley.md) explains why: it cancels oscillation. That is not the same thing as averaging across a basin. In the WiSE-FT paper an EMA
improved a fine-tune, and averaging that EMA model with the starting point improved it much more again (Lecture 5, slide 47, ≈46:21–47:55).

**With repeated data, it beats every schedule.** The [Quiz 6 review](17-dropout-learning-rate-schedules-ema-quiz.md) trains the course's model on 30M DNA tokens for up to 256 epochs. A constant rate with an EMA (decay 0.99 per update) reaches 1.2554 at 32 epochs and 1.2529 at 256, below all six tuned [learning-rate schedules](warmup-and-schedules.md) at every length
(Quiz 6 review, slide 46). Without the EMA the same runs end at 1.2632 and 1.2627 (slide 43). The reason offered is that an EMA finds the bottom of the region the run is already in, whereas lowering the rate also lets the run move into a sharper one. The measured sharpness agrees: 6,832 for the EMA, 15,467 for the raw weights and 100,962 for linear decay (Quiz 6 review, slides 40 and 41).
In one pass over fresh text, where nothing can overfit, decay did better than an EMA (Quiz 3 review, slide 19).

![Quiz 6 review, slide 46 — Problem 6 - EMA](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-46.jpg)

*Quiz 6 review, slide 46 — a constant rate with an EMA (dashed black, measured at 32 and 256 epochs) below six tuned schedules. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

**Dropout as an average of weights.** Turning dropout off at evaluation can be read as averaging the weights of all the random masks at once, which works because masks trained together share a basin (Quiz 6 review, slide 14, ≈4:42). Averaging the *predictions* of five masks instead gains only 0.0002 (Quiz 6 review, slide 13).

## On the course's model

Assignment 3 asks how weight averaging compares with ensembling, and how much training two forks of the d8 run must share before they can be averaged (≈13:15, ≈23:06). The lecture calls the answer "interesting and nuanced" (≈23:51)
and does not give it. The [Quiz 3 review](09-optimization-loss-landscapes-quiz.md) shows the assignment's results and extends them:

- **The ensemble always wins.** In a grid of forks at a constant learning rate of .003, with a shared prefix of 0 to 1,000 updates and branches of 25 to 500, the ensemble beats the mean of the two branches by about 0.04 to 0.11
  in every cell. The weight average beats them too, except for short prefixes with long branches, where there is a barrier of up to 0.66 (Quiz 3 review, slide 3).
- **A higher learning rate raises the barrier.** At .01 the branches move 3.3 times further per step, and a cell that averaged well at .003 (prefix 100, branches 250) now averages *worse* than the better branch (Quiz 3 review,
  slide 4).
- **Two full runs need thousands of shared updates.** Forking a full run with linear decay, the average is 0.82 worse than the better run with 100 shared updates, 0.057 worse with 1,000, and only ties with 4,000. Even then it does
  not beat it, because the decay has already removed the noise that averaging cancels (Quiz 3 review, slide 7; solutions, Q1). Two runs from the same initialization learn different features, and matching their neurons barely helps.
- **An EMA under a decaying schedule** helps until very late in the cooldown (Quiz 3 review, slide 19); see [the river valley](river-valley.md#on-the-courses-model).

## Related pages

[The river valley](river-valley.md) · [Training stochasticity](training-stochasticity.md) · [Critical points](critical-points.md) · [Flat minima and SAM](flat-minima-and-sam.md), on flat pre-training and fine-tuning · [The d8 model organism](d8-model-organism.md)
