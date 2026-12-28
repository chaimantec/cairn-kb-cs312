# Warmup and learning-rate schedules

A learning-rate *schedule* says how the learning rate changes over a run. The course's default, on the
[d8 model](d8-model-organism.md), warms up linearly from zero to the peak over the first 1% of steps and then decays linearly to zero.
This page collects what the course has measured about warmup and decay. Sources: the
[Quiz 1 review](03-basic-hyperparameter-tuning-scaling-quiz.md) (its answer slides are cited as "Quiz 1 review, slide N"),
[Lecture 2](02-hyperparameter-tuning-scaling-laws-debugging.md), [Lecture 3](04-noisy-quadratic-model-momentum-weight-decay.md), the [Quiz 3 review](09-optimization-loss-landscapes-quiz.md), the [Quiz 6 review](17-dropout-learning-rate-schedules-ema-quiz.md) and
[Lecture 5](07-loss-landscapes-basins-river-valleys-saddle-points.md); slide numbers are PDF pages.

## The schedules in the course code

The training code's `lr_schedule` takes `linear`, `cos`, `constant`, or `wsd<frac>`, and `warmup_percent` sets the warmup as a fraction of
the steps (see [the d8 model organism](d8-model-organism.md#default-configuration)). A *warmup-stable-decay* (WSD) schedule warms up,
holds the peak learning rate, and decays linearly to zero over the final fraction of training: `wsd0.2` decays over the last 20%. Linear
and cosine decay both fall from the peak to zero over the whole run, crossing near the middle (Quiz 1 review, slide 10).

## Warmup

**Skipping it costs about 0.1.** Removing the 1% warmup raised the final validation loss by 0.106, averaged over five seeds (Quiz 1
review, slide 17, ≈9:17–10:04). The visible symptom is in the activations, whose root mean square spikes to about 62 in the first hundred
steps before settling; the parameter and gradient norms look almost normal (Quiz 1 review, slide 18). With a constant learning rate,
warmup likewise changes the loss, the activations and the early gradient norm, but not the parameter norm (Quiz 1 review, slide 37).

**The default 1% is too short for d8.** A sweep of ten warmup fractions against peak learning rates (Quiz 1 review, slides 27–28,
≈15:27–17:02) showed three things:

- *Warmup raises the best learning rate.* With 0% or 0.1% warmup the best rate is about 1e-3 to 2e-3; with 10% to 30% it moves to about
  6e-3, where the loss reaches about 2.91, below the default's 2.93. In the quiz, a peak of 0.009 with 5% warmup reached 2.91646.
- *Warmup smooths the curve.* Short warmups give a jagged curve of loss against learning rate.
- *Too much warmup hurts.* 80% is worse than 30%, and 100% is far worse at every learning rate.

![Quiz 1 review, slide 28 — Question 5: The range of interest](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-28.jpg)

*Quiz 1 review, slide 28 — final loss against peak learning rate for ten warmup fractions: 10% to 30% are smoothest and best, near 6e-3. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

The best warmup was about 20-30% for this setting, and about 30% for a smaller (d4) and a larger (d12) model trained on the same number
of tokens (Quiz 1 review, slide 29). With a longer token horizon the best fraction gets shorter, which Kotha reads as a sign that warmup is
better thought of as a number of steps than a percentage (≈17:02). The slide's own guess at why d8 wants so much is "Maybe because our
step count is so low?" (Quiz 1 review, slide 28). Wortsman et al. (2023), shown for comparison, argue that warmup's main purpose is
tolerance to higher learning rates (Quiz 1 review, slide 30, ≈19:18).

**An open question from the class.** A student suggested that warmup is about steps because AdamW's momentum buffers take a number of
steps to fill. Untested; the experiment proposed is to change AdamW's momentum parameters and see whether the best warmup moves (≈18:33).

## Decay

**The loss follows the schedule.** While the learning rate is high the loss falls slowly, and when the rate is annealed the loss drops in
roughly the shape of the annealing (Lecture 2, slide 49, ≈1:00:35; Quiz 1 review, slide 22, ≈12:24). This is why an odd-looking loss curve
should first be checked against its schedule; see [debugging training](debugging-training.md#reading-loss-curves). The
[noisy quadratic model](noisy-quadratic-model.md) gives one reason: at a fixed learning rate the loss settles at a noise floor, and lowering
the rate lowers the floor (Lecture 3, ≈53:34–54:19).

**A WSD decay needs about the last 20% for d8.** Decaying over the last 20% came within 0.02 of linear decay; 10% and less did not, and 50%
was slightly better than linear (Quiz 1 review, slide 20, ≈11:38). The instructor had guessed 10%. Language-model reports use a range of
choices, such as MiniCPM's last 10% and DeepSeek-V2's decays at about 60% and later, so the number is "very instance-dependent"
(≈14:41–15:27).

![Quiz 1 review, slide 22 — Question 4: Loss curves for the decay fractions](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-22.jpg)

*Quiz 1 review, slide 22 — loss curves for WSD decay fractions from 99% to 0%: each rides the high-learning-rate curve until its decay starts, then plunges. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

Two explanations are offered (Quiz 1 review, slides 23–24): the river-valley picture of Wen et al. (2024), in which a high learning rate
bounces between the valley walls while moving downstream and a low one descends to the floor, and predictions from convex optimization
theory (Schaipp et al. 2024). The second also flags a confounder in the quiz's experiment: each schedule has its own best learning rate,
and the quiz used the one tuned for linear decay. The first explanation has [its own page](river-valley.md).

**Linear is a compromise, not an optimum.** Linear or cosine decay is not the best schedule in many settings; a tuned WSD can beat it.
People use linear because it has one less hyperparameter to tune (≈17:47).

**Rewarming and horizon-free schedules** (Lecture 5). If a high learning rate makes hidden progress, a run can decay, warm up again and continue at little cost. In Wen et al. (2024), one run with three decays roughly
matches three separate cosine runs (Lecture 5, slide 45, ≈44:49). That gives the loss at several token budgets from one run. Another way is to branch short cooldowns off one stable phase. Since the best
learning rate falls with longer horizons, the WSqD schedule also lowers the stable rate, as the inverse square root of the step. It ends below WSD at all four horizons shown, by 0.003 to 0.02
(Lecture 5, slides 49–50, ≈49:27–50:14). Assignment 3 tests such schedules on the course's model. Its dips and
rewarms, and a run whose peak rate was set wrong and corrected mid-run, are in the [Quiz 3 review](09-optimization-loss-landscapes-quiz.md) (questions 2 to 4): the lasting cost of a change follows the area of
learning rate removed, an instant return to the peak beats a gradual one, and fixing a too-low rate late is worse than leaving it; see [the river valley](river-valley.md#on-the-courses-model).

**A decay also sharpens the landscape** (Lecture 6). Sharpness settles near $2/\eta$, so lowering the learning rate $\eta$ shrinks the oscillation but also lets the run move into sharper regions (Lecture 6 ≈27:13–28:01); see [edge of stability](edge-of-stability.md).

**The alternative to decaying** is to average the weights along the run (Lecture 5, slides 41 and 46, ≈39:27–40:13, ≈45:35); see [the river valley](river-valley.md#the-theory-behind-it).

## When data is repeated, decay is what overfits

The numbers above are for one pass over fresh text. The [Quiz 6 review](17-dropout-learning-rate-schedules-ema-quiz.md) compares schedules on a fixed set of 30M DNA tokens, repeated for 16 to 256 epochs, and the order changes.

**At one fixed peak** (0.003, the rate tuned for linear decay), linear decay is best at 16 and 32 epochs, 50% WSD at 64, 20% at 128, and 10% or 20% at 256. Linear decay overfits badly in long runs: its loss goes from about 1.261 at 32 epochs to 1.380 at 256 (Quiz 6 review, slide 25).

**With the peak tuned for each schedule**, a WSD that decays over only the last 5% is best or tied at every length. The less a schedule decays, the lower its best peak: 0.0003 for a constant rate, 0.0003 to 0.001 for 5% WSD, 0.003 to 0.01 for linear decay (Quiz 6 review, slides 28 and 29).
This also bears out the confounder noted above for Quiz 1, that WSD should be judged at a peak of its own.

**A constant rate hardly overfits at all.** Tuned, its loss is about 1.2632 at 32 epochs and 1.2627 at 256. Kotha concludes that "the overfitting is not actually coming from the training, but it's coming from decaying the learning rate" (Quiz 6 review, ≈12:31). A high rate holds [sharpness](edge-of-stability.md) down, and a decay releases it.
A short decay reaches the bottom of the valley before the sharpness has risen much (Quiz 6 review, ≈13:19).

![Quiz 6 review, slide 28 — Problem 4 - Learning rate schedules](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-28.jpg)

*Quiz 6 review, slide 28 — loss against epochs with the peak tuned for each point: 5% WSD (orange) is lowest or tied everywhere, linear decay (blue) is worst in the longest runs. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

**Better than any of these schedules** is a constant rate with a moving average of the weights; see [weight averaging and basins](weight-averaging-and-basins.md#averaging-along-one-run-is-a-different-effect).

## Schedules and the rest of the model

- **Constant learning rate scales badly.** In Assignment 1's ladders it costs about 0.13 at d4 and about 0.24 at d16, a gap that grows
  with size (Quiz 1 review, slides 41–42). See [scaling laws](scaling-laws.md).
- **The schedule shapes the parameter norm.** Linear decay slows the norm's growth as the rate falls, and with weight decay 0.1 the norm
  turns down. With a constant rate it keeps growing (Quiz 1 review, slide 32). The mechanism is on
  [weight decay and the effective learning rate](weight-decay-and-effective-learning-rate.md), where Lecture 3 also shows the norm lagging
  behind a schedule (Lecture 3, slide 38).
- **It decides how much fine-tuning data is worth.** Under one schedule decaying across pre-training and fine-tuning, the fine-tuning data
  arrives at a learning rate near zero. A WSD schedule that decays over the fine-tuning data is better; with a released, already decayed
  model one re-warms and decays again ([Lecture 10](15-regularization-fine-tuning-limited-data.md), slides 103–105, ≈1:08:02–1:10:22). See
  [fine-tuning](fine-tuning.md#handing-over-the-learning-rate-schedule).
- **It barely changes the train-loss jitter**, which is set by the batch size (Quiz 1 review, slide 10). See
  [training stochasticity](training-stochasticity.md).

## Related pages

[Norm placement](normalization-placement.md), on why early post-norm transformers needed warmup (Lecture 7) · [Hyperparameter tuning](hyperparameter-tuning.md) · [Learning-rate sweeps](learning-rate-sweeps.md) ·
[Pre-training with limited data](data-constrained-pretraining.md) · [Debugging training](debugging-training.md) · [The d8 model organism](d8-model-organism.md) ·
[Weight decay and the effective learning rate](weight-decay-and-effective-learning-rate.md) · [The river valley](river-valley.md)
