---
title: "Quiz 1 review — Basic Hyperparameter Tuning and Scaling Predictions (answer slides)"
lecture: "Quiz 1 (Basics) review"
catalog_position: 3
slides: 52
source_pdf: https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf
quiz_paper: https://deep-learning-alchemy.github.io/assets/quizzes/basics_prediction_quiz.pdf (its text, and the site's interactive answer key, are in ../quizzes/03-basics-quiz.md)
numbering: "the deck prints no slide numbers; slide N = PDF page N (1-52)"
provenance: "Read and transcribed from page renders at 1400px and from the full-resolution images embedded in the PDF. Claude Opus 5.6 rendered and viewed every page; its safeguards then flagged the session (category frontier_llm), and Claude Opus 5.5 continued the same session, with those page images in its context, and wrote this file. No separate figure audit was run. Values not printed on a chart are read by eye and approximate."
images: "29 slides are rendered and shown under their headings (6-11, 13, 14, 18, 20-24, 27-30, 35-39, 42, 43, 45, 48-50). Not rendered: the title and text-only slides (1-5, 12, 15, 16, 19, 25, 31, 40, 46, 52); the tables of slides 26, 41, 44, 47 and 51, transcribed exactly below; slide 17, a crop of slide 18's figure; and slides 32-34, crops of slide 36's figure."
---

# Quiz 1 review — Basic Hyperparameter Tuning and Scaling Predictions: slide-by-slide

Text and figures of the answer slides for the Stanford CS312 "Deep Learning Alchemy" (Fall 2026) quiz "Basics", the first of the
course's outcome-prediction quizzes, presented in the third recording of the catalog. Cite these as "slide N", which is PDF page N.
Charts are described in prose, since the KB is read as text. Printed typos are kept as printed. Values read by eye from charts are approximate.

The questions themselves are on the quiz paper, transcribed in [the quiz file](../quizzes/03-basics-quiz.md).

Companion pages: [wiki page for this review](../../wiki/03-basic-hyperparameter-tuning-scaling-quiz.md) ·
[transcript](../transcripts/03-basic-hyperparameter-tuning-scaling-quiz.md)

**How several slides share one figure.** Many charts were made as one wide image and placed on several slides, each slide showing
a different part of it, with the rest outside the page. Each slide below describes only what is visible on its page. Two things in
the PDF are not visible in class: the left panel of slide 10's figure lies off the page (described under that slide), and slide 28
carries a second, smaller version of its chart underneath the visible one (also described there).

## Contents

| Slides | Section |
| ------ | ------- |
| 1–5 | Quiz-day instructions, title, reminders and calibration, structure, discussion |
| 6–12 | Question 1: what normal training noise looks like |
| 13–16 | Question 2: loss-curve microstructure (jitter and batch size) |
| 17–19 | Question 3: skipping warmup |
| 20–25 | Question 4: trimming the decay phase (WSD schedules) |
| 26–31 | Question 5: peak learning rate and warmup |
| 32–40 | Question 6: norm trajectories under schedule and weight decay |
| 41–46 | Question 7: extrapolating your scaling ladders |
| 47–51 | Question 8: one flipped token |
| 52 | Preview of the next assignment |

---

## Slide 1 — Quiz-day instructions

We will start promptly at 1:37 and end at 2:17

Come to the front and grab eight sheets (DON'T PEAK)

You will turn only ONE sheet (the last one). Please have your SUID on the sheet you will turn in

All other sheets will not be submitted and simply specify the questions

There are eight questions

NO CHEAT SHEETS (you can not look at your reports)

Feel free to grab a pen and hi-chew

Allowed to take the quiz if you're waitlist or waitlistwaitlist or auditing

## Slide 2 — Quiz 1 Answers

Section title: Quiz 1 Answers

## Slide 3 — Reminders

It is okay and expected to not get 100% on these quizzes. It is okay if this was uncomfortable, you'll have six more attempts to become familiar, and instructors are open to feedback about how to structure assignments and quizzes

Some calibration:

- Instructors without running assignment-specific experiments: ~70%
- Opus without running assignment-specific experiments: ~70%
- Opus with running experiments and access to report: ~100%

## Slide 4 — Structure

For each question, we'll go over the following

- The ground-truth answer with an experiment that reveals it (examples of experiments you might want to run on your assignment)
- Some papers on these topics
  - The papers may or may not be accurate
  - We don't expect you have seen these papers. They're just easy experiments for us to point to
- Potential mental model updates
  - These updates will likely be flawed. It is a useful exercise for you to come up with examples where they are flawed.

Now that you have the foundations, a lot of this class will be testing existing mental models and developing your own!

## Slide 5 — Discussion

Please treat this as interactive! (subject to time constraints of explanation)

You as a class will have collectively run more experiments than the staff (maybe not yet)

Please send any feedback you have (on quiz/assignment/course design or anything else). Make sure to meet us if you feel that it'd be helpful for your learning

## Slide 6 — Question 1: What normal training noise looks like (answer 1a)

![Slide 6 — Question 1: What normal training noise looks like (answer 1a)](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-6.jpg)

Answer 1a) run-to-run std for varying both seeds was measured to be (0.002807)

**Figure** (the left two panels of a three-panel figure; the third is on slide 8). Both panels have four categories on the x-axis:
"Both seeds", "Init only", "Data only" and "Deterministic control (n=2)".

- Left: a strip plot of "Final validation loss", y from 2.924 to 2.936. Both seeds (purple circles, 10 runs) spread from about 2.9272
  to 2.9355; Init only (blue squares, 10 runs) from about 2.9241 to 2.9322; Data only (cyan triangles, 10 runs) from about 2.9254 to
  2.9331. The deterministic control is two green diamonds at the same value, about 2.9277.
- Right: a bar chart of "Across-run sample SD", titled "95% bootstrap intervals", y from 0 to 0.0035, with error bars. Both seeds
  about 0.0028 (interval about 0.0017 to 0.00345); Init only about 0.00264 (about 0.00157 to 0.00331); Data only about 0.0026 (about
  0.00152 to 0.00316). The deterministic control has no bar: its standard deviation is zero.

## Slide 7 — Question 1: Varying one source of randomness

![Slide 7 — Question 1: Varying one source of randomness](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-7.jpg)

This run-to-run std is roughly the same if you vary the data seed, init seed, or both. You can find more thorough analysis from [Summers and Dineen 2021](https://arxiv.org/abs/2103.04514), [Jordan 2024](https://arxiv.org/abs/2304.01910) where they find similar results. They seem to have more discrepancy at low train epochs

**Figure:** a reproduced paper figure, the one shown in Lecture 2, slide 38, with its printed caption: "Figure 11: **One source of
stochasticity yields the same variance as three for full training.** When training for only 1 epoch, varying all three sources of
randomness induces a standard deviation of 1.33% in test-set accuracy between runs, while varying any single source alone induces
25-40% less variance. But when training for 64 epochs, varying any one source induces as much variance as all three together. Each
distribution corresponds to 4,000 runs of training."

- Left: overlaid histograms of CIFAR-10 test-set accuracy, in two parts with a broken axis: "CIFAR-10 epochs=1" (about 52% to 60%,
  centred near 56.5%) and "epochs=64" (about 93.5% to 94.0%). Four distributions: Only vary model init (blue), Only vary data order
  (orange), Only vary data augs (green), Vary all three (red). At 1 epoch the red one is visibly wider; at 64 epochs they coincide.
- Right: "Random factor isolation", "Accuracy std" from 0.0% to 1.4% against "Training epochs" 1, 2, 4, 8, 16, 32, 64, 128, with the
  same four series. At 1 epoch: vary all three about 1.33%, data order about 1.15%, model init and data augs about 1.02%. The gap
  narrows by 4 epochs (about 0.37% to 0.45%), and from 8 epochs on the four lines coincide, falling to about 0.16% at 128.

## Slide 8 — Question 1: Late-training jitter (answer 1b)

![Slide 8 — Question 1: Late-training jitter (answer 1b)](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-8.jpg)

Answer 1b) Jitter is close to 0.04. Plot below visualizes jitter for three sources of variation, finding it to be close to 0.04 in all settings

**Figure** (the third panel of the figure of slide 6): a strip plot of "Late-training jitter", y from about 0.0387 to 0.0409, with the
same four categories. Both seeds (purple, 10 runs) spread from about 0.0388 to 0.0408; Init only (blue, 10 runs) sits in a tight
cluster from about 0.0403 to 0.0405; Data only (cyan, 10 runs) spreads from about 0.0388 to 0.0409; the deterministic control is two
green diamonds at about 0.0403. Every run lies within about 3% of 0.04.

## Slide 9 — Question 1: Jitter in train loss and validation loss

![Slide 9 — Question 1: Jitter in train loss and validation loss](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-9.jpg)

Jitter for train loss vs test loss. This shows most of the variation in train jitter comes from the fact that samples keep changing

**Figure**, titled "Ten paired seeds; shaded Q1(b) window: 7375--9374 (zoom shown)". Two panels with a shared y-axis, "Loss (shared
scale)", from about 2.76 to 3.04, and x "Optimizer step" from 9000 to 9374.

- Left, "Training: every update": the per-step train losses of the ten runs, overlapping purple, blue and light-blue traces that
  swing between about 2.80 and 3.00 at every step, with occasional points as low as about 2.77 and as high as 3.00. A dashed vertical
  line marks step 9374.
- Right, "Validation: logged evaluations only": evaluations at about steps 9025, 9120, 9215, 9305 and 9374, all between about 2.93
  and 2.94. The lines are nearly flat and lie on top of each other. An annotation reads "Dashed line: Q1(a) final loss", at step 9374.

## Slide 10 — Question 1: Jitter over training and the schedule

![Slide 10 — Question 1: Jitter over training and the schedule](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-10.jpg)

Jitter might slightly increase over training? Learning rate schedule seems to have minimal role, so maybe it's an artifact of data order.

**Figure:** two panels, with five series: Linear (purple circles), Cosine (blue squares), WSD 20% (cyan triangles), Constant + warmup
(green diamonds), Constant, no warmup (orange down-triangles).

- Left: "2,000-update jitter", y from 0.034 to 0.041, against "Window center (optimizer step)" from 1000 to about 8250. The four runs
  with warmup nearly coincide: about 0.0394 at 1000, a dip to about 0.037 at 1250, about 0.0385 to 0.039 from 2250 to 3750, a dip to
  about 0.0376 at 4250, then a rise to a peak at 6000 to 6250 (about 0.0409 for linear and cosine, about 0.0405 for WSD 20% and
  constant), and about 0.0398 to 0.0403 to the end. Constant with no warmup is lower throughout: about 0.0346 at 1000 and 0.0343 at
  1250, climbing to about 0.038 by 3000, a dip to about 0.0371 at 4250, then about 0.0394 by 5500, about 0.040 at 6250 and about
  0.0395 at the end.
- Right: "Logged post-update LR", from 0 to 0.0030, against optimizer step 0 to about 9300. The two constant schedules stay at 0.003
  (Constant + warmup rises to it from near 0 at the first steps, Constant, no warmup starts there). Linear falls in a straight line
  from 0.003 to 0; cosine follows a cosine curve from 0.003 to 0, crossing the linear one near step 4700; WSD 20% stays at 0.003
  until about step 7500 and then falls linearly to 0.

*Not visible on the page.* The embedded image has a third panel, to the left, outside the page: "2,000-update jitter" at two points,
"Middle" and "End", for the same five runs. Every run rises from Middle (about 0.0382 to 0.0388) to End (about 0.0396 to 0.0404),
constant with no warmup lowest at both.

## Slide 11 — Question 1: Jitter with different data seeds

![Slide 11 — Question 1: Jitter with different data seeds](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-11.jpg)

When we try different data seeds, we still see similar shapes so it is a function of training dynamics

**Figure:** "Linear schedule, fixed model seed 42". "2,000-update jitter" from 0.0370 to 0.0410 against "Window center (optimizer
step)" from 1000 to about 8250. Five series: Data seed 4 (purple), 5 (blue), 6 (cyan), 7 (green), 8 (orange). All five start between
about 0.0396 and 0.0406 at 1000, drop to between about 0.0372 and 0.0381 at 1250, and climb to between about 0.0389 and 0.0408 by
3500 to 4000. After that they separate: seed 7 stays high (about 0.0400 to 0.0408) and ends near 0.0401; seed 5 peaks near 0.0407
at 4250 and 0.0406 at 5500, falls to about 0.0384 at 7750 and ends near 0.0386; seed 6 ends highest, near 0.0408; seed 4 ends near
0.0398; seed 8 is lowest in the middle (about 0.038 at 6000 to 6250) and ends near 0.0393.

## Slide 12 — Question 1: Potential mental model updates

Potential mental model updates:

1. Run-to-run variance is 0.003 in our setting and loss changes shouldn't be considered significant if they're around/below this
2. Neural network training is inherently unstable, and one source of variation is enough to expand the full range (more in question 8)
3. Measuring loss on the validation set is much less noisy then measuring loss on the train set.

## Slide 13 — Question 2: Loss-curve micostructure (answer)

![Slide 13 — Question 2: Loss-curve micostructure (answer)](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-13.jpg)

Answer 2) Batch size 16 has 2x jitter, Batch size 256 has 1/2x jitter

**Figure** (the bottom row of a two-by-two figure; the top row is on slide 14):

- Left: "Jitter: last 2,000 updates", from 0 to 0.08, against "Batch size" 16, 32, 64, 128, 256 (log axis). Measured (grey line,
  coloured markers): about 0.077 at 16, 0.056 at 32, 0.040 at 64, 0.028 at 128 and 0.020 at 256. A dashed line labelled
  "1/√B reference" passes through about 0.081, 0.057, 0.040, 0.0285 and 0.020; the measured points lie on it except at batch 16,
  slightly below.
- Right: "Per-step train loss", from 2.7 to 3.4, against "Optimizer steps relative to final update", from −375 to 0. Five traces:
  batch size 16 (purple), 32 (blue), 64 (cyan), 128 (green), 256 (orange). Batch 256 sits highest, about 2.95 to 3.07, and swings
  least; batch 16 swings widest, from about 2.65 to 3.10; the others lie between about 2.8 and 3.05.

## Slide 14 — Question 2: Jitter against the learning rate

![Slide 14 — Question 2: Jitter against the learning rate](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-14.jpg)

While batch size has a large impact on jitter, learning rate seems to have very little impact

**Figure** (the top row of the figure of slide 13):

- Left, "Jitter versus hyperparameter": "Jitter: last 2,000 updates", 0 to 0.08, against "Peak learning rate" 0.0003, 0.001, 0.003,
  0.01, 0.03. The points are about 0.0397, 0.0403, 0.0404, 0.0402 and 0.0406: flat at about 0.04.
- Right, "Late train-loss trajectories (unsmoothed)": per-step train loss, 2.7 to 3.4, over the last 375 steps, for LR 0.0003
  (purple), 0.001 (blue), 0.003 (cyan), 0.01 (green) and 0.03 (orange). LR 0.0003 sits highest (about 3.05 to 3.23), LR 0.03 next
  (about 2.93 to 3.13), and the other three overlap between about 2.78 and 3.05, LR 0.003 lowest. Each trace swings by about the same
  amount.

## Slide 15 — Question 2: Why batch size sets the jitter

We know that most of the training jitter is dominated by the fact that samples are different every batch. If you think about the examples in a batch being independent random variables, variance scales in the batch size and standard deviation scales in sqrt(batch size)

Reasoning about the variance of your loss and gradient are really important for optimization analyses when setting hyperparameters. You will explore this in your next assignment on optimization hyperparameters! Extra reading: [Malladi 2024](https://sadhikamalladi.github.io//blog/2024/01/22/SDEs-ScalingRules/), [Zhang et al 2019](https://arxiv.org/abs/1907.04164)

## Slide 16 — Question 2: Potential mental model updates

Potential mental model updates:

- Jitter comes from variance in the train data and is mostly controlled by batch size

## Slide 17 — Question 3: Skipping warmup (answer)

Answer 3) Loss differential averages to 0.106 over 5 seeds, all 5 remain in 0.05-0.15 bucket

**Figure** (the top-left panel of slide 18's figure): "Validation loss", 3.0 to 6.5, against "Optimizer step", 0 to about 9374. 1%
warmup (purple) starts near 5.08 at the first evaluation, about 3.9 by step 350, 3.35 at 1600, 3.18 at 3400, 3.01 at 7000 and about
2.93 at the end. No warmup (blue) starts near 6.4, about 5.35 at step 270, 4.36 at 750, 3.57 at 2000, 3.33 at 3750, 3.13 at 7300 and
about 3.05 at the end. The gap narrows over training but does not close.

*Printed slip:* the quiz's bin is $0.04 \le \Delta \lt 0.15$, not 0.05–0.15.

## Slide 18 — Question 3: Parameter statistics with and without warmup

![Slide 18 — Question 3: Parameter statistics with and without warmup](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-18.jpg)

Most of the parameter statistics look normal except for the activation RMS while the learning rate is still high

**Figure:** four panels against "Optimizer step" (0 to about 9374), 1% warmup (purple) and No warmup (blue).

- Top left, "Validation loss": as on slide 17.
- Top right, "Global parameter L2": both rise from about 250. With warmup the norm peaks near 578 at about step 4000 and falls to
  about 525 at the end; without warmup it peaks a little lower, near 565 at about 4200, and ends near 520.
- Bottom left, "Pre-clip gradient L2", log scale from about 0.08 to 30: faint per-step traces with spikes up to about 30 at the very
  start, and smoothed lines. Both fall from about 1 (1.5 with warmup, 0.9 without, at the first marker) to about 0.11 by step 2000,
  without warmup more slowly (about 0.3 at step 300 and 0.15 at 1100); both then creep up to about 0.13 to 0.14 at the end.
- Bottom right, "Global activation RMS", 0 to about 65: without warmup it spikes to about 62 at around step 100, falls to about 11 by
  700, 6 by 2400 and about 3.5 at the end. With warmup it rises smoothly from about 1 to about 3.4 by step 2000 and ends near 2.5.

## Slide 19 — Question 3: Potential mental model updates

Potential mental model updates:

- We will cover more of these in a more thorough analysis in question 5

Related reading: [Wortsman et al, 2023](https://arxiv.org/abs/2309.14322)

## Slide 20 — Question 4: Trimming the decay phase (answer)

![Slide 20 — Question 4: Trimming the decay phase (answer)](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-20.jpg)

Answer 4) the lowest cooldown period with 0.02 loss tolerance is 20%

**Figure** (the bottom-left panel of a figure whose other panels are on slides 21 and 22): "Final validation loss", from 2.925 to
3.100, against "Decay fraction (log spacing above 1%)": 0% about 3.100, 1% about 3.027, 2% about 3.010, 5% about 2.978, 10% about
2.955, 20% about 2.936, 50% about 2.920, 99% about 2.927. A dashed line, "Default linear", is at about 2.925, and a dotted line,
"Default + 0.02 tolerance", at about 2.945. 20% is the first point below the dotted line; 50% is below the dashed one.

## Slide 21 — Question 4: The schedules

![Slide 21 — Question 4: The schedules](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-21.jpg)

Context: here are the decay schedules we asked about

**Figure:** "Warmup-stable-decay schedules": "Learning rate", 0 to 0.0030, against "Fraction of training", 0 to 1.0. Eight
schedules, from light blue to dark purple: decay fraction 99%, 50%, 20%, 10%, 5%, 2%, 1% and 0%. All warm up to 0.003 by about 0.01
of training. Each then holds 0.003 and decays linearly to 0 at 1.0, starting at 1 minus its decay fraction: the 99% schedule decays
from the end of warmup, 50% from 0.5, 20% from 0.8, 10% from 0.9, and so on. The 0% schedule stays at 0.003 to the end.

## Slide 22 — Question 4: Loss curves for the decay fractions

![Slide 22 — Question 4: Loss curves for the decay fractions](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-22.jpg)

Here are the loss curves for these decay fractions. Notice there's a correspondence: slow progress for high lrs, rapid progress when lr decreases. However, too short of a decay period hurts loss

**Figure:** "Validation loss", 2.9 to 3.5, against "Optimizer step", 1000 to about 9374, one curve per decay fraction (colours as on
slide 21). All start near 3.48 at step 1000. The 99% curve is lowest through the middle (about 3.21 at 3000, 3.07 at 5650, 3.01 at
7050) and ends near 2.92. The others follow one higher curve while their learning rate is at its peak (about 3.15 at step 5500 and
3.10 at 8500) and drop steeply once their decay starts: 50% from about step 4700, ending near 2.92; 20% from about 7500, ending near
2.935; 10% from about 8400, ending near 2.955; 5%, 2% and 1% fall only in the last few hundred steps; 0% ends near 3.10.

## Slide 23 — Question 4: Why WSD has this shape

![Slide 23 — Question 4: Why WSD has this shape](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-23.jpg)

There are multiple intuitions for why WSD schedules have this loss shape

[Wen et al, 2024](https://arxiv.org/abs/2410.05192): River-valley landscape. High learning rates bounce around the top of the valley while making progress along the river, low learning rates reach the bottom of the valley

[Schaipp et al, 2024](https://arxiv.org/abs/2501.18965): Predictions from convex optimization theory (next slide)

**Figure:** an aerial photograph of a river in a steep, wooded valley, with a path drawn over it. In the part labelled "Stable",
blue points zigzag between the valley walls while moving downstream, ending at a point labelled "w" high on one side. From there a
teal arrow labelled "Decay" curves down to a point near the water, and a blue arrow continues downstream along the valley floor.

## Slide 24 — Question 4: A confounder

![Slide 24 — Question 4: A confounder](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-24.jpg)

Potential confounder: Previous works suggest WSD has different optimal learning rates from linear/cosine learning rate schedules according to convex optimization theory. Their experiments look like our plots!

**Figures**, from the Schaipp et al. paper:

- Left, a figure with its printed caption: "Figure 5. Schedule (left) and theoretical convergence (right) for varying cooldown
  fraction. With optimal base learning-rate $\gamma^\star$, starting the cooldown at $T_0 = 1$ is optimal. Fig. 21 shows the
  analogous plot for real experiments with the same behavior." Its left plot, "Tuned learning rate $\gamma^\star \eta_t$", 0 to 0.05
  against iteration $t$ from 0 to 400, shows schedules that are flat and then decay linearly to 0: the later the cooldown starts, the
  lower the tuned flat level, from about 0.05 (decaying from the start) to about 0.018 (the shortest cooldown). Its right plot,
  "Bound $\Omega_t$ (for $\gamma^\star$)", 0.10 to 0.35 against the same iterations, shows falling curves, the shortest cooldowns
  ending highest (about 0.14) and the longest lowest (about 0.10).
- Right: "Validation Loss", 2.9 to 3.5, against "Iteration $t$", 0 to 50000, legend "Cooldown Fraction
  $c \in [0.1, 0.2, 0.4, 0.8, 0.9, 0.994]$". The curves coincide until about 20000; the shortest cooldown stays near 3.12 until about
  45000 and then drops to about 2.95; 0.2 drops from about 40000; the long cooldowns are lower in the middle; all end between about
  2.92 and 2.95.

## Slide 25 — Question 4: Potential mental model updates

Potential mental model updates

- WSD shape has a sharp annealing period
- Need some time to decay the schedule to get the benefit of WSD, for d8 this is close to 20% of training
  - Typical for some existing language models such as MiniCPM
  - (I had estimated around 10% of training would be sufficient when I was looking at the quiz)
- Larger variation in the loss early in the training trajectory relative to the end of the trajectory

## Slide 26 — Question 5: Peak learning rate and warmup (answer)

Answer 5) LR 0.009 and 5% warmup is below 2.94 (in fact better than the baseline), LR 0.027 and 5/20% warmup is 2.94-3.05

| LR | Warmup | Final loss | Answer |
| --- | --- | --- | --- |
| 0.009 | 5% | 2.91646 | Below 2.94 |
| 0.027 | 5% | 2.97501 | 2.94–3.05 |
| 0.027 | 20% | 2.95563 | 2.94–3.05 |

## Slide 27 — Question 5: Loss against learning rate and warmup

![Slide 27 — Question 5: Loss against learning rate and warmup](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-27.jpg)

Here is loss as a function of warmup fraction and learning rate (for many more learning rates and warmup fractions than you as students can do)

**Figure:** "Full LR range": "Final validation loss", about 2.9 to 4.9, against "Peak learning rate" on a log axis, at 3e-4, 6e-4,
1e-3, 2e-3, 3e-3, 6e-3, 1e-2, 2e-2, 3e-2, 1e-1 and 3e-1. Ten series, "Warmup fraction": 0.0% (purple), 0.1% (blue), 1.0% (black),
3.0% (green), 10.0% (orange), 20.0% (pink), 30.0% (red), 50.0% (gold), 80.0% (dark green), 100.0% (cyan). The 100% curve lies far
above the rest everywhere: about 3.29, 3.20, 3.165, 3.155, 3.157, 3.20, 3.255, 3.38, 3.465, 3.82 and 4.87. The others form a band
between about 2.91 and 3.05 from 1e-3 to 3e-2 (shown in detail on slide 28), rise to about 3.14 to 3.24 at 1e-1, and spread at 3e-1:
0.1% about 3.95, 80% about 3.67, 0% about 3.60, the rest between about 3.38 and 3.47.

## Slide 28 — Question 5: The range of interest

![Slide 28 — Question 5: The range of interest](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-28.jpg)

Zoomed in on the range of interest.

Warmup increases optimal LR and has smoother scaling

The optimal warmup for our setting is longer than 1%, closer to 20-30%. Maybe because our step count is so low?

**Figure:** "Detail: LR at most 0.03": the same ten series as slide 27, y from about 2.9 to 3.45, at learning rates 3e-4, 6e-4,
1e-3, 2e-3, 3e-3, 6e-3, 1e-2, 2e-2 and 3e-2. Approximate values:

| Warmup | 3e-4 | 6e-4 | 1e-3 | 2e-3 | 3e-3 | 6e-3 | 1e-2 | 2e-2 | 3e-2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0% | 3.15 | 3.03 | 2.996 | 3.002 | 3.050 | 3.031 | 3.003 | 3.004 | 3.036 |
| 0.1% | 3.15 | 3.03 | 2.979 | 2.960 | 2.998 | 3.009 | 2.985 | 2.995 | 3.019 |
| 1.0% | 3.15 | 3.03 | 2.977 | 2.936 | 2.926 | 2.938 | 2.959 | 2.980 | 3.031 |
| 3.0% | 3.14 | 3.02 | 2.972 | 2.936 | 2.927 | 2.917 | 2.925 | 2.970 | 2.991 |
| 10.0% | 3.15 | 3.02 | 2.970 | 2.930 | 2.920 | 2.912 | 2.916 | 2.940 | 2.966 |
| 20.0% | 3.15 | 3.02 | 2.970 | 2.929 | 2.917 | 2.911 | 2.915 | 2.938 | 2.965 |
| 30.0% | 3.155 | 3.03 | 2.972 | 2.930 | 2.918 | 2.910 | 2.918 | 2.942 | 2.968 |
| 50.0% | 3.17 | 3.04 | 2.985 | 2.940 | 2.928 | 2.920 | 2.927 | 2.960 | 2.988 |
| 80.0% | 3.19 | 3.065 | 3.01 | 2.972 | 2.960 | 2.958 | 2.970 | 3.010 | 3.045 |
| 100.0% | 3.29 | 3.197 | 3.165 | 3.155 | 3.157 | 3.198 | 3.255 | 3.380 | 3.465 |

The 0% and 0.1% curves are jagged, with a bump at 3e-3; 1% has its minimum at 3e-3; 3% to 30% have theirs near 6e-3, at about 2.91.

*Hidden in the PDF.* Under the visible chart lies a second version of the figure with only six warmup fractions (0.0%, 0.1%, 1.0%,
3.0%, 10.0%, 20.0%) and both panels, "Full LR range" and "Detail: LR at most 0.03". Its values match the ones above.

## Slide 29 — Question 5: Other model sizes

![Slide 29 — Question 5: Other model sizes](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-29.jpg)

Seems to be similar situation for smaller/larger models on the same token horizon

**Figure:** two charts, "d4" (top) and "d12" (bottom), each "Final validation loss" against "Peak learning rate" at 3e-4, 1e-3,
3e-3, 1e-2 and 3e-2, with the ten warmup fractions of slide 27.

- d4, y about 3.25 to 3.67: 100% warmup is far above the rest (about 3.667, 3.492, 3.472, 3.527, 3.666). The others run from about
  3.57 to 3.60 at 3e-4, to 3.345 to 3.375 at 1e-3 and 3.275 to 3.30 at 3e-3. At 1e-2 they spread: 0% about 3.345, 0.1% about 3.317,
  1% and 80% about 3.29, 3% about 3.279, 50% about 3.266, and 10% to 30% about 3.26, the lowest. At 3e-2 they lie between about 3.278
  (20%) and 3.327 (80%).
- d12, y about 2.75 to 3.40: 100% warmup is far above (about 3.103, 3.022, 3.027, 3.158, 3.40). 80%: about 2.985, 2.851, 2.817, 2.845,
  2.943. 0%: about 2.955, 2.845, 2.905, 2.862, 2.935. 1%: about 2.95, 2.812, 2.794, 2.84, 2.905. 10% to 30%: about 2.945, 2.805,
  2.768, 2.776, 2.855, the lowest from 3e-3 up.

## Slide 30 — Question 5: Previous work

![Slide 30 — Question 5: Previous work](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-30.jpg)

Previous work ([Wortsman et al, 2023](https://arxiv.org/abs/2309.14322)) has tried to characterize how various deep learning components improve stability (QKnorm, WD, warmup, muP, AdamW)

Their shapes have some similarities and differences

**Figure** (from Wortsman et al.): "Final eval loss", about 2.7 to 4.3, against "Learning rate" from 1e-4 to 1e0 on a log axis.
Colour gives the warmup in steps (50, 500, 5000, 10000, 25000, from magenta to cyan); marker shape gives the model size, N = 2.4e+06,
9.4e+06, 1.9e+07, 4.2e+07, 8.5e+07, 1.5e+08 and 3.0e+08. Each model size forms a band of five curves, from about 3.72 (smallest) to
about 2.72 (largest) at their minima near 1e-3 to 3e-3. Between 1e-2 and 1e-1 the short warmups (magenta) rise above the long ones,
more so for the larger models. At about 3e-1 many curves shoot off the top of the chart; one cyan point is plotted at 1e0, near 3.77.

## Slide 31 — Question 5: Potential mental model updates

Potential mental model updates

- Warmup improves tolerance to high learning rates and gives more stable scaling
- Model size does not play a huge role

## Slide 32 — Question 6: Norm trajectories under schedule and WD (answer 6a)

Answer 6a) Parameter is norm is 3-15% below peak for linear 0.1 WD. Parameter norm is within 3% of peak for linear + 0.0 WD, constant + 0.0 WD, constant + 0.1 WD

**Figure** (the top-right panel of slide 36's figure): "Global parameter L2", 200 to about 1650, against "Optimizer step", 0 to
about 9374. Linear, WD 0.1 (purple) rises from about 250 to a peak near 578 at about step 4000 and falls to about 525 at the end.
Linear, WD 0 (blue) rises to about 960 and is flat from about step 8000. Constant, WD 0.1 (cyan) rises more and more slowly, to about
780 at the end. Constant, WD 0 (green) rises steadily to about 1640.

## Slide 33 — Question 6: Learning rate and weight decay both slow the growth

Lower lr seems to mean less parameter growth. Weight decay has same effect. Combination of both leads to parameter norm not growing constantly?

**Figure:** the same chart as slide 32.

## Slide 34 — Question 6: Gradient norms (answer 6b)

Answer 6b) None of the gradient norms double over the course of training

**Figure** (the bottom-left panel of slide 36's figure): "Pre-clip gradient L2" on a log scale, about 0.04 to 30, against "Optimizer
step", with faint per-step traces and smoothed lines. All four runs start high (spikes to about 30 at the very start; about 1 to 1.5
at the first marker) and fall steeply in the first 1500 steps. After that: Linear, WD 0.1 (purple) about 0.11, creeping up to about
0.13 at the end; Constant, WD 0.1 (cyan) about 0.10 to 0.11, with a brief bump to about 0.19 near step 7300; Linear, WD 0 (blue)
about 0.075 falling to 0.07; Constant, WD 0 (green) falling to about 0.057.

## Slide 35 — Question 6: A paper that disagrees

![Slide 35 — Question 6: A paper that disagrees](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-35.jpg)

We do not see the phenomenon reported by [AdamC (Defazio 2025)](https://arxiv.org/abs/2506.02285) where gradient norm rapidly increases during training

**Figure** (from the AdamC paper), with its printed caption: "Figure 1 A 120M parameter LLM training run on FineWeb-Edu, showing the
behavior where the gradient norm more than doubles towards the end of training." "Gradient Norm", 0 to 0.25, against "Tokens (B)", 0
to 200: a noisy trace near 0.07 to 0.08 for the first 100 billion tokens, rising from about 110 billion to about 0.165 at 185 billion
and about 0.16 at 200 billion, with isolated spikes to the top of the chart near 125 and 184 billion.

## Slide 36 — Question 6: Loss and other statistics

![Slide 36 — Question 6: Loss and other statistics](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-36.jpg)

Loss and other parameter statistics

Gradient norm seems more driven by weight decay

Known effect that activation norm adversely affected by warmup

**Figure:** four panels against "Optimizer step", for Linear, WD 0.1 (purple), Linear, WD 0 (blue), Constant, WD 0.1 (cyan) and
Constant, WD 0 (green).

- Top left, "Validation loss", 3.0 to 6.5: the two linear runs start near 5.1 and end near 2.93 (WD 0.1) and 2.95 (WD 0); the two
  constant runs start near 6.3 and end near 3.12 (WD 0) and 3.18 (WD 0.1).
- Top right, "Global parameter L2": as on slide 32.
- Bottom left, "Pre-clip gradient L2": as on slide 34. The two runs with weight decay end highest, the two without lowest.
- Bottom right, "Global activation RMS", 0 to about 45: Constant, WD 0 spikes to about 45 at around step 100, falls to about 10 by
  step 1000 and then rises steadily to about 25 at the end. Constant, WD 0.1 spikes to about 31, falls to about 6 by step 1000 and
  ends near 4.7, with a small bump near step 7300. Linear, WD 0 rises from about 1 to about 7.3 by step 5000 and stays there. Linear,
  WD 0.1 rises to about 3.4 by step 2000 and ends near 2.6.

The two constant runs in this figure start at the same loss as, and show the activation spikes of, the no-warmup runs of slide 37.

## Slide 37 — Question 6: Constant schedule with and without warmup

![Slide 37 — Question 6: Constant schedule with and without warmup](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-37.jpg)

Constant's parameter norm is not affected by warmup even though its gradient norm is

**Figure:** four panels against "Optimizer step", for Constant, 1% warmup, WD 0.1 (purple); Constant, 1% warmup, WD 0 (blue);
Constant, no warmup, WD 0.1 (cyan); Constant, no warmup, WD 0 (green).

- "Validation loss": the warmup runs start near 5.1, the no-warmup runs near 6.3. At the end: 1% warmup, WD 0 about 3.01; 1% warmup,
  WD 0.1 about 3.10; no warmup, WD 0 about 3.12; no warmup, WD 0.1 about 3.18.
- "Global parameter L2": the curves pair by weight decay, not by warmup. Both WD 0 runs rise almost identically to about 1640; both
  WD 0.1 runs to about 780 to 785.
- "Pre-clip gradient L2": also paired by weight decay at the end, about 0.10 to 0.11 with WD 0.1 and about 0.057 without. The
  no-warmup runs differ early on, and the cyan one has the bump near step 7300.
- "Global activation RMS": the no-warmup runs spike at the start (WD 0 to about 45, WD 0.1 to about 31); the warmup runs do not.
  Constant, 1% warmup, WD 0 rises steadily to about 16 at the end; with WD 0.1 it stays near 4. The no-warmup runs end near 25 (WD 0)
  and 4.7 (WD 0.1).

## Slide 38 — Question 6: Different learning rates

![Slide 38 — Question 6: Different learning rates](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-38.jpg)

Different learning rates

**Figure:** four panels against "Optimizer step", for LR 0.003, WD 0.1 (purple); LR 0.001, WD 0.1 (blue); LR 0.01, WD 0.1 (cyan);
LR 0.003, WD 0 (green). The slide does not state the schedule.

- "Validation loss": all start between about 5.1 and 5.3 and end between about 2.92 (LR 0.003, WD 0.1, lowest) and 2.97; LR 0.01 is
  highest through the middle.
- "Global parameter L2", about 250 to 1200: LR 0.01 rises fastest, to a peak near 1195 at about step 3000, and falls to about 1020.
  LR 0.003, WD 0 rises to about 960 and flattens. LR 0.003, WD 0.1 peaks near 578 at about step 4000 and ends near 525. LR 0.001
  barely moves: a peak near 315 around step 5000, about 305 at the end.
- "Pre-clip gradient L2" (log): LR 0.001 highest, about 0.2 to 0.22; LR 0.003, WD 0.1 about 0.11 to 0.13; LR 0.003, WD 0 about
  0.075; LR 0.01 lowest early (about 0.065) and rising to about 0.095 at the end, with a bump to about 0.12 near step 8200.
- "Global activation RMS", 0 to 16: LR 0.01 peaks near 15.4 at about step 400 and falls to about 3.7; LR 0.003, WD 0 rises to a
  plateau of about 7.3 to 7.5; LR 0.003, WD 0.1 peaks near 3.4 at about step 2000 and ends near 2.6; LR 0.001 stays near 1.9.

## Slide 39 — Question 6: Why norms grow (van Laarhoven)

![Slide 39 — Question 6: Why norms grow (van Laarhoven)](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-39.png)

[van Laarhoven 2017](https://arxiv.org/pdf/1706.05350) argues that parameter norm should equilibrate over the course of training.

- Because of prenorm, almost all layers have the property f(cw) = f(w)
- In this case, gradient is orthogonal to weights (any change in the direction of the weights doesn't affect the loss). Therefore, parameter norm grows (and gradient norm shrinks even further)
- Weight decay pulls the parameter norm back to 0

**Diagram:** a pair of axes. A thick white line from the origin, labelled "initial parameter", points up and to the right. At its tip
a short teal arrow, labelled "gradient update", points at right angles to the line. From the end of that arrow a purple arrow,
labelled "weight decay", points back toward the origin.

## Slide 40 — Question 6: Potential mental model updates

Potential mental model updates

- Lower LR and higher weight decay control parameter norm, enough to even decrease it over course of training
- Warmup mostly affects activation norm and slightly affects gradient norm
- For constant LR, warmup may only affect loss and activation norm

Further reading: [van Laarhoven 2017](https://arxiv.org/pdf/1706.05350)

## Slide 41 — Question 7: Extrapolating your scaling ladders (answer 7a)

Answer 7a) Dropout is fine, fixed high LR is okay, constant LR schedule is much worse

| Recipe | d16 loss | Gap | Answer bin |
| --- | --- | --- | --- |
| Constant LR | 2.97011 | +0.24228 | 0.18–0.4 |
| Dropout 0.2 | 2.79431 | +0.06648 | 0–0.08 |
| LR 0.03 | 2.86156 | +0.13373 | 0.08–0.18 |

## Slide 42 — Question 7: Ladders fitted on d4–d9

![Slide 42 — Question 7: Ladders fitted on d4–d9](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-42.jpg)

Here are the scaling ladders for the assignment with fits through d4-d9 only. In this case, the fits are not perfect but do predict the rankings

**Figure:** two panels.

- Left, "Dashed fits: d4--d9 only": "Final validation loss", 2.7 to about 3.45, against "Parameters N (millions)" on a log axis, from
  about 6 to about 250, with points at depths d4 to d16 (13 per recipe) and a dashed fit through the first six. Legend: base (purple
  circles), $L = 1.46 N^{-0.38} + 2.55$; constant (blue squares), $L = 1.02 N^{-0.35} + 2.87$; dropout0.2 (cyan triangles),
  $L = 2.08 N^{-0.16} + 1.89$; lr0.03 (green diamonds), $L = 1.23 N^{-0.51} + 2.82$. Measured, from d4 to d16: base about 3.29 to
  2.73; constant about 3.42 to 2.97; dropout about 3.45 to 2.79; lr0.03 about 3.32 to 2.86. At the largest model the dashed lines end
  at about 2.73 (base, on its point), 3.02 (constant, above its point), 2.74 (dropout, below its point) and 2.90 (lr0.03, above its
  point). Dropout crosses lr0.03 near 50 million parameters.
- Right: "Loss minus matched-depth baseline" against "Depth", 4 to 16; base is the dashed zero line. Approximate values:

| Depth | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| constant | 0.130 | 0.175 | 0.187 | 0.227 | 0.256 | 0.238 | 0.249 | 0.271 | 0.252 | 0.245 | 0.260 | 0.279 | 0.243 |
| dropout0.2 | 0.158 | 0.174 | 0.160 | 0.146 | 0.136 | 0.120 | 0.107 | 0.107 | 0.087 | 0.072 | 0.078 | 0.070 | 0.066 |
| lr0.03 | 0.026 | 0.056 | 0.052 | 0.082 | 0.105 | 0.106 | 0.120 | 0.121 | 0.111 | 0.113 | 0.111 | 0.124 | 0.134 |

The quiz paper's reminder table gives slightly different small-depth gaps from runs at the default seeds (for example lr 0.03 at d6,
+0.056); see [the quiz file](../quizzes/03-basics-quiz.md).

## Slide 43 — Question 7: Fitted on every depth

![Slide 43 — Question 7: Fitted on every depth](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-43.jpg)

Meanwhile, the fit looks great if you use all the points in the ladder. Scaling laws are hard!

**Figure:** "Dashed fits: all measured depths, d4--d16": the same points as slide 42's left panel, with fits through all of them.
Legend: base $L = 1.46 N^{-0.39} + 2.55$; constant $L = 1.11 N^{-0.24} + 2.69$; dropout0.2 $L = 1.71 N^{-0.26} + 2.38$; lr0.03
$L = 1.18 N^{-0.36} + 2.69$. Every dashed line follows its points closely over the whole range.

## Slide 44 — Question 7: Ladder-bending interventions (answer 7b)

Answer 7b) d9 still helps for eight epochs but less than the reference 0.41. d9 significantly hurts for no QKNorm

| Recipe | d4 | d9 | Difference | Answer |
| --- | --- | --- | --- | --- |
| Baseline | 3.29085 | 2.88283 | -0.40802 | Reference |
| Eight epochs | 3.32460 | 3.09510 | -0.22950 | -0.25 to 0 |
| No QK norm, LR 0.006 | 3.29834 | 3.87079 | +0.57245 | Above +0.5 |

## Slide 45 — Question 7: Why the ladders bend

![Slide 45 — Question 7: Why the ladders bend](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-45.jpg)

Larger models (relative to token count) eventually tolerate less epochs ([Kim et al, 2025](https://arxiv.org/abs/2509.14786))

QKNorm improves stability at high learning rates, important for larger models

**Figure:** "Final validation loss", about 2.85 to 3.9, against "Depth", 4 to 9. base (purple): about 3.29, 3.155, 3.057, 2.985,
2.925, 2.883. epochs8 (blue): about 3.325, 3.21, 3.145, 3.11, 3.093, 3.095, flattening from depth 7. noqknorm-lr0.006 (cyan): about
3.298, 3.185, 3.088, 3.088, then a jump to 3.662 at depth 8 and 3.871 at depth 9.

## Slide 46 — Question 7: Potential mental model updates

Potential mental model updates

- Different choices of hyperparameter recipes lead to different scaling, some cleaner than others
- Hard to ascertain quality of fit without extrapolation

## Slide 47 — Question 8: One flipped token (answer 8a)

Answer 8a) Five seed average of peak delta train loss was ~0.09 (0.05-0.16)

| Seed | Peak train gap, LR .003 | Final val gap, LR .003 | Peak train gap, LR .009 | Final val gap, LR .009 |
| --- | --- | --- | --- | --- |
| 42 | 0.06251 | 0.002311 | 0.10270 | 0.005198 |
| 43 | 0.04615 | 0.000101 | 0.05200 | 0.006462 |
| 44 | 0.06397 | 0.000843 | 0.15840 | 0.013318 |
| 45 | 0.05937 | 0.001595 | 0.06940 | 0.005411 |
| 46 | 0.04115 | 0.001298 | 0.05838 | 0.002864 |
| Mean | 0.05463 | 0.001230 | 0.08817 | 0.006651 |

## Slide 48 — Question 8: When the gap appears

![Slide 48 — Question 8: When the gap appears](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-48.jpg)

Seems to happen early and then go away

**Figure:** "Absolute train-loss gap", 0 to 0.16, against "Optimizer step", 0 to about 9374, for LR 0.003 (purple) and LR 0.009
(blue), each a faint per-step trace with a thicker smoothed line. At LR 0.009 the trace spikes to about 0.16 and 0.13 within the first
500 steps, and the smoothed line has a bump of about 0.04 near step 500; afterwards it stays near 0.005 to 0.01, with faint spikes to
0.02 to 0.05. At LR 0.003 the gap stays near 0.001 to 0.003 after the first steps.

## Slide 49 — Question 8: Final validation gap (answer 8b)

![Slide 49 — Question 8: Final validation gap (answer 8b)](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-49.jpg)

Answer 8b) The standard deviation of final loss for lr 0.003 is within 0.2sigma and 5sigma (for standard loss standard deviation)

**Figure:** "Absolute final validation gap", 0 to about 0.013, against "Paired seed" 42 to 46. LR 0.003 (purple circles): about
0.0023, 0.0001, 0.0008, 0.0016 and 0.0013. LR 0.009 (blue squares): about 0.0052, 0.0065, 0.0133, 0.0054 and 0.0029. A dashed line,
"Joint seed SD", is at about 0.0028. Every LR 0.003 point is below it; every LR 0.009 point is at or above it.

*Note:* the quantity in the answer is the five-seed mean of the absolute final validation gap (0.001230 on slide 47), which is about
0.44 of the seed standard deviation 0.002807 (slide 6). The printed words "standard deviation of final loss" refer to that mean gap.

## Slide 50 — Question 8: Compared with other sources of randomness

![Slide 50 — Question 8: Compared with other sources of randomness](../images/03-basic-hyperparameter-tuning-scaling-quiz/slide-50.jpg)

Seems much higher for higher learning rate (note this is validation gap, not train gap)

**Figure:** a bar chart, "Mean pairwise absolute final-loss gap", 0 to about 0.0067: One token LR .003 (purple) about 0.0012; One
token LR .009 (blue) about 0.0067; Fresh paired seeds (cyan) about 0.0033; Init only (green) about 0.0031; Data only (orange) about
0.0031; Deterministic control, no bar (zero).

## Slide 51 — Question 8: Summers and Dineen

[Summers and Dineen 2021](https://arxiv.org/abs/2103.04514) show that flipping one initial parameter bit initial parameter basically gets all of the variance!

This agrees qualitatively but disagrees quantitatively (for matched learning rate, we got 3x lower SD)

Two tables from the paper:

| Nondeterminism Source | PPL SD | Pairwise Disagree (%) | Ensemble PPL Δ |
| --- | --- | --- | --- |
| Parameter Initialization | 0.20 ± 0.01 | 17.3 | -2.07 |
| Stochastic Operations | 0.19 ± 0.01 | 17.3 | -2.08 |
| All Nondeterminism Sources | 0.18 ± 0.01 | 17.4 | -2.07 |

| Nondeterminism Source | PPL SD | Pairwise Disagree (%) | Ensemble PPL Δ |
| --- | --- | --- | --- |
| Random Bit Change | 0.19 ± 0.01 | 17.7 | -2.07 |

## Slide 52 — Sneak peak for next assignment

- Understanding the relationship between learning rate and token horizon
- Understanding the relationship between learning rate and weight decay
- Testing the Noisy Quadratic Model for predictions on learning rate, batch size, and weight decay
- Testing the Maximal Update Parameterization for predictions on weight initialization and learning rate as a function of width/depth

Released by tonight. Will come with some instructors sweeps to save compute. While we're waiting for more concurrency, launch your runs early! Work with others (please please please), many positive examples so far

If you're on the waitlistwaitlist, email us for compute access
