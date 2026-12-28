---
title: "Quiz 2 review — Optimization Hyperparameter Invariants Predictions (answer slides)"
lecture: "Quiz 2 (Optimization 1, \"Hyperparameter Scaling\") review"
catalog_position: 6
slides: 36
source_pdf: https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf
quiz_paper: https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_prediction_quiz.pdf (its text, and the site's interactive answer key, are in ../quizzes/06-hyperparameter-scaling-quiz.md)
numbering: "the deck prints no slide numbers (slide_number_map.py finds none, and none is visible on the pages); slide N = PDF page N (1-36)"
provenance: "Claude Opus 5.6 rendered every page at 1400px, extracted the embedded images and viewed all 36 pages and most charts at full resolution. Its safeguards then flagged the session with the category [frontier_llm], and Claude Opus 5.5 continued the same session (see BUILD_LOG.md, run 5): it viewed the remaining three charts (slides 12, 26 and 27) at full resolution and wrote this file. No separate figure audit was run. Values not printed on a chart are read by eye and approximate."
images: "23 slides are rendered and shown under their headings (5, 6, 9, 10, 12, 13, 15-19, 21, 22, 24, 26-28, 30-32, 34-36). Not rendered: the title, instruction and blank slides (1-3); the slides that only reproduce a question from the paper (4, 8, 11, 14, 20, 23, 25, 29, 33), whose text is below and in the quiz file; and slide 7, a table transcribed exactly below."
---

# Quiz 2 review — Optimization Hyperparameter Invariants Predictions: slide-by-slide

Text and figures of the answer slides for the Stanford CS312 "Deep Learning Alchemy" (Fall 2026) quiz on the Optimization 1 unit, the
course's second outcome-prediction quiz, presented in the sixth recording of the catalog. The deck's title slide calls it "Quiz 2
solutions", the quiz paper calls it "Outcome Prediction Quiz: Hyperparameter Scaling", and the course site lists it as "Quiz:
Optimization 1". Cite these as "slide N", which is PDF page N. Charts are described in prose, since the KB is read as text. Printed
typos are kept as printed. Values read by eye from charts are approximate.

The questions themselves are on the quiz paper, transcribed in [the quiz file](../quizzes/06-hyperparameter-scaling-quiz.md). Most
answer slides paste in the question as it appears on the paper; its text is given here too, so that each slide stands on its own.

Companion pages: [wiki page for this review](../../wiki/06-optimization-hyperparameter-invariants-quiz.md) ·
[transcript](../transcripts/06-optimization-hyperparameter-invariants-quiz.md)

**Where the data comes from.** Slides headed "Evidence from A2", "A2 data" or "Assignment data" show the staff's internal playtest of
Assignment 2, which, as said in the review, runs through the assignment autonomously without seeing the quiz (≈0:50). Slides headed
"Answer" show the quiz's key runs (seed 42) and, where marked, reruns at seeds 43 and 44.

**Parts of figures that a slide does not show.** Some pasted images run past the edge of the page, and each slide below describes only
what is visible on it. Slide 12 shows only the left panel (the heatmap) of the image that slide 13 shows whole. Slide 15 shows only the
left panel of a two-panel figure; slide 16 shows only the right panel of a second copy of the same figure. Slide 24's left chart is the
top part of slide 21's image, whose caption and table are below the page there.

## Contents

| Slides | Section |
| ------ | ------- |
| 1–3 | Title, quiz-day instructions, a blank slide |
| 4–10 | Question 1: depth scaling with a shared block |
| 11–16 | Question 2: predicting loss under joint LR and WD changes |
| 17–19 | Question 3: extrapolating Hyperball's optimal LR |
| 20–24 | Question 4: batch size and momentum |
| 25–28 | Question 5: learning-rate transfer with a changed readout ("almost-µP") |
| 29–32 | Question 6: Hyperball across widths |
| 33–36 | Question 7: scaling LR and WD to batch size 512 |

---

## Slide 1 — Quiz 2 solutions

Quiz 2 solutions

OPTIMIZERS 1

CS312

Tatsu H

## Slide 2 — Quiz instructions..

Please take your quiz from the front

We will start at 1:35.

The quiz is 40 minutes, and ends at 2:15

**The answer sheet is the \*last page\*. Please write your Sunet ID (not your ID #)**

There are 3 citation/reasoning fields for you to fill in for partial credit.

## Slide 3 — (blank)

The page has the deck's blue header bar and nothing else: no title, text or image.

## Slide 4 — Question 1a:

Change from '1000 different blocks' to '1000 shared param block'

Pasted from the quiz paper (Q1):

> **This question changes.** Depth $L = 1000$, so $r = 500$ and $c_L$ is 1, .0447 and .002 for A, B and C. The 1,000 blocks are **one
> shared block**: a single block, initialized like one block of the stress test, applied 1,000 times with shared weights. It takes its
> prescription's block LR and $\epsilon$.
>
> **(a) Residual stream at initialization (12 points, 4 per row).** Before any update, take the RMS of the final residual stream (the
> input to the final RMSNorm, pooled over the 8 fixed probe sequences). Let
> $\rho$ = (this RMS in the shared-block model) / (this RMS in the stress-test model with 1,000 independent blocks), with the same
> prescription and seed. Which interval contains $\rho$?
>
> | Prescription | Option 1 | Option 2 | Option 3 | Option 4 |
> | --- | --- | --- | --- | --- |
> | A. Standard µP | (0, 10) | [10, 100) | [100, 1000) | [1000, ∞) |
> | B. Depth-µP | (0, 10) | [10, 100) | [100, 1000) | [1000, ∞) |
> | C. CompleteP | (0, 10) | [10, 100) | [100, 1000) | [1000, ∞) |

## Slide 5 — Evidence from A2

![Slide 5 — Evidence from A2](../images/06-optimization-hyperparameter-invariants-quiz/slide-5.jpg)

We'll show some data from our playtest first..

**In the assignment (4.1)** – depth muP worked "better" and completeP overcorrected.

**Figure** (two panels, both with a logarithmic y-axis "Residual RMS" and x-axis "Depth" at 2, 100 and 1000). Three series in both:
µP (blue), Depth-µP (grey), CompleteP (orange). All three start from the same point at depth 2.

- "Initialization", y from about 0.9 to 40. µP rises from about 1.34 at depth 2 to about 9 at depth 100 and about 33 at depth 1000.
  Depth-µP stays flat at about 1.34. CompleteP falls slightly to about 1.0 at depths 100 and 1000.
- "After five updates", y from about 4 to 20,000. All start at about 7.5. µP rises to about 1,800 at depth 100 and about 15,000 at
  depth 1000. Depth-µP rises slightly, to about 8 and about 10. CompleteP falls to about 5 at both depths.

## Slide 6 — Answer

![Slide 6 — Answer](../images/06-optimization-hyperparameter-invariants-quiz/slide-6.jpg)

**Correct options: 2, 2, 1**

*Ratios* **similar for standard and dept muP but not for completeP. Why?**

Top right, the option table of slide 4, repeated.

**Figure** (two bar charts with logarithmic y-axes; x-axis the three prescriptions A. Standard µP, B. Depth-µP, C. CompleteP).

- Left, "Q1(a) ρ at init, seed 42 (key: A 2, B 2, C 1)", y "ρ (shared / independent final residual RMS)" from about 0.5 to 3,000, with
  dashed lines at 10, 100 and 1000 (the bin edges). Bars, labelled: A 32.2, B 28.6, C 1.6. Black dots "seeds 43, 44": for A at about
  43 and about 29; for B at about 38 and about 27; for C both at about 1.6.
- Right, "RMS values behind the ratio (seed 42)", y "final residual RMS at init" from about 0.5 to 2,000. Two bars per prescription,
  blue "1,000 independent blocks" and orange "one block × 1,000": A about 33 and about 1,060; B about 1.3 and about 38; C about 1.0
  and about 1.6. (Slide 7 prints these values.)

## Slide 7 — Rationale

Standard, Depth, CompleteP all just shift the residual contribution

The *ratio* at init should thus be constant on the residual sums.

| Prescription | $c_L$ | RMS, independent | RMS, shared | ρ | Branch sum, independent → shared | Branch-sum ratio |
| --- | --- | --- | --- | --- | --- | --- |
| A. Standard µP | 1 | 33 | 1,062 | 32.2 | 33 → 1,062 | ≈32× |
| B. Depth-µP | $r^{-1/2}$ ≈ .045 | 1.34 | 38.4 | 28.6 | 0.89 → 38.4 | ≈43× |
| C. CompleteP | $r^{-1}$ = .002 | 1.00 | 1.56 | 1.56 | 0.036 → 1.20 | ≈34× |

But! Notice how RMS is not just about the residuals sums. Embeddings are different
(think about the extreme of zeroing out the residual contribution)

## Slide 8 — Question 1b

Pasted from the quiz paper (Q1):

> **(b) Loss after five updates (8 points).** For each prescription, take the shared-block model's lowest validation loss after five
> updates over base LRs {.003, .01, .03}. Which prescription attains the lowest of these three losses?
>
> 1. A. Standard µP · 2. B. Depth-µP · 3. C. CompleteP · 4. All three within .005

**Five-step stability version**

## Slide 9 — From A2

![Slide 9 — From A2](../images/06-optimization-hyperparameter-invariants-quiz/slide-9.jpg)

**Data from A2:** Depth muP is the best for large depth

**Figure, top** (three panels, "Validation loss" against "Base LR" on a logarithmic axis; µP blue, Depth-µP grey, CompleteP orange; dots
are measurements, curves are fits, stars their minima). Printed caption: "Original five-update loss sweeps. Dots are measured losses;
stars are minima of local quadratics in log LR. All three prescriptions share the depth-two reference."

- "Depth 2": one blue curve, the shared reference. Points at about 0.003 (loss about 8.0), 0.01 (about 6.97) and 0.03 (about 7.0);
  star at about 0.017, loss about 6.87.
- "Depth 100": base LRs from about 0.003 to 0.1. CompleteP has points at about 0.003, 0.01 and 0.03 (about 7.85, 6.95, 7.13), Depth-µP
  at 0.003 to 0.1 (about 7.78, 6.97, 6.86, 8.68), µP at 0.01 to 0.1 (about 7.25, 7.1, 10.3). The stars all lie between about 0.01 and
  0.02, the grey one lowest.
- "Depth 1,000": similar. µP reaches about 9.5 and Depth-µP about 8.7 at base LR 0.1; the minima are near 6.8 to 6.9.

**Figure, bottom** (two panels against Depth 2, 100, 1000; same colours; all three start from the same point at depth 2):

- "Fitted optimal base LR": from about 0.0167 at depth 2, µP rises to about 0.0182 and 0.0186; Depth-µP rises to about 0.0187 at depth
  100 and falls back to about 0.0174 at 1000; CompleteP falls to about 0.0139 and 0.0130.
- "Fitted validation loss": from about 6.87 at depth 2, µP is about 6.82 at depth 100 and 6.90 at 1000; Depth-µP is lowest, about 6.71
  and 6.78; CompleteP is highest, about 6.90 and 6.91.

## Slide 10 — Q1b

![Slide 10 — Q1b](../images/06-optimization-hyperparameter-invariants-quiz/slide-10.jpg)

Top right, the text of part (b) and its four options, as on slide 8.

**Best:** CompleteP. How could we have known?

**Rationale:** complete P targets full alignment. This is exactly the 'block copying' case.

**Figure, left**, "Q1(b) seed 42 (key: option 3, CompleteP)": y "val loss after 5 updates" from 7.0 to 8.2, x "base LR" at .003, .01 and
.03. Six series, solid lines with dots for the shared-block model and dashed lines for the 1,000 independent blocks. **The colours
differ from slides 5 and 9**: here A. Standard µP is blue, B. Depth-µP orange and C. CompleteP green.

- A shared (blue solid): about 7.96, 7.21, 7.10. A independent (blue dashed): about 7.86, 7.20, 7.19.
- B shared (orange solid): about 8.14, 7.19, 7.20. B independent (orange dashed): about 7.90, 7.03, 7.02.
- C shared (green solid): about 8.01, 7.09, 7.13. C independent (green dashed): about 7.96, 7.07, 7.23.

So the lowest shared-block losses are about 7.09 for C (at .01), 7.10 for A (at .03) and 7.19 for B (at .01). The lowest line of all
is Depth-µP with independent blocks.

**Figure, right**, "Paired difference from standard µP, seeds 42-49": box plots of "best shared-block loss − standard µP (same seed)",
eight seeds each, with a dashed line at 0.

- "B. Depth-µP − A": median about +0.025, box from about −0.02 to +0.05, whiskers from about −0.107 to +0.085. Six of the eight points
  are at or above zero.
- "C. CompleteP − A": median about −0.069, box from about −0.103 to −0.033, whiskers from about −0.169 to −0.007. All eight points are
  below zero.

## Slide 11 — Q2a

Pasted from the quiz paper (Q2):

> **This question changes.** The LR schedule is **cosine decay to zero** instead of linear decay (same 1% warmup), at **1.2288B
> tokens**, on the same 3 × 3 LR–WD grid. With cosine decay, the grid's best cell is peak LR .003, WD .2 ($\eta\lambda = 6 \times 10^{-4}$),
> with loss 2.8354. Configurations A–F are six other cells of this grid:
>
> | Configuration | Peak LR $\eta$ | WD $\lambda$ | $\eta\lambda$ ($\times 10^{-4}$) |
> | --- | --- | --- | --- |
> | A | .006 | .1 | 6 |
> | B | .0015 | .4 | 6 |
> | C | .006 | .4 | 24 |
> | D | .0015 | .1 | 1.5 |
> | E | .006 | .2 | 12 |
> | F | .003 | .4 | 12 |
>
> Let $L_A, \ldots, L_F$ denote the losses of configurations A–F.
>
> **(a) Which loss ranking do you predict? (10 points)** Choose the option closest to the measured ranking (fewest pairs in the wrong order).
>
> 1. $L_A \lt L_B \lt L_F \lt L_E \lt L_D \lt L_C$
> 2. $L_D \lt L_B \lt L_F \lt L_E \lt L_A \lt L_C$
> 3. $L_F \lt L_E \lt L_A \lt L_B \lt L_C \lt L_D$
> 4. $L_C \lt L_E \lt L_F \lt L_A \lt L_B \lt L_D$

## Slide 12 — A2 information

![Slide 12 — A2 information](../images/06-optimization-hyperparameter-invariants-quiz/slide-12.jpg)

**Recall your joint WD/LR plots**

Rough rule of thumb – deviation from optimal is 'best' if you keep the WD*LR sum

**Figure, left** (two contour plots, "WD" against "Peak LR", both on logarithmic axes from .0015 to .006 and .1 to .4). Grey dots mark the
3 × 3 grid of runs, (.0015, .003, .006) × (.1, .2, .4). Blue contours of loss, one labelled "0.005"; an orange star at the fitted
optimum; a black dashed line along which LR × WD is constant, through the star.

- "0.6144B tokens": the star is at about LR .0021, WD .33. The innermost contour is a small ellipse around it, tilted down to the right.
- "1.2288B tokens": the star is at about LR .003, WD .165, near the grid's centre. The contours are ellipses tilted along the dashed
  line, so loss rises slowly along it and quickly across it.

**Figure, right**: the left (heatmap) panel of the figure shown whole on slide 13. The bar chart beside it lies off the page.

## Slide 13 — Q2 Answer

![Slide 13 — Q2 Answer](../images/06-optimization-hyperparameter-invariants-quiz/slide-13.jpg)

Top right, the text of part (a) and its four options, as on slide 11.

**Read straight off of the assignment – A B F E D C is the closest order.**

**Figure, left**, heatmap "Q2(a) excess over (.003, .2), cosine, 1.2288B": "weight decay" .1, .2, .4 (rows, bottom to top) against "peak
LR" 0.0015, 0.003, 0.006; colour bar "excess loss" from 0 to about 0.032. Cells as printed:

| WD \ peak LR | 0.0015 | 0.003 | 0.006 |
| --- | --- | --- | --- |
| 0.4 | B +0.0006 | F +0.0076 | C +0.0320 |
| 0.2 | +0.0091 | ref +0.0000 | E +0.0091 |
| 0.1 | D +0.0204 | +0.0041 | A +0.0016 |

**Figure, right**, bar chart "Measured B<A<F<E<D<C (key: option 1, Kendall dist. 1)", y "excess loss" from 0 to 0.030. Bars in order, each
labelled with its $\eta\lambda$: B (ηλ=0.0006) about 0.0006, A (ηλ=0.0006) about 0.0016, F (ηλ=0.0012) about 0.0076, E (ηλ=0.0012) about
0.0091, D (ηλ=0.00015) about 0.0204, C (ηλ=0.0024) about 0.032.

## Slide 14 — Q2b

Pasted from the quiz paper (Q2):

> **(b) (10 points)** Which interval contains configuration C's excess loss, $L_C - 2.8354$?
>
> 1. [0, .005) · 2. [.005, .015) · 3. [.015, .025) · 4. [.025, ∞)

**This is the numerical prediction followup**

## Slide 15 — Q2b assignment info

![Slide 15 — Q2b assignment info](../images/06-optimization-hyperparameter-invariants-quiz/slide-15.jpg)

**Roughly, quadratic penalty to being "off" on the product,** with 0.007*log product ^2

**Figure, left**: "LR × WD" (logarithmic, about 3 × 10⁻⁴ to 1.5 × 10⁻³) against "Tokens (billions)" (logarithmic: 0.15, 0.31, 0.61,
1.23, 2.46). Orange dots, "Fitted source products": about 1.4 × 10⁻³ at 0.15, 9 × 10⁻⁴ at 0.31, 7.3 × 10⁻⁴ at 0.61 and 4.7 × 10⁻⁴ at
1.23. A blue line, "Four-budget fit", runs from about 1.3 × 10⁻³ to 4.7 × 10⁻⁴ and continues dotted to an open blue diamond at 2.46,
about 3.2 × 10⁻⁴.

**Figure, right** (only the left panel of this image is on the page): "A2 supplied grids (linear decay): excess ≈ k · (log2 product
error)²". y "loss − fitted minimum" from 0 to 0.10; x "log2(LR×WD / fitted optimal product)" from −3 to 3. Four colours, one per token
budget, each with a fitted parabola. The legend, titled "curve: ratio LR/WD at its optimum", reads:

- 0.1536B: k = 0.0238 (blue; the steepest parabola)
- 0.3072B: k = 0.0084 (orange)
- 0.6144B: k = 0.0092 (green)
- 1.229B: k = 0.0074 (red)

The dots are the grid runs. Most lie near their parabola, but several sit well above it at the same product, up to about 0.07 for blue
near −0.4.

## Slide 16 — Answer / rationale:

![Slide 16 — Answer / rationale:](../images/06-optimization-hyperparameter-invariants-quiz/slide-16.jpg)

Top right, the text of part (b) and its four options, as on slide 14.

**This "rule of thumb" give us ~ 0.03, which resolves to option 4 (>=0.25)**

*Printed slip: the boundary of option 4 is .025, not 0.25. The text layer reads ">=0.25"; on the page the first character shows as a placeholder glyph.*

**Figure** (the right panel of the image whose left panel is on slide 15; a fragment of the left panel's title, ")²", shows at the page's
left edge): "Applied to Q2: cosine 1.2288B grid (points = measured)". y "excess over reference" from 0 to about 0.045; x "LR×WD relative
to the reference (.003 × .2)" at ¼×, ½×, 1×, 2×, 4× (logarithmic). A blue parabola, "rule: 0.0074 · (log2 product / ref)²", reaching
about 0.03 at ¼× and 4×. Black points, labelled: ref, B and A at 1× (0, about 0.0006, about 0.0016); F about 0.0076 and E about 0.0091
at 2×; D about 0.0204 at ¼×, well below the rule; C about 0.032 at 4×, just above the rule. Two black tick marks beside C, "C, seeds
43/44", at about 0.0305 and 0.034. Dashed horizontal lines at 0.005, 0.015 and 0.030.

*Observation, not printed: the top dashed line is at 0.030, while the edge of option 4 is .025. All three seeds of C are above both.*

## Slide 17 — Q3

![Slide 17 — Q3](../images/06-optimization-hyperparameter-invariants-quiz/slide-17.jpg)

Pasted from the quiz paper (Q3):

> **From the assignment (reference only).** Recall our study of Hyperball. We ran scaling ladders, with Hyperball for every linear-layer
> weight matrix (including the readout), and Adam on embeddings and normalization gains at peak LR .1041 η, where η is the Hyperball
> peak LR; for this problem, we disabled weight decay. For reference, we provide the fitted optima of three supplied budgets and of the
> 1.2288B target on log–log axes.
>
> **This question changes.** The token budget is **2.4576B tokens** (the dotted line), with peak LRs {.006, .01, .015}.
>
> **Which interval contains the fitted optimum at 2.4576B tokens? (20 points)**
>
> 1. [.0075, ∞) · 2. [.0055, .0075) · 3. [.004, .0055) · 4. (0, .004)

**Figure** (inside the question box): "Fitted optimal peak LR" (logarithmic, .004 to .016) against "Training tokens (billions)" at
0.1536, 0.3072, 0.6144, 1.2288 and 2.4576. Four blue dots, "Fitted optima": about .0138, .0130, .0121 and .0102 for the first four
budgets. A dotted vertical line at 2.4576, labelled "Predict here".

## Slide 18 — A2 data

![Slide 18 — A2 data](../images/06-optimization-hyperparameter-invariants-quiz/slide-18.jpg)

This was a slightly scaled up version of the assignment sweep.

**Main takeaway** – you can (roughly) extend the line on hyperball

**Figure, left**: "Optimal peak LR" (logarithmic) against "Tokens (billions)" (logarithmic, ticks .154, 1.23 and 9.83), six budgets from
.154 to about 4.9. Two series:

- Hyperball (blue): about .0137, .0123, .0120, .0104, .0088, .0078, falling steadily. A dotted straight fit continues to 9.83, ending near
  .0071; a blue star at 9.83 sits lower, at about .0061.
- AdamW (grey): about .0024, .0031, .0034, .0036, .0029, .0024, rising and then falling.

**Figure, right**, "Hyperball: 9.8304B": "Validation loss" against "Peak LR" (.003, .006, .015). Grey dots, "Measurements": about 2.6829
at .003, about 2.6733 at about .0105 and about 2.6894 at .015. A grey curve falls from .003 to a grey star at .006, about 2.6649. A blue
diamond, "Predicted LR", at about .0068 and 2.6656.

## Slide 19 — Q3 answer

![Slide 19 — Q3 answer](../images/06-optimization-hyperparameter-invariants-quiz/slide-19.jpg)

Top right, the question and its four options, as on slide 17.

Just follow the trendline to get the answer (~0.008)

**Figure, left**, "Q3 Hyperball optimum vs budget (key: option 1, ≥ .0075)": "fitted optimal peak LR" (logarithmic) against "training
tokens (B)" at .15, .31, .61, 1.23 and 2.46. Blue dots "supplied P1(d) + 1.2288B target", the four points of slide 17. An orange dotted
line, "LS fit (slope -0.14) → 0.0096". A green square, "measured 2.4576B: 0.00877", and black marks "seeds 43/44: 0.00889, 0.00881", all
at about .0088. Dashed horizontal lines at the option edges .0075, .0055 and .004. The measured point is below the fitted line and above
the top edge.

**Figure, right**, "2.4576B sweep": "final val loss" (2.7575 to 2.7775) against "peak LR" (logarithmic).

- "Hyperball, WD 0" (blue dots): about 2.7658 at .006, 2.7591 at .01 and 2.7735 at .015, with a fitted parabola whose minimum is about
  2.758 at about .0088.
- "AdamW (supplied P1b), WD .1" (orange squares joined by lines): about 2.7760 at .0015, 2.7682 at .003 and 2.7775 at .006.

## Slide 20 — Q4

Pasted from the quiz paper (Q4):

> **From the assignment (reference only).** Recall that we ran experiments varying momentum at 614.4M tokens. We build upon that set of
> experiments, keeping $\beta_2 = 0.95$ fixed, and varying only $\beta_1$.
>
> **This question changes.** We only consider two different batch size / learning rate / weight decay combinations, and $\beta_1$ takes
> three values: **A:** $\beta_1 = 0$, **B:** $\beta_1 = .9$, **C:** $\beta_1 = .98$.
>
> | Batch size B | Peak LR | WD | Loss at $\beta_1 = .9$ |
> | --- | --- | --- | --- |
> | 8 | .00075 | .1 | 2.936603 |
> | 256 | .0015 | 1.944 | 2.968249 |
>
> At each batch size, let $L_A, L_B, L_C$ be the losses with $\beta_1 = 0, .9, .98$.
>
> **(a) Rankings (5 points per batch size).** Option 1: $L_C \lt L_B \lt L_A$ · Option 2: $L_A \lt L_B \lt L_C$ ·
> Option 3: $L_A \lt L_C \lt L_B$ · Option 4: $L_B \lt L_C \lt L_A$. Choose one option for B = 8 and one for B = 256.

## Slide 21 — A2 data

![Slide 21 — A2 data](../images/06-optimization-hyperparameter-invariants-quiz/slide-21.jpg)

**Very characteristic momentum shape – flat in batch 8, sharp in batch 256**

**Figure**: "Validation loss" (about 2.92 to 3.24) against $\beta_1$ (ticks 0, .5, .8, .99), two series: Batch 8 (grey) and Batch 256 (blue),
at the seven values of the table below. The grey curve is nearly flat, falling gently from about 2.97 to about 2.93. The blue curve
falls from about 3.23 at 0 to its lowest, about 2.97, at 0.9, then rises steeply to about 3.13 at 0.99. Printed caption: "Both complete
momentum curves share an axis. LR and WD stay fixed within each batch, and β2 = .95."

| $\beta_1$ | Batch 8 loss | Batch 256 loss |
| --- | --- | --- |
| 0 | 2.972512 | 3.232685 |
| 0.5 | 2.945586 | 3.092095 |
| 0.8 | 2.941873 | 2.992511 |
| 0.9 | 2.937171 | 2.970108 |
| 0.95 | 2.934768 | 2.975301 |
| 0.98 | 2.931576 | 3.023549 |
| 0.99 | 2.936018 | 3.125746 |

## Slide 22 — Q4 answer

![Slide 22 — Q4 answer](../images/06-optimization-hyperparameter-invariants-quiz/slide-22.jpg)

Top right, part (a) and its four options, as on slide 20.

**Rankings: option 1 (CBA) and option 4 (BCA)**

This is basically 'read off of' the momentum chart.

The only / main trickiness is B/C on Batch=8, but knowing the "default" momentum would help.

**Figure**: two bar charts of "final val loss" with bars A: β1=0, B: β1=.9, C: β1=.98, values printed above the bars.

- "Q4(a) B = 8 (key: option 1)", y from 2.88 to 2.99: A 2.9642, B 2.9366, C 2.9257.
- "Q4(a) B = 256 (key: option 4)", y from 2.92 to 3.24: A 3.2186, B 2.9682, C 3.0182.

## Slide 23 — Part b

Pasted from the quiz paper (Q4):

> **(b) Cost of removing momentum (5 points per batch size).** Which interval contains $L_A - L_B$?
>
> | B | Option 1 | Option 2 | Option 3 | Option 4 |
> | --- | --- | --- | --- | --- |
> | 8 | (−∞, .01) | [.01, .06) | [.06, .15) | [.15, ∞) |
> | 256 | (−∞, .01) | [.01, .06) | [.06, .15) | [.15, ∞) |

## Slide 24 — Part b answer

![Slide 24 — Part b answer](../images/06-optimization-hyperparameter-invariants-quiz/slide-24.jpg)

Top right, part (b) and its options, as on slide 23.

**Should know that the cost is low ish for 8, high for 256. Options 2 and 4**

**Figure, left**: the momentum chart of slide 21 (its caption and table are below the page).

**Figure, right**, "Q4(b) cost of β1 = 0 (key: B=8 option 2, B=256 option 4)": "L_A − L_B" on a logarithmic axis, with dashed lines at
.01, .06 and .15. Bars: B = 8, 0.0276; B = 256, 0.2503. Black marks "seeds 43/44": for B = 8 at about 0.033 and about 0.020; for
B = 256 both at about 0.25.

## Slide 25 — Q5

Pasted from the quiz paper (Q5):

> **This question changes.** A third prescription, **almost-µP**: µP's embedding initialization ($G/n_0$) and hidden-matrix LR ($\eta/m$),
> but the course baseline's readout initialization ($G/\sqrt{n}$) and readout multiplier (1). It is trained at width 1024 ($m = 2$) with
> peak LRs {.00075, .0015, .003, .006, .012}.
>
> **(a) (10 points)** Let $\eta^\star(1024)$ be almost-µP's fitted optimum at width 1024 and $\eta^\star(512) = .002378$. Which interval
> contains $\eta^\star(1024)/\eta^\star(512)$?
>
> 1. (0, .5) · 2. [.5, .8) · 3. [.8, 1.25) · 4. [1.25, ∞)

## Slide 26 — Evidence from assignment

![Slide 26 — Evidence from assignment](../images/06-optimization-hyperparameter-invariants-quiz/slide-26.png)

Linear LR decay on baseline, flat on muP.

**Figure**: "Optimal peak base LR" (logarithmic, lowest tick $10^{-3}$) against "Width" (128, 256, 512, 1024). Two series, each with a fitted
line through widths 128–512 that continues dotted to an open diamond at 1024, and a star at 1024:

- Baseline (grey): about .0087 at 128, .0041 at 256 and .0023 at 512, falling steeply. Diamond at about .00114, star at about .0010.
- µP (blue): about .0021, .0020 and .0023, nearly flat. Diamond at about .0023, star at about .0026.

(The diamonds and the grey star match the "Power law" and "Grid best" learning rates in slide 28's table: .001141 and .001000 for the
baseline, .002286 for µP. The blue star is lower than that table's µP grid best, .003.)

## Slide 27 — Answer/rationale

![Slide 27 — Answer/rationale](../images/06-optimization-hyperparameter-invariants-quiz/slide-27.jpg)

Top right, part (a) and its options, as on slide 25.

**Almost MuP falls in the middle, a bit closer to muP than baseline.**

The readout has a smaller contribution

**Figure, left**, "Q5(a) LR sweeps, seed 42 (x = fitted optimum)": "final val loss (153.6M tokens)" against "peak base LR" (logarithmic).
Four series, each with its fitted optimum marked by an × in its colour:

- "width 512 (supplied, all prescriptions)" (black): about 3.244 at .0015, 3.229 at .003, 3.305 at .006; × at about .0023, 3.224.
- "Course baseline, width 1024" (blue): about 3.325 at .0003, 3.141 at .00075, 3.141 at .0015, 3.252 at .003, 3.349 at .006, 3.358 at
  .012; × at about .00105, 3.126.
- "µP, width 1024" (orange): about 3.238, 3.124, 3.108, 3.257, 3.313 at .00075 to .012; × at about .0023, 3.095.
- "Almost-µP, width 1024" (green): about 3.228, 3.112, 3.117, 3.238, 3.364 at .00075 to .012; × at about .0021, 3.100.

**Figure, right**, "Optimum ratio (key: option 3, [.8, 1.25))": "η*(1024) / η*(512) = η*(1024) / .002378" on a logarithmic axis from .3
to about 1.6, dashed lines at .5, .8 and 1.25. Bars: Course baseline 0.444, µP 0.955, Almost-µP 0.869. Black marks "almost-µP seeds
43/44" at about 0.88 and 0.85.

## Slide 28 — Part b

![Slide 28 — Part b](../images/06-optimization-hyperparameter-invariants-quiz/slide-28.jpg)

Pasted from the quiz paper (Q5):

> **(b) (10 points)** At width 1024, which interval contains almost-µP's transfer penalty for the transferred peak LR .003?
>
> 1. [.15, ∞) · 2. [.06, .15) · 3. [.01, .06) · 4. [0, .01)

**From A2** – we know the transfer penalty is much lower (near 0 in A2).

Our measured data is a bit higher due to suboptimality of our fits, but similar [0.01,0.06)

**Figure, left** (assignment data): two panels of "Validation loss" against "Peak base LR" (.0003 to .006). Printed caption: "Circles are
measurements, stars are local fitted minima, and open squares mark direct transfer of peak base LR .003."

- "Width 512", "Shared reference" (blue): about 3.65 at .0003, 3.30 at about .001, 3.24 at .0015 and 3.32 at .006; star at about .0023,
  3.22; open square at .003, about 3.22.
- "Width 1024", Baseline (grey) and µP (blue). Baseline: about 3.32 at .0003 and about 3.12 near .001, star at about .00114; open square
  at .003, about 3.24; about 3.34 at .006. µP: about 3.55 at .0003, 3.18 at about .001, 3.13 at .0015, star at about .0023, 3.10; open
  square at .003, about 3.10; about 3.27 at .006.

Its table:

| Recipe | Choice | LR | Measured loss | Grid gap |
| --- | --- | --- | --- | --- |
| Baseline | Power law | 0.001141 | 3.117064 | +0.002288 |
| Baseline | Direct LR | 0.003000 | 3.240047 | +0.125271 |
| Baseline | Grid best | 0.001000 | 3.114776 | +0.000000 |
| µP | Power law | 0.002286 | 3.102650 | -0.000029 |
| µP | Direct LR | 0.003000 | 3.102679 | +0.000000 |
| µP | Grid best | 0.003000 | 3.102679 | +0.000000 |

**Figure, centre**, "Q5(b) width 1024 (dotted = 3-point fit, x = vertex)": the three width-1024 sweeps of slide 27 (course baseline blue,
µP orange, almost-µP green), each with a dotted three-point quadratic around its best point and × at its vertex, and a vertical dashed
line at .003.

**Figure, right**, "Transfer penalty (key: option 3, [.01, .06))": "loss at .003 − fitted min" on a logarithmic axis, dashed lines at .01,
.06 and .15. Bars: Course baseline 0.1269, µP 0.0135, Almost-µP 0.0175. Black marks "almost-µP seeds 43/44" at about 0.020 and 0.012.

## Slide 29 — Q6

Pasted from the quiz paper (Q6):

> **From the assignment (reference only).**
>
> - **Hyperball**: Recall that in Hyperball, every linear-layer weight matrix, including the readout, takes an Adam-direction step and is
>   projected back to its initial Frobenius norm; embeddings and normalization gains use Adam at peak LR .1041 η; for this problem, we
>   disabled weight decay.
> - **Course-baseline width sweep**: From our assignment, we did width sweeps at 153.6M tokens with n/64 heads and feedforward width 3.5n;
>   the default initialization (embedding G/n, readout G/√n, hidden-matrix variance 1/k for fan-in k); readout multiplier 1. In this
>   problem we consider scaling in **the course baseline parametrization**, not µP. At n = 512 this is the default d8 model.
>
> **This question changes.** The assignment's width sweep is trained with **Hyperball** instead of AdamW, at widths
> $n \in \lbrace 128, 256, 512, 1024 \rbrace$ and peak LRs $\eta \in \lbrace .006, .01, .015, .022, .03, .045 \rbrace$.
>
> **(a) (10 points)** Fit $\eta^\star(n) = c n^p$ to the fitted optima at widths 128, 256, 512 and 1024. Which interval contains $p$?
>
> 1. (−∞, −.75) · 2. [−.75, −.25) · 3. [−.25, .25) · 4. [.25, ∞)

## Slide 30 — Q6 Assignment data

![Slide 30 — Q6 Assignment data](../images/06-optimization-hyperparameter-invariants-quiz/slide-30.jpg)

**Baseline scaling is roughly 1/n**

MuP is generally stable, and we know alignment is around 0.75

**Figure, left** (two panels against Width 128, 256, 512). Printed caption: "Solid curves show fitted minima; dashed curves show measured
losses at the directly transferred LR."

- "Fitted optimal base LR" (logarithmic): Baseline (grey) about .0087, .0041, .0023; µP (blue) about .0021, .0020, .0023.
- "Validation loss": four series, Baseline fitted (grey solid), Baseline LR .003 (grey dashed, open squares), µP fitted (blue solid), µP
  LR .003 (blue dashed, open squares), all falling from about 3.6–3.7 at width 128 to about 3.22 at 512. Values are in the table.

| Width | Recipe | Fitted LR | Fitted loss | Loss at .003 |
| --- | --- | --- | --- | --- |
| 128 | Baseline | 0.008736 | 3.616812 | 3.682442 |
| 128 | µP | 0.002144 | 3.633573 | 3.637125 |
| 256 | Baseline | 0.004127 | 3.382973 | 3.393821 |
| 256 | µP | 0.001997 | 3.396404 | 3.417492 |
| 512 | Shared | 0.002289 | 3.215923 | 3.223966 |

**Figure, right**: eight small panels of $\alpha_{\text{upd}}$ (about 0.6 to 0.97) against "Update" 1 to 5, one per matrix: Query, Key,
Value, Attention output (top row); Feedforward gate, Feedforward up, Feedforward down, Readout (bottom row). Legend: Kaiming, block 1
(grey solid); Kaiming, block 2 (grey dashed); µP, block 1 (blue solid); µP, block 2 (blue dashed). Printed caption: "Width 640, at the
best sampled LR for each prescription. Hidden-matrix solid and dashed lines identify blocks one and two. The final readout has one curve
per prescription. Alignment uses each actual matrix update, its pre-update input, and its own fan-in; the down-projection fan-in is 3.5n."

- In block 1 (solid lines) the hidden matrices stay near where they start, about 0.62–0.69, except the attention output, which rises from
  about 0.79 to about 0.85.
- In block 2 (dashed lines) every hidden matrix rises over the five updates: query and key to about 0.73, value to about 0.79, the
  feedforward down-projection to about 0.80–0.82, the gate and up-projections to about 0.85–0.87, and the attention output to about 0.96.
- The readout rises from about 0.62 to about 0.92–0.93.
- Kaiming and µP curves nearly coincide in every panel.

## Slide 31 — Q6 answer and rationale

![Slide 31 — Q6 answer and rationale](../images/06-optimization-hyperparameter-invariants-quiz/slide-31.jpg)

Top right, part (a) and its options, as on slide 29.

**Hyperball takes a step of size ~** $\frac{\eta \Vert W \Vert_F}{\Vert U \Vert_F} \ast \Vert U \Vert_F = O\left(\frac{1}{\sqrt{m}}\right)$.
**Base adamW needed** $\frac{1}{m}$ **scaling in LR, so we expect** $\frac{1}{\sqrt{m}}$

**Figure, left**, "Q6(a) Hyperball, course-baseline widths, seed 42": "final val loss (153.6M tokens)" against "Hyperball peak LR" (.006,
.01, .015, .022, .03, .045; logarithmic). Four widths, each with its fitted optimum marked by an ×:

- width 128 (blue): about 3.753, 3.648, 3.606, 3.598, 3.594, 3.647; × at about .027.
- width 256 (orange): about 3.463, 3.389, 3.365, 3.359, 3.373, 3.412; × at about .020.
- width 512 (green): about 3.259, 3.208, 3.204, 3.217, 3.250, 3.277; × at about .0135.
- width 1024 (red): about 3.126, 3.120, 3.149, 3.212, 3.202, 3.222; × at about .0083.

**Figure, right**, "η*(n) ∝ n^p (key: option 2, p in [−.75, −.25))": "fitted optimal LR" (logarithmic) against width 128 to 1024. Series:

- Hyperball seed 42: p = −0.561 (solid blue, circles): about .027, .020, .013, .0083.
- Hyperball seed 43: p = −0.380 (dotted, squares) and seed 44: p = −0.374 (dotted, triangles): about .018–.020 at 128 and 256, then .013
  and about .0085–.009.
- AdamW baseline (Q5): p = −0.96 (orange): about .0078, .0043, .0024, .00107.
- Three grey reference lines through the width-512 point: n^0 (solid, flat), n^-0.5 (dashed) and n^-1 (dotted).

## Slide 32 — Part b

![Slide 32 — Part b](../images/06-optimization-hyperparameter-invariants-quiz/slide-32.jpg)

Pasted from the quiz paper (Q6):

> **(b) (10 points)** At width 1024, which interval contains the transfer penalty of width 512's best sampled LR?
>
> 1. [0, .005) · 2. [.005, .02) · 3. [.02, .08) · 4. [.08, ∞)

Should expect slightly larger penalty, between adam and mup,

**so we expect the mid interval [0.02, 0.08)**

**Figure, left**, "Q6(b) width 1024, seed 42: penalty 0.033": the width-1024 sweep of slide 31 ("final val loss, width 1024", about 3.126,
3.120, 3.149, 3.212, 3.202, 3.222), a dotted "3-point fit" around .006–.015 with its vertex × at about .0083, 3.117, and a vertical dashed
line, "width 512 best sampled LR (.015)", where the loss is about 3.149.

**Figure, right**, "Transfer penalty at 1024 (key: option 3, [.02, .08))": "loss at transferred LR − fitted min" on a logarithmic axis, with
dashed lines at .005, .02 and .08. Bars: Hyperball s42 0.033, s43 0.041, s44 0.050 (blue), and "AdamW baseline (Q5, LR .003)" 0.127
(orange).

## Slide 33 — Q7

Pasted from the quiz paper (Q7):

> **This question changes.** Batch size **B = 512**, so training takes eight times fewer updates, with peak LR and WD set by one of five
> rules:
>
> | Recipe | Rule | Peak LR $\eta$ | WD $\lambda$ | $\eta\lambda$ ($\times 10^{-4}$) |
> | --- | --- | --- | --- | --- |
> | A | Keep both | .003 | .2 | 6 |
> | B | LR × √8 | .00849 | .2 | 17 |
> | C | LR ×8 | .024 | .2 | 48 |
> | D | WD ×8 | .003 | 1.6 | 48 |
> | E | LR × √8 and WD × √8 | .00849 | .566 | 48 |
>
> Let $L_A, \ldots, L_E$ denote the losses of recipes A–E.
>
> **(a) (10 points)** Which recipe gives the lowest loss? · A · B · C · D · E

## Slide 34 — Assignment data

![Slide 34 — Assignment data](../images/06-optimization-hyperparameter-invariants-quiz/slide-34.jpg)

Weight decay scaling is predictable for large batch, LR scaling tapers off

**Figure, left**: "Optimal peak LR" (logarithmic, $10^{-3}$ to $10^{-2}$) against "Batch size" 8 to 256 (logarithmic). Grey dots, "Fitted
source optima": about .0010 at 8, .0019 at 16, .0031 at 32, .0034 at 64. A blue "Source power law" through them, continued dotted to open
diamonds, "Predicted optima", at about .0061 (128) and .0092 (256). Orange squares, "Fitted target optima", well below them: about .0039
(128) and .0025 (256). Printed caption: "WD .1. Only batches 8–64 enter the power law. The dotted segment extrapolates to batches 128 and
256; target optima are fitted separately."

| B | Predicted LR | Measured loss | Grid best | Difference |
| --- | --- | --- | --- | --- |
| 128 | 0.006081 | 2.965250 | 2.956287 | +0.008964 |
| 256 | 0.009232 | 3.144123 | 3.013724 | +0.130398 |

**Figure, right**: "Optimal WD" (logarithmic, about 0.05 to 2) against "Batch size" 8 to 256. Grey "Fitted source optima": about 0.058 at 8,
about 0.087 at 16 (a second grey dot just left of 16, at about 0.065, is the legend's marker), about 0.22 at 32 and about 0.48 at 64. The
blue power law continues dotted to diamonds at about 0.94 (128) and 1.94 (256); the orange fitted target optima sit on them, at about
0.88 and 2.0. Printed caption: "Peak LR .0015. Only batches 8–64 enter the power law. The dotted segment extrapolates to batches 128 and
256; target optima are fitted separately."

| B | Predicted WD | Measured loss | Grid best | Difference |
| --- | --- | --- | --- | --- |
| 128 | 0.940724 | 2.939410 | 2.939511 | -0.000101 |
| 256 | 1.943967 | 2.970108 | 2.972917 | -0.002810 |

## Slide 35 — Answer and rationale

![Slide 35 — Answer and rationale](../images/06-optimization-hyperparameter-invariants-quiz/slide-35.jpg)

Top right, part (a) and its options, as on slide 33.

**WD scaling turns out to be the "right" thing to do.**

**Figure**, "Q7(a) recipes A–E (key: D lowest in every seed)": "final val loss, B = 512, 614.4M tokens" (2.9 to 3.5) for the five recipes,
each labelled with its LR, WD and "ηλ×1e4". Three dots per recipe, seed 42 (blue), 43 (orange), 44 (green); a dashed line "B=64
reference (.003, .2)" at about 2.918.

| Recipe | seed 42 | seed 43 | seed 44 |
| --- | --- | --- | --- |
| A (LR 0.003, WD 0.2, 6) | about 3.288 | about 3.155 | about 3.245 |
| B (LR 0.00849, WD 0.2, 17) | about 3.497 | about 3.390 | about 3.407 |
| C (LR 0.024, WD 0.2, 48) | about 3.432 | about 3.347 | about 3.359 |
| D (LR 0.003, WD 1.6, 48) | about 3.182 | about 3.084 | about 3.161 |
| E (LR 0.00849, WD 0.566, 48) | about 3.250 | about 3.267 | about 3.267 |

## Slide 36 — Part b answer

![Slide 36 — Part b answer](../images/06-optimization-hyperparameter-invariants-quiz/slide-36.jpg)

Pasted from the quiz paper (Q7):

> **(b) (10 points)** Which interval contains $L_A - \min(L_A, \ldots, L_E)$, the cost of keeping the batch-64 pair?
>
> 1. [0, .02) · 2. [.02, .05) · 3. [.05, .15) · 4. [.15, ∞)

We are 2^3 less on the LR*WD product.

**We know this should be a decent bit worse, but how much worse?**

- One way – 0.15 is much worse! As bad as just naively scaling batch linearly. (0.13)
- We had that each doubling costs ~ 0.01 so `log_2(8)^2 * 0.01 \approx. 0.082`

*As printed, with `\approx` as raw LaTeX. The arithmetic as written gives 9 × 0.01 = 0.09.*

**Figure, left**, "Q7(b) cost of keeping the B=64 pair (key: option 3, [.05, .15))": "L_A − min(L_A..L_E)" from 0 to 0.200, dashed lines
at .02, .05 and .15. Bars: seed 42, 0.106; seed 43, 0.072; seed 44, 0.084.

**Figure, right**, "Loss vs LR×WD at B = 512, seed 42": "final val loss, B = 512, seed 42" against "ηλ (per-update decay)" (logarithmic,
about 5 × 10⁻⁴ to 10⁻²).

- "recipes A–E" (blue, labelled): A about 3.288 at 6 × 10⁻⁴; B about 3.497 at 1.7 × 10⁻³; C about 3.432, E about 3.250 and D about 3.182,
  all at 4.8 × 10⁻³.
- "staff context points (LR, WD)" (orange squares, labelled): (0.003, 0.8) about 3.211 and (0.0015, 1.6) about 3.087, both at
  2.4 × 10⁻³; (0.0015, 3.2) about 3.060 at 4.8 × 10⁻³, the lowest point on the chart; (0.003, 3.2) and (0.006, 1.6) about 3.21 and
  3.20, at about 9.6 × 10⁻³.
- A dashed "B=64 reference" line at about 2.918.
