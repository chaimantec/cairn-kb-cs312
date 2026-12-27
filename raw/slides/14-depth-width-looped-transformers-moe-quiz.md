---
title: "Quiz 5 review — Depth vs. Width, Looped Transformers & MoE Routing Predictions (answer slides)"
lecture: "Quiz 5 (Architecture 2: capacity) review"
catalog_position: 14
slides: 43
source_pdf: https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf
quiz_paper: https://deep-learning-alchemy.github.io/assets/quizzes/capacity_prediction_quiz.pdf (its text, and the site's interactive answer key, are in ../quizzes/14-capacity-quiz.md)
numbering: "the deck prints no slide numbers (its text layer has none, and none is visible on the pages); slide N = PDF page N (1-43)"
provenance: "Transcribed by Claude Sonnet 5.6 from 1400px page renders and the embedded rasters at native resolution. Claude Opus 5.5 checked it on 2026-12-28: every printed value on slides 3, 5 (Option A), 9, 12, 18, 22, 26, 30, 34 and 38 against the measured values of the quiz page's answer key; the eye-read curves of slides 32 and 36 against the means and maxima in slide 31's table (all within 0.003); the parameter counts of slide 39 against the d8 block size; and slides 3, 4, 9, 10, 12, 13, 19, 20, 23, 24, 27, 31, 32, 36, 38-42 against the renders, and the option panels of slides 5, 29 and 33 against the quiz page's full-size figures. Nothing needed correcting; slide 12's cropped footnote was added. Values not printed on a chart are read by eye and approximate. Claude Opus 5.6 had downloaded the deck and started the transcription before a safety classifier stopped it (see BUILD_LOG.md, run 13)."
images: "25 slides are rendered and shown under their headings (3-6, 9, 10, 12, 13, 19, 20, 22, 24, 26, 27, 29, 30, 32-34, 36 and 38-42). Not rendered: the title (1); slides that paste question text or a table from the paper (2, 8, 11, 21, 25, 37), transcribed below; the text-only slides 7, 28, 35 and 43; slides 14-17, which repeat slide 13's chart; slide 18, the chart of slide 19 without the answer's additions; and slides 23 and 31, whose tables are transcribed."
---

# Quiz 5 review — Depth vs. Width, Looped Transformers & MoE Routing Predictions: slide-by-slide

Text and figures of the answer slides for the Stanford CS312 "Deep Learning Alchemy" (Fall 2026) quiz on the second architecture unit,
capacity. The deck's title slide calls it "Quiz 5 - Capacity" (11/10), the quiz paper "Outcome Prediction Quiz: Capacity" and the course
site "Quiz: Architecture 2". The slides call the six questions "Problem 1" to "Problem 6". Cite these as "slide N", which is PDF page N.
Charts are described in prose, since the KB is read as text. Printed typos are kept as printed. Values read by eye from charts are
approximate.

Some pages show only part of a larger figure, the rest lying off the page or cropped away. Each slide block describes what its own page
shows and says which parts never appear on any page.

Companion pages: [wiki page for this review](../../wiki/14-depth-width-looped-transformers-moe-quiz.md) ·
[transcript](../transcripts/14-depth-width-looped-transformers-moe-quiz.md) ·
[quiz paper and answer key](../quizzes/14-capacity-quiz.md)

**Where the data comes from.** Several reasoning slides say their evidence is "From assignment" or "Assignment plots" (slides 4, 13-17)
or "the assignment" (slide 31). The assignment the quiz paper draws on is A5. Slides 23, 24 and 41 reproduce results from published
papers, named on each.

## Contents

| Slides | Section |
| ------ | ------- |
| 1 | Title |
| 2–4 | Question 1: depth against width at a fixed parameter count |
| 5–10 | Question 2: looped models, more passes at inference and growing a loop |
| 11–20 | Question 3: the rank bottleneck of the vocabulary head |
| 21–28 | Question 4: MoE routing methods |
| 29–36 | Question 5: router load balance and entropy across layers |
| 37–42 | Question 6: loops against experts at fixed memory and compute |
| 43 | Announcements |

---

## Slide 1 — Quiz 5 - Capacity

Quiz 5 - Capacity

11/10

## Slide 2 — Problem 1: Depth vs Width

Which models do better or worse?

Pasted from the quiz paper, a table of the models and a table of the comparisons:

| Model | $D$ | $W$ | $W/D$ | Parameters (M) |
| --- | --- | --- | --- | --- |
| Super wide | 1 | 1280 | 1280.0 | 34.247 |
| 8× normal ratio | 2 | 960 | 480.0 | 34.596 |
| 2× normal ratio | 5 | 640 | 128.0 | 34.947 |
| **Normal** | **8** | **512** | **64.0** | **34.613** |
| ½× normal ratio | 13 | 416 | 32.0 | 36.041 |
| ⅛× normal ratio | 34 | 256 | 7.5 | 34.428 |
| Super narrow | 62 | 192 | 3.1 | 34.746 |

| | Comparison |
| --- | --- |
| (a) | Super narrow versus super wide |
| (b) | ½× normal aspect ratio versus 2× normal aspect ratio |
| (c) | ⅛× normal aspect ratio versus 8× normal aspect ratio |
| (d) | Super narrow versus normal |

## Slide 3 — Problem 1: Depth vs Width

![Slide 3 — Problem 1: Depth vs Width](../images/14-depth-width-looped-transformers-moe-quiz/slide-3.jpg)

Answer: narrow < fat, 2x = 1/2x, 8x > 1/8x, narrow > normal

**Figure**, a dot plot titled "Matched-parameter shape comparisons, peak LR .003". x "Final validation NLL", linear, ticks 2.9 to 3.5; one row
per model on the vertical axis. One point per row, each with its value printed; the Normal row is shaded and its label and value are bold:

| Row | Point colour | Final validation NLL |
| --- | --- | --- |
| Super wide: D1, W1280 | purple | 3.4325 |
| 8x ratio: D2, W960 | blue | 3.0771 |
| 2x ratio: D5, W640 | blue | 2.9526 |
| **Normal: D8, W512** | red | **2.9318** |
| 1/2 ratio: D13, W416 | blue | 2.9473 |
| 1/8 ratio: D34, W256 | blue | 2.9587 |
| Super narrow: D62, W192 | green | 3.0173 |

## Slide 4 — Problem 1: Depth vs Width

![Slide 4 — Problem 1: Depth vs Width](../images/14-depth-width-looped-transformers-moe-quiz/slide-4.jpg)

Reasoning: From assignment, larger regret from going too wide after a certain point

For a fixed parameter count, preferable to go deeper than wider

**Figure**, "Depth and width at 614.4M training positions". y "Validation loss (nats / next token)", linear, ticks 2.8 to 4.0; x "Total
parameters (millions)", logarithmic, ticks 1, 3, 10, 30, 100, 300, 1000. The legend is headed "Best available LR at each shape" and has five
series, each a line with round markers; faint points of the same colours, mostly above the lines, are also plotted and have no legend entry.
Points as (parameters in millions, loss), all read by eye:

- "W/D = 16", blue: (0.77, 3.94), (1.1, 3.77), (1.6, 3.60), (2.2, 3.55), (3.0, 3.42), (3.9, 3.38), (5.0, 3.28).
- "W/D = 32", purple: (2.0, 3.55), (3.2, 3.40), (4.8, 3.30), (6.9, 3.21), (9.7, 3.14), (13, 3.08), (17.5, 3.03).
- "W/D = 64", green: (5.9, 3.27), (10, 3.15), (16, 3.06), (24, 2.98), (35, 2.93), (48, 2.88), (64, 2.85).
- "W/D = 128", orange: (19, 3.05), (35, 2.95), (58, 2.88), (89, 2.83), (130, 2.81), (182, 2.75), (250, 2.73).
- "W/D = 256", gold: (69, 2.90), (130, 2.83), (218, 2.77), (340, 2.73), (500, 2.70), (710, 2.69), (970, 2.68).

Where their parameter ranges overlap, the W/D = 32 line runs slightly below the W/D = 16 and W/D = 64 lines, and the W/D = 64 line below the
W/D = 128 line, which is below the W/D = 256 line.

## Slide 5 — Problem 2: Looping

![Slide 5 — Problem 2: Looping](../images/14-depth-width-looped-transformers-moe-quiz/slide-5.jpg)

Part (a): Which plot best summarizes looping under extra inference?

**Figure**, pasted from the quiz paper: four panels "Option A" to "Option D" with a shared legend of three series, "Train R=2" (blue),
"Train R=3" (purple) and "Train R=6" (green), round markers. In every panel y is "Validation NLL", linear, 2.8 to about 3.55 (ticks 2.8, 3.0,
3.2, 3.4), and x is "Evaluation passes / training passes", linear, ticks 0.25, 0.50, 1.00, 1.50, 2.00. A dashed grey vertical line marks 1.00,
where each series has a large hollow marker. The x positions are the same in all panels: blue at 0.5, 1, 1.5, 2; purple at about 0.33, 1,
1.33, 2; green at about 0.17, 1, 1.17, 2. Every option has the same values at 1: blue about 2.95, purple about 2.97, green about 3.02.
Values about, in the x order above:

| Panel | Train R=2 (blue) | Train R=3 (purple) | Train R=6 (green) |
| --- | --- | --- | --- |
| Option A | 3.11, 2.95, 2.97, 2.99 | 3.29, 2.97, 2.99, 3.01 | 3.47, 3.02, 3.04, 3.03 |
| Option B | 3.11, 2.95, 2.89, 2.85 | 3.29, 2.97, 2.93, 2.87 | 3.47, 3.02, 2.99, 2.92 |
| Option C | 2.96, 2.95, 2.96, 2.96 | 2.98, 2.97, 2.98, 2.99 | 3.03, 3.02, 3.02, 3.03 |
| Option D | 3.11, 2.95, 3.25, 3.37 | 3.29, 2.97, 3.22, 3.39 | 3.47, 3.02, 3.19, 3.43 |

## Slide 6 — Problem 2: Looping

![Slide 6 — Problem 2: Looping](../images/14-depth-width-looped-transformers-moe-quiz/slide-6.jpg)

Answer: Option A

**Figure**, "Measured loop extrapolation, peak LR .003", the Option A panel of slide 5 drawn larger. y "Validation NLL", linear, ticks 3.0 to
3.4; x "Evaluation passes / training passes", linear, ticks 0.25, 0.50, 1.00, 1.50, 2.00, with the dashed grey line at 1.00. Three series
"Train R=2" (blue), "Train R=3" (purple), "Train R=6" (green), with the values given for Option A on slide 5: fewer passes than in training
raise the loss sharply, and more passes leave it slightly above its value at 1.

## Slide 7 — Problem 2: Looping

Reasoning: Without explicit training, models don’t generalize well past the loop count they were trained with.

This is a common phenomenon in deep learning: transformers often don’t length generalize past their training context, reasoning models often
don’t generalize to unseen effort levels, etc.

## Slide 8 — Problem 2: Looping

Part (b): Can you grow a looped model into an unlooped model?

Pasted from the quiz paper:

> Use the *plain* six-pass model (no extra boundary RMS or recall). All three plans use peak LR .003, and the reference token budget:
>
> - **Loop:** keep the shared block throughout.
> - **Grow:** halfway through training, clone the shared block into six independently trainable copies and continue.
> - **Dense:** train standard d8 with independent blocks throughout.
>
> All reset Adam halfway and keep the data and LR clocks. Growth leaves the other weights unchanged. All execute eight layers throughout.
> Given $L_{\text{dense}} \lt L_{\text{loop}}$ and $M = (L_{\text{dense}} + L_{\text{loop}})/2$, where does $L_{\text{grow}}$ fall?
>
> ○ **A.** $L_{\text{grow}} \ge L_{\text{loop}}$: as bad as or worse than keeping the loop.
>
> ○ **B.** $M \le L_{\text{grow}} \lt L_{\text{loop}}$: between the baselines, closer to Loop (or exactly midway).
>
> ○ **C.** $L_{\text{dense}} \le L_{\text{grow}} \lt M$: between the baselines, closer to Dense.
>
> ○ **D.** $L_{\text{grow}} \lt L_{\text{dense}}$: better than training dense throughout.
>
> *Record your choice, assignment evidence and rationale on the separate answer sheet.*

## Slide 9 — Problem 2: Looping

![Slide 9 — Problem 2: Looping](../images/14-depth-width-looped-transformers-moe-quiz/slide-9.jpg)

Answer: Loss is closer to dense than looped (option C)

**Figure**, "Final loss after matched Adam resets", a dot plot: the right panel of a two-panel figure whose left panel is off the page here
(slide 10 shows it). x "Final validation NLL", linear, ticks 2.95, 3.00, 3.05; one point per plan, with printed values:

| Plan | Point colour | Final validation NLL |
| --- | --- | --- |
| Dense throughout | blue | 2.9333 |
| Grow halfway | green | 2.9805 |
| Loop throughout | purple | 3.0538 |

## Slide 10 — Problem 2: Looping

![Slide 10 — Problem 2: Looping](../images/14-depth-width-looped-transformers-moe-quiz/slide-10.jpg)

Reasoning: Looped model starts off much worse, but dense allows it to recover most of the performance lost by looping

Looping can mostly be constrained by representation, overcome with sufficient dense training

**Figure**, "Training histories", the left panel of slide 9's figure (the dot plot is off the page here). y "Validation NLL", linear, ticks 3.0
to 3.8; x "Optimizer updates", linear, ticks 0 to 8000, data ending near 9400. A dotted grey vertical line marks about 4700 updates. Three
series, lines without markers: "Dense throughout" (blue, solid), "Grow halfway" (green, solid) and "Loop throughout" (purple, dashed).
Values about, at the updates shown:

| Optimizer updates | 470 | 940 | 1900 | 2800 | 4200 | 4700 | 5200 | 7000 | 9400 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense throughout | 3.80 | 3.53 | 3.33 | 3.23 | 3.15 | 3.16 | 3.10 | 3.02 | 2.93 |
| Grow halfway | 3.87 | 3.61 | 3.42 | 3.33 | 3.25 | 3.32 | 3.19 | 3.08 | 2.98 |
| Loop throughout | 3.87 | 3.61 | 3.42 | 3.33 | 3.25 | 3.30 | 3.21 | 3.13 | 3.05 |

Grow and Loop coincide until the dotted line; after it, Grow pulls below Loop. All three rise briefly at the line.

## Slide 11 — Problem 3: Rank bottleneck

Part (a): Under the wide models, which interventions help performance?

Pasted from the quiz paper:

> Compare two versions of Q1’s **super wide** $D = 1$**,** $W = 1280$ model:
>
> - **Wide:** the full-rank vocabulary head ($r = 1280$).
> - **Wide + rank-64 bottleneck:** the same backbone with an induced rank-64 vocabulary-head bottleneck.
>
> Use peak LR .003 for all methods; extra head parameters are allowed. For each model, compare Sigsoftmax, MoS-4 and CPLM to **its own
> Softmax baseline**. Write <, = or > in each box to compare the method’s validation loss (left) with its same-rank Softmax loss (right).
> Gaps below .02 NLL count as equal (six comparisons, 1 point each).

| Method | Rank 64 | Rank 1280 |
| --- | --- | --- |
| Sigsoftmax | $L_{\text{method}}$ □ $L_{\text{Softmax}}$ | $L_{\text{method}}$ □ $L_{\text{Softmax}}$ |
| MoS-4 | $L_{\text{method}}$ □ $L_{\text{Softmax}}$ | $L_{\text{method}}$ □ $L_{\text{Softmax}}$ |
| CPLM | $L_{\text{method}}$ □ $L_{\text{Softmax}}$ | $L_{\text{method}}$ □ $L_{\text{Softmax}}$ |

## Slide 12 — Problem 3: Rank bottleneck

![Slide 12 — Problem 3: Rank bottleneck](../images/14-depth-width-looped-transformers-moe-quiz/slide-12.jpg)

Answer: MoS-4 helps only at rank 64. CPLM helps at both ranks. Otherwise equal

**Figure**, "Wide D1/W1280 backbone on natural DCLM text". y "Final validation NLL", linear, ticks 3.2 to 3.7; x "Vocabulary-head bottleneck
rank", two categories, "64" and "1280 (full)". A grey band, "Softmax ±0.02 NLL", surrounds the Softmax line. Four series. Values about:

| Series | Colour and marker | Rank 64 | Rank 1280 |
| --- | --- | --- | --- |
| Softmax | blue, hollow circle | 3.66 | 3.43 |
| Sigsoftmax | green, thick cross | 3.67 | 3.43 |
| MoS-4 | purple, square | 3.55 | 3.44 |
| CPLM | gold, diamond | 3.40 | 3.24 |

The slide crops off the figure's two-line footnote, which never appears on any page. In the embedded image it reads: "MoS rank is per
component; CPLM copy branch is unrestricted. Dots are measured runs at LR .003; connecting lines are guides." The values above match
the quiz page's answer key (Softmax 3.6619 and 3.4325, Sigsoftmax 3.6672 and 3.4309, MoS-4 3.5514 and 3.4428, CPLM 3.3988 and 3.2415).

## Slide 13 — Problem 3: Rank bottleneck

![Slide 13 — Problem 3: Rank bottleneck](../images/14-depth-width-looped-transformers-moe-quiz/slide-13.jpg)

Reasoning: Assignment plots show that:

1) 1280 shouldn’t have an issue with rank bottleneck

**Figure**, a chart from the assignment (no title): y "Validation NLL", linear, ticks 2.90 to 3.25; x "Vocabulary-branch rank", logarithmic,
ticks 32, 64, 128, 256, 512. Four series with round markers. This is the left panel of a two-panel figure; its right panel is off the page on
every slide that uses it (13–17 and 20). Values about:

| Series | Colour | 32 | 64 | 128 | 256 | 512 |
| --- | --- | --- | --- | --- | --- | --- |
| Softmax | blue | 3.26 | 3.10 | 3.02 | 2.96 | 2.93 |
| Sigsoftmax | purple | 3.27 | 3.11 | 3.02 | 2.96 | 2.93 |
| MoS | green | 3.08 | 3.01 | 2.96 | 2.94 | 2.92 |
| CPLM (.003) | orange | not plotted | 3.04 | not plotted | 2.94 | 2.91 |

## Slide 14 — Problem 3: Rank bottleneck

Reasoning: Assignment plots show that:

2) sigsoftmax has no effect

adding a nonlinearity doesn’t remove the actual softmax bottleneck from the model

**Figure**: the chart of slide 13, unchanged.

## Slide 15 — Problem 3: Rank bottleneck

Reasoning: Assignment plots show that:

3) MoS-4 helps most at small ranks

MoS-4 can be thought of as an effective rank multiplier, so unimportant when there isn’t a strong rank bottleneck

**Figure**: the chart of slide 13, unchanged.

## Slide 16 — Problem 3: Rank bottleneck

Reasoning: Assignment plots show that:

4) CPLM helps at all ranks

Though CPLM alleviates rank bottleneck, it seems to have benefits beyond this

**Figure**: the chart of slide 13, unchanged.

## Slide 17 — Problem 3: Rank bottleneck

General strategy: Can utilize when algorithms help to understand what issues the algorithms is alleviating

**Figure**: the chart of slide 13, unchanged.

*Printed slip:* "the algorithms is alleviating" should read "the algorithm is alleviating" (or "the algorithms are alleviating").

## Slide 18 — Problem 3: Rank bottleneck

Part (b): Which rank is MoS-4 closest to?

**Figure**, "Wide D1/W1280 backbone on natural DCLM text". y "Final validation NLL", linear, ticks 3.45 to 3.65; x "Vocabulary-head bottleneck
rank", logarithmic, ticks 64, 128, 256, 512. One series, "Softmax baseline" (blue, round markers), with printed values: 3.6619 at 64, 3.5658
at 128, 3.5080 at 256, 3.4800 at 512.

## Slide 19 — Problem 3: Rank bottleneck

![Slide 19 — Problem 3: Rank bottleneck](../images/14-depth-width-looped-transformers-moe-quiz/slide-19.jpg)

Answer: Closest to 2x rank, or rank 128

**Figure**: the chart of slide 18 with three additions, each in the legend: a dashed purple horizontal reference line, "MoS-4, rank64: 3.5514",
with a purple star on it at rank 64; and a red ring around the 128 point (3.5658), "Closest Softmax rank: 128".

## Slide 20 — Problem 3: Rank bottleneck

![Slide 20 — Problem 3: Rank bottleneck](../images/14-depth-width-looped-transformers-moe-quiz/slide-20.jpg)

Reasoning: Even though the effective dimension is 4x larger, can see that 4 heads leads to a 2x rank multiplier across ranks

**Figure**: the chart of slide 13 with four thin black arrows added, each running to the right from a MoS point to about where the Softmax and
Sigsoftmax curves have the same loss: from 32 (about 3.08) to a little past 64; from 64 (about 3.01) to about 128; from 128 (about 2.96) to
about 256; and from 256 (about 2.94) to a little short of 512.

## Slide 21 — Problem 4: MoE loss comparisons

Part (a): How do these router losses compare?

Pasted from the quiz paper:

| Package | Intervention |
| --- | --- |
| A | Random top-1: independent uniform routing per token/application; unit combine weight. |
| B | Frozen top-1: hold a random router matrix fixed; train the backbone and experts. |
| C | Learned top-1: train the router, without a balancing loss. |
| D | Dense: standard d8. |

## Slide 22 — Problem 4: MoE loss comparisons

![Slide 22 — Problem 4: MoE loss comparisons](../images/14-depth-width-looped-transformers-moe-quiz/slide-22.jpg)

Answer: B = C < D < A

**Figure**, "Basic router packages, peak LR .003", a dot plot. x "Final validation NLL", linear, ticks 2.90 to 3.10; one point per package,
with printed values:

| Package | Point colour | Final validation NLL |
| --- | --- | --- |
| A: Random top-1 | purple | 3.0818 |
| B: Frozen top-1 | green | 2.8917 |
| C: Learned top-1 | blue | 2.8916 |
| D: Dense | red | 2.9318 |

## Slide 23 — Problem 4: MoE loss comparisons

Reasoning: Random routing should do poorly because the model can not specialize the experts to different inputs, so each expert gets a fourth
of the total gradient. Learned routing should do better than dense

Main surprise is learned and frozen doing the same. This has also been seen in [Fan et al, 2024](https://arxiv.org/abs/2402.13089)

A table from that paper (no title or caption is shown); the bold entries are bold in the original:

| Dataset | Routing Level | Routing Strategy | Validation Perplexity, *Sequence* | Validation Perplexity, *Token* |
| --- | --- | --- | --- | --- |
| Multilingual | Global | Language | 11.716 | - |
| | Global | Learned | 11.605 | - |
| | Layer-wise | Frozen | **10.601** | **9.810** |
| | Layer-wise | Random | 11.685 | 11.752 |
| | Layer-wise | Learned | **10.666** | **9.907** |

*Printed slip:* "can not" should read "cannot", and "et al" should read "et al.".

## Slide 24 — Problem 4: MoE loss comparisons

![Slide 24 — Problem 4: MoE loss comparisons](../images/14-depth-width-looped-transformers-moe-quiz/slide-24.jpg)

Frozen routing is conceptually similar to Hash layers [[Roller 2021](https://arxiv.org/abs/2106.04426)], though still data dependent

**Figure** from that paper, captioned "Figure 1: **Overview of the Hash Layer.** Tokens are routed to fixed expert modules based on their
hash." On the left, the tokens "We", "eat", "every", "taco" pass up (through elided layers) into "Layer $l$", which is a "self-attention" block
with one "MoE FFN" per token above it, and then into "Layer $l+1$". On the right, one MoE FFN is expanded: the token "taco" goes into a "Hash"
box, which outputs 3; the hidden state $\bar{\mathbf{h}}^l$ is sent to $\text{FFN}_ 3$ (of $\text{FFN}_ 1$, $\text{FFN}_ 2$, $\text{FFN}_ 3$), whose output
is $\mathbf{h}^l$.

Intuition: Even if router is frozen, model can adapt embeddings to match router

## Slide 25 — Problem 4: MoE loss comparisons

Part (b): Pick the best router

Pasted from the quiz paper:

| Package | Intervention |
| --- | --- |
| A | Cloned expert initialization |
| B | Auxiliary load balancing ($\lambda = .01$) |
| C | Quantile load balancing |
| D | Remove probability combine weight (use weight 1) |

## Slide 26 — Problem 4: MoE loss comparisons

![Slide 26 — Problem 4: MoE loss comparisons](../images/14-depth-width-looped-transformers-moe-quiz/slide-26.jpg)

Answer: Auxiliary balancing does best

**Figure**, "Common LR grid: selected final losses", a dot plot. x "Final validation NLL", linear, ticks 2.88 to 2.96; one point per package,
with printed values:

| Package | Point colour | Final validation NLL |
| --- | --- | --- |
| A: Cloned experts | purple | 2.9140 |
| B: Auxiliary balancing | green | 2.8690 |
| C: Quantile balancing | blue | 2.8940 |
| D: Unit combine weight | red | 2.9456 |

## Slide 27 — Problem 4: MoE loss comparisons

![Slide 27 — Problem 4: MoE loss comparisons](../images/14-depth-width-looped-transformers-moe-quiz/slide-27.jpg)

Answer: Visualizing learning rate sweep

**Figure**, "Common router LR grid: 28/28 terminal runs". y "Final validation NLL", linear, ticks 2.88 to 2.98; x "Peak learning rate",
logarithmic, ticks 0.001, 0.002, 0.003, 0.0045, 0.006, 0.009, 0.0135. Four series, dotted lines with round markers; each series' lowest point
is drawn larger, solid and ringed in black (the selected run of slide 26). Values about:

| Series | Colour | .001 | .002 | .003 | .0045 | .006 | .009 | .0135 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A: Cloned experts | purple | 2.952 | 2.942 | **2.914** | 2.933 | 2.986 | 2.937 | 2.934 |
| B: Auxiliary balancing | green | 2.955 | 2.907 | 2.899 | 2.886 | 2.877 | **2.869** | 2.885 |
| C: Quantile balancing | blue | 2.939 | 2.904 | 2.905 | 2.895 | **2.894** | 2.898 | 2.945 |
| D: Unit combine | red | 2.988 | 2.957 | 2.951 | **2.946** | 2.946 | 2.954 | 2.963 |

## Slide 28 — Problem 4: MoE loss comparisons

Reasoning: Quantile balancing more aggressively enforces load balancing relative to aux loss with the benefit of being more stable.

Since aux loss is sufficiently stable at our scale for balancing, we prefer it over quantile balancing. On the other hand, larger scales may
opt for the safer choice a the loss detriment (for example, Marin uses QB)

*Printed slip:* "a the loss detriment" should read "at the loss detriment".

## Slide 29 — Problem 5: MoE router balance

![Slide 29 — Problem 5: MoE router balance](../images/14-depth-width-looped-transformers-moe-quiz/slide-29.jpg)

Part (a): What best matches the plain router’s load balance?

**Figure**, pasted from the quiz paper: "Plain learned top-1 router, no balancing", four panels "Option A" to "Option D". In each, y is
"Expert-load CV", linear, ticks 0.0, 0.5, 1.0, 1.5 (top about 1.8), and x is "Layer", 1 to 8. One series per panel, red with round markers.
Values about, layers 1 to 8:

- Option A (falls steadily): 1.69, 1.47, 1.35, 1.14, 0.99, 0.78, 0.61, 0.39.
- Option B (rises): 0.24, 0.42, 0.39, 0.73, 1.02, 0.95, 1.36, 1.68.
- Option C (jagged): 1.73, 0.15, 0.71, 1.60, 1.28, 1.64, 0.82, 1.73.
- Option D (nearly flat): 0.60, 0.67, 0.61, 0.65, 0.58, 0.72, 0.62, 0.66.

## Slide 30 — Problem 5: MoE router balance

![Slide 30 — Problem 5: MoE router balance](../images/14-depth-width-looped-transformers-moe-quiz/slide-30.jpg)

Answer: Option C

**Figure**, "Measured plain learned top-1 router, peak LR .006": the Option C curve of slide 29 drawn large, same axes, one red series with
printed values at layers 1 to 8: 1.730, 0.152, 0.706, 1.604, 1.284, 1.640, 0.824, 1.732.

## Slide 31 — Problem 5: MoE router balance

Reasoning: When tracking metrics on the assignment, you might have found that plain learned has quite worse mean and max CV across the layers,
especially relative to Aux and Quantile (rules out Option D)

A table titled "Assignment router metrics: seed 42":

| Recipe | LR | Val NLL | Mean CV | Max CV | $H/\log 4$ | Mean $p_{\max}$ |
| --- | --- | --- | --- | --- | --- | --- |
| Plain learned | 0.006 | 2.9235 | 1.209 | 1.732 | 0.534 | 0.717 |
| A: Cloned experts | 0.003 | 2.9140 | 1.007 | 1.732 | 0.645 | 0.631 |
| B: Auxiliary balance | 0.009 | 2.8690 | 0.119 | 0.159 | 0.602 | 0.656 |
| C: Quantile balance | 0.006 | 2.8940 | 0.103 | 0.161 | 0.668 | 0.623 |
| D: Unit combine | 0.0045 | 2.9456 | 0.545 | 0.986 | 0.999 | 0.265 |

Footnote of the table: "CV / entropy / confidence: 8 sequences × 128 positions. NLL: full 1000-sequence validation set."

*Printed slip:* "quite worse" should read something like "quite a bit worse".

## Slide 32 — Problem 5: MoE router balance

![Slide 32 — Problem 5: MoE router balance](../images/14-depth-width-looped-transformers-moe-quiz/slide-32.jpg)

The balance doesn’t have any specific pattern, it’s mostly a failure of not optimizing for router loss appropriately

**Figure**, "Plain learned and Q4(b) packages: seed 42". y "Expert-load CV", linear, ticks 0.0 to 1.5; x "Layer", 1 to 8. Five series with
round markers; the plain learned line is thicker. Values about, except the plain learned ones, which are as printed on slide 30:

| Series | Colour | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Plain learned (LR 0.006) | red | 1.73 | 0.15 | 0.71 | 1.60 | 1.28 | 1.64 | 0.82 | 1.73 |
| A: Cloned experts (LR 0.003) | purple | 1.73 | 0.73 | 0.39 | 1.08 | 0.72 | 1.22 | 0.45 | 1.73 |
| B: Auxiliary balance (LR 0.009) | green | 0.13 | 0.14 | 0.10 | 0.13 | 0.14 | 0.07 | 0.16 | 0.09 |
| C: Quantile balance (LR 0.006) | blue | 0.09 | 0.16 | 0.10 | 0.16 | 0.06 | 0.06 | 0.11 | 0.08 |
| D: Unit combine (LR 0.0045) | gold | 0.99 | 0.80 | 0.78 | 0.29 | 0.26 | 0.52 | 0.29 | 0.44 |

## Slide 33 — Problem 5: MoE router balance

![Slide 33 — Problem 5: MoE router balance](../images/14-depth-width-looped-transformers-moe-quiz/slide-33.jpg)

Part (b): What best matches the plain router’s entropy (negative confidence)?

**Figure**, pasted from the quiz paper: "Plain learned top-1 router, no balancing", four panels "Option A" to "Option D". In each, y is
"Normalized per-token entropy", linear, 0.00 to 1.00, and x is "Layer", 1 to 8. One series per panel, red with round markers. Values about,
layers 1 to 8:

- Option A (rises): 0.20, 0.33, 0.31, 0.46, 0.61, 0.59, 0.75, 0.83.
- Option B (nearly flat): 0.70, 0.74, 0.71, 0.76, 0.72, 0.69, 0.73, 0.71.
- Option C (V shape): 0.81, 0.63, 0.46, 0.28, 0.32, 0.45, 0.64, 0.79.
- Option D (falls after layer 4): 0.62, 0.76, 0.65, 0.81, 0.56, 0.35, 0.40, 0.13.

## Slide 34 — Problem 5: MoE router balance

![Slide 34 — Problem 5: MoE router balance](../images/14-depth-width-looped-transformers-moe-quiz/slide-34.jpg)

Answer: Option D

**Figure**, "Measured plain learned top-1 router, peak LR .006": the Option D curve of slide 33 drawn large. y "Normalized per-token entropy",
linear, 0.0 to 1.0; x "Layer", 1 to 8. One red series with printed values at layers 1 to 8: 0.620, 0.760, 0.655, 0.808, 0.559, 0.345, 0.396,
0.130.

## Slide 35 — Problem 5: MoE router balance

Reasoning: Later layers have more available information from better embeddings, so they can make more confident predictions about routing. In
general, earlier layers have a harder time specializing the experts for this reason.

## Slide 36 — Problem 5: MoE router balance

![Slide 36 — Problem 5: MoE router balance](../images/14-depth-width-looped-transformers-moe-quiz/slide-36.jpg)

The later layers having lower entropy is relatively robust across a couple of different architectures.

**Figure**, "Plain learned and Q4(b) packages: seed 42". y "Router entropy / log 4", linear, 0.0 to 1.0; x "Layer", 1 to 8. Five series with
round markers, the same names and colours as on slide 32; the plain learned line is thicker. Values about, except the plain learned ones,
which are as printed on slide 34:

| Series | Colour | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Plain learned (LR 0.006) | red | 0.62 | 0.76 | 0.66 | 0.81 | 0.56 | 0.35 | 0.40 | 0.13 |
| A: Cloned experts (LR 0.003) | purple | 0.54 | 0.89 | 0.84 | 0.81 | 0.69 | 0.63 | 0.55 | 0.21 |
| B: Auxiliary balance (LR 0.009) | green | 0.94 | 0.87 | 0.91 | 0.73 | 0.45 | 0.40 | 0.31 | 0.20 |
| C: Quantile balance (LR 0.006) | blue | 0.87 | 0.88 | 0.91 | 0.82 | 0.68 | 0.45 | 0.46 | 0.29 |
| D: Unit combine (LR 0.0045) | gold | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

## Slide 37 — Problem 6: MoE + Looping

Under an inference and unique parameter constraint, should we use dense or MoE + looping?

Pasted from the quiz paper:

| Package | Passes | Core blocks | Experts per core block | Unique params (M) |
| --- | --- | --- | --- | --- |
| A | 6 | 1 | 6 | 29.37 |
| B | 3 | 2 | 3 | 30.42 |
| C | 2 | 3 | 2 | 31.47 |
| D | 1 | 6 | 1 | 34.61 |

## Slide 38 — Problem 6: MoE + Looping

![Slide 38 — Problem 6: MoE + Looping](../images/14-depth-width-looped-transformers-moe-quiz/slide-38.jpg)

Answer: Dense ends up doing best

**Figure**, "Plain looping + learned MoE, with dense prelude/coda". y "Final validation NLL", linear, ticks 2.94 to 3.04; x "Peak learning
rate", logarithmic, ticks 0.001, 0.002, 0.003, 0.0045, 0.006, 0.009. Four series with round markers; each has a ring around its lowest point,
at .003. D (1 pass, 1 expert, the dense model) is lowest at every learning rate. Values about:

| Series | Colour | .001 | .002 | .003 | .0045 | .006 | .009 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A: 6 pass(es), 6 expert(s) | purple | 3.044 | 2.992 | 2.984 | 2.988 | 3.006 | 3.043 |
| B: 3 pass(es), 3 expert(s) | green | 3.019 | 2.981 | 2.975 | 2.975 | 2.985 | 2.994 |
| C: 2 pass(es), 2 expert(s) | blue | 3.001 | 2.964 | 2.956 | 2.966 | 2.966 | 2.971 |
| D: 1 pass(es), 1 expert(s) | red | 2.974 | 2.938 | 2.932 | 2.935 | 2.938 | 2.948 |

## Slide 39 — Problem 6: MoE + Looping

![Slide 39 — Problem 6: MoE + Looping](../images/14-depth-width-looped-transformers-moe-quiz/slide-39.jpg)

Reasoning: We can think about the benefit of MoE and the regret of looping separately and then compose. For looping, we can see that there is
roughly 0.02 regret per loop

**Figure**, two panels (no titles).

- Left, a scatter plot: y "Validation NLL", linear, ticks 2.94 to 3.06; x "Distinct parameters (M)", linear, ticks 15 to 35. Four points,
  values about: "Unique d8" (blue) at 34.6 M, 2.93; "3-block core ×2" (purple) at 23 M, 2.97; "2-block core ×3" (green) at 19 M, 3.00;
  "1-block core ×6" (orange) at 16 M, 3.06.
- Right, a bar chart: y "NLL penalty vs unique d8", linear, 0.00 to 0.12 (ticks every 0.02; the tallest bar goes above the top tick). Bars,
  values about: "Unique" 0 (no bar), "R=2" (purple) 0.040, "R=3" (green) 0.066, "R=6" (orange) 0.130.

## Slide 40 — Problem 6: MoE + Looping

![Slide 40 — Problem 6: MoE + Looping](../images/14-depth-width-looped-transformers-moe-quiz/slide-40.jpg)

Reasoning: From MoE’s, we know that plain learned with 4 experts offers a 0.04 benefit on top of dense model. We can roughly estimate every
factor of 2 experts helps loss by 0.02

**Figure**, two panels.

- Left, "Loss and stored parameters": y "Validation NLL", linear, ticks 2.88 to 2.94; x "Stored parameters (M)", logarithmic, labelled ticks
  34.6 and 100.7. Two points with printed values: "Dense d8" (blue), 2.9318 at 34.6; "4-expert plain learned" (red), 2.8916 at 100.7.
- Right, "Final-loss regret (lower is better)": y "Final NLL minus dense d8", linear, ticks −0.05 to 0.01, with a solid black reference line
  at 0. "Dense d8" is a blue dot at zero, labelled "+0.0000"; "4-expert top-1" is a red bar downward, labelled "-0.0401".

Footnote of the figure: "LR .003, seed 42, 614.4M training positions; full 1000-sequence validation set." and "MoE: four full-size experts in
all eight MLPs, top-1 dispatch, native 4p combine weights; approximately dense active FLOPs."

*Printed slip:* "MoE’s" is a plural and should read "MoEs".

## Slide 41 — Problem 6: MoE + Looping

![Slide 41 — Problem 6: MoE + Looping](../images/14-depth-width-looped-transformers-moe-quiz/slide-41.jpg)

Reasoning: This is more rigorously established in [Tian et al, 2025](https://arxiv.org/abs/2507.17702)

**Figure** from that paper, three panels; no overall title or caption is shown, only the panel captions "(a) Scaling with Activation Ratio
($A$)", "(b) Scaling with Granularity ($G$)" and "(c) Scaling with Compute Budget ($C$)". y is "Efficiency Leverage" in all three, on a
logarithmic scale. Points with dashed fitted curves; all values read by eye.

Panel (a): x "Act. Ratio", logarithmic (each tick halves): 100.0%, 50.0%, 25.0%, 12.5%, 6.2%, 3.1%, 1.6%, 0.8%. y ticks 1 to 7. Four series,
named by numbers such as "1e+19".

| Series | Colour | 100% | 50% | 25% | 12.5% | 6.2% | 3.1% | 1.6% | 0.8% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1e+19 | cyan | 1.0 | 1.1 | 1.3 | 1.7 | 2.2 | 2.7 | 3.1 | 3.5 |
| 1e+20 | blue | 1.0 | 1.1 | 1.5 | 2.0 | 2.6 | 3.2 | 4.1 | 4.5 |
| 1e+21 | violet | 1.0 | 1.2 | 1.8 | 2.4 | 3.0 | 3.9 | 5.3 | 5.8 |
| 1e+22 | magenta | 1.0 | 1.3 | 2.0 | 2.8 | 3.6 | 4.7 | 7.0 | 7.5 |

Panel (b): x "Granularity", logarithmic, ticks $2^1$, $2^2$, $2^3$, $2^4$; there is also a point between $2^3$ and $2^4$, at about 12. y ticks
2 to 7. Each curve rises and then flattens, peaking near 12.

| Series | Colour | 2 | 4 | 8 | about 12 | 16 |
| --- | --- | --- | --- | --- | --- | --- |
| 1e+18 | cyan | 2.3 | 2.5 | 2.7 | 2.8 | 2.8 |
| 1e+19 | blue | 2.9 | 3.2 | 3.4 | 3.5 | 3.5 |
| 1e+20 | violet | 3.6 | 4.2 | 4.4 | 4.5 | 4.3 |
| 1e+21 | magenta | 4.4 | 5.3 | 5.5 | 5.8 | 5.4 |

Panel (c): x "FLOPs", logarithmic, $10^{18}$ to $10^{24}$. y ticks 1 to 7, with the top points above 7.

| Series | Colour | $10^{18}$ | $10^{19}$ | $10^{20}$ | $10^{21}$ | $10^{22}$ | $10^{23}$ | $10^{24}$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A=1.6%, G=2 | magenta | 2.3 | 3.1 | 4.1 | 5.3 | 7.0 | 9 | 12 |
| A=6.3%, G=2 | violet | 1.8 | 2.2 | 2.6 | 3.0 | 3.6 | 4.4 | 5.2 |
| A=25.0%, G=2 | blue | 1.2 | 1.3 | 1.5 | 1.8 | 2.0 | 2.3 | 2.7 |
| A=100%, G=2 | cyan | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

*Printed slip:* "et al" should read "et al.".

## Slide 42 — Problem 6: MoE + Looping

![Slide 42 — Problem 6: MoE + Looping](../images/14-depth-width-looped-transformers-moe-quiz/slide-42.jpg)

Reasoning: Composing these facts gives that loops hurt more than MoE’s help. Part of this is a consequence of our recipes, if we use better
looping and better MoE recipes, the gap exists but is smaller. Better recipes may flip the trend

**Figure**, two panels.

Left, "Shared LR sweeps": y "Final validation NLL", linear, ticks 2.94 to 3.04; x "Peak learning rate", logarithmic, ticks 0.001, 0.002,
0.003, 0.0045, 0.006, 0.009. A note in the panel reads "Solid: alternative; dashed: original Q6". Four solid series with round markers, each
with a ring at its lowest point; faint dashed lines show the original runs of slide 38 (D's solid line has the same values as its original).
Solid values about:

| Series | Colour | .001 | .002 | .003 | .0045 | .006 | .009 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A: 6 pass / 6 expert | purple | 3.013 | 2.973 | 2.966 | 2.965 | **2.959** | 2.961 |
| B: 3 pass / 3 expert | green | 2.985 | 2.949 | **2.939** | 2.945 | 2.952 | 2.957 |
| C: 2 pass / 2 expert | blue | 2.991 | 2.950 | **2.937** | 2.955 | 2.980 | 2.968 |
| D: 1 pass / 1 expert | red | 2.974 | 2.938 | **2.932** | 2.935 | 2.938 | 2.948 |

Right, "Same architecture and resource caps": y "LR-selected final validation NLL", linear, ticks 2.92 to 2.99; x "Passes = experts per core
block", logarithmic, ticks 1, 2, 3, 6. Two series (colours here do not mean packages): "Original Q6" (blue, dashed), about 2.932, 2.956,
2.975, 2.984; and "RMS/recall + quantile" (purple, solid), with printed values "D: 2.9324" at 1, "C: 2.9369" at 2, "B: 2.9386" at 3 and
"A: 2.9593" at 6.

*Printed slip:* "MoE’s help" is a plural and should read "MoEs help".

## Slide 43 — Announcements

Tonight, we will release Generalization assignment (💜), due on our quiz next Thursday (11/19)

After this, we will have our (final) Exotic assignment, which is currently planned to be RL
