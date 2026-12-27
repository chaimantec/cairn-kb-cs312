---
title: "Quiz 4 review — Architecture Stability Across Depth/Time Predictions (answer slides)"
lecture: "Quiz 4 (Architecture 1: stability across depth and time) review"
catalog_position: 12
slides: 41
source_pdf: https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf
quiz_paper: https://deep-learning-alchemy.github.io/assets/quizzes/stability_prediction_quiz.pdf (its text, and the site's interactive answer key, are in ../quizzes/12-stability-quiz.md)
numbering: "the deck prints no slide numbers (its text layer has none, and none is visible on the pages); slide N = PDF page N (1-41)"
provenance: "Transcribed by Claude Sonnet 5.6 from 1400px page renders and the embedded rasters at native resolution. Claude Opus 5.5 compared every chart, heatmap and diagram page with the renders on 2026-12-27 (2, 3, 4, 5, 8, 9, 11, 12, 14, 15, 17-21, 23-25, 27-29, 32-35, 38-40), and summed every row of the heatmaps of slides 28-30 (each comes to 100% within rounding); no value needed correcting. Values not printed on a chart are read by eye and approximate. Claude Opus 5.6 had downloaded the deck and viewed its pages before a safety classifier stopped it; it wrote nothing here (see BUILD_LOG.md, run 11)."
images: "26 slides are rendered and shown under their headings (3-5, 8, 9, 11, 12, 14, 15, 17, 18, 20, 21, 23-25, 27-30, 32, 33, 35, 38-40). Not rendered: the title (1); slide 2, the question figure that slides 3 and 5 show larger with the answer labels, and whose equations are transcribed; the text-only slides 6 and 41; slides that paste in question text, a table or equations from the paper (7, 10, 22, 26, 31, 37), transcribed below; repeats of the figure on the slide before (13, 16, 36); slide 19, the figure of slide 20 without its red ellipses; and slide 34, two of the three panels that slide 35 shows."
---

# Quiz 4 review — Architecture Stability Across Depth/Time Predictions: slide-by-slide

Text and figures of the answer slides for the Stanford CS312 "Deep Learning Alchemy" (Fall 2026) quiz on the architecture stability unit.
The deck's title slide calls it "Quiz 4 - Stability" (10/29), the quiz paper "Outcome Prediction Quiz: Stability" and the course site
"Quiz: Architecture 1". The slides call the six questions "Problem 1" to "Problem 6". Cite these as "slide N", which is PDF page N.
Charts are described in prose, since the KB is read as text. Printed typos are kept as printed. Values read by eye from charts are
approximate.

Several pages show only part of a larger figure, the rest lying off the page or cropped away. Each slide block describes what its own
page shows and says which parts of the figure never appear on any page.

Companion pages: [wiki page for this review](../../wiki/12-architecture-stability-depth-time-quiz.md) ·
[transcript](../transcripts/12-architecture-stability-depth-time-quiz.md) ·
[quiz paper and answer key](../quizzes/12-stability-quiz.md)

**Where the data comes from.** The slides do not head their evidence by source. Slide 13 cites what "you know" from the assignment, slide
24 refers to an "Earlier plot", and slide 30 points to a heatmap "in the assignment". The assignment the quiz paper draws on is A4.

## Contents

| Slides | Section |
| ------ | ------- |
| 1 | Title |
| 2–6 | Question 1: norms across depth |
| 7–14 | Question 2: RNNs and transformers across depth |
| 15–21 | Question 3: RNNs and transformers across time |
| 22–25 | Question 4: pinning residual-stream norms |
| 26–30 | Question 5: residual designs across depth |
| 31–40 | Question 6: changing the recurrent update |
| 41 | Next unit: capacity |

---

## Slide 1 — Quiz 4 - Stability

Quiz 4 - Stability

10/29

## Slide 2 — Problem 1: Norms

Match the methods to the correct norms

(a) activations (b) gradients

Pasted from the quiz paper (Q1):

$$\text{No pre-norm:}\quad x' = x + F(x),$$

$$\text{Post-norm:}\quad x' = N(x + F(x)),$$

$$\text{No residual:}\quad x' = F(N(x)).$$

Here $x$ is the incoming stream, $F$ the sublayer operation (attention or MLP) and $N$ its RMSNorm.

**Figure**, the quiz's two sets of panels A, B, C, each against "Block" (linear, ticks 1, 4, 8, one point for each block 1 to 8), one purple
series per panel:

- "(a) Activation RMS (6 points; 2 per variant)." y "Activation RMS", logarithmic from $10^{-2}$ to $10^3$. A rises slowly from about 0.055
  to 0.39; B is flat at about 1; C rises steeply from about 0.24 to about 440.
- "(b) Activation-gradient RMS (6 points; 2 per variant). The shared logarithmic y-axis is broken between $10^{-8}$ and $10^{-6}$." y
  "Gradient RMS". Upper part $10^{-6}$ to $10^{-3}$, one decade per tick; lower part $10^{-20}$ to $10^{-8}$, four decades per tick. A
  rises from about $3 \times 10^{-6}$ to about $1.3 \times 10^{-5}$; B, wholly in the lower part, rises from about $2 \times 10^{-20}$ to about
  $6 \times 10^{-9}$; C falls from about $4 \times 10^{-4}$ to about $4 \times 10^{-5}$.

Slides 3 and 5 show each half larger, with values block by block.

## Slide 3 — Problem 1: Norms

![Slide 3 — Problem 1: Norms](../images/12-architecture-stability-depth-time-quiz/slide-3.jpg)

Answer to (a): No pre-norm has norm growing over the layers, post-norm keeps the norms flat, no residual has much faster growth

**Figure**, part (a) of slide 2's figure (the part (b) half is off the page), with a label placed on each panel (each is one line cut from
the pasted equations of slide 2): "No pre-norm:" on A, "Post-norm:" on B and "No residual:" on C. y "Activation RMS", logarithmic,
$10^{-2}$ to $10^3$; x "Block", linear, 1 to 8. One series per panel, all purple with round markers; values about:

- A (No pre-norm), blocks 1 to 8: 0.055, 0.059, 0.066, 0.083, 0.11, 0.15, 0.21, 0.39.
- B (Post-norm): 1.0 at every block, with a slight dip to about 0.97 at block 7 and about 1.03 at block 8.
- C (No residual): 0.23, 0.70, 1.45, 3.1, 6.0, 7.4, 52, 440.

## Slide 4 — Problem 1: Norms

![Slide 4 — Problem 1: Norms](../images/12-architecture-stability-depth-time-quiz/slide-4.jpg)

Reasoning: Post-norm will definitionally keep norm flat (RMS 1). Without residuals, the norm growth is a lot more uncontrolled.

One intuition for pre-norm’s larger activations is that later layers naturally have exponentially less contribution. Therefore, later
layers need larger magnitude to compensate and contribute.

**Figure** from a paper, two diagrams joined by a large "=". "(a) Conventional 3-block residual network": a single chain through residual
modules $f_1$, $f_2$, $f_3$, each with a skip connection that rejoins at an addition node; the middle unit is shaded and labelled "Building
block", with "Skip connection" above and "Residual module" below. "(b) Unraveled view of (a)": the same network drawn as parallel paths
fanning out from the input and merging at the addition nodes. The bottom path runs through $f_1$, $f_2$, $f_3$; above it are a copy of
$f_1$ (feeding the node before $f_3$), a chain $f_1$, $f_2$ (feeding the last node) and a further $f_1$ that feeds that chain's $f_2$, with
skips around each.

## Slide 5 — Problem 1: Norms

![Slide 5 — Problem 1: Norms](../images/12-architecture-stability-depth-time-quiz/slide-5.jpg)

Answer to (b) Post-norm has smaller gradients for earlier layers, no residuals has extra small gradients, and no pre-norm has larger
gradients for earlier layers

**Figure**, part (b) of slide 2's figure (part (a) is off the page), captioned "(b) Activation-gradient RMS (6 points; 2 per variant). The
shared logarithmic y-axis is broken between $10^{-8}$ and $10^{-6}$.", with labels placed on the panels: "Post-norm:" on A, "No residual:" on
B and "No pre-norm:" on C. y "Gradient RMS", logarithmic and broken: $10^{-6}$ to $10^{-3}$ above the break (one decade per tick),
$10^{-20}$ to $10^{-8}$ below (four decades per tick). x "Block", linear, 1 to 8. One purple series per panel; values about:

- A (Post-norm), blocks 1 to 8: $2.8 \times 10^{-6}$, $2.9 \times 10^{-6}$, $3.2 \times 10^{-6}$, $4.1 \times 10^{-6}$, $7 \times 10^{-6}$,
  $1.1 \times 10^{-5}$, $1.5 \times 10^{-5}$, $1.3 \times 10^{-5}$.
- B (No residual): $2 \times 10^{-20}$, $6 \times 10^{-20}$, $3 \times 10^{-19}$, $3 \times 10^{-18}$, $4 \times 10^{-17}$, $5 \times 10^{-16}$,
  $5 \times 10^{-14}$, $6 \times 10^{-9}$.
- C (No pre-norm): $4.2 \times 10^{-4}$, $4.3 \times 10^{-4}$, $4.2 \times 10^{-4}$, $3.1 \times 10^{-4}$, $2 \times 10^{-4}$,
  $1.2 \times 10^{-4}$, $6 \times 10^{-5}$, $3.8 \times 10^{-5}$.

## Slide 6 — Problem 1: Norms

Reasoning: Under the unraveled view, its natural that earlier layers would have larger gradients, explaining no pre-norm. No residuals
has extremely poor vanishing gradients.

Post-norm has smaller gradients for earlier layers since every time we apply the norm, we rescale all gradients for earlier layers. This
is unlike pre-norm, where there exist pathways to the earlier gradient that are unscaled.

*Printed slip:* "its natural" means "it's natural".

## Slide 7 — Problem 2: RNNs vs Transformers, depth

Part (a): Does the stream grow more for RNN, Transformer, or neither?

Pasted from the quiz paper (Q2a):

> **(a) Stream growth (4 points).** Use the released default LRs: .003 for the transformer and .001 for the RNN, without tuning. Let
> $x_\ell$ be the stream after complete block $\ell$, including its MLP and depth skips. On the same four held-out sequences, measure
>
> $$R = \frac{\mathrm{RMS}(x_4)}{\mathrm{RMS}(x_1)} \qquad \text{for both models.}$$
>
> RMS averages over batch, time, and features. Which model has the larger $R$ from layer 1 to layer 4? Choose **Within 50%** if
> $\max(R_{\mathrm{T}}, R_{\mathrm{R}}) / \min(R_{\mathrm{T}}, R_{\mathrm{R}}) \le 1.50$; otherwise choose the larger ratio.
>
> Transformer · RNN · Within 50%

## Slide 8 — Problem 2: RNNs vs Transformers, depth

![Slide 8 — Problem 2: RNNs vs Transformers, depth](../images/12-architecture-stability-depth-time-quiz/slide-8.jpg)

Answer to (a): The stream norm growth is comparable for both

Implication: the phenomena of activations growing over depth is not specific to attention, maybe later layers simply want to contribute
more

**Figure**, "(a) Defaults: layer 4 relative to layer 1" (the upper panel of a two-panel figure whose lower panel is on slide 11). y
"RMS / layer-1 RMS", linear, ticks 1.0 to 2.5; x "Complete block", 1 to 4. Two series:

- "Transformer (.003)", blue circles: 1.0, about 1.24, about 1.61, 1.95 (labelled "1.95×").
- "Modern tanh (.001)", orange circles: 1.0, about 1.43, about 1.91, 2.29 (labelled "2.29×").

*Printed slip:* "the phenomena" means "the phenomenon".

## Slide 9 — Problem 2: RNNs vs Transformers, depth

![Slide 9 — Problem 2: RNNs vs Transformers, depth](../images/12-architecture-stability-depth-time-quiz/slide-9.jpg)

One interesting ablation is measuring the same quantity for a plain RNN (no MLP’s, residuals, prenorm). Interestingly, after layer 2,
there is no norm growth. This may impact why our plain 4 layer RNN’s were not training well.

**Figure**, "Trained plain four-layer tanh RNN". y "Activation RMS" (the absolute RMS, not the ratio), linear, 0.0 to 1.0; x "Recurrent
layer", 1 to 4. One purple series with printed values: 0.443, 0.845, 0.875, 0.869.

## Slide 10 — Problem 2: RNNs vs Transformers, depth

Part (b): Does the intervention helps transformers more, RNNs more, or neither?

Pasted from the quiz paper (Q2b):

| | Before | After |
| --- | --- | --- |
| (i) | No pre-norm: $x + F(x)$ | Pre-norm: $x + F(N(x))$ |
| (ii) | Pre-norm: $x + F(N(x))$ | Post-norm: $N(x + F(x))$ |
| (iii) | No RoPE | RoPE |

> For each family, compute $I = L^\star_ {\text{before}} - L^\star_ {\text{after}}$ for $L^\star$ as LR-tuned final validation loss. Choose
> **Transformer** if $I_{\mathrm{T}} - I_{\mathrm{R}} \ge .02$ (the transformer benefits more from the intervention), **RNN** if
> $I_{\mathrm{R}} - I_{\mathrm{T}} \ge .02$ (the RNN benefits more from the intervention), and **Similar** if
> $\vert I_{\mathrm{T}} - I_{\mathrm{R}} \vert \lt .02$ (both have similar benefits).

*Printed slip:* "Does the intervention helps" means "Does the intervention help".

## Slide 11 — Problem 2: RNNs vs Transformers, depth

![Slide 11 — Problem 2: RNNs vs Transformers, depth](../images/12-architecture-stability-depth-time-quiz/slide-11.jpg)

Answer to (b): Pre-norm helps transformer more, post-norm hurts transformer more (so RNN is better), RoPE helps transformer more

**Figure**, "(b) Independently tuned on each family’s common grid" (the lower panel of the figure whose upper panel is on slide 8). Grouped
bars; y "Loss gain (before − after)", linear, ticks −0.2 to 0.2, positive meaning the change helped. Two series with every value printed:

| | (i) Add pre-norm | (ii) Add post-norm | (iii) Add RoPE |
| --- | --- | --- | --- |
| Transformer (blue) | +0.105 | −0.216 | +0.139 |
| Modern tanh (orange) | −0.034 | +0.004 | −0.050 |

## Slide 12 — Problem 2: RNNs vs Transformers, depth

![Slide 12 — Problem 2: RNNs vs Transformers, depth](../images/12-architecture-stability-depth-time-quiz/slide-12.jpg)

Reasoning for (i) and (ii): The RNN has natural norm control due to its tanh components (which clamp output between -1, 1). Visualized
below as the empirical quantiles of the tanh components. Therefore, norms have little effect on training stability or loss. Nonetheless,
either norm reduces tanh saturation

**Figure**, three panels of cumulative distribution curves, "Pre-norm", "Post-norm" and "Neither norm". x "Raw tanh output", linear, −1 to 1;
y "Cumulative fraction", linear, 0 to 1. Each panel has four series: Layer 1 (purple), Layer 2 (blue), Layer 3 (orange), Layer 4 (green).
A jump at −1 or +1 is mass saturated there. The embedded image has a second row of panels, "RMS of a token’s tanh vector", which is cut off
the page and appears on no slide. Values about, at outputs −0.5, 0 and +0.5:

*Pre-norm:*

- Layer 1: starts near 0 at −1; about 0.35, 0.50, 0.65; curves up to 1.0 at +1.
- Layer 2: nearly on top of layer 1, starting slightly higher (about 0.05 just right of −1).
- Layer 3: jumps to about 0.3 at −1; about 0.49, 0.53, 0.57; reaches about 0.75 just before +1, then jumps to 1.
- Layer 4: about 0.1 at −1, rising fast; about 0.44, 0.48, 0.52; about 0.85 just before +1.

*Post-norm:*

- Layer 1: an S-curve, 0 until about −0.35, 0.50 at 0, about 1.0 from +0.35; no saturation.
- Layer 2: about 0.15 just right of −1; about 0.41, 0.52, 0.61; about 0.87 just before +1.
- Layer 3: about 0.05 just right of −1; about 0.33, 0.49, 0.64; about 0.92 just before +1.
- Layer 4: about 0.12 just right of −1; about 0.39, 0.53, 0.65; about 0.90 just before +1.

*Neither norm:*

- Layer 1: an S-curve, 0.50 at 0, about 1.0 from +0.35; no saturation.
- Layer 2: a wider S-curve, about 0.07 at −0.5, 0.50 at 0, about 0.94 at +0.5.
- Layer 3: jumps to about 0.45 at −1, stays flat at about 0.46, then jumps from about 0.47 to 1 at +1: fully saturated.
- Layer 4: jumps to about 0.51 at −1, flat at about 0.51, then jumps from about 0.52 to 1 at +1: fully saturated.

## Slide 13 — Problem 2: RNNs vs Transformers, depth

Reasoning for (i) and (ii): From the assignment, you know that pre-norm helps transformers and post-norm hurts transformers. This yields
the final answer

**Figure**: the same three cumulative-distribution panels as slide 12, in the same position (Pre-norm, Post-norm, Neither norm; "Raw tanh
output" against "Cumulative fraction"; layers 1 to 4). See slide 12 for the values.

## Slide 14 — Problem 2: RNNs vs Transformers, depth

![Slide 14 — Problem 2: RNNs vs Transformers, depth](../images/12-architecture-stability-depth-time-quiz/slide-14.jpg)

Reasoning for (iii): RNN’s already have temporal structure so they do not need positional encodings. These are for more important for a
transformer.

**Diagram** of a recurrent network, folded and unfolded. Left, folded: input circle "X" feeds box "h" by an arrow labelled "u"; "h" feeds
output circle "L" by "w"; a loop from "h" back to itself is labelled "v". An arrow labelled "Unfold" leads right to the chain over time:
three boxes "h_t-0", "h_t" and "h_t+1" (as printed), linked left to right by arrows labelled "v", with dots at both ends; each receives its
input ("X_t-0", "X_t", "X_t+1") through "u" and emits a loss through "w". All three loss circles are labelled "L_t-0".

*Printed slips:* "These are for more important" means "far more important". In the diagram, the labels "t-0" stand where $t-1$ would be
expected for the first step, and the three losses, all labelled "L_t-0", would be $L_{t-1}$, $L_t$ and $L_{t+1}$.

## Slide 15 — Problem 3: RNNs vs Transformers, time

![Slide 15 — Problem 3: RNNs vs Transformers, time](../images/12-architecture-stability-depth-time-quiz/slide-15.jpg)

Part (a): Which algorithm corresponds to each loss profile after context removal?

**Figure**, the quiz's context-removal curves. y "Last-target loss increase", linear, 0 to 7; x "Recent input tokens retained, K (BOS also
kept)", logarithmic, labelled 1, 4, 16, 64, 256, 1023, with a further unlabelled point at about 512. A legend headed "Curve" lists A, B, C.
Each curve has a shaded band. Values about, at K = 1, 4, 16, 64, 256, 512, 1023:

- A (purple, dashed, circles): 2.22, 0.74, 0.26, 0.11, 0.02, 0, 0. Band at K = 1 about 1.8 to 2.65.
- B (blue, solid, squares): 6.15, 1.49, 0.48, 0.22, 0.05, −0.01, 0. Band at K = 1 about 5.55 to 6.8.
- C (orange, dash-dot, triangles): 1.90, 0.52, 0.15, 0.02, 0, 0, 0. Band at K = 1 about 1.55 to 2.2.

## Slide 16 — Problem 3: RNNs vs Transformers, time

Answer to (a): B is transformer, A is GRU, C is RNN

Reasoning: Transformers actually leverage their context so they would be hurt the most by removing tokens. RNN’s are horrible at
leveraging context, GRU slightly

**Figure**: the same chart as slide 15 (curve A purple, B blue, C orange; "Last-target loss increase" against $K$). See slide 15 for the
values.

*Printed slip:* the last sentence is unfinished ("GRU slightly"); the slide's text ends there. "slightly less so" or similar is presumably
meant.

## Slide 17 — Problem 3: RNNs vs Transformers, time

![Slide 17 — Problem 3: RNNs vs Transformers, time](../images/12-architecture-stability-depth-time-quiz/slide-17.jpg)

Part (b): Which plot is the gradient of the last token loss with respect to the ith hidden state? What about full sequence loss?

**Figure**, four panels A to D, one purple series each. y "Relative gradient RMS (smoothed sketch)", logarithmic, ticks $10^{-18}$,
$10^{-12}$, $10^{-6}$, $10^0$; x "Token index", linear, ticks 1, 512, 1023.

- A: V-shaped. 1 at token 1, falling to about $10^{-9}$ at 512, rising again to 1 at 1023.
- B: falls throughout, from 1 at token 1 to about $10^{-17}$ at 1023 (about $10^{-9}$ at 512).
- C: the mirror image of B, rising from about $10^{-17}$ at token 1 through about $10^{-9}$ at 512 to 1 at 1023.
- D: flat, 1 at token 1 and then jittering at about 0.3 to 0.5 to the end.

Pasted from the quiz paper (Q3b), below the panels:

> Last-token loss gradient: $L = L_T$ — A · B · C · D
>
> Full-loss gradient: $L = T^{-1} \sum_{s=1}^{T} L_s$ — A · B · C · D

## Slide 18 — Problem 3: RNNs vs Transformers, time

![Slide 18 — Problem 3: RNNs vs Transformers, time](../images/12-architecture-stability-depth-time-quiz/slide-18.jpg)

Answer to (b): The last token loss gradient is exponentially decreasing in distance from last token (C) and the full sequence loss
gradient is flat (D).

**Figure**, "(b) Modern tanh: normalized, smoothed gradients". y "Relative gradient RMS", logarithmic, ticks $10^{-18}$, $10^{-12}$,
$10^{-6}$, $10^0$; x "Token index", linear, 1, 512, 1023. Two series:

- "C: Last-token loss" (purple): about $10^{-17}$ at token 1, $2 \times 10^{-14}$ near 160, $2 \times 10^{-10}$ near 420, $10^{-9}$ near 512,
  $10^{-6}$ near 700, $5 \times 10^{-3}$ near 860, 1 at 1023. It is close to a straight line on the log axis.
- "D: Full loss" (blue): 1 at token 1, then about 0.3 to 0.5 all the way to 1023.

The embedded image has an upper panel, "(a) Matched context-removal curves", that is cropped from the page and appears on no slide. (Its
curves are those of slide 15.)

## Slide 19 — Problem 3: RNNs vs Transformers, time

Reasoning for final token: RNN’s have horrible dependence across time and earlier tokens have little influence on later tokens. Therefore,
the gradient is quite poor. This is much better for GRU, but it’s still far less even than transformer

**Figure**, the top two panels of a two-by-two figure (slide 21 shows its bottom-left panel). y "Final-target loss Input-embedding gradient
RMS", logarithmic. x is the input position, linear; on this page its tick labels and axis title are cut off (they are 1, 512, 1023, "Input
position (1 is BOS)").

*Left, "All three models"*, y ticks $10^{-30}$, $10^{-20}$, $10^{-10}$, $10^{-2}$. Three series with shaded bands:

- Transformer (blue): about $2 \times 10^{-4}$ at the first position, about $10^{-4}$ in the middle, a few times $10^{-2}$ at the end.
- Modern tanh baseline (orange): about $6 \times 10^{-19}$ at the first position, about $10^{-15}$ a fifth of the way along, $10^{-10}$ at
  the middle, rising steadily to cross the other two at about position 900 and end near $10^{-1}$.
- GRU (purple): about $2 \times 10^{-5}$ at the start, about $5 \times 10^{-5}$ in the middle, a few times $10^{-2}$ at the end.

*Right, "Transformer + GRU (zoom)"*, y $10^{-6}$ to $10^{-1}$, one decade per tick. Two noisy series:

- Transformer (blue): about $2 \times 10^{-4}$ at the start, about $10^{-4}$ through the middle with spikes up to about $10^{-3}$, about
  $5 \times 10^{-4}$ near the end, then about $10^{-2}$ at the last position.
- GRU (purple): about $2 \times 10^{-5}$ at the start, lowest (about $10^{-5}$) around position 110, about $3 \times 10^{-5}$ at the middle,
  about $10^{-4}$ at 700, then up to about $3 \times 10^{-2}$ at the last position, the two curves overlapping over the last third.

## Slide 20 — Problem 3: RNNs vs Transformers, time

![Slide 20 — Problem 3: RNNs vs Transformers, time](../images/12-architecture-stability-depth-time-quiz/slide-20.jpg)

Aside: This diagram also reveals that transformers have extra sensitivity to the most recent tokens. It also reveals attention sinks by
squinting at the uptick at index 0 (not clearly visualized, but ~10x bigger gradient for first token)

**Figure**: the same two panels as slide 19 (see there for the values), with two red ellipses drawn on the right panel: a small one at its
left edge, around the thin spike at the first position (reaching a few times $10^{-3}$), and a tall one at its right edge, around the sharp
rise over the most recent tokens.

## Slide 21 — Problem 3: RNNs vs Transformers, time

![Slide 21 — Problem 3: RNNs vs Transformers, time](../images/12-architecture-stability-depth-time-quiz/slide-21.jpg)

Reasoning for sequence: Since we now get to average over all the tokens, the final gradient will depend equally on all of the tokens. This
is straightforward if the loss only depended on the previous token, though it’s true more generally

**Figure**, the bottom-left panel of the figure whose top row is on slides 19 and 20. y "Full-sequence mean loss Input-embedding gradient
RMS", logarithmic, $10^{-6}$ to $10^{-3}$; x "Input position (1 is BOS)", linear, 1, 512, 1023. No legend is on the page; the colours are
those of slide 19's. All three are noisy and flat across positions:

- Modern tanh baseline (orange): about $10^{-4}$ (mostly $5 \times 10^{-5}$ to $1.5 \times 10^{-4}$, spikes to about $2.7 \times 10^{-4}$).
- GRU (purple): about $3 \times 10^{-5}$.
- Transformer (blue): about $2 \times 10^{-5}$.

The bottom-right panel of the embedded figure (the full-sequence zoom on Transformer and GRU) appears on no slide.

## Slide 22 — Problem 4: Pinning residual stream norms

Can we pin the norms of the residual stream after training for a bit and be okay?

Pasted from the quiz paper (Q4):

> **Pin stream norms halfway through training.** At update 4,688 of the LR .003 baseline, fork two continuations. One continues unchanged.
> In the other, after each attention/MLP residual addition $y$, apply
>
> $$y \leftarrow s_j \thinspace y / \mathrm{RMS}(y).$$
>
> where $s_j$ is the mean tokenwise RMS on 16 validation sequences at the fork. Compare this constraint with the unchanged continuation at
> update 9,375. How much does the loss change after this modification? Choose the final loss-regret interval
> $\Delta = L_{\text{changed}} - L_{\text{control}}$.

## Slide 23 — Problem 4: Pinning residual stream norms

![Slide 23 — Problem 4: Pinning residual stream norms](../images/12-architecture-stability-depth-time-quiz/slide-23.jpg)

Answer: The loss gap is 0.0043, so effectively no impact from pinning (choice B)

**Figure**, "Paired continuations from update 4,688", two panels sharing x "Training update", linear, ticks 4688, 6000, 7500, 9375.

*Top:* y "Validation loss", linear, ticks 2.95 to 3.10. Two series that almost coincide:

- "Control" (blue): about 3.112 at the fork, 3.053 at 6,000, 2.99 at 7,500, 2.926 at 9,375.
- "Fixed stream RMS" (purple): the same, except for a brief rise to about 3.128 just after the fork and an end of about 2.931.

*Bottom:* y "Pinned − control loss", linear, ticks −0.02 to 0.02. A green band between the dashed lines at ±0.02 is labelled "Choice B:
little change". One purple series: about 0.017 just after the fork, 0.004 at the next point, within about ±0.002 of zero until about 7,800,
then rising slowly to the end, annotated "Final: +0.0043".

## Slide 24 — Problem 4: Pinning residual stream norms

![Slide 24 — Problem 4: Pinning residual stream norms](../images/12-architecture-stability-depth-time-quiz/slide-24.jpg)

Reasoning: After a certain amount into training, the norms are still changing, but the shape is somewhat stable. Perhaps it’s fine to pin
the norms because the model retains the same expressivity? Earlier plot had larger regret for more time

**Figure**, "Same default run, same four validation sequences" (the upper panel of a figure whose lower panel is on slide 25). y
"Residual-stream RMS", linear, 0 to 40; x "Complete block", 1 to 8. Five series, values about for blocks 1 to 8:

- "Update 0" (orange): 0.6, 1.0, 1.3, 1.5, 1.8, 2.0, 2.2, 2.4.
- "Update 100" (blue): 6.2, 7.6, 8.7, 9.8, 11, 12.2, 13.7, 15.3.
- "Update 4,688" (green): 8.0, 10.1, 12.8, 15.4, 18.5, 24.3, 31.3, 40.1.
- "Update 9,375" (purple): 4.5, 5.6, 7.3, 8.8, 10.7, 14.7, 19.2, 24.3.
- "Init-pinned, final" (black, dashed): lies on top of the "Update 0" curve.

## Slide 25 — Problem 4: Pinning residual stream norms

![Slide 25 — Problem 4: Pinning residual stream norms](../images/12-architecture-stability-depth-time-quiz/slide-25.jpg)

Aside: If you had instead pinned the activation norms to the values at initialization, the model does not train at all (it gets the same
loss as no residuals). Therefore, important to do this part way through training

**Figure**, "Train from scratch: fixed initialization targets versus default" (the lower panel of the figure begun on slide 24). y
"Validation loss", linear, 3 to 7; x "Training update", linear, ticks 0, 2500, 4688, 7500, 9375. Two series:

- "Default control" (blue): about 5.1 at the first evaluation (about update 100), 3.9 near 370, 3.55 near 750, 3.25 at 2,500, 3.11 at
  4,688, 2.99 at 7,500; final value printed, 2.9264.
- "Pin initialization RMS" (purple): flat from about 6.90; final value printed, 6.8746.

## Slide 26 — Problem 5: Residual design

Part (a): How much does loss change if we only have residuals for a block rather than residuals per module?

Pasted from the quiz paper (Q5a):

> **(a) Keep only a whole-block skip (10 points).** The default block has an attention skip and an MLP skip:
>
> $$u = x + A(N_1(x)), \qquad y = u + M(N_2(u)),$$
>
> where $A$ is attention, $M$ is the MLP, and $N_1, N_2$ are RMSNorms. Replace this rule by
>
> $$y = x + M(N_2(A(N_1(x)))),$$

## Slide 27 — Problem 5: Residual design

![Slide 27 — Problem 5: Residual design](../images/12-architecture-stability-depth-time-quiz/slide-27.jpg)

Answer to (a): We incur ~0.1 loss regret (Choice D)

Reasoning: It is interesting this trains at all. The blocks are only two layers, so maybe it is not catastrophic to train each two layer
subnetwork without residuals.

**Figure**, "(a) Whole-block skip: best loss regret +0.0995" (the upper panel of a figure whose lower panel is on slide 29). y "Final
validation loss", linear, ticks 2.95 to 3.10; x "Peak learning rate", logarithmic, ticks .001, .003, .009. Red rings mark each series' best
run. Two series:

- "Default" (blue), five rates: about 3.004 at .00075, 2.948 at .0015, **2.926 at .003** (ringed), 2.944 at .006, 2.963 at .012.
- "Whole-block skip" (purple), three rates: **about 3.026 at .001** (ringed), 3.046 at .003, 3.103 at .009.

## Slide 28 — Problem 5: Residual design

![Slide 28 — Problem 5: Residual design](../images/12-architecture-stability-depth-time-quiz/slide-28.jpg)

Part (b): Which best matches the attention residuals attention pattern for the final layer attending to all previous layers?

**Heatmap**, the quiz's four strips A to D (one row each) over "Source index" 0 to 16. Colour bar "Attention weight", 0% to 60% (light blue
to purple). Every printed cell, in percent:

| Strip | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0.1 | 0.1 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.8 | 1.3 | 1.9 | 2.1 | 3.2 | 4.7 | 6.3 | 10.4 | 12.7 | 55.0 |
| B | 11.7 | 23.3 | 10.5 | 3.4 | 8.9 | 2.5 | 7.5 | 3.1 | 3.9 | 0.6 | 2.3 | 4.0 | 2.3 | 0.4 | 5.9 | 2.1 | 7.6 |
| C | 55.0 | 12.7 | 10.4 | 6.3 | 4.7 | 3.2 | 2.1 | 1.9 | 1.3 | 0.8 | 0.5 | 0.4 | 0.3 | 0.2 | 0.1 | 0.1 | 0.1 |
| D | 7.6 | 2.1 | 5.9 | 0.4 | 2.3 | 4.0 | 2.3 | 0.6 | 3.9 | 3.1 | 7.5 | 2.5 | 8.9 | 3.4 | 10.5 | 23.3 | 11.7 |

B is D reversed.

## Slide 29 — Problem 5: Residual design

![Slide 29 — Problem 5: Residual design](../images/12-architecture-stability-depth-time-quiz/slide-29.jpg)

Answer (b): The correct choice was D, which pays slightly more attention to the later layers

**Figure**, "(b) D: measured final-read attention" (the lower panel of the figure begun on slide 27). Bar chart; y "Attention weight (%)",
linear, 0 to 30; x "Source index" 0 to 16. Bars are coloured by the type of source: Embedding (orange, source 0), Attention (blue, odd
sources), MLP (purple, even sources 2 to 16). Printed values:

| Source | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Weight | 7.6 | 2.1 | 5.9 | 0.4 | 2.3 | 4.0 | 2.3 | 0.6 | 3.9 | 3.1 | 7.5 | 2.5 | 8.9 | 3.4 | 10.5 | 23.3 | 11.7 |

## Slide 30 — Problem 5: Residual design

![Slide 30 — Problem 5: Residual design](../images/12-architecture-stability-depth-time-quiz/slide-30.jpg)

Reasoning: in the assignment, you might have built a heatmap that shows you this relationship across all of the layers

For all the later layers, there is more attention to the latest layer instead of the earliest layer. One intuition: later layers already
contain earlier layers

**Heatmap**, "Full learned attention across depth". Rows, "Read before this operation": A1, M1, …, A8, M8, Final (A is an attention branch,
M an MLP branch). Columns, "Source: embedding or raw branch output": Embed, A1, M1, …, A8, M8. Colour bar "Mean routing probability", 0.0 to
1.0. Each row reads only earlier sources, so the matrix is lower-triangular. The "Final" row is outlined in red; it is strip D of slide 28.
Every printed cell, in percent:

| Read | Embed | A1 | M1 | A2 | M2 | A3 | M3 | A4 | M4 | A5 | M5 | A6 | M6 | A7 | M7 | A8 | M8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 100.0 | | | | | | | | | | | | | | | | |
| M1 | 94.4 | 5.6 | | | | | | | | | | | | | | | |
| A2 | 26.3 | 31.4 | 42.3 | | | | | | | | | | | | | | |
| M2 | 16.0 | 42.2 | 22.6 | 19.2 | | | | | | | | | | | | | |
| A3 | 18.8 | 12.6 | 23.4 | 25.3 | 19.9 | | | | | | | | | | | | |
| M3 | 14.5 | 18.4 | 15.0 | 7.4 | 15.5 | 29.1 | | | | | | | | | | | |
| A4 | 18.1 | 4.1 | 11.4 | 8.9 | 13.7 | 12.4 | 31.4 | | | | | | | | | | |
| M4 | 10.1 | 20.7 | 12.8 | 4.7 | 8.9 | 9.3 | 13.2 | 20.2 | | | | | | | | | |
| A5 | 15.3 | 3.2 | 10.9 | 3.9 | 9.1 | 5.4 | 16.9 | 17.4 | 17.9 | | | | | | | | |
| M5 | 9.6 | 9.8 | 13.6 | 3.3 | 6.8 | 2.8 | 9.7 | 6.8 | 11.2 | 26.5 | | | | | | | |
| A6 | 11.6 | 1.6 | 7.9 | 2.9 | 6.2 | 4.4 | 11.5 | 11.7 | 8.3 | 13.4 | 20.5 | | | | | | |
| M6 | 10.0 | 4.9 | 9.0 | 1.8 | 4.3 | 3.6 | 7.3 | 3.7 | 7.3 | 14.6 | 15.4 | 18.2 | | | | | |
| A7 | 11.4 | 2.1 | 8.8 | 2.7 | 4.7 | 2.9 | 6.8 | 5.2 | 5.6 | 6.1 | 10.9 | 11.2 | 21.6 | | | | |
| M7 | 8.5 | 6.1 | 10.3 | 1.5 | 4.1 | 2.0 | 5.2 | 2.4 | 5.8 | 9.2 | 11.5 | 5.2 | 14.5 | 13.7 | | | |
| A8 | 7.4 | 3.6 | 13.6 | 4.3 | 4.8 | 2.6 | 6.9 | 4.5 | 4.8 | 4.7 | 5.5 | 5.4 | 10.5 | 13.6 | 7.9 | | |
| M8 | 7.6 | 2.9 | 7.6 | 0.9 | 2.5 | 2.3 | 2.8 | 1.0 | 4.0 | 5.5 | 7.5 | 3.3 | 10.3 | 5.7 | 12.0 | 23.9 | |
| Final | 7.6 | 2.1 | 5.9 | 0.4 | 2.3 | 4.0 | 2.3 | 0.6 | 3.9 | 3.1 | 7.5 | 2.5 | 8.9 | 3.4 | 10.5 | 23.3 | 11.7 |

## Slide 31 — Problem 6: Changing the recurrent update

Part (a): Rank the following recurrent updates

Pasted from the quiz paper (Q6a):

> **(a) Rank four designs (12 points).** Let $c_t = \tanh(W x_t + U h_{t-1} + b)$.
>
> - **A:** Modern tanh baseline, $h_t = c_t$,
> - **B:** Time residual, $h_t = h_{t-1} + c_t$,
> - **C:** Normalized time residual, $s_t = h_{t-1} + c_t$, $h_t = s_t \Big/ \sqrt{\frac{1}{512} \sum_{j=1}^{512} s_{t,j}^2 + 10^{-5}}$,
> - **D:** Full GRU, update below.
>
> The full GRU update is
>
> $$r_t = \sigma(W_r x_t + U_r h_{t-1} + b_r),$$
>
> $$z_t = \sigma(W_z x_t + U_z h_{t-1} + b_z),$$
>
> $$\tilde{h}_ t = \tanh(W_h x_t + U_h (r_t \odot h_{t-1}) + b_h),$$
>
> $$h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_ t.$$

## Slide 32 — Problem 6: Changing the recurrent update

![Slide 32 — Problem 6: Changing the recurrent update](../images/12-architecture-stability-depth-time-quiz/slide-32.jpg)

Answer to part (a): GRU < RNN < normed time residual < time residual

(The order is from lowest, best, loss to highest.)

**Figure**, "(a) Shared LR grid; rings mark each design’s best run". y "Final validation loss", linear, 3 to 7; x "Peak learning rate",
logarithmic, .001, .002, .004. Four series, values about at the three rates:

- "A: Modern tanh" (orange): 3.52, 3.52, 3.68; best at .002.
- "B: Time residual" (red): 5.48, 5.74, 6.84; best at .001.
- "C: Normalized time residual" (blue): 3.58, 3.56, 3.61; best at .002.
- "D: GRU" (purple): 3.27, 3.21, 3.18; best at .004.

Below the chart, a table:

| Design | Best LR | Best final loss |
| --- | --- | --- |
| A: Modern tanh baseline | 0.002 | 3.5160 |
| B: Time residual | 0.001 | 5.4757 |
| C: Normalized time residual | 0.002 | 3.5565 |
| D: GRU | 0.004 | 3.1813 |

The embedded image goes on to a panel "(b)", off this page; that panel is shown on slide 38.

## Slide 33 — Problem 6: Changing the recurrent update

![Slide 33 — Problem 6: Changing the recurrent update](../images/12-architecture-stability-depth-time-quiz/slide-33.jpg)

Reasoning: Adding residuals would lead to accumulation in hidden state norm over time

**Figure**, two panels, "Modern tanh baseline" and "Time residual": the first two panels of the top row of a three-by-three figure. y "State
RMS", logarithmic, $10^0$ to $10^3$ (the axis extends a little below 1); x is the input position, linear, with three ticks whose labels are
off the page (1, 512, 1023). Four series: Layer 1 (purple), Layer 2 (blue), Layer 3 (orange), Layer 4 (green).

*Modern tanh baseline*, all flat:

- Layer 1: about 0.72.
- Layer 2: about 0.75.
- Layer 3: about 0.93.
- Layer 4: about 0.90.

*Time residual:* all four layers lie almost on top of one another, rising from about 1 at the first position to about 500 at the middle and
about 1,000 at position 1023 (growth roughly proportional to position).

The third panel of this row ("Normalized time residual", flat at 1) and the figure's whole middle row ("State gradient RMS") appear on no
slide.

## Slide 34 — Problem 6: Changing the recurrent update

Reasoning: However, as we discussed for transformers, this would result in larger gradients for earlier time steps. This can result in
crazy unstable gradients for this architecture (vanishing for default, exploding for time residuals)

**Figure**, the first two panels (Modern tanh baseline on the left, Time residual on the right; the panel titles are off the page) of the
bottom row of the figure begun on slide 33. y "Tanh-input gradient RMS", logarithmic, ticks $10^{-30}$, $10^{-20}$, $10^{-10}$, $10^{-2}$,
with $10^{-30}$ the floor of the plot; x "Input position", linear, 1, 512, 1023. Layer colours as on slide 33.

*Left (Modern tanh baseline):*

- Layer 1 (purple): about $10^{-19}$ at position 1, $10^{-11}$ at 512, $10^{-4}$ near 900, $10^{-2}$ at 1023.
- Layer 2 (blue): about $10^{-19}$ at position 1, $10^{-11}$ at 512, a little below layer 1 after that, meeting it at the end.
- Layer 3 (orange): at the floor until about position 930, then rising almost vertically.
- Layer 4 (green): at the floor until about position 970, then rising almost vertically.

*Right (Time residual):*

- Layer 1 (purple): jumps between the floor and about $10^{-4}$ to $10^{-3}$ in dense spikes over roughly the first 210 positions, then at
  the floor.
- Layer 2 (blue): hidden behind the other curves.
- Layer 3 (orange) and Layer 4 (green): nonzero only in the first 20 or so positions, then at the floor.

## Slide 35 — Problem 6: Changing the recurrent update

![Slide 35 — Problem 6: Changing the recurrent update](../images/12-architecture-stability-depth-time-quiz/slide-35.jpg)

Reasoning: Normalization would fix the gradient stability.

**Figure**, all three panels of the bottom row of the figure begun on slide 33 (titles off the page): Modern tanh baseline, Time residual,
Normalized time residual. Axes as on slide 34: "Tanh-input gradient RMS", logarithmic, $10^{-30}$ to $10^{-2}$, against "Input position".
The left two panels are those of slide 34. *Third panel (Normalized time residual):*

- Layer 1 (purple): about $10^{-14}$ at position 1, $10^{-11}$ a quarter of the way along, $10^{-8}$ at 512, $10^{-4}$ near 900, $10^{-2}$ at
  1023.
- Layers 3 (orange) and 4 (green): at the floor until about position 900, then rising steeply to about $10^{-4}$ to $10^{-3}$ at the end.
- Layer 2 (blue): not separately visible.

## Slide 36 — Problem 6: Changing the recurrent update

Reasoning: Normalization would fix the gradient stability. It is harder to predict this beforehand, but normalization still hurts
performance. One intuition is that normalization can hurt because it prevents input-dependent norm changes

**Figure**: the same three panels of "Tanh-input gradient RMS" against "Input position" as slide 35 (Modern tanh baseline, Time residual,
Normalized time residual). See slides 34 and 35 for the values.

## Slide 37 — Problem 6: Changing the recurrent update

Part (b): What happens if we took the GRU and tuned a fixed gate rather than learn an input-dependent gate?

Pasted from the quiz paper (Q6b):

> **(b) Fixed versus learned write gate (8 points).** Keep the GRU’s learned reset gate and candidate. Replace its write gate by a constant
> $z$, shared across all channels, layers, and time steps:
>
> $$h_t = (1 - z) h_{t-1} + z \tilde{h}_ t, \qquad h_0 = 0.$$
>
> Train from scratch, tuning $z \in \lbrace 0.0, 0.25, 0.5, 0.75, 1.0 \rbrace$ and LR $\eta \in \lbrace .001, .002, .004 \rbrace$. Compare
> the best $\text{fixed-}z$ model with the full GRU from (a), tuned over the same LR grid. Which interval contains the final validation loss gap
>
> $$\Delta = \min_{z,\eta} L_{\text{fixed}}(z, \eta) - \min_{\eta} L_{\text{GRU}}(\eta)?$$

## Slide 38 — Problem 6: Changing the recurrent update

![Slide 38 — Problem 6: Changing the recurrent update](../images/12-architecture-stability-depth-time-quiz/slide-38.jpg)

Answer to (b): The choice of write gate between 0.25, 0.5, and 0.75 had little impact. However, this significantly underperformed a
data-dependent gate

**Figure**, "(b) Tuned fixed write gate versus full GRU: gap +0.1982". y "Final validation loss", linear, 3 to 7; x "Write gate z", 0.00,
0.25, 0.50, 0.75, 1.00. A green dashed line is "Full GRU (best LR)", at about 3.18. One purple series, the best LR at each $z$, with faint
points for the other rates (the highest about 3.55 at $z = 1$):

- Fixed write gate: about 4.87 at 0.00, 3.38 at 0.25 (ringed in red), 3.39 at 0.50, 3.40 at 0.75, 3.43 at 1.00.

An inset, "Best fixed write gates and learned-gate reference" (y linear, 3.2 to 3.4; x 0.25 to 1.00), shows the same purple series at about
3.380, 3.393, 3.403 and 3.428, the "Full GRU" line at about 3.181, and a red double arrow at $z = 0.25$ labelled "Gap 0.1982".

The embedded image's panel "(a)" above is off this page; it is the chart of slide 32.

## Slide 39 — Problem 6: Changing the recurrent update

![Slide 39 — Problem 6: Changing the recurrent update](../images/12-architecture-stability-depth-time-quiz/slide-39.jpg)

Reasoning: If you track the statistics of the gates, you’ll notice that the model leverages the flexibility quite a bit. Different layers
have different mean values and different inputs have different choices

**Figure**, the top two panels of a three-panel figure (slide 40 shows the third).

*Top, "Mean learned write gate: all 1,000 validation sequences"*: bars; y "Mean write gate z", linear, 0.00 to 1.00; x "Layer". Printed
values: layer 1 0.726, layer 2 0.566, layer 3 0.346, layer 4 0.228. A red dashed line at .25 is "Best fixed write gate: .25".

*Bottom, "Input variation at fixed channel and position"*: grouped bars; y "SD of write gate", linear, ticks 0.0 to 0.6; x "Layer". Two
series, values about for layers 1 to 4:

- "All values" (purple): 0.26, 0.34, 0.41, 0.37.
- "Across inputs; fixed position + channel" (blue): 0.25, 0.23, 0.15, 0.11.

## Slide 40 — Problem 6: Changing the recurrent update

![Slide 40 — Problem 6: Changing the recurrent update](../images/12-architecture-stability-depth-time-quiz/slide-40.jpg)

Reasoning: Importantly, the write gate is often 0 or 1, ~40% outside 0.1-0.9). Therefore, its ability to turn on/off is important, not just
its average value.

**Figure**, "Full gate distributions on 64 validation sequences", the third panel of the figure begun on slide 39. y "Fraction per bin",
linear, 0.0 to 0.6; x "Write gate z", linear, 0.0 to 1.0. Four series, values about for the first bin (near 0), the middle and the last bins
(near 1):

- Layer 1 (purple): 0 at the start, near 0.01 in the middle, peaks at about 0.09 near 0.97, 0.08 in the last bin.
- Layer 2 (blue): 0.055, about 0.012, about 0.06.
- Layer 3 (orange): 0.41, near 0, 0.10.
- Layer 4 (green): 0.60, near 0, 0.06.

*Printed slip:* the closing parenthesis has no opening one; "(~40% outside 0.1-0.9)" is presumably meant.

## Slide 41 — Next unit: Capacity

So far, we’ve reasoned about how to maintain stable training and signal propagation in various architectures.

Next unit, we will reason about capacity: how expressive is my model, how much capacity can we get for fixed compute/parameters, and how
can we overcome bottlenecks

We will release the assignment hopefully by tonight.

Reminder: No class on Tuesday!
