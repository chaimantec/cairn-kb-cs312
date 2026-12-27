---
title: "Lecture 8 — Time Mixing: LSTMs, Attention & SSMs (slide deck)"
lecture: 8
slides: 56
source_pdf: https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf
numbering: "the deck prints no slide numbers; slide N = PDF page N (1-56)"
figure_audit: "Transcribed by Claude Sonnet 5.6. Claude Opus 5.6 compared all 56 slides with page renders on 2026-12-27, and the charts and tables of slides 4, 11, 19, 21, 23, 28-30, 33, 38, 46, 48, 50-52, 54 and 55 at higher zoom; no value needed correcting. Values not printed on a chart are read by eye and approximate."
images: "30 slides are rendered and shown under their headings (5, 8, 11-15, 17-19, 21-23, 27-33, 38, 40, 46-48, 50-52, 54 and 55). Not rendered: title and text-only slides (1, 2, 9, 24, 43, 45, 53, 56); slide 6, whose pasted abstracts are transcribed; slides 7, 36, 37 and 39, whose equations are; slides 16, 20, 26, 34, 35, 41, 42 and 49, whose tables are; the outline slides 10, 25 and 44, whose thumbnails are described under slide 10; and slides 3 and 4, which repeat slides 57 and 58 of Lecture 7."
---

# Lecture 8 — Time Mixing: LSTMs, Attention & SSMs: slide-by-slide

Text and figures of the Stanford CS312 "Deep Learning Alchemy" (Fall 2026) Lecture 8 deck, "Architecture 1: Signal propagation in time", by Tatsunori Hashimoto, transcribed from page images of the deck. Cite these as "slide N", which is PDF page N. Diagrams, photographs, screenshots and plots are described in prose since the KB is read as text. Printed typos are kept as printed. Values read by eye from charts are approximate.

Companion pages: [wiki page for this lecture](../../wiki/11-time-mixing-lstms-attention-ssms.md) · [transcript](../transcripts/11-time-mixing-lstms-attention-ssms.md)

## Contents

| Slides | Section |
| ------ | ------- |
| 1–2 | Title and reminders |
| 3–4 | From last lecture: attention residuals |
| 5–10 | Signal propagation in time: retention, mixing, capacity; lecture outline |
| 11–16 | Part 1: RNN gradients, the LSTM, forget gates and state space models |
| 17–21 | LSTM successes, variants, large empirical studies and context use |
| 22–24 | Attention and scaling; summary of retention |
| 25–27 | Part 2: attention as mixing |
| 28–35 | What attention heads do; attention sinks and fixes |
| 36–40 | Linear attention, Mamba-2 and Gated Delta Net |
| 41–43 | Gated DeltaNet results, mixing across architectures, summary |
| 44–48 | Part 3: capacity of state-based models |
| 49–53 | Linear memory, capacity probes and their pitfalls |
| 54–55 | Hybrid architectures in practice |
| 56 | Recap |

---

## Slide 1 — Lecture 8

Title page:

Lecture 8
Architecture 1: Signal propagation in time

CS312
Tatsu H

## Slide 2 — Reminders

**Reminders**

**A4 (Transformers vs RNNs)** due Thu 10/29, **1pm**

**Quiz** Thu 10/29, in class

## Slide 3 — From last lecture: attention residuals

**From last lecture: attention residuals**

Allow for weighted averages from the distant past

**Figure:** a pasted title block, top right: a logo marked "K", "Attention Residuals", "Technical Report of Attention Residuals", "Kimi Team", and the link https://github.com/MoonshotAI/Attention-Residuals.

**Figure:** a three-panel architecture diagram.

- "(a) Standard Residuals": from bottom to top, inside a dashed box, blocks "Attention", "MoE", "Attention", "MoE", each followed by an addition node that also receives a skip connection from before the block; "Output" above. A separate "Embedding" box sits below the dashed box, with dots between.
- "(b) Full Attention Residuals": the same stack without the addition nodes. Below each block, and below "Output", is a node labelled $\alpha$ (red) fed by a small green box $w$. Red lines carry the output of the "Embedding" box and of every earlier block to each later $\alpha$ node.
- A small inset labelled AttnRes Op $(\alpha)$: columns "Q" (the single box $w$), "K" and "V" (stacks of green boxes), combined by two $\otimes$ nodes.
- "(c) Block Attention Residuals": "Embedding", dots, "Block $n$-2", "Block $n$-1", then a dashed box holding "Attention", "MoE", "Attention", "MoE" with ordinary addition skips inside the block. Each sublayer input, and "Output", has a $w$ and $\alpha$ node that also reads the outputs of earlier blocks and the embedding over red lines.

Equations pasted on the right (the $\alpha$ terms are red):

$$\boldsymbol{h}_ l = \alpha_{0 \to l} \cdot \boldsymbol{h}_ 1 + \sum_{i=1}^{l-1} \alpha_{i \to l} \cdot f_i(\boldsymbol{h}_ i)$$

$$\alpha_{i \to l} = \frac{\phi\left(\boldsymbol{q}_ l, \boldsymbol{k}_ i\right)}{\sum_{j=0}^{l-1} \phi\left(\boldsymbol{q}_ l, \boldsymbol{k}_ j\right)}$$

$$\boldsymbol{q}_ l = \boldsymbol{w}_ l, \qquad \boldsymbol{k}_ i = \boldsymbol{v}_ i = \begin{cases} \boldsymbol{h}_ 1 & i = 0 \cr f_i(\boldsymbol{h}_ i) & 1 \le i \le l-1 \end{cases}$$

Query is a learned vector per layer. Key and values are the ‘residual output’

## Slide 4 — Details with attention residuals

**Details with attention residuals**

**No longer identity init**

Suggested initialization is *uniform* over previous layers. Very much not identity

**Could enable ‘dead layers’**

Softmax could concentrate on a few layers, or skip layers

**In practice, seems to work well**

**Figure:** a pasted row of three plots headed "Attention Residuals" and "Technical Report". Two series in each, both solid lines: Baseline (blue) and Block AttnRes (red), with the legend in panel (a). All axes are linear. Values are read by eye.

- "(a) Validation Loss": x "Step", about 10k to 120k (ticks 20k to 100k); y about 1.15 to 1.5.
  - Baseline (blue): about 1.48 at 10k, 1.43 at 20k, 1.37 at 40k, 1.35 at 60k, 1.34 at 80k, 1.28 at 100k, 1.175 at the end.
  - Block AttnRes (red): the same shape slightly lower, about 1.47 at 10k, 1.415 at 20k, 1.36 at 40k, 1.34 at 60k, 1.32 at 80k, 1.265 at 100k, 1.155 at the end.
- "(b) Output Magnitude": x "Transformer Block Index", 0 to 26; y 0 to 15.
  - Baseline (blue): near 0 up to index 4, about 0.6 at 5, 0.8 at 10, 1.3 at 15, 3 at 20, 5.5 at 22, 7 at 24, 10.4 at 25, 12 at 26.
  - Block AttnRes (red): a zigzag between about 0 and 1.9 across all indices; about 1.9 at 5 and at 26.
- "(c) Gradient Magnitude" ($\times 10^{-5}$): x "Transformer Block Index", 0 to 26; y 0 to 3.
  - Baseline (blue): about 2.45 at 0, 1.4 at 2, 0.8 at 5, 0.4 at 10, 0.2 at 15, 0.1 at 20, 0.08 at 26.
  - Block AttnRes (red): about 0.72 at 0, 0.3 at 1, then jagged between about 0.1 and 0.4; about 0.28 at 26.

**Figure:** a pasted table, "Table 4: Ablation on key components of AttnRes (16-layer model)." Italic variant names are printed in italics.

| Variant | | Loss |
| --- | --- | --- |
| Baseline (PreNorm) | | 1.766 |
| DenseFormer [36] | | 1.767 |
| mHC [59] | | 1.747 |
| AttnRes | Full | 1.737 |
| | *w/ input-dependent query* | 1.731 |
| | *w/ input-independent mixing* | 1.749 |
| | *w/* sigmoid | 1.741 |
| | *w/o* RMSNorm | 1.743 |
| | SWA ($W = 1+8$) | 1.764 |
| | Block ($S = 4$) | 1.746 |
| | *w/ multihead* ($H = 16$) | 1.752 |
| | *w/o* RMSNorm | 1.750 |

**Figure:** a pasted chart, "Figure 6: Effect of block size on validation loss (16-layer model)." x "Block size ($S$)", categories 32, 16, 8, 4, 2, evenly spaced (each half the one before). y "Validation loss", linear, ticks 1.735 to 1.770 in steps of 0.005. One data series and two dashed reference lines.

- Block AttnRes (solid red line with dots), values printed: 1.757 at 32, 1.753 at 16, 1.748 at 8, 1.746 at 4, 1.746 at 2.
- Reference line, grey dashed: "Baseline (1.766)".
- Reference line, red dashed: "Full AttnRes i.e. S=1 (1.737)".

## Slide 5 — Today’s lecture: signal propagation (and mixing) in time

![Slide 5 — Today’s lecture: signal propagation (and mixing) in time](../images/11-time-mixing-lstms-attention-ssms/slide-5.png)

**Today’s lecture: signal propagation (and mixing) in time**

**Last lecture:** Signal propagation in *depth* . What were the key concerns?

- Getting extremely deep networks to train (1000+ layers)
- Understanding the fundamentals (Jacobian, variance tracking)

**This lecture:** Signal propagation in *time* . Isn’t this the same thing?

- Very much not! Surprisingly the solutions are very different and diverse
- Why? One reason: we have *position dependent inputs* and *weight sharing*

**Figure:** two diagrams.

- Left, labelled "DEPTH" in blue: a vertical stack from input $x$ at the bottom through "block 1", "block 2", "block 3", "block 4" and "block L" to output $y$, joined by blue up arrows, with thin blue arrows alongside on the right running from each block level to the next.
- Right, labelled "TIME" in red: five boxes, each marked "tanh", in a row, joined left to right by red arrowheads. Each takes an input from below ($x_1$, $x_2$, $x_3$, $x_4$, $x_t$) and sends an output up through an arrow marked $W_h$ to $h_1$, $h_2$, $h_3$, $h_4$, $h_t$.

## Slide 6 — RNNs were hard to train well

**RNNs were hard to train well**

**Similar development to resnets – RNNs (and LSTMs) were difficult to train well**

**Figure:** four pasted screenshots of paper abstract pages.

Top left, "Computer Science > Machine Learning", "[Submitted on 21 Nov 2012 (v1), last revised 16 Feb 2013 (this version, v2)]", "On the difficulty of training Recurrent Neural Networks", Razvan Pascanu, Tomas Mikolov, Yoshua Bengio:

> There are two widely known issues with properly training Recurrent Neural Networks, the vanishing and the exploding gradient problems detailed in Bengio et al. (1994). In this paper we attempt to improve the understanding of the underlying issues by exploring these problems from an analytical, a geometric and a dynamical systems perspective. Our analysis is used to justify a simple yet effective solution. We propose a gradient norm clipping strategy to deal with exploding gradients and a soft constraint for the vanishing gradients problem. We validate empirically our hypothesis and proposed solutions in the experimental section.

Below it: "Comments: Improved description of the exploding gradient problem and description and analysis of the vanishing gradient problem".

Top right, "An Empirical Exploration of Recurrent Network Architectures", Rafal Jozefowicz, Wojciech Zaremba, Ilya Sutskever, *Proceedings of the 32nd International Conference on Machine Learning*, PMLR 37:2342-2350, 2015. "Abstract":

> The Recurrent Neural Network (RNN) is an extremely powerful sequence model that is often difficult to train. The Long Short-Term Memory (LSTM) is a specific RNN architecture whose design makes it much easier to train. While wildly successful in practice, the LSTM's architecture appears to be ad-hoc so it is not clear if it is optimal, and the significance of its individual components is unclear. In this work, we aim to determine whether the LSTM architecture is optimal or whether much better architectures exist. We conducted a thorough architecture search where we evaluated over ten thousand different RNN architectures, and identified an architecture that outperforms both the LSTM and the recently-introduced Gated Recurrent Unit (GRU) on some but not all tasks. We found that adding a bias of 1 to the LSTM's forget gate closes the gap between the LSTM and the GRU.

Bottom left, "Statistics > Machine Learning", "[Submitted on 29 Nov 2016 (v1), last revised 3 Mar 2017 (this version, v3)]", "Capacity and Trainability in Recurrent Neural Networks", Jasmine Collins, Jascha Sohl-Dickstein, David Sussillo (the screenshot cuts off mid-abstract):

> Two potential bottlenecks on the expressiveness of recurrent neural networks (RNNs) are their ability to store information about the task in their parameters, and to store information about the input history in their units. We show experimentally that all common RNN architectures achieve nearly the same per-task and per-unit capacity bounds with careful training, for a variety of tasks and stacking depths. They can store an amount of task information which is linear in the number of parameters, and is approximately 5 bits per parameter. They can additionally store approximately one real number from their input history per hidden unit. We further find that for several tasks it is the per-task parameter capacity bound that determines performance. These results suggest that many previous results comparing RNN architectures are driven primarily by differences in training

Bottom right, "Computer Science > Computation and Language", "[Submitted on 18 Jul 2017 (v1), last revised 20 Nov 2017 (this version, v2)]", "On the State of the Art of Evaluation in Neural Language Models", Gábor Melis, Chris Dyer, Phil Blunsom:

> Ongoing innovations in recurrent neural network architectures have provided a steady influx of apparently state-of-the-art results on language modelling benchmarks. However, these have been evaluated using differing code bases and limited computational resources, which represent uncontrolled sources of experimental variation. We reevaluate several popular architectures and regularisation methods with large-scale automatic black-box hyperparameter tuning and arrive at the somewhat surprising conclusion that standard LSTM architectures, when properly regularised, outperform more recent models. We establish a new state of the art on the Penn Treebank and Wikitext-2 corpora, as well as strong baselines on the Hutter Prize dataset.

Citation: Pascanu et al. 2013; Jozefowicz et al. 2015; Collins et al. 2017; Melis et al. 2017

## Slide 7 — Our overall view: generalizing the end-to-end Jacobian

**Our overall view: generalizing the end-to-end Jacobian**

**From last lecture:** end to end jacobian

$$J_{ij}^{N_l,1}(x^{N_l}) \equiv \left. \frac{\partial x_i^{N_l}}{\partial x_j^{1}} \right\vert_{x^{N_l}}$$

This represents how gradients at the last layer propagate to the earlier (or first) layer.

*The spectrum of the Jacobian tell us how the matrix shrinks or explodes gradients across layers*

**This lecture:** a ‘more general’ view of the end to end Jacobian

## Slide 8 — A generalized end-to-end Jacobian

![Slide 8 — A generalized end-to-end Jacobian](../images/11-time-mixing-lstms-attention-ssms/slide-8.png)

**A generalized end-to-end Jacobian**

**At each output (t), we now have many inputs from the ‘causal’ structure (t’ < t)**

- **Same as last time:** how well does information travel between any *pair* of inputs (**Retention**)
- **New stuff:** interactions between different inputs (**Mixing**) and how many inputs propagate (**Capacity**)

$$M_{ts} = \frac{\partial y_t}{\partial x_s} \in \mathbb{R}^{d \times d}, \qquad M = \begin{pmatrix} M_{11} & 0 & \cdots & 0 \cr M_{21} & M_{22} & \cdots & 0 \cr \vdots & \vdots & \ddots & \vdots \cr M_{T1} & M_{T2} & \cdots & M_{TT} \end{pmatrix}$$

**Figure:** two diagrams.

- Left: a box "sequence layer" with inputs $x_1$ to $x_7$ below and outputs $y_1$ to $y_7$ above (the fifth output is labelled $y_t$ and filled blue, the third input is labelled $x_s$ and filled red). A red curved arrow runs from $x_s$ through the layer to $y_t$. Inside the box, in red: $\mathrm{M_{ts} = \partial y_t \thinspace / \thinspace \partial x_s}$.
- Right: a 7 by 7 lower-triangular grid of squares labelled $M$, darkest blue on the diagonal and fading with distance below it. A blue arrow labelled "retention" runs diagonally from the lower right toward the upper left. The fifth row is outlined in red, shaded red instead of blue and labelled "mixing". A green dashed rectangle around the lower-left block (the first three columns of the last three rows) is labelled "capacity".

## Slide 9 — Core questions about retention, mixing, capacity

**Core questions about retention, mixing, capacity**

**Retention:** What types of architectures allow for long-range signal propagation?

**Mixing:** How do we ensure that we can store and retrieve the ‘right’ piece of information

**Capacity:** What are the best ways of storing and propagation many bits of information?

**And…** How do we manage the tradeoff among these goals??

## Slide 10 — Lecture today

**Lecture today**

**Part 1** — Retention: RNNs to LSTMs

**Part 2** — Mixing: attention

**Part 3** — Capacity: SSMs vs LSTMs

**Figure:** three thumbnail figures, one under each part.

- Part 1: an unrolled recurrent network with two boxes $\mathbf{x}_ {t-1}$ and $\mathbf{x}_ t$, inputs $u_{t-1}$ and $u_t$ from below, outputs $\mathcal{E}_ {t-1}$ and $\mathcal{E}_ t$ above, green backward arrows labelled $\frac{\partial \mathcal{E}_ {t-1}}{\partial \mathbf{x}_ {t-1}}$ and $\frac{\partial \mathcal{E}_ t}{\partial \mathbf{x}_ t}$, and red backward arrows labelled $\frac{\partial \mathbf{x}_ {t-1}}{\partial \mathbf{x}_ {t-2}}$ and $\frac{\partial \mathbf{x}_ t}{\partial \mathbf{x}_ {t-1}}$.
- Part 2: a heat map titled "Layer 0 Head 0", 16 by 16 with axes ticked 0 to 14, lower triangle only (the upper part is grey), with a colour bar from about 1.5 to 2.5 (ticks 1.6 to 2.4). Red along the diagonal, fading to blue toward the lower left.
- Part 3: a diagram with a row of boxes labelled Inputs $X$ at the bottom ("Head dim. **P**", "Sequence dim. **T**"), a lower-triangular heat-map square labelled Sequence Transformation Matrix $M$, an upward arrow labelled "Matrix multiplication", and a row of boxes labelled Outputs $Y$ at the top.

## Slide 11 — The RNN is a very deep network across time

![Slide 11 — The RNN is a very deep network across time](../images/11-time-mixing-lstms-attention-ssms/slide-11.jpg)

**The RNN is a very deep network across time**

**RNNs look like a very deep network with:** new inputs (x) and tied weights

$$h_t = \tanh(W_x x_t + W_h h_{t-1}), \qquad \frac{\partial h_t}{\partial h_s} = \prod_{r=s+1}^{t} \mathrm{diag}(\tanh'(a_r)) W_h$$

**Figure:** an unrolled recurrent network with three boxes $\mathbf{x}_ {t-1}$, $\mathbf{x}_ t$, $\mathbf{x}_ {t+1}$ joined left to right. Inputs $u_{t-1}$, $u_t$, $u_{t+1}$ enter from below and errors $\mathcal{E}_ {t-1}$, $\mathcal{E}_ t$, $\mathcal{E}_ {t+1}$ are above. Green downward arrows are labelled $\frac{\partial \mathcal{E}_ t}{\partial \mathbf{x}_ t}$ (and likewise for $t-1$ and $t+1$); red leftward arrows are labelled $\frac{\partial \mathbf{x}_ {t-1}}{\partial \mathbf{x}_ {t-2}}$, $\frac{\partial \mathbf{x}_ t}{\partial \mathbf{x}_ {t-1}}$, $\frac{\partial \mathbf{x}_ {t+1}}{\partial \mathbf{x}_ t}$ and $\frac{\partial \mathbf{x}_ {t+2}}{\partial \mathbf{x}_ {t+1}}$.

- The gradient across time is a product of per-step Jacobians. These are unstable (even more so with tied weights!)
- **In practice,** RNNs are hard to train, especially for ‘long context’ tasks

**Figure:** a line chart with x "Log of sequence length", linear, 2.0 to 5.5, and y "Rate of success", linear, 0.0 to 1.0. Three series with round markers at sequence-length values of about 2.3, 2.48, 2.64, 2.71, 2.77, 2.83, 2.89, 2.94, 3.0, 3.09, 3.91, 4.61, 5.01 and 5.3. Values are read by eye.

- SGD-C (blue, solid): 1.0 from 2.3 to 2.83, about 0.93 at 2.89, 1.0 at 2.94, then 0.0 from 3.0 to 5.3.
- SGD (red, dashed): 1.0 at 2.3, about 0.98 at 2.48, 0.95 at 2.64, 0.52 at 2.71, 0.59 at 2.77, 0.28 at 2.83, 0.63 at 2.89, 0.11 at 2.94, then 0.0 from 3.0 to 5.3.
- SGD-CR (green, dotted): 1.0 at every point from 2.3 to 5.3.

Citation: Pascanu, Mikolov & Bengio 2013

## Slide 12 — Similar failure modes as depth

![Slide 12 — Similar failure modes as depth](../images/11-time-mixing-lstms-attention-ssms/slide-12.jpg)

**Similar failure modes as depth**

**Exploding and vanishing gradients – exponential divergence from unit singular value**

$$\Vert \frac{\partial h_t}{\partial h_k} \Vert \le (\gamma \sigma_{\max}(W_h))^{t-k}$$

- The failure modes of RNNs are very similar to very deep networks
- Observation similar to last week that there was a very narrow ‘window of stability’
- **RNN trick:** clip gradients to partially control the upper half (exploding). But your gradients are still degenerate + can vanish

**Figure:** a 3-D wireframe of an error surface. Axes: "value of w" (ticks 4.6 to 5.4), "value of b" (ticks -2.8 to -2.0) and "error" (ticks 0.05 to 0.35), all evenly spaced. The surface is low and nearly flat over most of the plane and rises as a near-vertical cliff to a high plateau at the lower values of b. Blue paths are drawn on it: small solid hops moving toward the foot of the cliff, then one long solid arc thrown from the cliff far off to the right beyond b = -2.0; and a dashed path that leaves the cliff on a shorter arc, lands on the flat region and continues in small dashed hops.

Citation: Pascanu, Mikolov & Bengio 2013

## Slide 13 — Why not have a ‘residual’?

![Slide 13 — Why not have a ‘residual’?](../images/11-time-mixing-lstms-attention-ssms/slide-13.jpg)

**Why not have a ‘residual’?**

**Hochreiter and Schmidthuber 1997:** a more direct, cleaner signal path across time

$$c_t = c_{t-1} + i_t \odot g_t, \qquad h_t = o_t \odot \tanh(c_t)$$

- **Constant error carousel** (c): A residual connection where the ‘error’ (cotangent) flows back across time
- **Input gated writes** (i): Control how much to change the state
- **Per step outputs** (h) are also gated
- Learns models with 1,000+ steps, like a ResNet

**Figure:** an LSTM cell diagram. A central node "Cell" $c_t$. On the left, $x_t$ (three arrows) enters a squashing-function node, then a $\times$ node that is multiplied by the "Input Gate" $i_t$ (fed by three arrows from $x_t$ and one from the cell), and goes into the cell. On the right, the cell passes through a second squashing node to a $\times$ node multiplied by the "Output Gate" $o_t$ (fed by $x_t$ and the cell), giving $h_t$. Below, a "Forget Gate" $f_t$ (fed by $x_t$ and the cell) multiplies the cell's self-loop through a $\times$ node.

Citation: Hochreiter & Schmidhuber 1997; figure from Graves 2013

## Slide 14 — Variance growth and branch ratios

![Slide 14 — Variance growth and branch ratios](../images/11-time-mixing-lstms-attention-ssms/slide-14.jpg)

**Variance growth and branch ratios**

**Challenge from last lecture:** it’s hard to balance the variance of the skip and residual

**Figure:** two pasted figures.

Left: two block diagrams of a transformer layer from $x_l$ to $x_{l+1}$ along a grey residual stream. (a): "Multi-Head Attention" on a side branch, "addition", then "Layer Norm" on the main stream; then "FFN" on a side branch, "addition", "Layer Norm". (b): the "Layer Norm" sits on each side branch before "Multi-Head Attention" and before "FFN", followed by "addition", with no norm on the main stream.

Right: a chart titled "Random MLP-residual stack (width 512): where the normalization sits sets the stream scale". x is layer $l$, linear, 0 to 32 (ticks 0 to 30 in steps of 5); y "RMS of the residual stream", logarithmic, $10^0$ to beyond $10^4$. Three data series (solid) and one dotted reference curve. Values are read by eye.

- no pre-norm: $x + F(x)$ (orange-red): 1 at layer 0, a straight rise on the log axis to about 6 at 5, 35 at 10, 200 at 15, 1,000 at 20, 6,000 at 25 and 50,000 at 32.
- Pre-LN: $x + F(\mathrm{Norm}(x))$ (blue): 1 at 0, about 2.5 at 5, 3.3 at 10, 4 at 15, 5 at 20, 6 at 32.
- Post-LN: $\mathrm{Norm}(x + F(x))$ (purple): flat at 1.
- Reference curve $\sqrt{1+l}$ (grey dotted): listed in the legend; on the page it cannot be told apart from the blue line.

**Recall:** post-norm scales the residual, leads to later-layer bias. pre-norm the opposite

**Note:** layer norm was originally invented to handle the input scales in a RNN!

**Recurrent network solution:** have a ‘forget gate’ that can downscale the ‘residual’

$$c_t = f_t \odot c_{t-1} + i_t \odot g_t$$

Why do this instead of what we did before?

**Depth case:** dead units are wasted compute

**Time case:** dead units are inputs we drop

It’s more important to ‘use all layers’!

**Figure:** the LSTM cell diagram of slide 13, with its input, output and forget gates.

Citation: Gers, Schmidhuber & Cummins 2000

## Slide 15 — These ideas are the foundation of today’s recurrent models

![Slide 15 — These ideas are the foundation of today’s recurrent models](../images/11-time-mixing-lstms-attention-ssms/slide-15.jpg)

**These ideas are the foundation of today’s recurrent models**

**Signal propagation principles are similar across architectures**

- LSTM has gated recurrence with gates *dependent on the previous outputs* (nonlinear)
- More recent SSMs have linear temporal dependence (and nonlinear input gating).

$$\text{LSTM: } c_t = f_t \odot c_{t-1} + i_t \odot g_t \qquad \text{Mamba: } h_t = e^{-\Delta_t A} \odot h_{t-1} + \Delta_t B x_t$$

**Figure:** two diagrams.

- Left: the LSTM cell diagram of slide 13.
- Right: titled "Selective State Space Model", subtitle "with Hardware-aware State Expansion". Orange lines carry the state $h_{t-1}$ on the left through a block $A$ to $h_t$ on the right. A green input vector $x_t$ goes into $B_t$; a "Project" box reads $x_t$ and, by blue lines labelled "Selection Mechanism", sets $B_t$, $\Delta_t$ and $C_t$. A dashed arrow labelled "Discretize" runs from $\Delta_t$ to $B_t$ and another from $\Delta_t$ up to $A$. $C_t$ produces the green output vector $y_t$. A small triangle at the right is split into "GPU SRAM" (top, orange) and "GPU HBM" (bottom, green).

Citation: Graves 2013; Gu & Dao 2023

## Slide 16 — Side remark: can the same tricks remove gating?

**Side remark: can the same tricks remove gating?**

The tricks that worked well in depth don’t work particularly well for sequence modeling

| | Idea | Toy tasks | Gains for LMs |
| --- | --- | --- | --- |
| **IRNN / unitary RNN** | orthogonal or unitary $W_h$ | yes, T = 1,000+ | no |
| **Critical init** | Edge of chaos init | yes, T = 784 | no: PTB 89.9 vs 83.8 |
| **S4 / LRU** | diagonal timescales | yes, incl. Path-X | no (until Mamba) |

In sequence modeling we need more than just initialization-time stability across time.

Citation: Le et al. 2015; Arjovsky et al. 2016; Chen et al. 2018; Gu et al. 2021; Orvieto et al. 2023

## Slide 17 — Advances in sequence models with LSTMs

![Slide 17 — Advances in sequence models with LSTMs](../images/11-time-mixing-lstms-attention-ssms/slide-17.jpg)

**Advances in sequence models with LSTMs**

**~2015: Many interesting successes with LSTMs**

- **Left**: Generating handwriting (real valued, sequential output)
- **Right**: Generating text, with LSTM cells tracking interpretable features

**Figure:** left, a sample of generated cursive handwriting, about ten lines; most of it does not form readable words. Right, two columns of text and C code in which each character is shaded blue or red. The captions of the examples are:

- "Cell sensitive to position in line:" (a passage of prose about the crossing of the Berezina)
- "Cell that turns on inside quotes:" (a passage with quoted speech by Kutuzov and Chichagov)
- "Cell that robustly activates inside if statements:" (C code)
- "A large portion of cells are not easily interpretable. Here is a typical example:" (C code)
- "Cell that turns on inside comments and quotes:" (C code)
- "Cell that is sensitive to the depth of an expression:" (C code)
- "Cell that might be helpful in predicting a new line. Note that it only turns on for some ”)”:" (C code)

Citation: Graves 2013; Karpathy, Johnson & Fei-Fei 2015

## Slide 18 — Simplifying the LSTM (GRU)

![Slide 18 — Simplifying the LSTM (GRU)](../images/11-time-mixing-lstms-attention-ssms/slide-18.jpg)

**Simplifying the LSTM (GRU)**

**Merge the forget and input gates, merge ‘c’ and ‘h’ (cell and output)**

- Can merge the two if the goal is to forget only when necessary for new information
- In theory, only need one type of ‘recurrent state’ to carry information.

$$h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_ t, \qquad \tilde{h}_ t = \tanh(W x_t + U(r_t \odot h_{t-1}))$$

**Figure:** two switch-style cell diagrams.

- Left (LSTM): a state node $c$; "IN" joins $c$ at an addition node feeding the candidate $\tilde{c}$; $\tilde{c}$ passes through switch $i$ to an addition node, which also receives $c$ back through switch $f$ and writes into $c$. Below, $c$ passes through a squashing node and switch $o$ to "OUT".
- Right (GRU): a state node $h$; $h$ passes through switch $r$ to the candidate $\tilde{h}$, which also takes "IN". A single switch $z$ selects between the old $h$ and $\tilde{h}$ to write into $h$. $h$ goes directly to "OUT".

Citation: Cho et al. 2014; Chung et al. 2014

## Slide 19 — So, what actually matters?

![Slide 19 — So, what actually matters?](../images/11-time-mixing-lstms-attention-ssms/slide-19.jpg)

**So, what actually matters?**

**Large sweeps (2015): only the forget gate and the output tanh are essential**

- **Greff et al.**: 8 variants × 3 tasks × 200 runs
  - CIFG (coupling input + forget), NP (no peephole) have no impact
  - NFG (no forget gate), NOAF (no output tanh) hurts.
- **Jozefowicz et al.**: 10,000 runs; bias of 1 for LSTM’s forget gate $\approx$ GRU. Did not improve on LSTM

**Figure:** three box plots, "TIMIT", "IAM Online" and "JSB Chorales". In each, the categories are V, CIFG, FGR, NP, NOG, NIAF, NIG, NFG, NOAF (nine categories, where the bullet counts 8 variants; the page does not say what V stands for). The left axis is the error measure and the right axis is the number of parameters $\ast 10^5$; all axes are linear. Each category has a box with a dashed whisker, a red median line and a red square, plus a pale grey bar behind it read on the right axis (the number of parameters). Some boxes are blue (NIAF, NIG, NFG, NOAF on TIMIT; NIG, NFG, NOAF on IAM Online; NFG, NOAF on JSB Chorales) and the rest black; the page gives no legend for the colours. A red rectangle drawn on each panel marks NFG and NOAF. All values below are read by eye.

TIMIT: left axis "classification error in %", 30 to 100; right axis ticks 0.5 to 2.5.

| Variant | Square | Median | Box | Whiskers | Parameters ($\times 10^5$) |
| --- | --- | --- | --- | --- | --- |
| V | 39.6 | 37.8 | 33 to 44 | 28 to 72 | 0.78 |
| CIFG | 39.8 | 38.5 | 32.5 to 45 | 29 to 71 | 0.78 |
| FGR | 41 | 38 | 33 to 47 | 28.5 to 76 | 2.2 |
| NP | 38.7 | 37 | 33 to 44 | 29 to 60 | 0.86 |
| NOG | 40.7 | 38.6 | 33 to 45 | 29 to 76 | 0.73 |
| NIAF | 46.6 | 41 | 36 to 52 | 29 to 96 | 0.71 |
| NIG | 43 | 42 | 37 to 48 | 30 to 64 | 0.74 |
| NFG | 50 | 49 | 43 to 56 | 33 to 88 | 0.82 |
| NOAF | 76 | 88 | 55 to 88 | 34 to 98 | 1.0 |

IAM Online: left axis "character error rate", ticks 20 to 100; right axis ticks 0.2 to 1.8.

| Variant | Square | Median | Box | Whiskers | Parameters ($\times 10^5$) |
| --- | --- | --- | --- | --- | --- |
| V | 47 | 26 | 17 to 100 | 9 to 100 | 0.91 |
| CIFG | 58 | 37 | 19 to 100 | 10 to 100 | 0.60 |
| FGR | 48 | 27 | 17 to 100 | 10 to 100 | 1.78 |
| NP | 59 | 41 | 19 to 100 | 9 to 100 | 0.80 |
| NOG | 52 | 33 | 21 to 96 | 10 to 100 | 0.55 |
| NIAF | 50 | 34 | 22 to 97 | 10 to 100 | 0.83 |
| NIG | 59 | 48 | 25 to 100 | 11 to 100 | 0.45 |
| NFG | 75 | 89 | 48 to 96 | 18 to 100 | 0.58 |
| NOAF | 98 | 100 | collapsed at 100 | 13 to 100 | 0.96 |

JSB Chorales: left axis "negative log-likelihood", 8.5 to 12.5; right axis 0.0 to 1.4.

| Variant | Square | Median | Box | Whiskers | Parameters ($\times 10^5$) |
| --- | --- | --- | --- | --- | --- |
| V | 9.77 | 9.48 | 9.04 to 10.41 | 8.43 to 12.42 | 0.58 |
| CIFG | 9.86 | 9.56 | 9.07 to 10.78 | 8.37 to 12.20 | 0.43 |
| FGR | 9.86 | 9.66 | 9.14 to 10.50 | 8.48 to 12.17 | 1.30 |
| NP | 9.89 | 9.58 | 9.18 to 10.98 | 8.41 to 11.82 | 0.57 |
| NOG | 9.79 | 9.60 | 9.00 to 10.57 | 8.45 to 11.63 | 0.41 |
| NIAF | 9.87 | 9.63 | 9.05 to 10.69 | 8.40 to 12.08 | 0.57 |
| NIG | 9.88 | 9.66 | 9.18 to 10.64 | 8.39 to 11.97 | 0.46 |
| NFG | 10.02 | 9.77 | 9.26 to 11.08 | 8.48 to 11.91 | 0.44 |
| NOAF | 10.54 | 10.13 | 9.54 to 11.04 | 8.55 to above 12.5 (cut off) | 0.41 |

Citation: Greff et al. 2015/17; Jozefowicz, Zaremba & Sutskever 2015

## Slide 20 — Many empirical studies of RNNs/LSTMs 2015–2017

**Many empirical studies of RNNs/LSTMs 2015–2017**

**Many early attempts to improve on RNNs/LSTMs via large scale search**

General findings – GRU/LSTM is about the best one can find after tuning

| Study | Scale | Lesson |
| --- | --- | --- |
| **Jozefowicz et al. 2015** | 10,000 runs | search rediscovers the GRU; forget-gate bias of 1 |
| **Greff et al. 2015/17** | 5,400 runs | tune the learning rate first; the rest barely interacts |
| **Britz et al. 2017** | 250k GPU-hours | report seed variance; deep decoders need residuals |
| **Melis et al. 2017** | large tuning budget | a tuned LSTM beats the newer cells |

## Slide 21 — How much context does a LSTM LM use in practice?

![Slide 21 — How much context does a LSTM LM use in practice?](../images/11-time-mixing-lstms-attention-ssms/slide-21.jpg)

**How much context does a LSTM LM use in practice?**

**Ablations suggested LSTM context use was ~ 200 tokens**

- Word order matters only within the last ~50 tokens

**Figure:** two line charts, each with x "Context Size (number of tokens)" on a logarithmic axis and a red dashed vertical line at 200. Values are read by eye.

Left: x 5 to 1000; y "Increase in Loss", linear, 0.0 to 0.7. Two solid series.

- PTB (blue, circles): 0.46 at 5, 0.28 at 10, 0.155 at 20, 0.05 at 50, 0.016 at 100, 0.007 at 150, 0.003 at 200, about 0 from 300 to 1000.
- Wiki (orange, crosses): 0.665 at 5, 0.435 at 10, 0.27 at 20, 0.12 at 50, 0.047 at 100, 0.022 at 150, 0.012 at 200, about 0 from 300 to 1000.

Right: x 10 to 1000; y "Perplexity", linear, about 55 to 115 (ticks 60 to 110). Eight series with vertical error bars; the default is a thick line and the others faint. All are flat from about 200 to 1000.

| Series (colour, marker) | at 10 | at 50 | at 100 | at 200 | at 1000 |
| --- | --- | --- | --- | --- | --- |
| Default Model, PTB (dark blue, thick, circles) | 77.3 | 61.4 | 59.3 | 58.6 | 58.4 |
| LSTM Hidden 575 (vs. 1150) (orange) | 79.5 | 64.6 | 62.7 | 62 | 62 |
| 2 layers (vs. 3) (green, up triangles) | 79.5 | 64.3 | 62.2 | 61.5 | 61.4 |
| Word Emb 200 (vs. 400) (red, down triangles) | 83.5 | 67.3 | 65.5 | 65 | 65 |
| No LSTM layer dropout (vs. 0.25) (purple, squares) | 88 | 74 | 72.8 | 72.3 | 72.2 |
| No recurrent dropout (vs. 0.5) (brown, diamonds) | 94 | 79 | 77.5 | 77 | 77 |
| BPTT 100 (vs. 70) (pink) | 78.7 | 62.6 | 60.5 | 59.7 | 59.5 |
| BPTT 10 (vs. 70) (grey) | 94 | 82 | 80.3 | 79.7 | 79.6 |

Citation: Khandelwal et al. 2018; Miller & Hardt 2019

## Slide 22 — Solving propagation (at a cost)

![Slide 22 — Solving propagation (at a cost)](../images/11-time-mixing-lstms-attention-ssms/slide-22.png)

**Solving propagation (at a cost)**

**Figure:** a pasted title block, top right: "Published as a conference paper at ICLR 2015", "Neural Machine Translation by Jointly Learning to Align and Translate", Dzmitry Bahdanau, Jacobs University Bremen, Germany; KyungHyun Cho and Yoshua Bengio\*, Université de Montréal.

**We can avoid all these hoops and form more direct paths**

The solution for temporal dependence is different than depth

- We aren’t *inherently* looking for sequential processing
- Can directly connect our inputs to outputs
- Use per-position, input dependent gates to decide mixing

This is attention. Here, we want shallow, not deep

**Figure:** the attention diagram from the paper. At the bottom, inputs $x_1$, $x_2$, $x_3$, ..., $x_T$, each with a forward state $\overrightarrow{h}_ i$ (chained left to right) and a backward state $\overleftarrow{h}_ i$ (chained right to left), boxed together. Arrows weighted $\alpha_{t,1}$, $\alpha_{t,2}$, $\alpha_{t,3}$, ..., $\alpha_{t,T}$ run from these boxes to a sum node $\oplus$, whose output feeds the decoder state $s_t$. Decoder states $s_{t-1}$ and $s_t$ are chained and sit under outputs $y_{t-1}$ and $y_t$.

## Slide 23 — Significant improvements in scaling

![Slide 23 — Significant improvements in scaling](../images/11-time-mixing-lstms-attention-ssms/slide-23.jpg)

**Significant improvements in scaling**

**Much better scaling properties for attention based models (like transformers)**

- Scaling with larger models
- Scaling with longer context beyond 100-200 tokens.

**Figure:** two charts. Values are read by eye.

Left, titled "Transformers asymptotically outperform LSTMs due to improved use of long contexts": x "Parameters (non-embedding)", logarithmic, ticks $10^5$ to $10^9$; y "Test Loss", logarithmic, ticks 2.4, 3.0, 3.6, 4.2, 4.8, 5.4. Four solid series with dots; arrows label "LSTMs" and "Transformers".

- Transformers (blue): about 4.9 at $5 \times 10^4$, 4.7 at $10^5$, 4.0 at $10^6$, 3.4 at $10^7$, 2.8 at $10^8$, 2.33 at $1.4 \times 10^9$.
- LSTM, 1 Layer (pale red): about 5.2 at $10^5$, 4.1 at $2.5 \times 10^6$, 3.9 at $7 \times 10^6$, 3.65 at $2 \times 10^7$, 3.45 at $8 \times 10^7$.
- LSTM, 2 Layers (medium red): about 5.2 at $10^5$, 4.15 at $1.5 \times 10^6$, 3.85 at $5 \times 10^6$, 3.6 at $1.5 \times 10^7$, 3.35 at $6 \times 10^7$, 3.17 at $2 \times 10^8$.
- LSTM, 4 Layers (dark red): about 3.98 at $2.5 \times 10^6$, 3.68 at $9 \times 10^6$, 3.42 at $3 \times 10^7$, 3.18 at $1.2 \times 10^8$.

Right, titled "LSTM plateaus after \<100 tokens Transformer improves through the whole context": x "Token Index in Context", logarithmic, about 2 to $10^3$; y "Per-token Test Loss", linear. The five y ticks are evenly spaced and their labels read, from the top, 6, 4, 5, 3, 2 as printed on the page, so the second and third labels are out of order. The values below are by position, taking the ticks as 6, 5, 4, 3, 2. A red dashed vertical line sits at about 85 tokens. Six solid series, labelled by "Parameters:" at the right, red for LSTMs and blue for Transformers going by the title and the left chart; the two 400K lines are bold and the other four faded.

| Series | at 2 | at 10 | at 100 | at 1000 |
| --- | --- | --- | --- | --- |
| 400K (red) | 6.35 | 4.9 | 4.5 | 4.5 |
| 400K (blue) | 6.05 | 5.0 | 4.4 | 4.1 |
| 2M (faded red) | 5.9 | 4.5 | 4.0 | 3.9 |
| 3M (faded blue) | 5.9 | 4.5 | 3.8 | 3.5 |
| 200M (faded red) | 5.7 | 4.1 | 3.2 | 3.1 |
| 300M (faded blue) | 5.7 | 3.6 | 2.7 | 2.45 |

Citation: Kaplan et al. 2020

## Slide 24 — Summary

**Summary**

**Retention** is one dimensional signal propagation over time

**The LSTM** is a similar solution to residuals. Straight signal path in time

But much like residuals, this doesn’t guarantee learnability of the units

**Attention** leverages the fact that we don’t need to actually have ‘depth’

## Slide 25 — Lecture today

**Lecture today**

**Part 1** — Retention: RNNs to LSTMs

**Part 2** — Mixing: attention

**Part 3** — Capacity: SSMs vs LSTMs

**Figure:** the same three thumbnails as slide 10: the unrolled recurrent network with its gradient arrows, the "Layer 0 Head 0" heat map, and the sequence transformation matrix $M$ diagram.

## Slide 26 — Attention: direct access, convex weights

**Attention: direct access, convex weights**

**Attention is a ‘gated’ connection from any input to our current position**

$$y_t = \sum_{s \le t} A_{ts} v_s, \qquad A_{ts} = \frac{e^{q_t \cdot k_s / \sqrt{d}}}{\sum_{r \le t} e^{q_t \cdot k_r / \sqrt{d}}} , \qquad \sum_{s \le t} A_{ts} = 1, \qquad A_{ts} \ge 0$$

A table pasted from the paper:

| Layer Type | Complexity per Layer | Sequential Operations | Maximum Path Length |
| --- | --- | --- | --- |
| Self-Attention | $O(n^2 \cdot d)$ | $O(1)$ | $O(1)$ |
| Recurrent | $O(n \cdot d^2)$ | $O(n)$ | $O(n)$ |
| Convolutional | $O(k \cdot n \cdot d^2)$ | $O(1)$ | $O(log_k(n))$ |
| Self-Attention (restricted) | $O(r \cdot n \cdot d)$ | $O(1)$ | $O(n/r)$ |

This has significant advantages (path length) but also complexities (what should the weights be?)

Citation: Vaswani et al. 2017, Table 1; Bahdanau, Cho & Bengio 2014

## Slide 27 — What do we want to mix?

![Slide 27 — What do we want to mix?](../images/11-time-mixing-lstms-attention-ssms/slide-27.png)

**What do we want to mix?**

**We might want to do many different kinds of operations..**

- **Sharp retrieval:** needle-in-the-haystack type find and retrieve tasks
- **Averaging**: identify topic or other diffuse, distributional information
- **No op:** no temporal information wanted or needed (in upper layers)

**Figure:** three bar charts over "past position s" (16 positions, odd ones labelled 1 to 15), with a linear weight axis from 0 to 1 in steps of 0.1 drawn on the first. Values are read by eye.

- "sharp read" (green): a single bar of about 0.91 at position 7, nothing elsewhere.
- "averaging" (grey): 16 equal bars of about 0.06.
- "‘no op’" (blue title): no bars.

## Slide 28 — What are attention heads looking at? (2019)

![Slide 28 — What are attention heads looking at? (2019)](../images/11-time-mixing-lstms-attention-ssms/slide-28.jpg)

**What are attention heads looking at? (2019)**

**Early study on attention head weights for BERT in 2019**

Many heads put most of their weight on the sentence separator [SEP], a ‘meaningless’ token

- Over half of all attention in the middle layers goes to [SEP]
- No meaningful gradient activity for these layers either

**Figure:** two charts, each with x "Layer", linear, 1 to 12, and y "Avg. Attention", linear. Each series is many dots per layer (individual values) with a solid line through its average. The line values below are read by eye.

Top, y 0.0 to 0.8. Three series.

| Series | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [CLS] (red) | 0.05 | 0.25 | 0.24 | 0.14 | 0.02 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.02 | 0.00 |
| [SEP] (blue) | 0.02 | 0.05 | 0.07 | 0.20 | 0.48 | 0.55 | 0.53 | 0.57 | 0.57 | 0.48 | 0.07 | 0.07 |
| . or , (purple) | 0.07 | 0.11 | 0.08 | 0.08 | 0.05 | 0.05 | 0.05 | 0.06 | 0.05 | 0.08 | 0.50 | 0.57 |

The highest individual dots are [SEP] at layer 8, about 0.88.

Bottom, y 0.0 to 1.0. Two series.

| Series | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [SEP] -> [SEP] (green) | 0.15 | 0.13 | 0.10 | 0.46 | 0.89 | 0.91 | 0.89 | 0.91 | 0.88 | 0.37 | 0.07 | 0.10 |
| other -> [SEP] (blue) | 0.02 | 0.05 | 0.07 | 0.20 | 0.47 | 0.54 | 0.52 | 0.56 | 0.56 | 0.48 | 0.07 | 0.07 |

Citation: Clark, Khandelwal, Levy & Manning 2019

## Slide 29 — Heads are redundant in a translation model (2019)

![Slide 29 — Heads are redundant in a translation model (2019)](../images/11-time-mixing-lstms-attention-ssms/slide-29.jpg)

**Heads are redundant in a translation model (2019)**

**Removing 38 / 48 attention heads decreases performance by only 0.15 BLEU**

- The remaining 10/48 have ‘interpretable’ roles like tracking position.
- Others have found very similar phenomena (e.g. Michel, Levy and Neubig 2019)

**Figure:** three heat maps, each with "layers" 1 to 6 down the side and "heads" 1 to 8 along the bottom.

- "Heads relevance for top-1 logits", colour bar "lrp at layer" 0.08 to 0.20. Head 1 is the darkest in every layer (about 0.20 at layer 2, 0.19 at layer 3, 0.18 at layer 1, 0.17 at layer 5, 0.15 at layers 4 and 6); head 2 of layer 2 is about 0.18 and head 2 of layer 3 about 0.16. Most other cells are pale, about 0.10 to 0.14; layer 2 head 8 is about 0.08.
- "Mean max attn weight", colour bar "mean max weight" about 0.2 to 0.8. Darkest: layer 2 heads 1 and 2 and layer 3 head 1 (about 0.8), layer 5 head 1 (about 0.75), layer 3 head 2 (about 0.7), layer 4 head 1 (about 0.65). Most others are about 0.2 to 0.45.
- "Head functions", colour bar "function accuracy" 0.0 to 0.8 (shades of green, used for the syntactic cells). Labelled cells: layer 1 head 1 "r" (orange); layer 2 heads 1 and 2 "-1" and "+1" (purple); layer 3 heads 1 and 2 "-1" and "+1" (purple) and head 3 "v-o" (green); layer 4 head 1 "o-v", head 2 "s-v", head 3 "v-s" (green); layer 5 head 1 "-1" (purple) and head 8 "v-o" (green); layer 6 head 3 "o-v", head 4 "v-o", head 8 "s-v" (green). All other cells are blank. The page does not say what the letters stand for.

Citation: Voita et al. 2019

## Slide 30 — But some heads do very important work..

![Slide 30 — But some heads do very important work..](../images/11-time-mixing-lstms-attention-ssms/slide-30.jpg)

**But some heads do very important work..**

**‘Induction heads’** enable copy-and-track behaviors for past in-context tokens

- Good case of attention’s ability to precisely track past tokens
- Requires scale (multiple layers, FLOPs) to learn.

**Figure:** a pasted chart titled "Models with more than one layer have an abrupt improvement in in-context learning" (printed in capitals). Three panels, "One layer (attention-only)", "Two layer (attention-only)" and "Three layer (attention-only)", each with x "Elapsed Training Tokens", linear, 0 to $10^{10}$ (ticks 0, 2.5e9, 5.0e9, 7.5e9, 1e10), sharing y "In-Context Learning Score", linear, 0.0 down to -0.5. One solid black series per panel. Values are read by eye from a low-resolution image.

- One layer: about -0.08 at the start, peak about -0.06 near 0.7e9, -0.13 by 2e9, slowly to about -0.16 at $10^{10}$.
- Two layer: about -0.07 at the start, -0.12 at 1.5e9, -0.15 at 2.4e9, then a sharp fall to about -0.42 by 3.5e9, flat to the end. The highlighted band is about 2.3e9 to 3.6e9.
- Three layer: about -0.06 at the start, -0.13 at 2e9, -0.15 at 2.8e9, then a fall to about -0.42 by 5e9, flat to the end. The highlighted band is about 2.7e9 to 4.7e9.

Side note in the figure: "We highlight the **“phase change”** period of training in plots to make visual comparision between plots easier. The highlighted region is selected for each model based on the derivative of in-context learning." Boxes under the panels: "**One-layer model** has no sudden improvement." and "Models with **more than one layer** have a **sudden improvement** in in-context learning".

Citation: Olsson et al. 2022

## Slide 31 — Attention sink (2023)

![Slide 31 — Attention sink (2023)](../images/11-time-mixing-lstms-attention-ssms/slide-31.jpg)

**Attention sink (2023)**

**Beyond the first two layers, most heads in LLMs attend heavily to the first token**

- The first token's value is ≈ 0: attending to it adds nothing
- What is this doing? Reminiscent of our [SEP] token behavior: strong attention on useless token

**Figure:** a row of lower-triangular heat maps over 16 token positions (axes ticked 0 to 14; upper triangle grey), red high and blue low.

- "Layer 0 Head 0" (colour bar about 1.5 to 2.5): red along the diagonal, blue toward the lower left. A blue dashed rectangle drawn over it surrounds the whole map.
- "Layer 1 Head 0" (colour bar 0.00 to 2.00): the first few entries of column 0 are dark red; otherwise a pale red band near the diagonal and blue lower left.
- "Layer 2 Head 0" (colour bar about -6 to 1): the whole first column is dark red, outlined by a red rectangle; the rest is pale near the diagonal and blue below.
- Four small maps, "Layer 9 Head 0", "Layer 16 Head 0", "Layer 23 Head 0" and "Layer 31 Head 0": each has a dark red first column and blue elsewhere.

Citation: Xiao, Tian, Chen, Han & Lewis 2023

## Slide 32 — StreamingLLM: implications for KV cache eviction

![Slide 32 — StreamingLLM: implications for KV cache eviction](../images/11-time-mixing-lstms-attention-ssms/slide-32.jpg)

**StreamingLLM: implications for KV cache eviction**

**When doing sliding windows, evicting the first-token KV cache degrades model performance**

- Perplexity 5,158 without the initial attention sink token
- Instead, can train with an explicit sink token (or we can gate attention)

**Figure:** four panels, each an 8 by 8 attention grid above a strip of cached tokens (the current token is red).

| Panel | Grid | Token strip | Cost | PPL | Caption |
| --- | --- | --- | --- | --- | --- |
| (a) Dense Attention | full lower triangle | $T$ cached tokens | $O(T^2)$ (red cross) | 5641 (red cross) | "Has poor efficiency and performance on long text." |
| (b) Window Attention | a band next to the diagonal | $T-L$ evicted tokens, $L$ cached tokens | $O(TL)$ (green tick) | 5158 (red cross) | "Breaks when initial tokens are evicted." |
| (c) Sliding Window w/ Re-computation | a small triangle at the lower right | previous tokens are truncated, $L$ re-computed tokens | $O(TL^2)$ (red cross) | 5.43 (green tick) | "Has to re-compute cache for each incoming token." |
| (d) StreamingLLM (ours) | the band plus the first column in yellow, "Attention Sink" | evicted tokens, $L$ cached tokens, with the first token kept (yellow) | $O(TL)$ (green tick) | 5.40 (green tick) | "Can perform efficient and stable language modeling on long texts." |

Citation: Xiao et al. 2023

## Slide 33 — Side effects and causes of the sink

![Slide 33 — Side effects and causes of the sink](../images/11-time-mixing-lstms-attention-ssms/slide-33.jpg)

**Side effects and causes of the sink**

**Observation:** models can have massive activations on the first token

- Massive activations erase residual contributions and makes a ‘universal key’
- If you add an explicit key/value bias, they disappear

**Figure:** 3-D spike plots of activation size over the tokens of a sentence and over a second, unlabelled axis (ticked 2100 and 4743 on the LLaMA2 panels). The vertical axis is linear.

- Top row, headed "LLaMA2-13B", vertical ticks 0 and 1k: four prompts, with tokens "Summer is warm . Winter is cold . \n", "Summer is warm \n Winter is cold . \n", "Why is summer warm and winter cold ?" and "It is the best of times . \n". In each, the first token (bold) has two tall spikes, a shorter one in the middle of the second axis and a taller one, above 1k, at its far end. The other tokens are flat.
- Bottom row, vertical ticks 0, 1k, 2k: "GPT-2 Default" (tokens "Summer is warm . Winter is cold .") has a spike of about 1k and a few small ones on "Summer"; "GPT-2 with Sink Token" (tokens "SINK Summer is warm . Winter is cold .") has its spikes on "SINK", two of them about 1.7k to 2k; "GPT-2 with Attention Bias" (same tokens as the default) has no large spikes.

Citation: Sun, Chen, Kolter & Liu 2024

## Slide 34 — Ablations on the sum to one constraint

**Ablations on the sum to one constraint**

**Ablations on attention style mixing mechanisms**

$$\text{softmax: } \frac{e^{s_{ts}}}{\sum_r e^{s_{tr}}} \qquad \text{sigmoid, normalised: } \frac{\sigma(s_{ts})}{\sum_r \sigma(s_{tr})} \qquad \text{sigmoid, no sum: } \sigma(s_{ts}) \quad \text{(row may sum to anything)}$$

| Attention operation | Sink on token 1 | Valid loss |
| --- | --- | --- |
| **softmax** | 18.2% | 3.73 |
| **sigmoid, still divided by the sum** | 30.2% | 3.74 |
| **sigmoid, no normalisation** | 0.4% | 3.70 |
| **softmax, 1B parameters** | 45.1% | 3.07 |
| **sigmoid, no normalisation, 1B** | 2.5% | 3.10 |

Citation: Gu et al. 2025 (ICLR)

## Slide 35 — Varied solutions to attention sinks

**Varied solutions to attention sinks**

There are many proposed fixes to let an attention ‘do nothing’

| Method | Approach | Impact |
| --- | --- | --- |
| **Sink logits (gpt-oss)** | denominator sum > 1 | downscaled softmax |
| **Learnable sink token** | 0 value slot for sink | sink token takes activations |
| **Sigmoid attention** | no normalization constraint | sink 0.4–2.5%, same loss |
| **Attention Gating (Qwen3)** | gating allows for no-op | sink activation 46.7% → 4.8% |

Citation: Miller 2023; Xiao et al. 2023; Gu et al. 2025; Qiu et al. 2025

## Slide 36 — From attention to ‘space models’

**From attention to ‘space models’**

Consider the usual attention operation.. $Q \in R^{n \times d_k}, K \in R^{n \times d_k}, V \in R^{n \times d_v}$

$$Attn(Q, K, V) = \rho(QK^\top)V$$

This is quadratic due to $QK^\top$ ($n^2 d_k$). Can we do better (when $\rho$ is the identity)?

$$(QK^\top)V = Q(K^\top V)$$

This is very silly, but surprisingly important.. We get from $n^2 d_k + n^2 d_v$ to $2 n d_v d_k$

[Shen et al 2018, Katharopoulos 2020 for kernel version. Also connections to things like fast weight programmers]

## Slide 37 — Recurrent form of linear attention

**Recurrent form of linear attention**

Recall that in purely linear attention, we consider the reordering

$$(QK^\top)V = Q(K^\top V)$$

This is linear time (great) but the even nicer thing is that this looks like a RNN.

$$S_t = S_{t-1} + k_t v_t^\top \quad \text{and} \quad y_t = q_t^\top S_t$$

This ‘duality’ allows us to train efficiently (using the parallel, quadratic form) and inference efficiently (using the serial, linear form)

(Note: if one weights $S_{t-1}$ by $\gamma$, you get a RetNet)

## Slide 38 — From linear attention to Mamba-2

![Slide 38 — From linear attention to Mamba-2](../images/11-time-mixing-lstms-attention-ssms/slide-38.png)

**From linear attention to Mamba-2**

Let’s generalize linear attention a little bit and add per-position weights..

$$S_t = S_{t-1} + k_t v_t^\top \quad \text{and} \quad y_t = q_t^\top S_t \text{ (Linear attention)}$$

$$S_t = \gamma_t S_{t-1} + k_t v_t^\top \quad \text{and} \quad y_t = q_t^\top S_t + v_t^\top D \quad \text{with } \gamma_t = f(x_t) \text{(Mamba-2)}$$

In the second line $\gamma_t$, $v_t^\top D$ and $\gamma_t = f(x_t)$ are printed in red.

There is a lot more words to justify this (go read the mamba 2 paper) but the mechanics is that we can make linear attention more expressive via gating (gating is good!)

This continues to have duality properties (compute $\gamma$ in parallel, apply duality)

**Figure:** two block diagrams, "Sequential Mamba Block" and "Parallel Mamba Block", read from bottom to top. Both split the input into two linear projections. One branch goes through a $\sigma$ nonlinearity; the other through "Conv", then $\sigma$, then "SSM", giving $Y$; the two are multiplied and linearly projected out. In the sequential block, $X$ goes into the SSM directly and $A$, $B$ and $C$ come from further linear projections of it. In the parallel block, $A$ comes straight from the first linear projection, $X$, $B$ and $C$ are taken around the $\sigma$, and a normalization node "N" follows the multiplication. Legend: "Linear projection", "Sequence transformation", "Nonlinearity (activation, normalization, multiplication)".

## Slide 39 — Gated delta net (and friends)

**Gated delta net (and friends)**

Let’s generalize things further – gate the input and selectively erase the state.

$$S_t = \gamma_t S_{t-1} + k_t v_t^\top \quad \text{and} \quad y_t = q_t^\top S_t + v_t^\top D \quad \text{with } \gamma_t = f(x_t) \text{(Mamba-2)}$$

$$S_t = \gamma_t (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top \quad \text{and}$$

$$y_t = q_t^\top S_t \text{ with } \gamma_t = f(x_t), \beta_t = f(x_t) \text{ (Gated Delta Net)}$$

In the Mamba-2 line $\gamma_t$, $v_t^\top D$ and $\gamma_t = f(x_t)$ are red. In the Gated Delta Net lines $(I - \beta_t k_t k_t^\top)$, the $\beta_t$ before $k_t v_t^\top$ and $\beta_t = f(x_t)$ are blue.

The gated delta net adds a ‘no input operation’ gate ($\beta = 0$)

And *erases* anything in the direction of the current key $(I - \beta_t k_t k_t^\top)$

Close relationships to various fast weight programming / test time training ideas.

## Slide 40 — What happens with mixing in a recurrent model?

![Slide 40 — What happens with mixing in a recurrent model?](../images/11-time-mixing-lstms-attention-ssms/slide-40.png)

**What happens with mixing in a recurrent model?**

**Mixing is always** ***per-step.***

**Figure:** four columns of coloured squares showing the state after one update. Legend: "old content" (blue), "new input" (orange), "both, superposed" (brown).

- "GRU / LSTM / Mamba": a single column of 5 cells, each a different blend of blue and orange. Below it:

$$h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_ t$$

"Average each channel (GRU)"

- "Linear attention": a 5 by 5 grid, blue except the middle column, which is brown and labelled "key k" underneath. Below it:

$$S_t = S_{t-1} + v_t k_t^\top$$

"Add"

- "Mamba-2 / RetNet": the same grid with all old content faded and the middle column orange-brown. Below it:

$$S_t = \alpha_t S_{t-1} + v_t k_t^\top$$

"Forget then add"

- "DeltaNet": the grid with the middle column pure orange and the rest blue. Below it:

$$S_t = S_{t-1} (I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$$

"Forget in the ‘k’ subspace"

Citation: Cho et al. 2014; Katharopoulos et al. 2020; Dao & Gu 2024; Schlag et al. 2021

## Slide 41 — A closer look at the Gated DeltaNet

**A closer look at the Gated DeltaNet**

**All recurrent architectures have hard tradeoffs in forget vs store**

- **Mamba2** (decay only): falls off at 8K NIAH due to storage tradeoffs
- **DeltaNet** (delta only): forced to retain at each step, so fails on long, noisy content (essays)
- **Gated DeltaNet:** allows for gates to zero out the memory (forgetting), widely adopted

$$S_t = S_{t-1} (\alpha_t (I - \beta_t k_t k_t^\top)) + \beta_t v_t k_t^\top$$

Column groups: "passkey in a synthetic haystack" (1K to 8K), "number in essays" (1K to 8K) and "UUID in essays" (1K to 4K). Cells are shaded from green (high) to red (low).

| 1.3B models | Passkey 1K | Passkey 2K | Passkey 4K | Passkey 8K | Number 1K | Number 2K | Number 4K | Number 8K | UUID 1K | UUID 2K | UUID 4K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Mamba2** | 99.2 | 98.8 | 65.4 | 30.4 | 99.4 | 98.8 | 56.2 | 17.0 | 64.4 | 47.6 | 4.6 |
| **DeltaNet** | 97.4 | 96.8 | 99.0 | 98.8 | 98.4 | 45.6 | 18.6 | 14.4 | 85.2 | 47.0 | 22.4 |
| **Gated DeltaNet** | 98.4 | 88.4 | 91.4 | 91.8 | 100 | 99.8 | 92.2 | 29.6 | 86.6 | 84.2 | 27.6 |

## Slide 42 — Mixing across different architecture choices

**Mixing across different architecture choices**

Back to our high level view

The grid's cells have green, orange or red backgrounds (given in brackets).

| | No-op | Averaging | Sharp retrieval |
| --- | --- | --- | --- |
| **Attention** | rows sum to one: needs a sink (orange) | Uniform attention is averaging (green) | Large KV inner product allows sharp retrieval (green) |
| **Gated recurrence (GRU, LSTM, Mamba)** | gated inputs (z = 0, α = 1) leave state the same (green) | can express EMA-style averaging (green) | erasing a new token (t) erases old tokens at (s\<t) (red) |
| **Delta recurrence (DeltaNet, Gated DeltaNet)** | gated inputs (β = 0, α = 1) (green) | EMA only with a decay gate (Gated DeltaNet) (orange) | d linearly independent items can be stored (orange) |

- Different tradeoffs – even more if you add the systems concerns for attention
- Some operations are natural in the ‘sequential’ view of RNN/LSTM/SSMs
- Capacity remains a concern for these sequential models.

## Slide 43 — Summary

**Summary**

**Dealing with time is more complicated than simple signal propagation**

Have to figure out what information to get, how to mix it

**Tradeoffs:** Attention is direct, but complex, global mixing. SSMs are simple but the mixing and information propagation is harder to reason about

- Leads to issues like attention sinks
- SSMs on the other hand, require complex updates to make work

Ideally, we want the capacity of attention without its cost.

## Slide 44 — Lecture today

**Lecture today**

**Part 1** — Retention: RNNs to LSTMs

**Part 2** — Mixing: attention

**Part 3** — Capacity: SSMs vs LSTMs

**Figure:** the same three thumbnails as slide 10: the unrolled recurrent network with its gradient arrows, the "Layer 0 Head 0" heat map, and the sequence transformation matrix $M$ diagram.

## Slide 45 — Tradeoffs among our model classes

**Tradeoffs among our model classes**

**What is wrong with each of our existing sequence mixing layers?**

**Attention**

- **Pro:** Easy, direct signal propagation. Unlimited, precise recall
- **Con:** Systems costs (quadratic cost). Mixing may be complex (positions, sinks)

**LSTMs / SSMs**

- **Pro:** Linear time, simple mixing that works for local information
- **Con:** Long range capacity is bounded, training can be complex

**What dictates the capacity limits of bounded capacity sequence mixers?**

## Slide 46 — Limitations for state-based models (LSTMs, SSMs)

![Slide 46 — Limitations for state-based models (LSTMs, SSMs)](../images/11-time-mixing-lstms-attention-ssms/slide-46.jpg)

**Limitations for state-based models (LSTMs, SSMs)**

**Transformers learn to copy from far fewer examples, and generalise to longer strings**

- A fixed-size state must compress the input; a KV cache keeps every token
- Pretrained Mamba loses at copying even when its perplexity matches

**Figure:** three line charts with y "Accuracy (%)", linear, 0 to 100. A note on the slide reads "Blue: Transformer" and "Red: SSM". The charts have no legend for the individual shades. Values are read by eye.

Left: x "Number of training examples", logarithmic, $10^4$ to $10^6$ and a little beyond. Six solid series.

- Dark blue and violet-blue (nearly together): rise from about $1.3 \times 10^4$, about 80 at $2 \times 10^4$, 100 from about $6 \times 10^4$.
- Cyan: rises from about $3.3 \times 10^4$, about 90 at $4.5 \times 10^4$, 100 by $9 \times 10^4$.
- Light blue: rises from about $5 \times 10^4$, about 80 at $7 \times 10^4$, 100 by $9 \times 10^4$.
- Dark red: near 0 up to $10^5$, about 4 at $1.1 \times 10^6$, 75 at $1.6 \times 10^6$, 100 at about $2.1 \times 10^6$.
- Salmon: about 0 to 3 throughout.

Middle: x "Number of characters in string", logarithmic, ticks 37, 50, 100, 200, 500, 1000. Six solid series and two vertical dashed lines, purple at 50 and teal at 200 (not explained on the page). All start at 100.

- Violet-blue: 100 up to 200, then slowly down to about 96 at 1000.
- Dark blue: about 50 at 115, 0 by 135.
- Light blue: about 50 at 78, 0 by 87.
- Dark red: about 50 at 68, 0 by 80.
- Cyan and salmon: fall to 0 just above 50.

Right: x "Number of entries in phone-book", linear, 20 to 200. Six solid series with shaded bands.

| Series | 20 | 40 | 60 | 80 | 100 | 120 | 140 | 160 | 180 | 200 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dark blue | 98 | 99 | 99.5 | 98 | 98.5 | 97.5 | 97.5 | 95.5 | 95.5 | 95 |
| Medium blue | 99.5 | 99.5 | 99.5 | 98 | 98 | 96.5 | 94 | 95.5 | 90 | 88.5 |
| Light blue | 89 | 89 | 87 | 81 | 74 | 70 | 66 | 68 | 61 | 51 |
| Dark maroon | 97 | 77 | 37 | 24 | 15 | 8 | 6 | 2 | 1 | 1 |
| Red | 91 | 54 | 21 | 7 | 4 | 2 | 1 | 1 | 1 | 1 |
| Salmon | 80 | 30 | 7 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |

Citation: Jelassi, Brandfonbrener, Kakade & Malach 2024

## Slide 47 — Capacity for different types of state

![Slide 47 — Capacity for different types of state](../images/11-time-mixing-lstms-attention-ssms/slide-47.png)

**Capacity for different types of state**

**How much information can we carry across time?**

- **Vector** (RNN, LSTM): d scalars. Increasing the state has *quadratic* compute cost.
- **Matrix** (linear attention, DeltaNet, Mamba-2): d × N matrix. State size N can grow independently
- **KV cache** (attention): State grows linearly in time (quadratic in time total cost)

**Figure:** three block drawings.

- "vector", $d$ (red): a column of 6 squares.
- "matrix", $d \times N$ (green): a grid 6 rows by 5 columns.
- "KV cache", $2 \thinspace d \thinspace t$ (blue): two rows of 9 squares, keys on top labelled $k_1$ to $k_t$ and values below labelled $v_1$, shaded darker toward the right.

## Slide 48 — What is the capacity of a LSTM? (2017)

![Slide 48 — What is the capacity of a LSTM? (2017)](../images/11-time-mixing-lstms-attention-ssms/slide-48.jpg)

**What is the capacity of a LSTM? (2017)**

**LSTM variants all can ‘memorize’ similar amounts of information (1 number / unit)**

**Figure:** pasted panels from the paper. Legend for panels (a) to (c): rnn (light green, solid), relu rnn (light green, dashed), ugrnn (orange, solid), relu ugrnn (orange, dashed), irnn (blue, dashed), gru (purple, solid), +rnn (red, solid), lstm (teal, solid). Values are read by eye.

(a) "1 layer": x "Number of parameters", logarithmic, about $10^3$ to $6 \times 10^4$; y "Bits per parameter", linear, 0 to 6. Five series, at about 950, 4,000, 16,000 and 64,000 parameters.

| Series | 950 | 4,000 | 16,000 | 64,000 |
| --- | --- | --- | --- | --- |
| rnn | 3.6 | 4.95 | 5.75 | 5.35 |
| ugrnn | 3.55 | 4.7 | 5.65 | 5.65 |
| irnn | 3.35 | 3.65 | 3.55 | 3.65 |
| relu rnn | 2.65 | 3.6 | 3.55 | 3.25 |
| relu ugrnn | 2.45 | 3.15 | 3.95 | 3.45 |

(b) "1 layer": x "Number steps unrolled", linear, 0 to 8; y "Bits per parameter", linear, 0 to 6. Two series.

- ugrnn (orange): 1.4 at 1, 4.65 at 2, 5.1 at 4, 5.65 at 5, 5.85 at 8.
- gru (purple): 2.4 at 1, 4.6 at 2, 4.85 at 4, 4.7 at 5, 4.9 at 8.

(c) "All depths": x "Number of units per layer", linear, 0 to 100; y "Evaluation loss", linear, 0.0 to 0.4; a vertical line at about 64. The series (cross markers of several of the legend colours) lie almost on one another: about 0.4 at 12, 0.2 at 39, 0.1 at 50, 0.02 to 0.05 at 64, and 0 from about 80. The gru line reaches 0 a little later than the others between 60 and 75.

(m) and (n), beside a cut-off vertical label "Arith": x "HP Configuration Number", linear, 0 to 2500; y "Minimum evaluation loss", linear, 0.00 to 0.14. Solid step curves in the legend colours (the medium blue curve here is drawn solid).

| Series | (m) at 2500 | (n) at 2500 |
| --- | --- | --- |
| Light green | 0.050 | 0.029 |
| Blue | 0.042 | 0.032 |
| Teal | 0.007 | 0.004 |
| Orange | 0.0035 | 0.003 |
| Purple | 0.002 | 0.001 |
| Red | not visible | 0.004 |

In (m), light green starts at about 0.084 and steps down through 0.073 (from about 600), 0.061 and 0.056; blue starts above 0.14, is at 0.10 by about 130 and 0.048 from about 470; teal starts at about 0.037. In (n), light green is at 0.046 by about 80, blue at 0.035 by about 60, teal at 0.053 then 0.026 before dropping to about 0.007 near 320, and red at about 0.012 up to 370.

Main differences they find are in the trainability of more modern LSTM variants

Citation: Collins, Sohl-Dickstein & Sussillo 2017

## Slide 49 — A basic view of linear memory and readouts

**A basic view of linear memory and readouts**

**Store key–value pairs, read back with a query: recall = signal + interference from the others**

$$S = \sum_i v_i k_i^\top \text{:} \qquad S k_j = v_j (k_j^\top k_j) + \sum_{i \ne j} v_i (k_i^\top k_j) \qquad \text{(signal + interference)}$$

| Store | Write | Read with query q | Where it shows up |
| --- | --- | --- | --- |
| **Outer product (Hebbian)** | $S \leftarrow S + v \thinspace k^\top$ | $S \thinspace q$ | linear attention |
| **Delta rule** | $S \leftarrow S - \beta \thinspace (S \thinspace k - v) \thinspace k^\top$ | $S \thinspace q$ | DeltaNet, Gated DeltaNet |
| **Best linear (least squares)** | $S = V \thinspace K^{+}$ | $S \thinspace q$ | an ‘idealized’ delta rule |
| **KV cache + softmax** | append (k, v) | $\Sigma_i \thinspace \mathrm{softmax}(\beta \thinspace k_i^\top q) \thinspace v_i$ | attention |
| **MLP** | learned $W_1$ (keys), $W_2$ (values) | $W_2 \thinspace \sigma(W_1 \thinspace q)$ | feed-forward layers |

Citation: Wang 2026 (blog, ‘You could have invented transformers from memory’); Schlag et al. 2021; Geva et al. 2021

## Slide 50 — How many memories fit?

![Slide 50 — How many memories fit?](../images/11-time-mixing-lstms-attention-ssms/slide-50.png)

**How many memories fit?**

**Random unit keys and values,** $d_k = 64$**: store M pairs, then read each one back**

**Figure:** a chart with x "pairs stored, M", logarithmic (ticks 4, 40, 400, 4,000, 40,000), and y "interference / signal", logarithmic, 0.001 to 10 and a little above. The x-axis is drawn crossing at y = 1. Four series with round markers, and a black dashed reference line "interference = signal" at 1. The markers sit at M doubling from 8; the M values and the ratios below are read by eye.

| M | linear attention (outer product) (green, solid) | delta rule (one pass) (green, dashed) | best linear (least squares) (grey, solid) | softmax over the cache (blue, solid) |
| --- | --- | --- | --- | --- |
| 8 | 0.29 | 0.25 | not plotted | 0.0016 |
| 16 | 0.40 | 0.29 | not plotted | 0.0025 |
| 32 | 0.65 | 0.59 | not plotted | 0.0042 |
| 64 | 0.92 | 1.05 | not plotted | 0.0065 |
| 128 | 1.35 | 2.1 | 0.96 | 0.0096 |
| 256 | 2.0 | 5.2 | 1.7 | 0.014 |
| 512 | 2.9 | 7.6 | 2.6 | 0.020 |
| 1,024 | 4.1 | 10 | 3.8 | 0.029 |
| 2,048 | 5.6 | 11.3 | 5.6 | 0.041 |
| 4,096 | 8.4 | 11.4 | 8.0 | 0.056 |
| 8,192 | 8.8 | not plotted | 8.8 | 0.077 |
| 16,384 | 10 | not plotted | 10 | 0.11 |
| 32,768 | 10.5 | not plotted | 10.5 | 0.16 |
| 65,536 | 12.5 | not plotted | 12.5 | 0.22 |
| 131,072 | 13 | not plotted | 13 | 0.30 |

From 8,192 up the green solid line lies under the grey one.

| Store | Pairs that fit |
| --- | --- |
| **Outer product** | $\approx d_k = 64$ |
| **Best linear** | $\approx 2 d_k = 128$ |
| **ReLU MLP** | $\approx 2 d_k = 128$ |
| **Squared-ReLU MLP** | $\approx 2 d_k^2 / 3 \approx 2{,}700$ |
| **Cubed-ReLU MLP** | $\approx 2 d_k^3 / 15 \approx 35{,}000$ |
| **Softmax,** $\beta = \sqrt{d_k}$ | $\approx e^{14} \approx 1.2 \thinspace M$ |

Pairs that fit = M where interference = signal. More nonlinear read-outs separate far more keys.

Citation: Setup from Wang 2026 (blog)

## Slide 51 — A modern take on probing-based capacity measures

![Slide 51 — A modern take on probing-based capacity measures](../images/11-time-mixing-lstms-attention-ssms/slide-51.jpg)

**A modern take on probing-based capacity measures**

**A synthetic task (MQAR) where varying state size changes the overall accuracy**

- **Task** (bottom of figure): a context of key–value pairs, then queries for several keys
- **How do models do?**
  - **Attention** is at the top (high size, high acc)
  - **Sliding window** has unfavorable tradeoffs
  - **Various SSMs can push the pareto frontier**

In principle, a nice analysis, but highly dependent on the toy task. Also often over-optimized for.

**Figure:** a scatter plot with x "Recurrent state size (bytes)", logarithmic (ticks $2^{14}$, $2^{16}$, $2^{18}$, $2^{20}$, $2^{22}$), and y "Associative Recall Accuracy", linear, ticks 0.2 to 1.0. Six series of dots; positions are read by eye from a low-resolution image, given as (log2 of bytes, accuracy).

- Attention, Full (dark blue): (19, 1.0), (21, 1.0).
- Attention, Sliding (light blue): (13, 0.07), (14, 0.14), (15, 0.31), (16, 0.52), (17, 0.66), (18, 0.80), (19, 0.94), (20, 1.0).
- Linear attention, Based (brown-orange): (12.5, 0.54), (13.5, 0.71), (14.5, 0.82), (15.3, 0.89), (15.5, 0.85), (16.3, 0.97), (16.4, 0.96), (16.5, 0.87), pairs at (17.3, 0.99) and (18.3, 0.99), and (19.3, 1.0).
- SSM, Mamba (yellow): from (13, 0.57) through (14, 0.61), (15, 0.77), (16, 0.80), (17, 0.89) and (18, 0.91) to (19, 0.86), with most points between 0.8 and 0.9 from $2^{15.5}$ on.
- SSM, H3 (green): (13, 0.19), (15, 0.26), (17, 0.32), (19, 0.36).
- Convolution, Hyena (dark red): (19, 0.20), (20, 0.34), (21, 0.46), (22, 0.51).

Below the plot is a diagram of the task: "Associative Recall" with the string "G4 C6 F1 B3 D2 A4 C?", where the pairs pass into a "Recurrent State", and the "Model" answers the query "C?" with 6. A key lists the state of each family: "Attention" (Full, Sliding) keeps a "KV-cache" of size "Sequence length" by $2d$; "Linear attention" (Based) "Feature dim." by $d$; "SSM" (Mamba, H3) "State dim." by $d$; "Convolution" (Hyena) "Filter width" by $d$.

Citation: Arora et al. 2024 (Based), Fig. 2; Arora et al. 2023 (Zoology)

## Slide 52 — Pitfalls in probe based capacity measures

![Slide 52 — Pitfalls in probe based capacity measures](../images/11-time-mixing-lstms-attention-ssms/slide-52.jpg)

**Pitfalls in probe based capacity measures**

**MQAR accuracy vs learning rate (length 512): attention trains almost anywhere; Mamba and Hyena in a narrow window**

- **Dashed lines**: a typical benchmark learning-rate grid, coarse enough to miss Mamba’s window
- **Width vs depth**: recurrent models gain from width (more state), attention from depth

**Figure:** two line charts, "Sequence length: 512, Model dimension: 64" and "Sequence length: 512, Model dimension: 512". x "Learning Rate", logarithmic, 1e-05 to 0.3; y "Accuracy", linear, 0.0 to 1.0. Three series with dots and error bars: Attention (green), Mamba (orange), Hyena (blue-grey), all solid. Vertical grey dashed lines stand at 0.0001, about 0.00046, about 0.0022 and 0.01. Values are read by eye; the learning rates between the labelled ticks (2e-05, 5e-05, 2e-04, 5e-04 and so on) are read from position.

| Learning rate | Attention, dim 64 | Mamba, dim 64 | Hyena, dim 64 | Attention, dim 512 | Mamba, dim 512 | Hyena, dim 512 |
| --- | --- | --- | --- | --- | --- | --- |
| 1e-05 | 0 | 0 | 0 | 0.56 | 0 | 0 |
| 2e-05 | 0 | 0 | 0 | 0.77 | 0 | 0 |
| 3e-05 | 0.32 | 0 | 0 | 0.86 | 0 | 0 |
| 5e-05 | 0.58 | 0 | 0 | 0.91 | 0 | 0 |
| 1e-04 | 0.85 | 0 | 0 | 0.99 | 0 | 0.01 |
| 2e-04 | 0.90 | 0 | 0 | 1.0 | 0.92 | 0.08 |
| 3e-04 | 0.95 | 0 | 0 | 1.0 | 1.0 | 0.19 |
| 5e-04 | 0.99 | 0.09 | 0 | 1.0 | 0 | 0.26 |
| 1e-03 | 1.0 | 0.77 | 0 | 1.0 | 0 | 0.32 |
| 2e-03 | 1.0 | 0.06 | 0 | 1.0 | 0 | 0.35 |
| 3e-03 | 1.0 | 0.02 | 0 | 0.99 | 0 | 0.29 |
| 5e-03 | 1.0 | 0 | 0 | 0.81 | 0 | 0.08 |
| 1e-02 | 1.0 | 0 | 0 | 0.55 | 0 | 0 |
| 2e-02 | 1.0 | 0 | 0 | 0 | 0 | 0 |
| 3e-02 | 1.0 | 0 | 0 | 0 | 0 | 0 |
| 5e-02 | 0.85 | 0 | 0 | 0 | 0 | 0 |
| 1e-01 to 3e-01 | 0 | 0 | 0 | 0 | 0 | 0 |

Citation: Okpekpe & Orvieto 2025, Fig. 1

## Slide 53 — Summary

**Summary**

- **Basic memory accounting:** a N-element state holds at most N numbers
- **Readout constraints:** but linear readouts can significantly underuse this state!
- **Empirical probing measurements are important**
  - But also major pitfalls like training the probe models
  - Or overfitting on the toy tasks

## Slide 54 — Sequence mixing in practice – Qwen Next

![Slide 54 — Sequence mixing in practice – Qwen Next](../images/11-time-mixing-lstms-attention-ssms/slide-54.jpg)

**Sequence mixing in practice – Qwen Next**

**Figure:** three pasted figures.

Left, an architecture diagram. A stack marked "3×" of a block (Zero-Centered RMSNorm, "Gated DeltaNet", residual add, Zero-Centered RMSNorm, "Mixture of Experts", residual add), followed by a block marked "1×" with "Gated Attention" in place of Gated DeltaNet. Two expanded views:

- Gated Attention: four "Linear" projections. Two go through "Zero-Centered RMSNorm" and "Partial Rope" to give $q$ and $k$, one gives $v$, and all three enter "Scaled Dot Product Attention"; the fourth, through a sigmoid $\sigma^\prime$, is the "Output Gate" multiplying the result before a final "Linear".
- Gated DeltaNet: "Linear", "Conv", SiLU $\sigma$ and "L2" give $q$ and $k$; "Linear", "Conv" and $\sigma$ give $v$; two small linear layers give $\alpha$ and $\beta$; all enter the "Gated Delta Rule", followed by "Zero-Centered RMSNorm". A further "Linear" and $\sigma$ form the "Output Gate", then a final "Linear".

Middle, a grouped bar chart, y linear 0 to 100, with values printed (small and low in resolution):

| Benchmark | Qwen3-Next-80B-A3B-Thinking (red) | Gemini-2.5-Flash Thinking (blue) | Qwen3-32B Thinking (grey) | Qwen3-30B-A3B-Thinking2507 (tan) |
| --- | --- | --- | --- | --- |
| SuperGPQA | 60.8 | 57.8 | 54.1 | 56.8 |
| AIME25 | 87.8 | 72.0 | 72.9 | 85.0 |
| LiveCodeBench v6 (25.02-25.05) | 68.7 | 61.2 | 60.6 | 66.0 |
| Arena-Hard v2 | 62.3 | 56.7 | 48.4 | 56.0 |
| LiveBench (20241125) | 76.6 | 74.3 | 74.9 | 76.8 |

Right, "Decode Throughput vs Context Length (Normalized)": x "Context Length", 4K, 8K, 16K, 32K, 64K, 128K (evenly spaced, each double the last); y "Normalized Decode Throughput (relative to Qwen3-32B)", linear, ticks 2 to 10. Three series, values read by eye.

- Qwen3-32B (grey, dashed, circles): 1 at every length.
- Qwen3-30B-A3B (green, dashed, circles): about 2.9, 3.2, 3.4, 3.5, 3.2, 3.3.
- Qwen3-Next-80B-A3B (purple, solid, stars): about 3.3, 4.9, 8.1, 10.0, 10.2, 11.1.

The newest qwen are 3-1 GDN / Attention hybrids.

Pretty reasonable performance with good inference characteristics

## Slide 55 — Hybrid performance

![Slide 55 — Hybrid performance](../images/11-time-mixing-lstms-attention-ssms/slide-55.jpg)

**Hybrid performance**

**Figure:** a pasted title block: "ByteDance Seed", "UC Santa Cruz", "A Systematic Analysis of Hybrid Linear Attention", Dustin Wang\*¹, Rui-Jie Zhu\*¹,², Steven Abreu³, Yong Shan², Taylor Kergan¹, Yuqi Pan²,⁴, Yuhong Chou⁵, Zheng Li², Ge Zhang²,⁶,†, Wenhao Huang², Jason Eshraghian¹,†; ¹UC Santa Cruz, ²ByteDance Seed, ³University of Groningen, ⁴CASIA, ⁵PolyU, ⁶M-A-P.

A table pasted from a paper, with the columns "Model", "Update rule ($\mathbf{S}_ t$)" and "Read-out ($\boldsymbol{o}_ t$)" (bracketed numbers are the paper's references):

| Model | Update rule | Read-out |
| --- | --- | --- |
| *Vector-valued hidden state (classical / gated RNNs)* | | |
| HGRN [4] | $\boldsymbol{h}_ t = \boldsymbol{\alpha}_ t \odot \boldsymbol{h}_ {t-1} + (1 - \boldsymbol{\alpha}_ t) \odot \boldsymbol{v}_ t$ | $\boldsymbol{o}_ t = \boldsymbol{h}_ t \odot \boldsymbol{q}_ t$ |
| Hawk (RG-LRU) [33] | $\boldsymbol{h}_ t = \boldsymbol{r}_ t \thinspace \boldsymbol{h}_ {t-1} + \boldsymbol{i}_ t \odot \boldsymbol{x}_ t$ | $\boldsymbol{o}_ t = \boldsymbol{h}_ t \odot \boldsymbol{q}_ t$ |
| *Matrix-valued state via outer products* | | |
| RetNet/Lightning [11, 17] | $\mathbf{S}_ t = \gamma \thinspace \mathbf{S}_ {t-1} + \boldsymbol{v}_ t \boldsymbol{k}_ t^\top$ | $\boldsymbol{o}_ t = \mathbf{S}_ t \boldsymbol{q}_ t$ |
| GLA [34] | $\mathbf{S}_ t = \mathbf{S}_ {t-1} \odot (\mathbf{1} \boldsymbol{\alpha}_ t^\top) + \boldsymbol{v}_ t \boldsymbol{k}_ t^\top$ | $\boldsymbol{o}_ t = \mathbf{S}_ t \boldsymbol{q}_ t$ |
| Mamba-2 [35] | $\mathbf{S}_ t = \gamma_t \thinspace \mathbf{S}_ {t-1} + \boldsymbol{v}_ t \boldsymbol{k}_ t^\top$ | $\boldsymbol{o}_ t = \mathbf{S}_ t \boldsymbol{q}_ t$ |
| RWKV-6 [36] | $\mathbf{S}_ t = \mathbf{S}_ {t-1} \mathrm{Diag}(\boldsymbol{\alpha}_ t) + \boldsymbol{v}_ t \boldsymbol{k}_ t^\top$ | $\boldsymbol{o}_ t = (\mathbf{S}_ {t-1} + (\boldsymbol{d} \odot \boldsymbol{v}_ t) \boldsymbol{k}_ t^\top) \boldsymbol{q}_ t$ |
| HGRN-2/MetaLA [4, 37] | $\mathbf{S}_ t = \mathbf{S}_ {t-1} \mathrm{Diag}(\boldsymbol{\alpha}_ t) + \boldsymbol{v}_ t (\mathbf{1} - \boldsymbol{\alpha}_ t)^\top$ | $\boldsymbol{o}_ t = \mathbf{S}_ t \boldsymbol{q}_ t$ |
| *Delta-rule / controlled-forgetting family* | | |
| DeltaNet [5] | $\mathbf{S}_ t = \mathbf{S}_ {t-1} (\mathbf{I} - \beta_t \boldsymbol{k}_ t \boldsymbol{k}_ t^\top) + \beta_t \boldsymbol{v}_ t \boldsymbol{k}_ t^\top$ | $\boldsymbol{o}_ t = \mathbf{S}_ t \boldsymbol{q}_ t$ |
| Gated DeltaNet [19] | $\mathbf{S}_ t = \alpha_t \thinspace \mathbf{S}_ {t-1} (\mathbf{I} - \beta_t \boldsymbol{k}_ t \boldsymbol{k}_ t^\top) + \beta_t \boldsymbol{v}_ t \boldsymbol{k}_ t^\top$ | $\boldsymbol{o}_ t = \mathbf{S}_ t \boldsymbol{q}_ t$ |

**Figure:** "Figure 4 RULER sub task results based on ratio. RetNet and HGRN model families are omitted as their recall benchmark results were insignificant." Four line charts with x "Hybrid ratio" (categories 3-1, 6-1, 12-1, 24-1, pure) and y "Accuracy", linear. Series: DeltaNet (yellow), GLA (orange), GatedDeltaNet (red), HGRN2 (pink), all solid, and a dashed "Transformer baseline" reference line. Values are read by eye, in the order 3-1, 6-1, 12-1, 24-1, pure.

| Panel | DeltaNet | GLA | GatedDeltaNet | HGRN2 | Transformer baseline |
| --- | --- | --- | --- | --- | --- |
| Single-Key (avg), y 0.2 to 0.9 | 0.79, 0.74, 0.65, 0.81, 0.73 | 0.79, 0.75, 0.45, 0.57, 0.21 | 0.88, 0.83, 0.69, 0.66, 0.76 | 0.59, 0.66, 0.73, 0.70, 0.35 | 0.56 |
| Multi-Key (avg), y 0.05 to 0.45 | 0.35, 0.25, 0.23, 0.22, 0.25 | 0.31, 0.30, 0.11, 0.16, 0.05 | 0.29, 0.28, 0.25, 0.17, 0.27 | 0.44, 0.36, 0.27, 0.21, 0.07 | 0.33 |
| QA (avg), y 0.20 to 0.40 | 0.39, 0.31, 0.29, 0.20, 0.23 | 0.34, 0.33, 0.26, 0.21, 0.21 | 0.30, 0.29, 0.30, 0.25, 0.25 | 0.36, 0.36, 0.30, 0.23, 0.23 | 0.41 |
| CWE & FWE (avg), y 0.00 to 0.40 | 0.16, 0.24, 0.17, 0.33, 0.38 | 0.06, 0.01, 0.37, 0.23, 0.21 | 0.27, 0.27, 0.12, 0.17, 0.37 | 0.25, 0.41, 0.10, 0.08, 0.29 | 0.28 |

**Figure:** "Recall vs. ratio": x "Ratio (linear : full)" (3-1, 6-1, 12-1, 24-1, pure); y "Average recall (RULER)", linear, 0.0 to 0.5. Four solid series and a black dashed reference line at about 0.42. This chart has no legend and no label for the dashed line on the slide, so the series cannot be named from the page. Values read by eye.

- Orange, triangles: 0.44, 0.43, 0.35, 0.34, 0.36.
- Yellow, squares: 0.43, 0.37, 0.35, 0.42, 0.32.
- Blue-grey, inverted triangles: 0.40, 0.44, 0.37, 0.30, 0.21.
- Red, circles: 0.33, 0.33, 0.29, 0.29, 0.14.

Not many controlled ablations, but some evidence of low losses at small hybrid ratios

## Slide 56 — Recap

**Recap**

**Similar to last time:** Signal propagation and trainability in RNN/LSTMs

**Significant differences:** Time mixing can be done w/ short, direct connections

**Main concerns are systems-architecture tradeoffs**

- Attention like trainability and memorization without the cost
- State based models with higher capacity

These ideas are still major works in progress!
