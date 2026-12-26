---
title: Lecture 2 — Hyperparameter Tuning, Scaling Laws & Debugging (slide deck)
lecture: 2
slides: 57
source_pdf: https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf
numbering: "the deck prints no slide numbers; slide N = PDF page N (1-57)"
figure_audit: "Transcribed by Claude Sonnet 5.6. All 57 slides were compared with page renders by Claude Opus 5.6 on 2026-12-27, dense charts at higher zoom. Printed text, tables and slide 9's heatmap had no errors; the descriptions of slides 4, 5, 7, 10-12, 16, 24, 27, 28, 40, 45 and 52 were corrected. Values not printed on a chart are read by eye and approximate."
images: "38 slides are rendered and shown under their headings (4-12, 15-17, 19, 23-31, 34, 35, 38-41, 43, 45, 47-52, 54, 55). Slide 9's image shows the whole embedded heatmap, part of which the PDF page covers with white rectangles. Not rendered: title, logistics, recap and text-only slides (1, 2, 20, 22, 33, 37, 44, 46, 53, 56, 57); slides 18 and 21, which repeat the figures of 12, 16 and 4; and slides 3, 13, 14, 32, 36 and 42, whose tables, equations and title blocks are transcribed exactly below."
---

# Lecture 2 — Hyperparameter Tuning, Scaling Laws & Debugging: slide-by-slide

Text and figures of the Stanford CS312 "Deep Learning Alchemy" (Fall 2026) Lecture 2 deck, by Tatsunori Hashimoto, transcribed from the page images of the PDF. Cite these as "slide N", which is PDF page N. Diagrams, photographs, screenshots and plots are described in prose since the KB is read as text. Printed typos are kept as printed.

Companion pages: [wiki page for this lecture](../../wiki/02-hyperparameter-tuning-scaling-laws-debugging.md) · [transcript](../transcripts/02-hyperparameter-tuning-scaling-laws-debugging.md)

---

## Contents

| Slides | Section |
| ------ | ------- |
| 1–2 | Title and logistics |
| 3–5 | Deep learning as an experimental science; the four parts of the lecture |
| 6–13 | Hyperparameters: what they are, three case studies (DP-SGD, repeated data, optimizers), the Assignment 1 list |
| 14–20 | A learning rate and batch size investigation (Step Law), mental model, vmapping |
| 21–25 | Experimental efficiency, expensive experiments and cheap proxies |
| 26–30 | Scaling laws: history, joint data-model laws, pitfalls |
| 31–33 | What can fail when scaling, scaling hyperparameters, recap |
| 34–40 | Stochasticity: comparing methods, sources of randomness, chaotic systems |
| 41–44 | Spikes in full-batch training, reporting randomness, paired tests, recap |
| 45–49 | Debugging: observables, loss curves and learning rate schedules |
| 50–52 | Internal diagnostics in papers: activations and gradients, pre-norm, QK norm |
| 53–57 | Normal behaviour, a live Marin example, summaries |

---

## Slide 1 — Lecture 2: Basics

Title page:

Lecture 2

Basics

CS312

Tatsu H

## Slide 2 — Logistics

**Assignments**

- A1 out. Due Midnight Monday

**Quiz**

- Q1 on Tuesday during class time.
- Just show up – closed book, no cheatsheet etc.
- We will go over answers right after in class.

**Office hours**

- We will have them for next 2 weeks. See website for when!

## Slide 3 — Deep learning is now an experimental science

Screenshots of two papers.

**Left screenshot:** the title block "GLU Variants Improve Transformer", "Noam Shazeer", "Google", "noam@google.com", "February 14, 2020", followed by its conclusion (the right edge is covered by the second screenshot): "4 Conclusions. We have extended the GLU family of layers and proposed their use in Transformer. In a transfer-lear[ning] setup, the new variants seem to produce better perplexities for the de-noising objective used in pre-train[ing], as well as better results on many downstream language-understanding tasks. These architectures are sim[ple] to implement, and have no apparent computational drawbacks. We offer no explanation as to why th[ese] architectures seem to work; we attribute their success, as all else, to divine benevolence." Bracketed letters are the covered part.

**Right screenshot:** "Do Transformer Modifications Transfer Across Implementations and Applications?" by Sharan Narang*, Hyung Won Chung, Yi Tay, William Fedus, Thibault Fevry†, Michael Matena†, Karishma Malkan†, Noah Fiedel, Noam Shazeer, Zhenzhong Lan†, Yanqi Zhou, Wei Li, Nan Ding, Jake Marcus, Adam Roberts, Colin Raffel (Google Research), with a results table (cut off at the bottom of the slide):

| Model | Params | Ops | Step/s | Early loss | Final loss | SGLUE |
| ----- | ------ | --- | ------ | ---------- | ---------- | ----- |
| Vanilla Transformer | $223M$ | $11.1T$ | 3.50 | $2.182 \pm 0.005$ | 1.838 | 70.97 |
| GeLU | $223M$ | $11.1T$ | 3.58 | $2.179 \pm 0.003$ | 1.838 | **73.67** |
| Swish | $223M$ | $11.1T$ | 3.62 | $2.186 \pm 0.003$ | 1.847 | **72.03** |
| ELU | $223M$ | $11.1T$ | 3.56 | $2.270 \pm 0.007$ | 1.932 | 65.86 |
| GLU | $223M$ | $11.1T$ | 3.59 | $2.174 \pm 0.003$ | **1.814** | **67.86** |
| GeGLU | $223M$ | $11.1T$ | 3.55 | $2.130 \pm 0.006$ | **1.792** | **74.86** |
| ReGLU | $223M$ | $11.1T$ | 3.57 | $2.145 \pm 0.004$ | **1.803** | **73.40** |
| SeLU | $223M$ | $11.1T$ | 3.55 | $2.315 \pm 0.004$ | 1.948 | 66.13 |
| SwiGLU | $223M$ | $11.1T$ | 3.53 | $2.127 \pm 0.003$ | **1.789** | **74.21** |
| LiGLU | $223M$ | $11.1T$ | 3.59 | $2.149 \pm 0.005$ | **1.798** | **73.97** |
| Sigmoid | $223M$ | $11.1T$ | 3.63 | $2.291 \pm 0.019$ | 1.867 | **71.27** |
| Softplus | $223M$ | $11.1T$ | 3.47 | $2.207 \pm 0.011$ | 1.850 | 70.86 |
| RMS Norm | $223M$ | $11.1T$ | 3.68 | $2.167 \pm 0.008$ | **1.821** | **73.73** |
| Rezero | $223M$ | $11.1T$ | 3.51 | $2.262 \pm 0.003$ | 1.939 | 57.21 |
| Rezero + LayerNorm | $223M$ | $11.1T$ | 3.26 | $2.223 \pm 0.006$ | 1.858 | 68.16 |
| Rezero + RMS Norm | $223M$ | $11.1T$ | 3.34 | $2.221 \pm 0.009$ | 1.875 | 65.14 |
| Fixup | $223M$ | $11.1T$ | 2.95 | $2.382 \pm 0.012$ | 2.067 | 55.71 |
| 24 layers, $d_{\text{ff}} = 1536, H = 6$ | $224M$ | $11.1T$ | 3.33 | $2.200 \pm 0.007$ | 1.843 | **72.55** |
| 18 layers, $d_{\text{ff}} = 2048, H = 8$ | $223M$ | $11.1T$ | 3.38 | $2.185 \pm 0.005$ | **1.831** | **74.74** |
| 8 layers, $d_{\text{ff}} = 4608, H = 18$ | $223M$ | $11.1T$ | 3.69 | $2.190 \pm 0.005$ | 1.847 | **72.17** |
| 6 layers, $d_{\text{ff}} = 6144, H = 24$ | $223M$ | $11.1T$ | 3.70 | $2.201 \pm 0.010$ | 1.857 | 70.28 |

## Slide 4 — Experimental sciences have universal skills

![Slide 4 — Experimental sciences have universal skills](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-4.jpg)

A cycle diagram with three nodes and curved arrows:

- "Researcher" (an icon of a person with glasses), with a thought bubble holding a small figure: a grey dot labelled "a lesser known paper", red dots labelled "synthesized notes on the paper" and "synthesized blogpost about the paper", and a horizontal arrow labelled "Step 3: synthesis at scale".
- An arrow labelled "Implement" points from the researcher to "Code" (a screenshot of Python code).
- An arrow labelled "Run experiment" leads from the code down to a results chart, and an arrow labelled "Learning" leads from the chart back up to the researcher.

**Chart:** x axis "Compute (in billions of tokens)", logarithmic, labelled ticks 25, 50, 100; y axis "Test loss (OpenWebText2)", also logarithmic, ticks 2.3 to 2.7 in steps of 0.1. Three series, each with five points; values read by eye at about 17, 25, 42, 84 and 175 billion tokens:

- Black solid, "Baseline": about 2.70, 2.60, 2.53, 2.46, 2.45 (flattens out).
- Red solid, "SBP": about 2.74, 2.64, 2.56, 2.48, 2.37.
- Grey dashed, "Oracle": about 2.69, 2.59, 2.50, 2.41, 2.26.

Bottom:

Deep learning is a lot less like CS, a lot more like biology

Tight experiment loops, learning from and designing experiments are very important

## Slide 5 — Building good basic skills for experimentation

![Slide 5 — Building good basic skills for experimentation](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-5.jpg)

Three columns, each with a heading, a figure and the lecture part(s) it corresponds to:

- "Optimizing the system" — Part 1: Hyperparams
- "Being efficient" — Part 2: Scaling
- "Measuring the right thing" — Part 3: Stochasticity; Part 4: Debugging

**Left figure:** a contour plot of loss with x axis "Learning Rate" (log; labelled $5 \times 10^{-4}$, $10^{-3}$, $5 \times 10^{-3}$) and y axis "Batch Size" (log; labelled $5 \times 10^5$, $10^6$, $5 \times 10^6$), with a colour bar "Loss" from about 2.076 to 2.18 (ticks 2.08 to 2.18 in steps of 0.02). Nested contours (the outer ones run off the plot) are labelled, from the inside out, +0.125%, +0.250%, +0.500%, +1.000%, +2.000%. Legend markers and lines, with approximate (learning rate, batch size) read by eye:

- Red cross, "Global Minimum": about $(1.4 \times 10^{-3}, 1.05 \times 10^6)$.
- Yellow star, "Ours(Step Law)": about $(1.6 \times 10^{-3}, 1.1 \times 10^6)$.
- Cyan triangle, "DeepSeek Law": about $(8 \times 10^{-4}, 1.9 \times 10^6)$.
- Purple square, "Porian Law": about $(2 \times 10^{-3}, 1.85 \times 10^6)$.
- Salmon dashed vertical line, "Microsoft Law": learning rate about $3.5 \times 10^{-4}$.
- Orange dash-dot vertical line, "OpenAI Law": learning rate about $3.4 \times 10^{-4}$.

**Middle figure:** x axis "Parameters (non-embedding)", log, $10^3$ to $10^9$; y axis "Test Loss", log, ticks 2 to 7. Five series of dots joined by lines, values read by eye:

- Dark purple, "1 Layer": from about 6.4 at $8 \times 10^2$, 5.1 at $5 \times 10^4$, 4.1 at $3 \times 10^6$, to 3.55 at $5 \times 10^7$. It sits above the others from about $5 \times 10^4$ on.
- Purple, "2 Layers": from about 5.9 at $6 \times 10^3$, 4.7 at $10^5$, 3.5 at $6 \times 10^6$, to 3.0 at $10^8$.
- Magenta-pink, "3 Layers": from about 5.9 at $9 \times 10^3$, 4.1 at $6 \times 10^5$, to 2.85 at $1.5 \times 10^8$.
- Orange, "6 Layers": from about 3.95 at $1.2 \times 10^6$, 3.2 at $2 \times 10^7$, to 2.4 at $1.3 \times 10^9$.
- Yellow, labelled $\gt 6$ Layers: from about 3.15 at $2.5 \times 10^7$ to 2.34 at $1.5 \times 10^9$.

**Right figure:** random-walk sample paths with x axis $t_i$ (0.0 to 1.0) and y axis $S_N(t_i)$ (-1.5 to 1.5), linear. Three paths, labelled by step size: a thin grey zig-zag, $\Delta_t = 10^{-2}$; a fine jagged black path, $\Delta_t = 10^{-4}$, which dips to about -0.5 near $t = 0.33$; and a heavy jagged black path, $\Delta_t = 10^{-6}$, which reaches about 1.55 near $t = 0.9$. All end near 0.8 to 1.2. Two straight grey reference lines run from the origin to about 1.0 and -1.0 at $t = 1$.

## Slide 6 — Hyperparameters

![Slide 6 — Hyperparameters](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-6.png)

What’s a hyperparameter? Anything we choose by hand (often any *nuisance* parameter)

**Diagram:** a light blue box of choices feeds an arrow into a black cube labelled "Deep learning", and a second arrow leads to "Outcome", a small loss-curve plot (two noisy curves, blue above orange, falling steeply and then levelling; its labels are too small to matter). The box reads:

- Optimizer
    - Which optimizer?
    - What learning rate?
- Architecture
    - QK norm yes or no?

When an experiment ‘fails’, the only thing we know is that *at least one* setting is baad

## Slide 7 — Common (and important?) hyperparameters

![Slide 7 — Common (and important?) hyperparameters](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-7.jpg)

Three figures with captions "Learning rate", "Model size / shape" and "Number of steps"; a second line reading "Learning rate" is printed below the middle caption.

**Left figure:** two panels of a convex curve $J(\theta)$ against $\theta$ with red gradient-step arrows from a yellow starting point. "Just right": short steps down to the minimum, captioned "The optimal learning rate swiftly reaches the minimum point". "Too high": long arrows bouncing between the walls and climbing, captioned "Too large of a learning rate causes drastic updates which lead to divergent behaviors".

**Middle figure:** a transformer architecture stack, bottom to top: "Input tokens", "Embedding", a block repeated "8x" containing a "Residual stream" arrow with "RMS norm", "Attention", "RMS norm", "MLP", then "Unembedding" and "Next token probabilities".

**Right figure:** chart titled "Curve Fit using Recursive least squares"; x axis "Training sample size" (linear, 0 to about 1,400,000, ticks every 200000), y axis "BLEU scores" (linear, 0.14 to 0.22). All lines are black, told apart by style. The observed series (crosses, "Observed values", joined by the solid "Observed curve") reads about 0.145 near 0, 0.197 at 100000, 0.200 at 200000, 0.204 at 400000, 0.207 at 600000, 0.208 at 800000 and 1000000, and 0.207 at 1400000. Six fitted curves are in the legend: "Exp3" (dotted) levels off at about 0.203 from about 150000; "Exp4" (dashed), "ExpP3" (dash-dot), "Pow3" (dashed), "Pow4" (dash-dot) and "ILog2" (dash-dot) have similar styles and cannot all be matched to curves reliably. At the right edge, two of the fitted curves end at about 0.216, and the rest, apart from Exp3, at about 0.208 to 0.209.

## Slide 8 — What happens when you don’t tune a hyperparameter?

![Slide 8 — What happens when you don’t tune a hyperparameter?](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-8.png)

Let’s go through a simple case study.. Building a “differentially private” language model

**Open problem –** large model size poses statistical + computational issues

**Using a public language model to build a private downstream model**

**This is possible!**

**Diagram:** "Public data" (document icon) → "Large LM" (node-graph icon) → "Differential privacy" (a person inside a shield-like network). "Private data" (a document with a green padlock badge) feeds upward into "Differential privacy".

## Slide 9 — Doing the “obvious” thing (DP-SGD)

![Slide 9 — Doing the “obvious” thing (DP-SGD)](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-9.jpg)

**What people thought:** The “obvious” thing of using DP-SGD doesn’t work

**Actual phenomenon:** People just didn’t tune the hyperparameters enough

**Figure:** a heatmap with x axis "batch size $B$", y axis "learning rate $\eta$" and a colour bar "E2E test set BLEU ($\varepsilon = 3$)" running from 0 (dark purple) to about 66 (yellow), ticks every 10. Only the lower-left block of cells is visible on this page; the rest of the plot area is blank.

| learning rate | $B = 16$ | $B = 32$ | $B = 64$ |
| ------------- | -------- | -------- | -------- |
| $10^{-3}/2^5$ | 36.85 | 34.54 | 33.21 |
| $10^{-3}/2^6$ | 30.89 | 30.40 | 29.01 |
| $10^{-3}/2^7$ | 29.36 | 29.91 | 29.41 |
| $10^{-3}/2^8$ | 21.25 | 19.35 | 17.03 |
| $10^{-3}/2^9$ | 2.67 | 7.56 | 10.10 |

**The full heatmap.** The figure embedded in the PDF is larger than the page shows: two white rectangles cover its upper and right parts. The image of this slide has them removed. The whole figure reads:

| learning rate | $B = 16$ | $B = 32$ | $B = 64$ | $B = 512$ | $B = 1024$ | $B = 2048$ |
| ------------- | -------- | -------- | -------- | --------- | ---------- | ---------- |
| $10^{-3} \cdot 2^2$ | 0.00 | 0.15 | 3.69 | 33.42 | 53.99 | 60.62 |
| $10^{-3} \cdot 2$ | 4.10 | 11.27 | 3.82 | 63.77 | 63.23 | 62.54 |
| $10^{-3}$ | 1.31 | 12.79 | 33.51 | 62.79 | 62.90 | 61.35 |
| $10^{-3}/2$ | 21.01 | 47.32 | 53.78 | 61.55 | 56.63 | 53.28 |
| $10^{-3}/2^2$ | 43.31 | 53.11 | 56.16 | 54.72 | 48.74 | 39.70 |
| $10^{-3}/2^5$ | 36.85 | 34.54 | 33.21 | 30.45 | 29.98 | 30.25 |
| $10^{-3}/2^6$ | 30.89 | 30.40 | 29.01 | 29.23 | 29.95 | 28.39 |
| $10^{-3}/2^7$ | 29.36 | 29.91 | 29.41 | 29.81 | 16.69 | 10.93 |
| $10^{-3}/2^8$ | 21.25 | 19.35 | 17.03 | 11.12 | 9.68 | 4.27 |
| $10^{-3}/2^9$ | 2.67 | 7.56 | 10.10 | 4.92 | 0.86 | 0.00 |

Red lines divide the grid between $B = 64$ and $B = 512$, and between $10^{-3}/2^2$ and $10^{-3}/2^5$.

Two boxed callouts: "Optimal hyperparameters / Found via a ‘signal-to-noise ratio’ analysis", whose red arrow points into the upper right block (blank on the PDF page); and "Typical hyperparameters", whose red arrow points to the $10^{-3}/2^8$ row.

‘Naive’ choices were almost 100x off!

## Slide 10 — Case study 2: repeating data

![Slide 10 — Case study 2: repeating data](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-10.jpg)

Can repeating data give us better performance?

**Left chart**, "Increasing epoch count": x axis "Epochs" (log base 2 spacing: 1, 2, 4, 8, 16, 32, 64, 128), y axis "Loss" (linear, 3.8 to 5.0). One series, red with dots, values read by eye:

| Epochs | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
| ------ | - | - | - | - | -- | -- | -- | --- |
| Loss | 4.99 | 4.16 | 3.82 | 3.79 | 3.94 | 4.31 | 4.66 | 4.97 |

Table under it:

| Tuned $H$ | 1 | 8 | 128 |
| --------- | - | - | --- |
| Learning rate | 1e-3 | 1e-3 | 3e-3 |

**Right chart**, "Increasing parameter count": x axis "Parameter count" (logarithmic: 150M, 300M, 600M, 1.4B), y axis "Loss" (linear, 3.8 to 5.0, same scale as the left). One series, red with dots, values read by eye: about 3.84, 3.79, 3.75, 3.76.

Table under it:

| Tuned $H$ | 150M | 300M | 600M | 1.4B |
| --------- | ---- | ---- | ---- | ---- |
| Learning rate | 3e-3 | 1e-3 | 1e-3 | 3e-4 |
| Epoch count | 8 | 8 | 4 | 4 |

We get *no benefits* past a certain point (600M params w/ 200M dataset) even with infinite compute

## Slide 11 — Case study 2: repeating data

![Slide 11 — Case study 2: repeating data](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-11.jpg)

**With optimal (or well tuned) regularization, we get clean trends**

**Chart** titled "Regularized parameter scaling". x axis "Parameter count" (logarithmic: 150M, 300M, 600M, 1.4B), y axis "Loss", linear, ticks 3.45 to 3.85 in steps of 0.05. Two series, values read by eye:

| Series | 150M | 300M | 600M | 1.4B |
| ------ | ---- | ---- | ---- | ---- |
| Red solid line with dots, "Epoched recipe" | 3.84 | 3.79 | 3.75 | 3.76 |
| Purple dashed curve with dots, "Regularized recipe (Fit: 0.05/N^1.02 + 3.43)" | 3.75 | 3.59 | 3.51 | 3.46 |

Table beside it:

| Tuned $H$ | 150M | 300M | 600M | 1.4B |
| --------- | ---- | ---- | ---- | ---- |
| Learning rate | 3e-3 | 3e-3 | 1e-3 | 1e-3 |
| Epoch count | 16 | 16 | 8 | 8 |
| Weight decay | 0.8 | 1.6 | 3.2 | 3.2 |

Changes the performance by a lot, *and* changes the qualitative conclusions

## Slide 12 — Case Study 3: AdamW alternatives

![Slide 12 — Case Study 3: AdamW alternatives](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-12.jpg)

Top right, a screenshot of a paper's title block: "Fantastic Pretraining Optimizers and Where to Find Them", Kaiyue Wen (Stanford University, kaiyuew@stanford.edu), David Hall (Stanford University, dlwh@cs.stanford.edu), Tengyu Ma (Stanford University), Percy Liang (Stanford University).

**Left chart**, "Loss on C4/EN on 130M models": x axis "Step" (linear, ticks 2000 to 10000), y axis "Loss" (linear, 3.5 to 4.0). Four series, values read by eye:

- Brown, "AdamW w/ lr 6e-4": about 3.89 at 4000, 3.79 at 5000, 3.71 at 6000, 3.62 at 8000, 3.59 at 10000 (end dot).
- Blue, "Mars": about 3.70 at 4000, 3.535 at 5000.
- Purple, "Nesterov AdamW": almost entirely under the red line.
- Red, "AdamW w/ lr 8e-3": about 3.83 at 3000, 3.64 at 4000, 3.53 at 5000 (a blue dot marks this end point).

A horizontal black arrow at loss about 3.59 runs from the fast curves (near step 4700) to the end of the brown curve at 10000, with a box: "Tuning LR of AdamW leads to 2x speedup".

**Right chart**, "C4/EN Loss vs Weight Decay": x axis "Weight Decay" (linear, 0.0 to 1.0), y axis "Loss" (linear, 3.32 to 3.37). Two series, values read by eye:

- Green, "Lion": about 3.374 at 0.0, 3.356 at 0.1, 3.344 at 0.2, 3.338 at 0.3, 3.335 at 0.4, 3.333 at 0.5, 3.329 at 0.6 (marked with a blue star), 3.331 at 0.7, 3.332 at 0.8 and 0.9, 3.335 at 1.0.
- Red, "AdamW" (only three points): about 3.359 at 0.0, 3.322 at 0.1, 3.336 at 0.2.

An annotation with an arrow to the star reads "wd ≈ 0.6 is optimal for Lion".

Different optimizers can require different hyperparameters!
(*and* likely have different optimal hyperparameter scaling)

## Slide 13 — What hyperparameters should we consider?

From assignment 1: a non-comprehensive list.

| Hyperparameter | Default | Notes |
| -------------- | ------- | ----- |
| **Optimizer** | | |
| `learning_rate` | 0.003 | peak learning rate |
| `optimizer_name` | `adamw` | `adamw` or `sgd` |
| `beta1` | 0.9 | Adam $\beta_1$ (momentum) |
| `beta2` | 0.95 | Adam $\beta_2$ |
| `lr_schedule` | `linear` | `linear`, `cos`, `constant`, `wsd<frac>` (e.g. `wsd0.2`: stable then linear decay over the last 20%) |
| `warmup_percent` | 0.01 | linear warmup, as a fraction of total steps |
| `weight_decay` | 0.1 | masked: no decay on embeddings, norms, or biases |
| `grad_norm` | 1.0 | gradient-clipping threshold; set to `None` to disable |
| **Data** | | |
| `num_train_sequences` | 600,000 | training horizon; each sequence is 1024 tokens |
| `num_epochs` | 1.0 | fractional values allowed, $\gt 1$ repeats data |
| `batch_size` | 64 | sequences per optimizer step |
| context length | 1024 | fixed by the preprocessed dataset |
| `data_seed` | 42 | shuffle order of training sequences |
| **Model** | | |
| depth (`d4`–`d18`) | `d8` | built-in ladder: layers = depth, hidden = 64·depth, heads = hidden/64, MLP = 3.5× hidden, `head_dim`=64, `vocab_size`=4096, context length 1024. Custom `LMConfig`s can override these choices. |
| `qk_norm` | true | normalize queries and keys before attention dot products |
| `tie_word_embeddings` | false | share input and output embedding weights when true |
| `model_seed` | 42 | initialization randomness |
| `dropout` | 0.0 | shared attention and residual-branch dropout probability |
| **Systems** | | |
| `num_micro_batches` | 1 | gradient accumulation chunks per optimizer step; usually only needed above batch size 256 |
| `deterministic` | false | request deterministic PyTorch behavior when possible |
| `precision` | `mp` | `mp`, `bf16`, or `fp32` |

This is a lot! It’s very high dimensional and potentially hopeless if hyperparam-> loss is an arbitrary function in 21 dims

## Slide 14 — Let’s walk through a hyperparameter investigation together

Large scale scaling law study from StepFun

A screenshot of a paper's title block: "Predictable Scale: Part I, Step Law – Optimal Hyperparameter Scaling Law in Large Language Model Pre-training", by Houyi Li* (StepFun, Fudan University), Wenzhen Zheng* (StepFun), Qiufeng Wang (StepFun), Hanshan Zhang (StepFun), Zili Wang (StepFun), Shijie Xuyang (StepFun, Fudan University), YuanTao Fan (StepFun), Zhenyu Ding (Xi’an Jiaotong University), Haoying Wang (Xi’an Jiaotong University), Ning Ding (Xi’an Jiaotong University), Shuigeng Zhou (Fudan University), Xiangyu Zhang (StepFun, Megvii Technology), Daxin Jiang (StepFun).

**Core question:** how do we set LR / batch hyperparameters?

## Slide 15 — First step: how does performance change with LR and BS?

![Slide 15 — First step: how does performance change with LR and BS?](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-15.jpg)

A figure from the study in two rows. Each row has four small line charts of "Smooth Loss" (linear) and, at the right, a 3D loss surface over "Learning Rate (log10)" and "Batch Size (log10)", with vertical axis "Smooth Loss (log)" and a red-to-blue colour bar (about 0.74 to 0.82). A translucent plane cuts the surface and an arrow points from it to the charts. The top surface's heading is cut off; the bottom one is headed "4 BS-axis slices". The point labels are tiny and rounded to two decimals; values below are read by eye.

**Top row** (blue dots, dashed lines): loss against "Batch Size" (log axis), one chart per learning rate, ten points each.

| Chart | Smallest batch | Minimum | Largest batch |
| ----- | -------------- | ------- | ------------- |
| Learning Rate = 3.450e-04 | 2.11 | 2.09 | 2.18 |
| Learning Rate = 4.880e-04 | 2.11 | 2.09 | 2.16 |
| Learning Rate = 6.910e-04 | 2.11 | 2.08 | 2.15 |
| Learning Rate = 9.770e-04 | 2.12 | 2.08 | 2.14 |

**Bottom row** (red dots, dashed lines): loss against "Learning Rate" (log axis, $10^{-3}$ marked), one chart per batch size, twelve points each.

| Chart | Smallest LR | Minimum | Largest LR |
| ----- | ----------- | ------- | ---------- |
| Batch Size = 262144 | 2.13 | 2.09 | 2.17 |
| Batch Size = 524288 | 2.13 | 2.08 | 2.12 |
| Batch Size = 786432 | 2.14 | 2.08 | 2.12 |
| Batch Size = 1048576 | 2.15 | 2.08 | 2.11 |

All eight curves are U-shaped.

1. Using the same optimal LR isn’t *too* bad (yay AdamW)
2. But the optimum does shift with batch size!
3. Nice, quadratic-ish shape in log-LR space.

## Slide 16 — A 2d version of this surface

![Slide 16 — A 2d version of this surface](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-16.jpg)

Thanks to StepFun compute, we can see a ‘nice’ surface on how these two seem to relate

**Figure:** a contour plot of loss (the same one as on slide 5, larger). x axis "Learning Rate" (log; labelled $5 \times 10^{-4}$, $10^{-3}$, $5 \times 10^{-3}$), y axis "Batch Size" (log; labelled $5 \times 10^5$, $10^6$, $5 \times 10^6$), colour bar "Loss" (ticks 2.08 to 2.18). Nested contours (the outer ones run off the plot), from the inside out, are labelled +0.125%, +0.250%, +0.500%, +1.000%, +2.000%. Legend entries, positions read by eye as (learning rate, batch size):

- Red cross, "Global Minimum": about $(1.4 \times 10^{-3}, 1.05 \times 10^6)$.
- Yellow star, "Ours(Step Law)": about $(1.6 \times 10^{-3}, 1.1 \times 10^6)$, on the upper edge of the innermost contour. The red cross is just inside that contour, near its upper left.
- Cyan triangle, "DeepSeek Law": about $(8 \times 10^{-4}, 1.9 \times 10^6)$.
- Purple square, "Porian Law": about $(2 \times 10^{-3}, 1.85 \times 10^6)$.
- Salmon dashed vertical line, "Microsoft Law": learning rate about $3.5 \times 10^{-4}$.
- Orange dash-dot vertical line, "OpenAI Law": learning rate about $3.4 \times 10^{-4}$.

## Slide 17 — How does this change with model size / data size?

![Slide 17 — How does this change with model size / data size?](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-17.jpg)

Two log-log scatter charts, each with x axis "D" (dataset size; labelled ticks $10^{10}$ and $10^{11}$, data from about $2 \times 10^9$ to $10^{11}$). Both have seven series distinguished by colour: blue "N=59M", orange "N=119M", green "N=214M", red "N=268M", purple "N=429M", brown "N=536M", pink "N=1B". Each series has dots, a dashed fit line and a shaded band.

**Left chart**, y axis "Learning Rate" (log, $10^{-3}$ labelled). The fit lines are roughly parallel and rise with D; larger models sit lower. Approximate fit-line values read by eye (from the start of each line to its end):

- Blue, N=59M: $3.7 \times 10^{-3}$ at $D = 2 \times 10^9$ to $5.7 \times 10^{-3}$ at $8 \times 10^9$.
- Orange, N=119M: $2.3 \times 10^{-3}$ to $3.5 \times 10^{-3}$ at $8 \times 10^9$.
- Green, N=214M: $1.5 \times 10^{-3}$ to $5.0 \times 10^{-3}$ at $10^{11}$.
- Red, N=268M: $1.3 \times 10^{-3}$ to $4.2 \times 10^{-3}$ at $10^{11}$.
- Purple, N=429M: $9 \times 10^{-4}$ to $3.0 \times 10^{-3}$ at $10^{11}$.
- Brown, N=536M: $8 \times 10^{-4}$ to $2.1 \times 10^{-3}$ at $5 \times 10^{10}$.
- Pink, N=1B: $4.8 \times 10^{-4}$ to $1.35 \times 10^{-3}$ at $5.7 \times 10^{10}$.

**Right chart**, y axis "Batch Size" (log, $10^5$ and $10^6$ labelled). The fit lines and bands of all seven models lie on top of one another, rising from about $1.2 \times 10^5$ at $D = 2 \times 10^9$ to about $1.1 \times 10^6$ at $10^{11}$. The dots of all colours scatter around this single line, up to about $1.7 \times 10^6$ (red, at $10^{11}$).

As we change the dataset size (D), the optimal batch size and learning rates both shift.
As we change the model size (N), the optimal LR also shifts!

**We need to always be vigilant in making sure our hyperparameters are (near) optimal!**

## Slide 18 — Rough mental model of hyperparameters

**Hyperparams need to be constantly re-tuned** (esp for new methods and settings)

Small copies of the two charts from slide 12: "Loss on C4/EN on 130M models" and "C4/EN Loss vs Weight Decay".

**Have a good sense of what to tune, and how**

A small copy of the learning rate / batch size contour plot from slide 16.

**Be efficient with your compute!** (hyperparameters are ultimately very trial-and-error)

## Slide 19 — One final trick: vmapping

![Slide 19 — One final trick: vmapping](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-19.png)

To search over big hyperparameter grids, we want small models.
**But!** Small models are sometimes *very* inefficient due to kernel launch overheads

**Upper diagram:** a timeline ("Time" arrow) with orange bars for "kernel execution": "kernel (0)", "kernel (1)", "kernel (2)", a row of dots, "kernel (round – 2)", "kernel (round – 1)". Under the bars are durations $t_0, t_1, t_2, t_{\text{round}-2}, t_{\text{round}-1}$; a red arrow in the gap between the first two marks "Kernel launch time", and a long arrow $T$ spans the whole sequence. Printed formula:

$$\text{Per kernel launch overhead} = \frac{\left(T - \sum_{i=0}^{round-1} ti\right)}{round - 1}$$

Is there something better we can do? **Yes!** A ‘vmap’ is generalized batching that’s useful

**Lower diagram:** "jax.vmap(f)": a box "f(x)" with one input and one output, then a red arrow to a triangle "f(x)" with three stacked inputs and three stacked outputs, captioned "parallel data!".

## Slide 20 — Hyperparameters

The unglamorous, but very important part of empirical ML research.

**Image:** a meme photograph of a smiling farmer in overalls and a cap standing in a field, captioned "It ain't much, but it's honest work".

**In theory its not hard (‘just search’) but practically complex**

- Searching the ‘right’ variables and scales (takes experience)
- Being rigorous about falsifying your own setup
- Picking the right scale to trade off number of experiements vs fidelity

## Slide 21 — Experimental efficiency

Deep learning is partly a numbers game

The same cycle diagram as on slide 4 (Researcher → "Implement" → Code → "Run experiment" → results chart → "Learning" → Researcher, with the same thought bubble and the same Baseline / SBP / Oracle test-loss chart), with the chart now captioned "Experiment".

Your best shot at learning and optimizing systems is to run lots of experiments

## Slide 22 — Bottlenecks in empirical ML

There are bottlenecks to each of the 3 steps

**Learning:** we need to think, absorb experiments (but maybe you’re fast at this)
**Implementation:** getting easier all the time with agents
**Running experiments:** FLOPs bound. At larger labs, your experiments get bigger.

How can we run experiments more efficiently? Core answer: scaling laws

## Slide 23 — Dealing with expensive experiments in ML

![Slide 23 — Dealing with expensive experiments in ML](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-23.png)

**Chart:** y axis "Cost (2023 USD)" (log, ticks 1k, 10k, 100k, 1M, 10M, 100M, 1B), x axis "Publication date" (linear, labelled 2018 to 2026 every two years); top right "59 models". One scatter series (teal dots, one per model) and a pink trend line labelled "2.7x/year", which runs from about 5k in late 2016 to about 55M at 2026. Labelled models, with cost read by eye:

- GNMT: about 200k (late 2016).
- AlphaGo Master and AlphaGo Zero: about 500k and 600k (late 2017).
- GPT-3: about 2M (mid 2020).
- DALL-E: about 130k (early 2021).
- PaLM: about 3M (early 2022).
- GPT-4: about 40M (early 2023).
- Gemini Ultra: about 30M (late 2023).

The most expensive dot, unlabelled, is about 500M in mid 2025.

**Especially in LLM land**: experiments are getting more and more expensive! What do we do?

## Slide 24 — Cheap proxies to expensive realities

![Slide 24 — Cheap proxies to expensive realities](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-24.jpg)

**This is far from unique**
biology has similar challenges

**What we need**
simple, model systems and an understanding of their limits

**Upper figure**, "The Drug Discovery Process": a pipeline of chevrons from green to dark red. Two spans: "Early Discovery: 2 - 5 y - 4M dollars" and "Development: 5 -10 y - 40M dollars". (Dollar figures on this slide are printed with a leading dollar sign; here they are written as "dollars".)

A row of boxes runs under the chevrons, one below each stage, and curved arrows lead from each box to the next: a stage starts from the box below it and produces the following one.

| Stage | Cost and duration as printed | Box below the stage |
| ----- | ---------------------------- | ------------------- |
| TargetID, Target Validation, Target selection | 1M dollars, 1 – 3 y | Knowledge |
| Target to Lead | "M2" (printed with the dollar sign before the M), 1 y | Validated Target |
| Lead to Candidate | 1M dollars, 1 – 3 y | Lead Molecule, Effective in target |
| Preclinical Development | 6M dollars, 1 – 2 y | Candidate Molecule, Effective in animal models |
| Phase I (FTIH) First Time in Humans | 4M dollars, X m | Drug, Safe in animals |
| Phase II (PoC) Proof of Concept | 13M dollars, X m – 2 y | Drug, Safe in humans |
| Phase III Multicenter Trials | 20M dollars, 1 – 4 y | Drug, Effective in X00 humans |
| Phase IV Postmarketing Surveillance | "Sine die…", 20M dollars | Drug, Effective in X000 humans |

The last box leads to "MEDICINE". A side box after Phase III reads "Licensing: 1-2 y, 2M dollars" and also leads to "MEDICINE".

**Lower figure:** a staircase of model systems, each step with its uses, then advantages and disadvantages.

| Model | Uses | Advantages | Disadvantages |
| ----- | ---- | ---------- | ------------- |
| Cellular models | Evaluation of cellular and molecular mechanisms | | |
| Mouse models | Identification of (drug) targets; Genetic investigations | Availability; Transgenic mice; Housing and breeding at most institutions; Low costs; High societal acceptance | Cardiovascular anatomy |
| Rabbit models | Evaluation of ion channel function; Drug safety; (Re-entrant) ventricular arrhythmias; Ex vivo investigations | Availability; Housing and breeding at most institutions; Relatively low costs; Vetricular electrophysiology; Ideal for ex vivo studies; High societal acceptance | Only a few transgenic rabbits |
| Pig models | Validation of identified (drug) targets; Preclinical (interventional) studies; In the future: genetic investigations? | Availability; Cardiovascular anatomy; Electrophysiology; Instrumentation (regular electrophysiology study is possible and human equipment can be used); Growing number of transgenic pigs; Relatively high societal acceptance | Housing and breeding possible only at a few institutions |
| Patients | Clinical trials; Improved patient care | | |

## Slide 25 — Scaling laws as ‘cheap proxies’

![Slide 25 — Scaling laws as ‘cheap proxies’](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-25.jpg)

Thankfully ML is easier to work with than biology (for now)

**Chart** (the same as the middle figure of slide 5): x axis "Parameters (non-embedding)", log, $10^3$ to $10^9$; y axis "Test Loss", log, ticks 2 to 7. Five series of dots joined by lines, values read by eye:

- Dark purple, "1 Layer": 6.4 at $8 \times 10^2$, 6.0 at $3 \times 10^3$, 5.1 at $5 \times 10^4$, 4.45 at $8 \times 10^5$, 4.1 at $3 \times 10^6$, 3.55 at $5 \times 10^7$.
- Purple, "2 Layers": 5.9 at $6 \times 10^3$, 4.7 at $10^5$, 4.25 at $4 \times 10^5$, 3.5 at $6 \times 10^6$, 3.0 at $10^8$.
- Magenta-pink, "3 Layers": 5.9 at $9 \times 10^3$, 4.65 at $1.5 \times 10^5$, 4.1 at $6 \times 10^5$, 3.1 at $4 \times 10^7$, 2.85 at $1.5 \times 10^8$.
- Orange, "6 Layers": 3.95 at $1.2 \times 10^6$, 3.4 at $10^7$, 2.65 at $3 \times 10^8$, 2.4 at $1.3 \times 10^9$.
- Yellow, labelled $\gt 6$ Layers: 3.15 at $2.5 \times 10^7$, 2.85 at $8 \times 10^7$, 2.6 at $3 \times 10^8$, 2.34 at $1.5 \times 10^9$.

The multi-layer curves fall along nearly one straight line; the 1-layer curve lies above them at large sizes.

We can run experiments at various ‘scales’ (more realistic) and draw inferences
Surprising, and very strong regularities across compute scales!

## Slide 26 — Earliest (data) scaling law paper – 1993

![Slide 26 — Earliest (data) scaling law paper – 1993](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-26.jpg)

A screenshot of a paper: "Learning Curves: Asymptotic Values and Rate of Convergence", Corinna Cortes, L. D. Jackel, Sara A. Solla, Vladimir Vapnik, and John S. Denker, AT&T Bell Laboratories, Holmdel, NJ 07733.

"**Abstract.** Training classifiers on large databases is computationally demanding. It is desirable to develop efficient procedures for a reliable prediction of a classifier’s suitability for implementing a given task, so that resources can be assigned to the most promising candidates or freed for exploring new classifier candidates. We propose such a practical and principled predictive method. Practical because it avoids the costly procedure of training poor classifiers on the whole training set, and principled because of its theoretical foundation. The effectiveness of the proposed procedure is demonstrated for both single- and multi-layer networks."

Excerpt on the right: "A typical example of learning curves is shown in Fig. 2. The test error is always larger than the training error, but asymptotically they reach a common value, $a$. We model the errors for large sizes of the training set as power-law decays to the" (the sentence is cut off), followed by

$$\mathcal{E}_ {\text{test}} = a + \frac{b}{l^{\alpha}} \qquad \text{and} \qquad \mathcal{E}_ {\text{train}} = a - \frac{c}{l^{\beta}}$$

**Chart:** y axis "error" (linear, 0 to 0.25), x axis "training set size, $l$" (labelled 2560, 7680, 15360). The key shows a solid line for "points used for prediction" and a dashed line for "predicted learning curves". Two series, both black: "test error" (circles with error bars) falls from about 0.26, 0.2 at the smallest sizes to about 0.09 by 5000 and 0.08 at 15360; "training error" (triangles) rises from about 0.02 to about 0.06 by 5000 and 0.07 at 15360. The two approach each other.

Bottom right: Materials from CS336. See Lecture 9/10 on a whole lecture on this stuff

## Slide 27 — Early history of scaling laws – data scaling

![Slide 27 — Early history of scaling laws – data scaling](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-27.jpg)

**Chart** (the same as the right figure of slide 7): "Curve Fit using Recursive least squares"; x axis "Training sample size" (linear, 0 to about 1,400,000), y axis "BLEU scores" (linear, 0.14 to 0.22). Observed values (crosses joined by a solid line) rise from about 0.145 to 0.197 at 100000, 0.204 at 400000, 0.208 at 800000 and 0.207 at 1400000. Six fitted curves, all black and told apart by dash style: Exp3, Exp4, ExpP3, Pow3, Pow4, ILog2. Exp3 (dotted) flattens early at about 0.203; two fits keep rising to about 0.216 at the right edge; the rest end at about 0.208 to 0.209. The similar dash styles do not let every curve be matched to its name.

**Table 1: Curve families.**

| Model | Formula |
| ----- | ------- |
| $\text{Exp}_ 3$ | $y = c - e^{-ax+b}$ |
| $\text{Exp}_ 4$ | $y = c - e^{-ax^{\alpha}+b}$ |
| $\text{ExpP}_ 3$ | $y = c - e^{(x-b)^{\alpha}}$ |
| $\text{Pow}_ 3$ | $y = c - ax^{-\alpha}$ |
| $\text{Pow}_ 4$ | $y = c - (-ax+b)^{-\alpha}$ |
| $\text{ILog}_ 2$ | $y = c - (a/\log x)$ |

**Early tests of functional forms**
Kolachina et al 2012 – power law relation between data and downstream performance

## Slide 28 — Hestness et al 2017

![Slide 28 — Hestness et al 2017](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-28.jpg)

"Figure 1: Neural machine translation learning curves. Left: the learning curves for separate models follow $\varepsilon(m) = \alpha m^{\beta_g} + \gamma$. Right: composite learning curve of best-fit model at each data set size."

**Left chart:** x axis "Training Data Set Size, Number of Tokens (Log-scale)", $2^{20}$ to $2^{27}$; y axis "Minimum Test Loss (Log-scale)", ticks 0.41 to 0.67. Two data series and their two fitted trends, read by eye:

- Blue solid, "208 Hidden": 0.68 at $2^{20}$, 0.56 at $2^{22}$, 0.50 at $2^{24}$, 0.47 at $2^{25}$, 0.44 at $2^{27}$. Trend (green dashed, "208 Hidden Trend") follows it, ending slightly lower at about 0.435. Printed fit: $\varepsilon_{208}(m) = 41.2 \thinspace m^{-0.36} + 0.39$.
- Orange solid, "512 Hidden": 0.67 at $2^{20}$, 0.545 at $2^{22}$, 0.47 at $2^{24}$, 0.44 at $2^{25}$, 0.40 at $2^{27}$. Trend (red dashed, "512 Hidden Trend") follows it closely. Printed fit: $\varepsilon_{512}(m) = 21.5 \thinspace m^{-0.30} + 0.32$.

**Middle chart:** same x axis from $2^{19}$ to $2^{27}$; y axis "Minimum Test Loss (Log-scale)", ticks 0.36 to 0.71. Blue solid "Token Error Rate": 0.73 at $2^{19}$, 0.60 at $2^{21}$, 0.50 at $2^{23}$, 0.43 at $2^{25}$, 0.395 at $2^{27}$. Orange dashed "Token Error Rate Trend": coincides up to about $2^{24}$, then continues straight down to about 0.355 at $2^{27}$. Printed fit: $\varepsilon(m) = 3.87 \thinspace m^{-0.13}$.

**Right schematic:** x axis "Training Data Set Size (Log-scale)", y axis "Generalization Error (Log-scale)", no ticks. Vertical grey lines split it into "Small Data Region", "Power-law Region" and "Irreducible Error Region". A blue curve starts flat just under a green dashed line, "Best Guess Error", falls as a straight line through the power-law region, and flattens just above a red dashed line, "Irreducible Error".

**Earliest ‘large scale neural’ scaling work:** Hestness 2017
Predictable scaling on many tasks (MT, LM, Speech) and hypothesized scaling shape.

## Slide 29 — One important use of scaling laws

![Slide 29 — One important use of scaling laws](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-29.jpg)

**Q:** Do we need more data or bigger models?

Clearly, lots of data is wasted on small models

**Joint data-model scaling laws** describe how the two relate

From Rosenfeld+ 2020,

$$Error = n^{-\alpha} + m^{-\beta} + C$$

From Kaplan+ 2020

$$Error = [m^{-\alpha} + n^{-1}]^{\beta}$$

Provides surprisingly good fits to model-data joint error.

**Upper chart**, "Loss vs Model and Dataset Size": x axis "Tokens in Dataset" (log, $10^7$ to $10^{10}$ labelled), y axis "Loss" (log, ticks 2.5 to 4.5). Six series (dots with dotted fit curves), legend "Params" listed as 708M, 302M, 85M, 3M, 25M, 393.2K in that order. Values read by eye at the largest dataset, about $2 \times 10^{10}$ tokens:

- Dark purple, 393.2K: 4.65 at $2 \times 10^7$, levels at about 4.2.
- Dark blue, 3M: 4.45 at $2 \times 10^7$, levels at about 3.65.
- Teal, 25M: 4.15 at $2 \times 10^7$, levels at about 3.15.
- Green, 85M: levels at about 2.85.
- Light green, 302M: ends at about 2.6.
- Yellow, 708M: ends at about 2.4.

**Lower figure:** a 3D surface captioned "(a) Wiki103 error (cross entropy) landscape." with axes "log2(data fraction)" (-5 to 0), "log2(model fraction)" (-12 to 0) and "log10(err)" (0.55 to 0.80). A red-to-blue fitted surface passes through blue data points, high (red) at small data and model fractions and low (blue) near fractions of 1; contour lines are projected onto the walls and floor.

## Slide 30 — Pitfalls with scaling laws

![Slide 30 — Pitfalls with scaling laws](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-30.jpg)

**Scaling laws don’t come for free!** *Tons of subtleties*

**Left chart**, "IsoFLOP parabolas per compute bucket": x axis "Training tokens" (log, 1B to about 200B), y axis "Paloma macro loss" (ticks 3, 3.2, 3.4, 3.6, 3.8). Seven series by "Compute (FLOPs)", each dots with a dashed U-shaped fit and a cross at its minimum (tokens, loss read by eye):

- Blue, 3e+18: minimum about 1.7B, 3.74.
- Brown, 9e+18: about 3.5B, 3.51.
- Teal, 1.8e+19: about 5B, 3.38.
- Magenta, 3e+19: about 7B, 3.29.
- Olive green, 9e+19: about 12B, 3.11.
- Indigo, 1.8e+20: about 18B, 2.99.
- Dark red, 3e+20: about 23B, 2.90.

**Right chart**, "Scaling law + held-out validation": x axis "Compute (FLOPs)" (log, $10^{19}$ to $10^{23}$), y axis "Paloma macro loss at IsoFLOP optimum" (ticks 2.2 to 3.8). A vertical dotted line at about $5 \times 10^{20}$ separates "fit ←" from "→ extrapolation". One series of brown points with a dashed straight fit line: seven fit points from about 3.74 at $3 \times 10^{18}$ to 2.91 at $3 \times 10^{20}$; held-out points at $10^{21}$, about 2.77, labelled "0.8% worse", and at $10^{22}$, about 2.53, labelled "2.5% worse"; and a cross at $10^{23}$, about 2.77, labelled "Run Diverged", far above the line (about 2.23 there).

From: marin scaling blog https://openathena.ai/blog/delphi/

## Slide 31 — What are all the things that could fail when scaling?

![Slide 31 — What are all the things that could fail when scaling?](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-31.jpg)

Scaling vs hyperparameters

**Figure (a) "Batch size scaling curve":** x axis "Non-Embedding Training FLOPs" (log, $10^{16}$ to $10^{24}$), y axis "Optimal Batch Size (Tokens)" (log base 2, $2^{16}$ to $2^{26}$). Grey dots (small-scale runs, about $10^{17}$ to $10^{20}$ FLOPs, $2^{17}$ to $2^{21}$), a rising dashed fit line in a grey band, and two blue stars on the line: "7B MHA 2T Token" at about $10^{23}$, labelled 9.2M, and "67B GQA 2T Token" at about $10^{24}$, labelled 19.7M.

**Figure (b) "Learning rate scaling curve":** same x axis, y axis "Optimal Learning Rate" (log, ticks 1.25e-4, 2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3, 8e-3). Grey dots at 1e-3 to about 2.8e-3 between about $10^{17}$ and $2 \times 10^{19}$, a falling dashed fit line in a grey band, and the two stars: 7B labelled 4.2e-04 and 67B labelled 3.2e-04.

Optimal hypers change with scale!

Parameter / flops accounting

**Flow diagram** of an analysis in boxes joined by arrows. The first box reads "Start from fitted model of **Chinchilla’s** training curves"

$$\text{Loss}(N_T, D) = \frac{482}{N_T^{0.35}} + \frac{2085}{D^{0.37}} + 1.82$$

then "Generate training curves for model sizes used in **Kaplan’s** study (1k to 1.5B params)" (a plot of loss against $D$ with one curve per model size, purple to yellow). Two branches follow.

- Upper branch: "Find compute optimal frontier in terms of **total** parameters $N_T$ and compute as in **Chinchilla**" (loss against total compute, red dots marking the "Compute efficient frontier"), then "Find power law scaling coefficient of 0.51, close to Chinchilla’s 0.50": a straight log-log fit of total parameters against total compute, legend "Local fit to frontier: $log(N_T^\ast) = 0.51 log(C_T) - 3.09$", annotated $N_T^\ast \propto C_T^{0.51}$.
- Lower branch: "Find compute optimal frontier in **non-embedding** parameters $N_{\backslash E}$ and compute as in **Kaplan**" (the same kind of plot against non-embedding compute), then "Find **local** power law scaling coefficient of 0.78, close to Kaplan’s 0.73": log-log fit, legend "Local fit to frontier: $log(N_{\backslash E}^\ast) = 0.78 log(C_{\backslash E}) - 14.92$", annotated $N_{\backslash E}^\ast \overset{\propto}{\sim} C_{\backslash E}^{0.78}$.

Which parameters count?
Is a embedding lookup a FLOP?

## Slide 32 — Teaser: scaling hyperparameters

Key trick: find scaling rules for optimal hyperparameters

| Name | Data Recipe | Model Sparsity | Learning Rate | Batch Size | Relative Error |
| ---- | ----------- | -------------- | ------------- | ---------- | -------------- |
| OpenAI Law [20] | ✘ | ✘ | $3.239 \ast 10^{-3} + -1.395 \ast 10^{-4} log(N)$ | $2e18 \mathcal{L}^{-4.76190}$ | 9.51‰ |
| Microsoft Law [2] | ✘ | ✘ | $1.3192 e^{-5} N^{-0.23} D^{-0.32}$ | - | 9.25‰ |
| DeepSeek Law [6] | ✘ | ✘ | $0.3188 C^{-0.1250}$ | $0.2920 C^{0.3271}$ | 9.26‰ |
| Porian Law [26] | ✘ | ✘ | $3.7 N^{-0.36}$ | $0.7576 N^{0.703}$ | 3.71‰ |
| MiniCPM Law [18] | ✘ | ✘ | - | $\frac{2e18}{L^{6.24}}$ | - |
| MeiTuan Law [36] | ✘ | ✔ | $\lambda \mathcal{L}^{-\alpha}$ | $\lambda_B \mathcal{L}^{-\alpha_B^{-1}}$ | - |
| Ours (Step Law) | ✔ | ✔ | $1.79 N^{-0.713} D^{0.307}$ | $0.58 D^{0.571}$ | **0.94‰** |

Or invariances (i.e. learning rate = O(sqrt(batch_size))

This lets us dramatically simplify the search and scaling process!

## Slide 33 — Scaling recap

Scaling is critical to modern empirical ML! Data and model scale impact perf

Predictability of scaling can be a very powerful tool in experiment efficiency

But also, scaling can be pretty tricky – it can look good until it’s not

## Slide 34 — How do we know if methods are better or worse?

![Slide 34 — How do we know if methods are better or worse?](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-34.jpg)

Is method A actually better than method B?

| Variant | Intervention | Best LR | Final loss | Gap to A |
| ------- | ------------ | ------- | ---------- | -------- |
| A | Baseline | 0.003 | 2.9267 | +0.0000 |
| B | No prenorm | 0.001 | 3.0766 | +0.1498 |
| C | No residuals | 0.03 | 6.8745 | +3.9478 |
| D | No MLP | 0.003 | 3.2199 | +0.2931 |
| E | No attention | 0.003 | 4.8641 | +1.9373 |
| F | No RoPE | 0.003 | 3.0671 | +0.1403 |

**Chart** titled "Best LR selected per method": x axis "Optimizer step" (log, $10^2$ to $10^4$), y axis "Validation loss" (linear, 3.0 to 7.0). Six series, values read by eye at about step 100, 1000 and the end (about 9500):

- Purple, "A: Baseline, LR 0.003": 5.05, 3.48, 2.93 (lowest throughout).
- Red, "B: No prenorm, LR 0.001": 5.3, 3.65, 3.08.
- Cyan, "C: No residuals, LR 0.03": flat at about 6.9.
- Green, "D: No MLP, LR 0.003": 5.25, 3.73, 3.22.
- Orange, "E: No attention, LR 0.003": 5.2, 4.96, 4.86.
- Blue, "F: No RoPE, LR 0.003": 5.2, 3.77, 3.07 (slower early on: about 4.7 at step 400).

Many layers to this question, such as if methods are tuned right.
But let’s start with an even more basic one: is this statistically significant?

## Slide 35 — Modern deep learning is a random process

![Slide 35 — Modern deep learning is a random process](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-35.jpg)

We train most models using SGD (and friends, like Adam), often for compute reasons.

**Diagram:** nested elliptical contours with a red dot at the minimum and three optimization paths. Blue, "Batch gradient descent": a smooth, direct path of arrows from the outer contour to the minimum. Green, "Mini-batch gradient Descent": a mildly zig-zagging path from the right. Purple, "Stochastic gradient descent": a very noisy path from above that wanders around the minimum.

(Minibatch) SGD operates by gradient descent on *randomly* sampled examples’ losses.
This is, of course, stochastic (from the random sampling)

## Slide 36 — Modern deep learning is a random process

We also initialize neural networks randomly. For $D_{in}$ input and $D_{out}$ output dims

**Glorot / Xavier Initialization**

$$W \sim \text{Unif}\left(-\sqrt{\frac{6}{D_{in} + D_{out}}}, \sqrt{\frac{6}{D_{in} + D_{out}}}\right)$$

**He Initialization**

$$W \sim \text{N}\left(0, \sqrt{\frac{2}{D_{in} + D_{out}}}\right)$$

(and more. The point is to do symmetry breaking)

**Icon** at lower left: a ball rolling from the top of a central bump down into the surrounding circular trough (a "Mexican hat" shape), with arrows showing it can go either way.

## Slide 37 — Sources of randomness

**Data choice and order**

For all stochastic gradient methods, major source of randomness

**Initialization**

Necessary for sane functioning of neural nets.

**Stochastic regularization**

Not something we’ll do *too* much with here, since it’s uncommon in LM land

**How much does each source contribute?**

## Slide 38 — Decomposing sources of randomness

![Slide 38 — Decomposing sources of randomness](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-38.jpg)

Top right, a screenshot of a paper's title block: "Published as a conference paper at ICLR 2024", "On the Variance of Neural Network Training with respect to Test Sets and Distributions", Keller Jordan*, Independent researcher.

**Left figure:** histograms of "Test-set accuracy" on a broken x axis, one panel "CIFAR-10 epochs=1" (ticks 52% to 60%) and one "epochs=64" (ticks 93.5%, 94.0%). Four overlaid distributions: blue "Only vary model init", orange "Only vary data order", green "Only vary data augs", red "Vary all three". At 1 epoch they are centred near 56.5%, with "Vary all three" the widest; at 64 epochs they centre near 93.8% and nearly coincide.

**Right chart**, "Random factor isolation": x axis "Training epochs" (1, 2, 4, 8, 16, 32, 64, 128, log base 2), y axis "Accuracy std" (linear, 0.0% to 1.4%). Four series, read by eye:

| Series | 1 | 2 | 4 | 8 | 16 | 128 |
| ------ | - | - | - | - | -- | --- |
| Blue circles, "Only vary model init" | 1.02% | 0.73% | 0.38% | 0.24% | 0.19% | 0.15% |
| Orange triangles, "Only vary data order" | 1.15% | 0.83% | 0.42% | 0.25% | 0.19% | 0.15% |
| Green squares, "Only vary data augs" | 1.02% | 0.71% | 0.37% | 0.24% | 0.19% | 0.15% |
| Red diamonds, "Vary all three" | 1.33% | 0.92% | 0.45% | 0.26% | 0.20% | 0.15% |

"Figure 10: **One source of stochasticity suffices for long training.** When training for only 1 epoch, varying all three sources of randomness induces a standard deviation of 1.33% in test-set accuracy between runs, while each source alone induces 25-40% less variance. But when training for 64 epochs, varying any one source induces as much variance as all three together. Each distribution corresponds to 4,000 runs of training."

In CIFAR, randomness sources are *not* additive. Any single source leads to similar variance

## Slide 39 — Mental models of deep learning randomness

![Slide 39 — Mental models of deep learning randomness](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-39.jpg)

Three figures with captions:

- The contour diagram with the batch, mini-batch and stochastic gradient descent paths from slide 35 (without its legend): "SGD is like GD + noise"
- The random-walk chart from slide 5 ($S_N(t_i)$ against $t_i$ for $\Delta_t = 10^{-2}, 10^{-4}, 10^{-6}$): "SGD is like Brownian Motion"
- A butterfly-shaped attractor, two sets of looping trajectories with a black dot on one of them: "SGD is like a chaotic system"

Below the first two: “Small perturbations keep you close”. Below the third: “Small perturbations take you far”.

## Slide 40 — Chaotic systems

![Slide 40 — Chaotic systems](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-40.jpg)

Infinitesimal perturbations can lead to macroscopic divergence

**Left chart:** x axis $t$ (linear, 0 to 50), y axis $x$ (linear, -20 to 15). A red vertical line at $t = 20$ is labelled "perturbation"; two black horizontal reference lines sit at about +8.5 and -8.5. Two series (no legend entries for them):

- Blue: starts near 0, dips to about -20 near $t = 0.5$, then oscillates around +8.5 with growing amplitude until about $t = 17$, after which it swings irregularly between about -17 and +17 up to $t = 50$.
- Orange: appears from $t = 20$, drawn over the blue, and swings between about -18 and +17. No separate blue is visible until about $t = 33$, so the two trajectories still coincide there; by about $t = 36$ they are plainly out of step.

**Right image:** a double pendulum (black pivot, two orange masses) with grey traces of its path.

**Examples** – the weather, human behavior, etc .. But also, training deep nets?

## Slide 41 — Slight spoilers: ‘stochastic’ behavior in deterministic training

![Slide 41 — Slight spoilers: ‘stochastic’ behavior in deterministic training](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-41.jpg)

**Chart** titled "Fully-connected net on CIFAR-10 5k subset": y axis "train loss" (linear, ticks 1 and 2); the x axis has no label or ticks (it runs over training progress). Four series, all starting near 2.3 and ending near 0.2 or below:

- Blue, $\eta = 2/20$: falls fastest, very noisy with tall spikes (some jumping back up to about 1.5); ends earliest, a bit over a quarter of the way along.
- Orange, $\eta = 2/50$: slower, frequent smaller spikes; ends about halfway along.
- Green, $\eta = 2/80$: slower still, occasional spikes; ends about three quarters of the way along.
- Red, $\eta = 2/110$: the smoothest and slowest, with a few small bumps; reaches about 0.2 at the far right.

A *full batch* gradient descent run on CIFAR.
**There should be no stochasticity at all!** Why do we see ‘stochastic’ spikes?

## Slide 42 — Know your stochasticity!

Many of the best architecture works in the past had careful treatment of randomness

**Left screenshot:** the title block of "GLU Variants Improve Transformer" (Noam Shazeer, Google, noam@google.com, February 14, 2020), with a results table:

| Training Steps | 65,536 | 524,288 |
| -------------- | ------ | ------- |
| $\text{FFN}_ {\text{ReLU}}(baseline)$ | 1.997 (0.005) | 1.677 |
| $\text{FFN}_ {\text{GELU}}$ | 1.983 (0.005) | 1.679 |
| $\text{FFN}_ {\text{Swish}}$ | 1.994 (0.003) | 1.683 |
| $\text{FFN}_ {\text{GLU}}$ | 1.982 (0.006) | 1.663 |
| $\text{FFN}_ {\text{Bilinear}}$ | 1.960 (0.005) | 1.648 |
| $\text{FFN}_ {\text{GEGLU}}$ | **1.942** (0.004) | **1.633** |
| $\text{FFN}_ {\text{SwiGLU}}$ | **1.944** (0.010) | **1.636** |
| $\text{FFN}_ {\text{ReGLU}}$ | 1.953 (0.003) | 1.645 |

**Right screenshot:** the paper "Do Transformer Modifications Transfer Across Implementations and Applications?" with its authors and results table, the same as on slide 3 (where the table is transcribed in full). Its "Early loss" column gives each value with a ± interval.

## Slide 43 — Minor tip: paired significance tests

![Slide 43 — Minor tip: paired significance tests](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-43.jpg)

**Stats 101 reminder:** Usually, we generate standard errors (std dev/sqrt(n)) and 1.96* this standard error is the 95% confidence interval.

You have two methods, and the standard errors overlap. Is the difference significant?
**Often yes, in machine learning..**

**Key observation:**
*A lot* of the variation in loss is variance in problem difficulty, not variability in training

**Figure:** two sets of cartoon characters with "BEFORE" and "AFTER" scores.

- Left set (four different characters before and four unrelated ones after): before 47, 92, 77, 65; after 53, 71, 60, 98.
- Right set (the same four characters before and after, joined by arrows): before 47, 92, 77, 65; after 46, 100, 89, 68.

**Takeaway:** Be vigilant and know your randomness, but also things are often ok

https://blog.minitab.com/en/blog/statistics-and-quality-data-analysis/t-for-2-should-i-use-a-paired-t-or-a-2-sample-t

## Slide 44 — Recap: stochasticity

Treat **all** of deep learning as semi-stochastic

Know the run-to-run variation in your domain

Know how training and optimization amplifies (or damps) randomness

(But often, this is not your biggest problem)

## Slide 45 — What do we do when things don’t work?

![Slide 45 — What do we do when things don’t work?](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-45.jpg)

Three columns: "Training blows up", "Training stops", "It’s less good than I thought", each above a chart of "Validation loss" against "Optimizer step" (log axis, about 100 to 10,000).

**Left chart**, "One recipe: LR 0.003 for every method" (y ticks 3 to 7). Six series, values read by eye at the start and end:

- Purple, "A: Baseline": 5.05 to 2.93.
- Red cross, "B: No prenorm (non-finite final loss)": only a single point, about 7.6 at the first step.
- Cyan, "C: No residuals": flat at about 6.9.
- Green, "D: No MLP": 5.25 to 3.22.
- Orange, "E: No attention": 5.2 to 4.86.
- Blue, "F: No RoPE": 5.2 to 3.07.

**Middle chart**, "Loss Trajectories" (y log, ticks 3 to 6; legend "LR"). Six series from dark purple to light cyan, start and end values read by eye:

- "1e-04" (darkest purple): 6.2 to 3.5.
- "3e-04": 5.65 to 3.15.
- "1e-03": 5.2 to 2.98.
- "3e-03" (blue-grey): 5.05 to 2.93.
- "1e-02" (light blue): 5.3 to 2.95.
- "3e-02" (light cyan): 6.15 to 3.05; it starts high, is slow mid-run (above the 3e-04 curve after about 1000 steps), has a small spike near 7000 and drops steeply at the end.

**Right chart**, "Peak LR 0.003" (y ticks 3.0 to 7.0). Five series, values read by eye:

- Purple, "Baseline": not separately visible; it lies under the other curves.
- Teal, "Skip scale 0.5": 6.6 at the start, about 4.15 at 1000, 3.22 at the end (clearly worst).
- Green, "Skip scale 2": 4.97 to 2.95.
- Light blue, "Gaussian noise, std 0.1": 5.07 to 2.93.
- Orange, "Gaussian noise, std 1": 5.3 to 2.96.

**We need ‘debugging tools’ to see what’s going on inside the model**

## Slide 46 — Diagnostics in deep learning

What do we ‘watch’ in deep learning?

**External observables**

- Loss curves
- Model predictions (we wont deal with this)

**Internal observables**

- Activations
- Gradients
- Parameters

## Slide 47 — When are internal diagnostics useful?

![Slide 47 — When are internal diagnostics useful?](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-47.jpg)

**Isolating the failing component**

A diagram of a convolutional network: a photo of a cup of coffee goes in, “espresso” + loss comes out. A rightward arrow above is labelled "Forward: inference" $f_W(x)$ (Activations); a leftward arrow below is labelled $\nabla f_W(x)$ "Backward: learning" (Gradients / Cotangents).

**Tracking dynamics, temporal effects**

A small copy of the "Loss Trajectories" chart from slide 45, with the labels:

Parameters (and optimizer state)

Loss curve shapes

## Slide 48 — Learning rate scheduling / loss curves

![Slide 48 — Learning rate scheduling / loss curves](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-48.jpg)

Loss curves are one useful diagnostic!

**Left chart:** "Loss Trajectories", a larger copy of the middle chart of slide 45: "Validation loss" (log, 3 to 6) against "Optimizer step" (log, 100 to 10k) for learning rates 1e-04, 3e-04, 1e-03, 3e-03, 1e-02, 3e-02. The 3e-03 curve is lowest; 1e-04 ends highest (about 3.5).

**Right chart:** a screenshot of a training dashboard panel titled "val-aux/reward/reward-unpenalized-mean", x axis "Step" (0 to about 3200; ticks 0, 500, 1k, 1.5k, 2k, 2.5k, 3k), y axis ticks -1.142, -1.143, -1.144 (-1.142 at the top). The legend has four entries (teal, orange, pink, purple), all reading "prestar_rl/qwen-4B-instruct/reason-only/stride1-consumer/full/lr7e-7-kl0.0". The line appears as consecutive segments in seven colours, three of which are not in the legend:

- Blue (dashed, then solid), steps 0 to about 500: rises from -1.1446 to -1.1436.
- Red, about 500 to 700: around -1.1435.
- Green, about 750 to 900: around -1.1431, then plunges off the bottom.
- Purple, about 930 to 2200: mostly between -1.1435 and -1.1425, with one sharp dip to -1.1445 near 2050, then peaks at -1.1420.
- Pink, about 2250 to 2430: falls from -1.1421 to -1.1432.
- Orange, about 2470 to 2700: falls from -1.1432 to -1.1443.
- Teal, about 2720 to 3200: about -1.1444, recovering to -1.1431.

A red circle marks the peak near step 2200, where the purple segment ends and the pink one starts.

## Slide 49 — What can change loss curves?

![Slide 49 — What can change loss curves?](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-49.jpg)

Learning rate schedules can leave clear signs on the loss curves

**Top left chart**, "1.2B Parameters": x axis "Step" (linear, 0 to 50000), y axis "Loss" (linear, 1.8 to 2.1). The legend reads "WSD-S" (blue solid) and "Cosine" (orange dashed). The blue curve is noisy, with jumps upward after about steps 12500 and 25000 and a spike to about 2.05 near 32000; it passes about 2.07 at 12500, 1.95 at 25000 and 1.86 at 50000. The orange dashed horizontal lines (about 2.07, 1.95, 1.85) and stars at 12500, 25000 and 50000 mark the Cosine results, which the blue curve meets at those steps. Faint orange curves show the cosine runs' trajectories.

**Top right chart:** x axis "Step" (0 to 50000), y axis "Learning Rate" (ticks "0", "min", "peak"). Both schedules warm up to peak in the first several hundred steps. Blue, "WSD-S": stays at peak and drops quickly to min, ending at step 12500, jumps back to peak, drops again to min at 25000, jumps back, holds until about 45000 and decays to min at 50000. Orange, "cosine": three separate cosine curves from peak down to min, ending at 12500, 25000 and 50000.

**Bottom left chart**, "(1 - Sqrt) vs Linear decay": x axis "Steps" (0 to 200000), y axis "Perplexity" (linear, 16 to 24). A shared main curve falls from above 24 to about 21.5 at 32000, 20.2 at 100000 and 19.8 at 160000. Nine cooldown branches leave it, about every 16000 steps from 32000 to 160000, each in two versions: blue "Linear" and orange "1 - Sqrt". The orange branch lies below the blue one on the way down and ends slightly lower; branch ends go from about 17.7 (the first) to about 15.6 (the last, at 200000).

**Bottom right chart**, "Cosine vs (1 - Sqrt) & Linear decay": x axis "Steps" (140000 to 200000), y axis "Perplexity" (16 to 22). Three series: dark red "Cosine" falls slowly from about 17.4 to 16.0; blue "Linear Cooldown" branches end at about 15.8 (at 160000), 15.75 (at 180000) and 15.6 (at 200000), from a plateau near 19.9; orange "1 - Sqrt Cooldown" branches end slightly lower, about 15.65, 15.6 and 15.45.

## Slide 50 — Activation / cotangent tracking

![Slide 50 — Activation / cotangent tracking](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-50.jpg)

Top right, a screenshot of a paper's title block: "Understanding the difficulty of training deep feedforward neural networks", Xavier Glorot and Yoshua Bengio, DIRO, Université de Montréal, Montréal, Québec, Canada.

What about internal monitoring? Activations and cotangents can inform signal propagation

Four normalized histograms, each with five series: red "Layer 1", green "Layer 2", blue "Layer 3", black "Layer 4", cyan "Layer 5".

"Figure 6: *Activation values normalized histograms with hyperbolic tangent activation, with standard (top) vs normalized initialization (bottom). Top: 0-peak increases for higher layers.*" x axis "Activation value" (-1 to 1).

- Top (standard initialization), y 0 to 15: peak heights at 0 are about Layer 1 1.4, Layer 2 2.6, Layer 3 4.3, Layer 4 7.8, Layer 5 13.8; higher layers are narrower.
- Bottom (normalized), y 0 to 2: all five nearly coincide, peaking at about 1.3 to 1.5.

"Figure 7: *Back-propagated gradients normalized histograms with hyperbolic tangent activation, with standard (top) vs normalized (bottom) initialization. Top: 0-peak decreases for higher layers.*" x axis "Backpropagated gradients".

- Top (standard), x -0.2 to 0.2, y 0 to 100: peaks about Layer 1 85, Layer 2 43, Layer 3 24, Layer 4 14, Layer 5 8; higher layers are wider.
- Bottom (normalized), x about -0.3 to 0.3, y 0 to 10: all five nearly coincide, peaking at about 7 to 9.

## Slide 51 — Pre-norm layer norms

![Slide 51 — Pre-norm layer norms](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-51.jpg)

Top right, a screenshot of a paper's title block: "On Layer Normalization in the Transformer Architecture", Ruibin Xiong, Yunchang Yang, Di He, Kai Zheng, Shuxin Zheng, Chen Xing, Huishuai Zhang, Yanyan Lan, Liwei Wang, Tie-Yan Liu.

Similarly, gradient norms can tell us quite a bit about how (and if) models train well

**Left diagrams:** two transformer blocks from $x_l$ to $x_{l+1}$. (a) Post-norm: Multi-Head Attention, addition, Layer Norm, then FFN, addition, Layer Norm, with the Layer Norms on the residual path. (b) Pre-norm: Layer Norm then Multi-Head Attention on the side branch, addition; Layer Norm then FFN on the side branch, addition; the residual path has no Layer Norm.

**Right bar charts:** x axis "Layer" (1 to 6), y axis "Gradient Expectation" (linear). Three series: blue "Pre-LN (init)", orange "Post-LN (init)", green "Post-LN (after warm-up)". Values read by eye.

(a) $W^1$ in the FFN sub-layers:

| Series | 1 | 2 | 3 | 4 | 5 | 6 |
| ------ | - | - | - | - | - | - |
| Pre-LN (init) | 0.22 | 0.22 | 0.22 | 0.18 | 0.17 | 0.18 |
| Post-LN (init) | 0.07 | 0.12 | 0.27 | 0.37 | 0.76 | 1.26 |
| Post-LN (after warm-up) | about 0 | about 0 | 0.01 | 0.01 | 0.01 | 0.01 |

(b) $W^2$ in the FFN sub-layers:

| Series | 1 | 2 | 3 | 4 | 5 | 6 |
| ------ | - | - | - | - | - | - |
| Pre-LN (init) | 0.56 | 0.43 | 0.41 | 0.37 | 0.31 | 0.30 |
| Post-LN (init) | 0.13 | 0.20 | 0.37 | 0.58 | 1.10 | 1.66 |
| Post-LN (after warm-up) | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 |

## Slide 52 — QK norm

![Slide 52 — QK norm](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-52.jpg)

Top right, a screenshot of a paper's title block: "Scaling Vision Transformers to 22 Billion Parameters", Mostafa Dehghani and many co-authors, Google Research.

**'QK norm’ stabilizes training by making the attention and logit better behaved.**

In the scaling ViT paper, we see that internal state tracking makes the mechanisms clear

"Figure 1: Effect of query/key normalization on an 8B parameter model." Five panels against "steps" (0 to about 5k). Colour: green "norm", red "no norm". In the last two panels, line style gives the layer: dash-dot "first lyr", dashed "mid lyr", solid "last lyr". Values read by eye.

- "loss (training)" (ticks 10, 15): both start near 18 and fall together to about 10 by step 2200; green keeps falling to about 7.7; red turns upward to about 14.
- "gradient L2 norm" (log, $10^1$, $10^3$ labelled): both about 2 to 3 at first; green drifts down to about 1.3; red grows from step 2000 and spikes to about $10^3$ near 5000.
- "param L2 norm" (3.6k, 3.7k): both about 3.59k at first, rising together until about step 2600; green climbs steadily to about 3.72k; red flattens at about 3.64k.
- "logit max" (log, $10^2$, $10^4$ labelled): the green lines stay near 10 to 15; the red first- and mid-layer lines climb to about $10^5$ or more, and the red last-layer line to about $2 \times 10^3$.
- "attn max" (linear, 0.0 to 1.0): the red lines reach 1.0 at about step 1700 (mid layer) and 2200 (first and last), the last two as the loss turns; green ends at about 0.45 (last layer), 0.32 (mid) and 0.15 (first).

## Slide 53 — Build intuition for ‘normal’ behaviors

Some key debugging tools that you should have

**Have a good sense of what’s normal.**
Are nonmontone / spikey losses normal? How much?
Should internal statistics grow or shrink? By how much?

**Know your invariances.**
Certain factors can ‘blow up’ without affecting models
(a good example of this is models under layer norm)

**Compare to ‘known good controls’**
Have baselines, smaller scale runs, that you know work that you can compare to

## Slide 54 — ”Live” example from the Marin training process

![Slide 54 — ”Live” example from the Marin training process](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-54.png)

**During training.. Strange phenomena compared to small scale models**

**Chart** (a dashboard screenshot) titled "params/norm/stacked_blocks.stacked.attn.attn_gate": x axis "run_progress" (linear, 0 to 1), y axis linear (ticks 0, 50, 100, 150, 200). Five series, values read by eye:

- Blue, "hero-12d8b6f0-dee637": about 22 just after the start, then climbs steeply to about 100 at 0.04, 215 at 0.1 and off the top of the chart (about 235) at 0.115.
- Light olive green, "rav-ladder-d1536": flat at about 15.
- Peach, "rav-ladder-d1024": flat at about 9.
- Darker green, "rav-ladder-d2048-v3": about 20 early, rising slowly to about 28; it stops at about 0.81.
- Red, "rav-ladder-d768-v2": flat at about 5.

Pretty concerning shapes compared to the smaller scale ladders (colored lines)
Very big parameter norms for ’gated attention’ layers

## Slide 55 — Debugging steps.

![Slide 55 — Debugging steps.](../images/02-hyperparameter-tuning-scaling-laws-debugging/slide-55.jpg)

**Upper figure**, titled "Hero d6144 step-42k: layer-0 attention gate is ~closed across the full 128k vocabulary (mean 0.013, median 0.007)", three panels:

1. "All layer-0 gates: 98.3% shut ($\lt 0.05$)": histogram (blue) of "gate value (2·sigmoid, range 0–2)" against "count (of 6,156,288 gates), log". A dashed line marks "identity = 1.0". About $6 \times 10^6$ gates are in the first bin near 0; counts fall to a few tens around 1.0 and rise again to about $6 \times 10^3$ in the bin at 2.0.
2. "Per-head open-rate: 0.11–0.33% (never $\gt$ ~0.3%)": bars of "% of vocab with gate open ($\gt 1$)" against "head index (0–47)". Almost all heads are at about 0.11 to 0.15; head 2 stands out at about 0.33.
3. "Only 546 / 128,256 tokens (0.43%) open any head": histogram (orange) of "per-token max gate (over 48 heads)" against "count (of tokens), log". The mass is near 0 (about $7 \times 10^4$ at the peak), with a long thin tail and a bar of about 200 tokens at 2.0.

The early layers seem to have ‘attention gates’ that make activations small

**Lower figure:** two line charts whose titles are partly cut off (they appear to read "target pos 3" and "target pos 4"). y axis "contribution $\Vert \Delta x\Vert$ (log)"; the x axis labels are cut off (the points run from the first layer to the last). Two series each, about 48 points: blue "attention" and orange "MLP (+shared)". In both charts the MLP line starts at about 0.3, drops to about 0.01 at the second point, then rises steadily to about 40 to 50 at the end. The attention line is jagged, lies below the MLP line throughout, and rises from about 0.002 to 0.01 at the start to about 4 at the end.

Early layers seem to contribute very little to the residual stream
Solution: light weight decay to bring the norms back to ‘sane’ values.

## Slide 56 — Summary for diagnostics

Know what to track, and how these statistics look “normally”

Know when deviations on these metrics impact behavior (e.g. invariances)

Understand all the knobs you have at your disposal to intervene on the metrics

Other tips:

- Change one thing at a time
- Interpolate from known good (or bad) configurations

## Slide 57 — Overall summary

**Experimental sciences require experiment skills! Think like a biologist or neuroscientist**

Be paranoid about your system (hyperparams, stochasticity)

Be efficient, have good model systems (scaling)

Have controls – compare to known good and bad states (debugging)
