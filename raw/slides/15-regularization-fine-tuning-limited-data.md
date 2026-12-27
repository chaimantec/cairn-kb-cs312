---
title: "Lecture 10 — Regularization & Fine-Tuning with Limited Data (slide deck)"
lecture: 10
catalog_position: 15
slides: 116
source_pdf: https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf
numbering: "every page prints its number, and it equals the PDF page: slide N = PDF page N (1-116)"
figure_audit: "Transcribed by Claude Sonnet 5.6 from 1400px page renders and native-resolution crops. Claude Opus 5.6 compared 60 chart and diagram pages with the renders on contact sheets; Claude Opus 5.5 checked the eye-read values of slides 72 and 85 against the fits printed on them and slide 51's curves against its heatmaps, and a Claude Sonnet 5.6 audit compared slides 3, 8, 9, 30, 44, 45, 89, 99, 100, 101, 106, 107, 109, 110 and 114 with 600 dpi crops: every cell of slide 101 is exact, and the descriptions of slides 45, 100, 106, 110 and 114 were corrected. Values not printed on a chart are read by eye and approximate."
provenance: "Claude Opus 5.6 downloaded and rendered the deck and started two Claude Sonnet 5.6 agents, which transcribed the slides. The session's model then changed to Claude Opus 5.5 (no notice text was shown), which checked the transcription, applied the audit's corrections and wrote this header and the link table."
images: "39 slides are rendered and shown under their headings (3, 4, 9, 11, 20, 22, 24, 27, 30, 32, 39, 42, 44, 45, 48, 50-53, 58, 67, 72, 83, 85, 89, 93, 94, 99, 100, 103-110, 113 and 114). Not rendered: title, section and text-only slides (1, 2, 6, 10, 12-16, 25, 26, 28, 29, 34, 36, 46, 47, 54, 55, 61, 62, 76-78, 81, 82, 84, 86, 87, 90-92, 95-98, 102, 115, 116); slides 17, 18 and 56, whose equations and diagram are transcribed; slides 37, 38 and 101, whose tables are; slides 5 and 7, a logo and a collage of icons; and the build steps 8, 19, 21, 23, 31, 33, 35, 40, 41, 43, 49, 57, 59, 60, 63-66, 68-71, 73-75, 79, 80, 88, 111 and 112, each shown whole by a rendered slide (8 by 9, 19 and 21 by 20, 31 by 32, 35 by 24, 40, 41 and 43 by 39, 49 by 48, 57 and 59 by 58, 60 by 27, 63-66 by 67, 68-71 and 73-75 by 72, 79 and 80 by 83, 88, 111 and 112 by 113)."
---

# Lecture 10 — Regularization & Fine-Tuning with Limited Data: slide-by-slide

Text and figures of the Stanford CS312 "Deep Learning Alchemy" (Fall 2026) Lecture 10 deck, "Generalization Lecture 1 — Regularization and fine-tuning", presented by Suhas Kotha, transcribed from page images of the deck. Cite these as "slide N", which is PDF page N. Diagrams, photographs, screenshots and plots are described in prose since the KB is read as text. Printed typos are kept as printed. Values read by eye from charts are approximate (≈); printed numbers are exact.

Companion pages: [wiki page for this lecture](../../wiki/15-regularization-fine-tuning-limited-data.md) · [transcript](../transcripts/15-regularization-fine-tuning-limited-data.md)

## Contents

| Slides | Section |
| ------ | ------- |
| 1–13 | Title; compute-efficient pre-training; data-constrained domains; classical machine learning and five principles |
| 14–25 | Regularization concepts: bias and variance, double descent, ridge regression |
| 26–33 | Regularization empirics: the setting (200M tokens) and current recipes (epoching, more parameters) |
| 34–45 | 2. Regularized parameter scaling: high weight decay, a power law in parameters, its asymptote |
| 46–53 | 3. Ensemble scaling: better asymptotes, multi-view data, seeds, dropout |
| 54–60 | 4. Composing ensembles and parameter scaling; summary at 200M tokens |
| 61–75 | 5. Scaling the seed token count |
| 76–85 | 6. Distillation: ensemble distillation and self-distillation |
| 86–90 | 7. Downstream benefits: in- and out-of-distribution; summary |
| 91–97 | Fine-tuning concepts: in-context learning as Bayesian inference, fine-tuning as reweighting |
| 98–101 | Fine-tuning empirics: effective data transferred, better pre-training, data-efficiency interventions |
| 102–107 | Challenges: handing over from pre-training (schedules, fine-tunability) |
| 108–110 | Catastrophic forgetting and replay |
| 111–116 | Out-of-distribution generalization; summary; next week |

## Links printed in the deck

The citations on the slides are links. Where a citation's text and its target disagree, both are given.

| Slide | Citation as printed | Link |
| --- | --- | --- |
| 3 | Kaplan et al, 2020 | <https://arxiv.org/abs/2001.08361> |
| 3 | Hoffman et al, 2022 | <https://arxiv.org/abs/2203.15556> |
| 4 | Sardana et al, 2025 | <https://arxiv.org/abs/2401.00448> |
| 8 | Villalobos et al, 2024 | <https://epoch.ai/blog/will-we-run-out-of-data-limits-of-llm-scaling-based-on-human-generated-data> |
| 9 | Sevilla and Roldán, 2024 | <https://epoch.ai/blog/%20training-compute-of-frontier-ai-models-grows-by-4-5x-per-year> |
| 15 | Belkin et al, 2018 | <https://arxiv.org/abs/1812.11118> |
| 15 | Hastie et al, 2021 | <https://arxiv.org/abs/1903.08560> |
| 27 | Pre-training under infinite compute | <https://arxiv.org/abs/2509.14786> |
| 30 | Muennighoff et al, 2023 | <https://arxiv.org/abs/2305.16264> |
| 35 | Nakkiran et al, 2021 | <https://arxiv.org/abs/2003.01897> |
| 40 | Bahri et al, 2021 | <https://arxiv.org/abs/2102.06701> |
| 50 | Allen-Zhu and Li, 2023 | <https://arxiv.org/abs/2012.09816> |
| 53 | Hinton et al, 2012 | <https://arxiv.org/abs/1207.0580> |
| 78 | Kim and Rush, 2016 | <https://arxiv.org/abs/1606.07947> |
| 81 | Dohmatob et al, 2024 | <https://arxiv.org/abs/2410.04840> |
| 81 | Gerstgrasser et al, 2024 | <https://arxiv.org/abs/2404.01413> |
| 81 | Shumailov et al, 2024 | <https://www.nature.com/articles/s41586-024-07566-y> |
| 85 | Kim et al, 2026 | <https://arxiv.org/abs/2603.18534> |
| 88 | Recht et al, 2019 | <https://arxiv.org/abs/1902.10811> |
| 88 | Miller et al, 2021 | <https://arxiv.org/abs/2107.04649> |
| 94 | Xie et al, 2021 | <https://arxiv.org/abs/2111.02080> |
| 99 | Kaplan et al, 2021 | <https://arxiv.org/abs/2102.01293> |
| 100 | Han et al, 2026 | <https://arxiv.org/abs/2603.23562> |
| 100 | Shen et al, 2026 | <https://arxiv.org/abs/2607.16097> |
| 106 | Watts et al, 2026 | <https://arxiv.org/abs/2605.02105> |
| 107 | Li et al, 2026 | <https://arxiv.org/abs/2611.03633v2> |
| 108 | McCloskey and Cohen, 1989 | <https://www.andywills.info/hbab/mccloskeycohen.pdf> |
| 109 | Schaul et al, 2015 | <https://arxiv.org/abs/1511.05952> |
| 109 | Marek et al, 2026 | <https://arxiv.org/abs/2605.26097> |
| 114 | Fang et al, 2022 | <https://arxiv.org/abs/2205.01397> |

**Notes.** Slide 27's "Pre-training under infinite compute" and slide 101's "Kim et al, 2025" link to the same paper. Slide 99's "Kaplan et al, 2021" links to arXiv 2102.01293, which the course schedule lists as the reading "Scaling laws for transfer".

**Printed slips**, kept as printed in the slides below: 7 "i.e." for examples; 13 "Procuring more data", where slide 12 has "more related data"; 17 "gradient descent, naturally converges"; 24 "bias variance and double descent goes away"; 28 "a N = 300M"; 58 and 59 legend "209M tokens" (the slides' titles say 200M); 64-71 legends "838M tokens", where the axes of 63-67 and 72-75 print 839M; 95 two items numbered "(1)"; 99 "Effective Data Transfered"; 101 "17.5x data-efficiency", where 73B / 4B is 18.25; 110 "its most prevalent". On slide 101, the printed Average is not the mean of the three rows above it in four columns: Llama 3B (24.25 printed, 23.40 computed), Epoching (35.82, 35.46), $K = 2$ (38.79, 38.75) and $K = 4$ (40.35, 40.30). The others match.

**Disagreements with the talk** are noted in the transcript's `[Ed: …]` marks: on slide 47 the logits are averaged, where the talk says weights (≈30:09); slide 110 says forgetting is "mostly induced by capacity", where the talk at ≈1:13:24 says the opposite in passing; slide 101's 73B tokens is "70 billion" at ≈1:06:30.

---

## Slide 1 — Generalization Lecture 1

Title page:

Generalization Lecture 1
Regularization and fine-tuning

## Slide 2 — Compute-efficient pre-training

**Compute-efficient pre-training**

Since pre-training is so expensive, people reason about the best pre-training recipe under compute constraints.

## Slide 3 — Compute-efficient pre-training (Example 1: train compute)

![Slide 3 — Compute-efficient pre-training (Example 1: train compute)](../images/15-regularization-fine-tuning-limited-data/slide-3.jpg)

**Compute-efficient pre-training**

Since pre-training is so expensive, people reason about the best pre-training recipe under compute constraints.

<u>Example 1: Train compute</u>
Chinchilla scaling: for a fixed compute budget, set parameter count N and token count D in a 1:20 ratio with no repetitions

**Figure:** a pasted chart. x "Parameters", logarithmic (ticks 100M, 300M, 1B, 3B, 6B, 30B). y "Training Loss", linear, 2.0 to 3.2. Nine series of dots joined by lines, one per value in the legend (the legend has no title), each with a dashed U-shaped fit; colours run from pale green to near black. Lowest point of each series, by eye:

- 6e18 (palest green): ≈3.01 near 180M.
- 1e19 (light green): ≈2.91 near 280M.
- 3e19 (teal green): ≈2.71 near 600M.
- 6e19 (teal): ≈2.61 near 600M to 800M.
- 1e20 (steel blue): ≈2.53 near 1B.
- 3e20 (blue): ≈2.40 near 2B.
- 6e20 (indigo): ≈2.34 near 2B.
- 1e21 (dark purple): ≈2.28 near 2.6B to 3B.
- 3e21 (near black): ≈2.19 near 4.5B.

Citation: Kaplan et al, 2020 ; Hoffman et al, 2022

## Slide 4 — Compute-efficient pre-training (Example 2: inference compute)

![Slide 4 — Compute-efficient pre-training (Example 2: inference compute)](../images/15-regularization-fine-tuning-limited-data/slide-4.jpg)

**Compute-efficient pre-training**

Since pre-training is so expensive, people reason about the best pre-training recipe under compute constraints.

<u>Example 2: Inference compute</u>
To lower inference costs with small models, common to over-train models with 1:2000 parameter to token ratio

**Figure:** a schematic chart. x "Pretraining FLOPs", y "Pretraining Loss"; no numbers on the y axis and only two labelled x positions, so the scales cannot be judged. Two fitted curves with data dots, both falling:

- Dark navy, "7B": the upper curve.
- Pink, "13B": the lower curve.

A horizontal dashed line at a loss level marked $\mathcal{L}$ meets the pink curve at $4.5 \times 10^{22}$ FLOPs (annotated "Chinchilla optimal 13B") and the navy curve at $5.2 \times 10^{22}$ FLOPs (annotated "train smaller model on more data"), each with a dashed vertical line.

Beside the chart are two logos, Meta and Qwen.

Citation: Sardana et al, 2025, Llama, Qwen, ...

## Slide 5 — Compute-efficient pre-training (Example 3: deep learning alchemy)

**Compute-efficient pre-training**

Since pre-training is so expensive, people reason about the best pre-training recipe under compute constraints.

<u>Example 3: Deep learning alchemy</u>
We constrain both inference compute to be 30M parameters and train compute to be proportional to 600M tokens.

**Figure:** a logo of a purple alchemy flask with a neural network (cyan nodes and dashed connections) inside it, above cyan liquid.

## Slide 6 — Infinite data regime

**Infinite data regime**

When we think about compute efficiency, we’re implicitly assuming access to infinite data. In this regime, train loss is the same as test loss, we can not overfit to the train set, and we must generalize to the test set

**Figure:** a stream of boxes, "…", "t-3", "t-2", "t-1" (grey), "t", "t+1", "t+2", "t+3" (white), "…", followed by a right arrow. An upward arrow points at box "t", labelled in code font:

```
loss
opt.step
```

## Slide 7 — Many domains are naturally data-constrained

**Many domains are naturally data-constrained**

Beyond text, many distributions genuinely have few samples

**Figure:** five pictures with captions.

- An empty browser window: *Agents (i.e. web navigation trajectories)*
- A candlestick price chart trending upward: *Finance (i.e. stock prices)*
- A DNA double helix: *Biology (i.e. DNA sequences)*. This picture and its caption are each boxed in cyan.
- A cartoon of a person at a face-ID phone screen: *Personalization (i.e. personal information)*
- A yellow robot arm (the image is placed twice, slightly offset): *Robotics (i.e. robot trajectories)*

## Slide 8 — Same fate for text

**Same fate for text**

The amount of data available on the internet grows quite slowly (approximately 3% per year), and we can not assume that we will always have access to more.

**Figure:** a pasted chart. x "Year", linear, 2020 to 2034. y "Effective stock (number of tokens)", logarithmic, about $10^{11}$ to $5 \times 10^{15}$. Legend: "Stock of data" (teal line), "Median date of full stock utilization" (pink dashed vertical line), "Dataset size projection" (blue line), "Median date of full stock utilization (5x overtraining)" (purple dashed vertical line). Values by eye.

- Stock of data (teal solid, with a dashed-edged teal band): ≈ $2.4 \times 10^{14}$ in 2020, ≈ $4 \times 10^{14}$ in 2026, ≈ $7 \times 10^{14}$ in 2034. Band ≈ $6 \times 10^{13}$ to ≈ $10^{15}$ in 2020, ≈ $1.7 \times 10^{14}$ to ≈ $3 \times 10^{15}$ in 2034.
- Dataset size projection (blue solid, with a dashed-edged blue band): ≈ $7 \times 10^{11}$ in early 2020, ≈ $2 \times 10^{13}$ in 2024, ≈ $10^{14}$ in 2026, ≈ $3 \times 10^{14}$ in 2028, joining the stock line at about 2031 to 2034.
- Vertical lines: purple at ≈2027.6, pink at ≈2028.6.
- Labelled model points (grey-blue dots): GPT-3 (≈2020.5, ≈ $4 \times 10^{11}$), FLAN (≈2021.7, ≈ $2 \times 10^{12}$), PaLM (≈2022.3, ≈ $6 \times 10^{11}$), Falcon-180B (≈2023.7, ≈ $2.6 \times 10^{12}$), DBRX (≈2024.3, ≈ $1.2 \times 10^{13}$), Llama 3 (≈2024.4, ≈ $1.5 \times 10^{13}$).

Citation: Villalobos et al, 2024

## Slide 9 — Observation: compute continues to increase

![Slide 9 — Observation: compute continues to increase](../images/15-regularization-fine-tuning-limited-data/slide-9.jpg)

**Observation: compute continues to increase**

On the other hand, compute continues to rapidly increase, with pre-training spending 5x more compute per year

**Figure:** two charts.

Left: the same chart as on slide 8.

Right: titled "Frontier models". x is years, linear, 2010 to 2024. y is logarithmic, $10^{14}$ to $10^{26}$, with no axis title. A scatter of "Frontier" points (teal) and two "Outliers" (orange, at about 2017 to 2018, near $10^{23}$). A pink two-segment fitted line rises from ≈ $3 \times 10^{14}$ in 2010 to ≈ $10^{21}$ at a knot in 2018, annotated "6.7x/year", then to ≈ $10^{25}$ in mid-2024, annotated "4.2x/year".

Citation: Villalobos et al, 2024 (left); Sevilla and Roldán, 2024 (right)

## Slide 10 — How should one approach training when constrained by data and willing to spend compute?

How should one approach training when constrained by data and willing to spend compute?

## Slide 11 — Classical machine learning

![Slide 11 — Classical machine learning](../images/15-regularization-fine-tuning-limited-data/slide-11.jpg)

**Classical machine learning**

This is closer to ML before the modern LLM era. Empirically, benchmarks such as MNIST and Penn Tree Bank often had few samples. Unfortunately, they didn’t have as strong empirical rigor for scaling

**Figure:** a grid of MNIST handwritten digits (rows 0 to 9); a constituency parse tree of "How quickly things change" (nodes SBAR, WHADVP-1, S, WRB, RB, NP-SBJ, VP, NNS, VBP, ADVP-MNR, -NONE-, *T*-1); and two pasted results tables, transcribed below.

Table 1:

| Model | #Param | Validation | Test |
| --- | --- | --- | --- |
| Mikolov & Zweig (2012) – RNN-LDA + KN-5 + cache | 9M‡ | - | 92.0 |
| Zaremba et al. (2014) – LSTM | 20M | 86.2 | 82.7 |
| Gal & Ghahramani (2016) – Variational LSTM (MC) | 20M | - | 78.6 |
| Kim et al. (2016) – CharCNN | 19M | - | 78.9 |
| Merity et al. (2016) – Pointer Sentinel-LSTM | 21M | 72.4 | 70.9 |
| Grave et al. (2016) – LSTM + continuous cache pointer† | - | - | 72.1 |
| Inan et al. (2016) – Tied Variational LSTM + augmented loss | 24M | 75.7 | 73.2 |
| Zilly et al. (2016) – Variational RHN | 23M | 67.9 | 65.4 |
| Zoph & Le (2016) – NAS Cell | 25M | - | 64.0 |
| Melis et al. (2017) – 2-layer skip connection LSTM | 24M | 60.9 | 58.3 |
| Merity et al. (2017) – AWD-LSTM w/o finetune | 24M | 60.7 | 58.8 |
| Merity et al. (2017) – AWD-LSTM | 24M | 60.0 | 57.3 |
| Ours – AWD-LSTM-MoS w/o finetune | 22M | 58.08 | 55.97 |
| Ours – AWD-LSTM-MoS | 22M | **56.54** | **54.44** |
| Merity et al. (2017) – AWD-LSTM + continuous cache pointer† | 24M | 53.9 | 52.8 |
| Krause et al. (2017) – AWD-LSTM + dynamic evaluation† | 24M | 51.6 | 51.1 |
| Ours – AWD-LSTM-MoS + dynamic evaluation† | 22M | **48.33** | **47.69** |

> Table 1: Single model perplexity on validation and test sets on Penn Treebank. Baseline results are obtained from Merity et al. (2017) and Krause et al. (2017). † indicates using dynamic evaluation.

Table 2:

| Model | #Param | Validation | Test |
| --- | --- | --- | --- |
| Inan et al. (2016) – Variational LSTM + augmented loss | 28M | 91.5 | 87.0 |
| Grave et al. (2016) – LSTM + continuous cache pointer† | - | - | 68.9 |
| Melis et al. (2017) – 2-layer skip connection LSTM | 24M | 69.1 | 65.9 |
| Merity et al. (2017) – AWD-LSTM w/o finetune | 33M | 69.1 | 66.0 |
| Merity et al. (2017) – AWD-LSTM | 33M | 68.6 | 65.8 |
| Ours – AWD-LSTM-MoS w/o finetune | 35M | 66.01 | 63.33 |
| Ours – AWD-LSTM-MoS | 35M | **63.88** | **61.45** |
| Merity et al. (2017) – AWD-LSTM + continuous cache pointer † | 33M | 53.8 | 52.0 |
| Krause et al. (2017) – AWD-LSTM + dynamic evaluation† | 33M | 46.4 | 44.3 |
| Ours – AWD-LSTM-MoS + dynamical evaluation† | 35M | **42.41** | **40.68** |

> Table 2: Single model perplexity over WikiText-2. Baseline results are obtained from Merity et al. (2017) and Krause et al. (2017). † indicates using dynamic evaluation.

## Slide 12 — Classical machine learning (five principles)

**Classical machine learning**

From many experiments over history, we have developed a few principles for how we can extract value from limited data

1. Regularization (statistics)
2. Sharpness (optimization)
3. Description length (architecture)
4. Conditioning on less related data (fine-tuning, in-context learning)
5. Procuring more related data (augmentation, filtering)

## Slide 13 — Classical machine learning (what is covered today)

**Classical machine learning**

From many experiments over history, we have developed a few principles for how we can extract value from limited data

1. <u>**Regularization (statistics)**</u>
2. Sharpness (optimization)
3. Description length (architecture)
4. <u>**Conditioning on less related data (fine-tuning, in-context learning)**</u>
5. Procuring more data (augmentation, filtering)

We will cover perspectives 1 and maybe 4 today and 2, 3, and 5 next week

## Slide 14 — Regularization concepts

Section title page: Regularization concepts

## Slide 15 — Perspective from statistics - Bias Variance (linear regression setup)

**Perspective from statistics - Bias Variance**

Simplest example of generalization in statistics comes from linear regression (studied in Belkin et al, 2018, Hastie et al, 2021)

For tractable analysis, assume n data points come from:

arbitrary w in $\mathbb{R}^p$, $\quad x^{(i)} \sim N(0, I_p)$, $\quad \varepsilon^{(i)} \sim N(0, \sigma^2)$, $\quad y^{(i)} = w^T x^{(i)} + \varepsilon^{(i)}$

When $p \lt n$, the linear solution that minimizes mean squared error is given by $w^{\ast} = (X^T X)^{-1} X^T y$. This is called Ordinary Least Squares

## Slide 16 — Perspective from statistics - Bias Variance (p greater than n)

**Perspective from statistics - Bias Variance**

When $p \gt n$, there are multiple solutions that would interpolate the train set and get zero loss. How can we know what will perform best on the test set?

Given no other information, we might want to pick the simplest solution. One operationalization is smallest norm

## Slide 17 — Perspective from statistics - Bias Variance (implicit regularization)

**Perspective from statistics - Bias Variance**

Interestingly, gradient descent, naturally converges to the minimum norm interpolator of the data points. *Inductive bias* or *implicit regularization* of the algorithm

$$\hat{\beta} = \arg\min \left\lbrace \Vert b \Vert_2 : b \text{ minimizes } \Vert y - Xb \Vert_2^2 \right\rbrace = (X^T X)^{+} X^T y$$

A pasted proposition and proof:

> **Proposition 1.** *Initialize* $\beta^{(0)} = 0$, *and consider running gradient descent on the least squares loss, yielding iterates*
>
> $$\beta^{(k)} = \beta^{(k-1)} + tX^T(y - X\beta^{(k-1)}), \quad k = 1, 2, 3, \ldots,$$
>
> *where we take* $0 \lt t \leq 1/\lambda_{\max}(X^T X)$ *(and* $\lambda_{\max}(X^T X)$ *is the largest eigenvalue of* $X^T X$*). Then* $\lim_{k \to \infty} \beta^{(k)} = \hat{\beta}$, *the min-norm least squares solution in (4).*
>
> *Proof.* The choice of step size guarantees that $\beta^{(k)}$ converges to a least squares solution as $k \to \infty$, call it $\tilde{\beta}$. Note that $\beta^{(k)}$, $k = 1, 2, 3, \ldots$ all lie in the row space of $X$; therefore $\tilde{\beta}$ must also lie in the row space of $X$; and the min-norm least squares solution $\hat{\beta}$ is the unique least squares solution with this property. $\square$

## Slide 18 — Perspective from statistics - Bias Variance (latent space model)

**Perspective from statistics - Bias Variance**

One drawback of the linear regression model is that the underlying problem dimension changes as we scale p (parameter count). To fix the underlying problem dimension, we introduce the latent space model

**Figure:** a diagram of three purple boxes. At the bottom, labelled $\mathbb{R}^d$:

$$z^{(i)} \sim N(0, I_d)$$

Arrows lead from it to the two boxes above. Upper left, labelled $\mathbb{R}^p$:

$$x^{(i)} \sim W z^{(i)} + \text{gaussian noise}$$

Upper right, labelled $\mathbb{R}^1$:

$$y^{(i)} \sim \theta z^{(i)} + \text{gaussian noise}$$

A block arrow points from the $x$ box to the $y$ box.

## Slide 19 — Perspective from statistics - Bias Variance (latent space test loss)

**Perspective from statistics - Bias Variance**

Under latent space, there’s an issue where too low of a parameter count means you can’t fit the target distribution and too high of a parameter count overfits to the noise in the data

**Figure:** a chart titled "Latent-space regression: $p/n \lt 1$". x $p/n$, logarithmic, 0.1 to 1. y "Test loss (MSE)", linear, 0 to about 45. One series, purple with dots, "Min-norm (unregularized)": ≈18 at 0.1, ≈16 at 0.18, ≈14 at 0.26, ≈10 at 0.38, ≈7 at 0.5, minimum ≈6.9 at 0.6 to 0.66, ≈10 at 0.79, ≈15 at 0.87, ≈43 at 0.95.

## Slide 20 — Perspective from statistics - Bias Variance (bias and variance)

![Slide 20 — Perspective from statistics - Bias Variance (bias and variance)](../images/15-regularization-fine-tuning-limited-data/slide-20.jpg)

**Perspective from statistics - Bias Variance**

Under latent space, there’s an issue where too low of a parameter count means you can’t fit the target distribution (high $\text{bias}^2$) and too high of a parameter count overfits to the noise in the data (high variance)

**Figure:** two panels.

Left: the same chart as on slide 19.

Right: a schematic, x "Model Complexity", y "Error", with no numbers on either axis. A black U-shaped curve "Total error", a green curve "Variance" rising with complexity and a green curve $\text{Bias}^2$ falling with complexity. A dotted vertical line labelled "Optimal Model Complexity" passes through the point where the two green curves cross, at the bottom of the total-error curve.

## Slide 21 — Perspective from statistics - Bias Variance (picking complexity)

**Perspective from statistics - Bias Variance**

Therefore, we may regularize by picking an optimal model complexity: not too small, not too big. Many formulations of controlling complexity: PAC learning, VC dimension, Rademacher complexity, etc.

**Figure:** the same chart as on slide 19, with a grey block arrow added that points down at the minimum of the curve, near $p/n$ 0.6 to 0.66.

## Slide 22 — Perspective from statistics - Double Descent

![Slide 22 — Perspective from statistics - Double Descent](../images/15-regularization-fine-tuning-limited-data/slide-22.jpg)

**Perspective from statistics - Double Descent**

One of the big surprises in deep learning is that bias variance is *not* an issue and you can keep training larger models. Even in our example, the inductive bias of minimum norm leads to benefits from overparameterization.

**Figure:** a chart titled "Test Loss vs Overparametrization Ratio (Latent Space Model)". x $p/n$, logarithmic, $10^{-1}$ to $10^{1}$. y "Test Loss", linear, 0.0 to 20.0 (the plot runs to about 22). One series, purple with dots, "Test Loss", and a grey dashed vertical line at $p/n = 1$. Left of the line it matches slide 19: ≈17.8 at 0.1, ≈14 at 0.26, ≈7 at 0.5, ≈6.9 at 0.6, ≈14.8 at 0.87, then off the top of the plot. Right of the line it comes back down from off the top: ≈15.5 at 1.15, ≈8.5 at 1.26, ≈5.1 at 1.5, ≈3.3 at 2, ≈2.5 at 3, ≈2.0 at 5, ≈1.85 at 10.

## Slide 23 — Perspective from statistics - Explicit Regularization (ridge regression)

**Perspective from statistics - Explicit Regularization**

In the previous case, we relied on the implicit regularization from overparameterization to do well. However, if we are familiar with problem structure, we can derive better algorithms

Assume we have a prior that the weights are small:

$w \sim N(0, \tau^2 I_p)$, $\quad x^{(i)} \sim N(0, I_p)$, $\quad \varepsilon^{(i)} \sim N(0, \sigma^2)$, $\quad y^{(i)} = w^T x^{(i)} + \varepsilon^{(i)}$

The optimal solution is now $w^{\ast} = (X^T X + (\sigma^2/\tau^2) I_p)^{-1} X^T y$. This is called ridge regression and is uniquely defined for all parameter counts

The prior on $w$ and the term $(\sigma^2/\tau^2) I_p$ are highlighted in cyan.

## Slide 24 — Perspective from statistics - Explicit Regularization (tuned ridge)

![Slide 24 — Perspective from statistics - Explicit Regularization (tuned ridge)](../images/15-regularization-fine-tuning-limited-data/slide-24.jpg)

**Perspective from statistics - Explicit Regularization**

When we tune the strength of ridge regression, bias variance and double descent goes away and we simply get monotone scaling

**Figure:** a chart titled "Latent-space regression with ridge", subtitle "Objective: $\Vert X\beta - y \Vert^2 / n + \lambda \Vert \beta \Vert^2$". x $p/n$, logarithmic, 0.1 to 10. y "Test loss (MSE)", linear, 0.0 to 20.0 (the plot runs to about 22). Grey dashed vertical line at $p/n = 1$. Six series, values by eye:

- Purple, "Min-norm (unregularized)": ≈17.8 at 0.1, ≈7 at 0.5, off the top near 1, ≈3.3 at 2, ≈1.9 at 10.
- Blue, "Ridge $\lambda = 0.01$": ≈17.8 at 0.1, ≈6.6 at 0.65, peak ≈11.7 near 1.05, ≈3.3 at 2, ≈1.9 at 10.
- Cyan, "Ridge $\lambda = 0.1$": ≈17.7 at 0.1, ≈6.6 at 0.5, ≈4.9 at 1, ≈3.0 at 2, ≈1.9 at 10.
- Green, "Ridge $\lambda = 1$": ≈17.6 at 0.1, ≈6.0 at 0.5, ≈3.0 at 1, ≈2.4 at 2, ≈1.8 at 10.
- Orange, "Ridge $\lambda = 10$": ≈17.5 at 0.1, ≈8.8 at 0.5, ≈4.7 at 1, ≈2.7 at 2, ≈1.8 at 10.
- Red, "Ridge $\lambda = 100$": ≈19.5 at 0.1, ≈15.4 at 0.5, ≈12 at 1, ≈8.7 at 2, ≈4.8 at 5, ≈3.0 at 10.

## Slide 25 — Transferring to empirics

**Transferring to empirics**

Since we don’t know the distribution, we don’t know the right complexity measure to regularize (parameter count and norm for linear regression). Nonetheless, we have two lessons

- Lesson 1: Neural network training may have some inductive bias that minimizes the right notion of complexity and improves generalization
- Lesson 2: We have to identify explicit forms of regularization that can improve performance and scaling behavior

## Slide 26 — Regularization empirics

Section title page: Regularization empirics

## Slide 27 — Empirical investigation of regularization

![Slide 27 — Empirical investigation of regularization](../images/15-regularization-fine-tuning-limited-data/slide-27.jpg)

**Empirical investigation of regularization**

How far can regularization take us?

We will follow Pre-training under infinite compute to see different regularization baselines. We will specifically develop scaling laws for how loss changes as compute increases (and approaches infinity)

**Figure:** a chart titled "Comparing scaling recipes with no compute constraints". x "Total parameter count", logarithmic (labelled ticks 150M, 300M, 600M, 1.4B; the axis continues far to the right). y "DCLM validation loss", linear, ticks 3.2 to 3.8. Right axis "Data efficiency", with a mark at each dotted asymptote line. Values by eye.

- Red solid, "Standard recipe": ≈3.84 at 150M, ≈3.79 at 300M, ≈3.75 at 600M, ≈3.76 at 1.4B. Red dotted line at ≈3.75, marked 1.00×.
- Purple dashed, "Regularized recipe (Fit: 0.05/N^1.02 + 3.43)": dots ≈3.75 at 150M, ≈3.59 at 300M, ≈3.51 at 600M, ≈3.46 at 1.4B. Purple dotted line at ≈3.43, marked 2.29×.
- Cyan dashed, "Ensembling recipe (Fit: 0.25/K^1.02 + 3.34)": ten dots, from ≈3.59 at 300M, ≈3.46 at 600M, ≈3.42 at about 900M, ≈3.40 at about 1.2B, falling to ≈3.36 at about 3B. Cyan dotted line at ≈3.34, marked 3.03×.
- Gold dotted, "Joint scaling recipe asymptote (N, K → ∞)": horizontal line at ≈3.17, marked 5.17×.

Citation: the link "Pre-training under infinite compute" in the body text.

## Slide 28 — Setting

**Setting**

We will operate under a limit of 200M training tokens from DCLM with a held-out validation set (Note: your assignment will be on DNA, not DCLM).

We will use a recipe similar to class (transformer, AdamW, etc.)

Since we are assuming infinite compute, we train much larger models than normal, defaulting to a N = 300M parameter model (30x larger than Chinchilla)

## Slide 29 — 1. Current recipes

Section title page:

1. Current recipes
*how well do existing methods handle data constraints?*

## Slide 30 — 1. Current recipes (repeating data and adding parameters)

![Slide 30 — 1. Current recipes (repeating data and adding parameters)](../images/15-regularization-fine-tuning-limited-data/slide-30.jpg)

**1. Current recipes**

We start by considering some existing data-constrained pre-training recipes such as repeating the data [Muennighoff et al, 2023] and increasing parameter count [Kaplan et al, 2020 ; Hoffman et al, 2022]

**Figure:** two pasted charts.

Left, "Return on compute when repeating". x "Tokens (Epochs)", logarithmic: 12B (1), 48B (4), 120B (10), 480B (40), 1.2T (100). y "Final test loss", linear, 2.0 to 3.4. Two orange curves with no legend, and an inset enlarging the points around 4 epochs:

- Solid curve with black-edged dots: ≈3.3 at the left edge, ≈2.85 at 12B, ≈2.58 at 48B, ≈2.53 at about 84B, flattening to ≈2.42 at 480B and fading out.
- Dotted curve: leaves the solid curve at 12B, ≈2.54 at 48B, ≈2.41 at 120B, ≈2.27 at 480B, ≈2.17 past 1.2T.
- Red dashed vertical line at 4 epochs, light orange dashed vertical line at 40 epochs. Annotations: "Up to ≈ 4 epochs repeating is almost as good as new data"; "Rapidly diminishing returns for more repetitions"; "At ≈ 40 epochs, repeating is worthless".

Right, "Data Size Bottleneck". x "Params (non-embed)", logarithmic, ticks $10^{6}$ to $10^{9}$. y "Test Loss", logarithmic (tick spacing widens downward), labelled 2.5 to 4.5. Legend "Data Size": eight series of dots with dotted fitted curves, purple to yellow. Approximate values at about 4e5, 3e6, 2.5e7, 8e7, 3e8 and 7e8 parameters (points hidden under others are left out):

- 21M (darkest purple): 4.69, 4.48, 4.18, 4.13, 4.18, 4.25.
- 43M: 4.40 at 4e5, 4.00 at 3e6, 3.83 at 2.5e7.
- 86M: 3.81 at 3e6, 3.60, 3.55, 3.56, 3.58.
- 172M: 3.41 at 2.5e7, 3.33, 3.32.
- 344M: 3.26 at 2.5e7, 3.17, 3.14.
- 688M: 3.19 at 2.5e7, 2.99, 2.92, 2.93.
- 1.4B: 2.93 at 8e7, 2.77, 2.75.
- 22.0B (yellow): 4.20, 3.65, 3.13, 2.87, 2.59, 2.43.

Citations: Muennighoff et al, 2023; Kaplan et al, 2020 ; Hoffman et al, 2022

## Slide 31 — 1a. Current recipes: epoching

**1a. Current recipes: epoching**

If we repeat the data too many times, we start overfitting

**Figure:** a chart titled "Increasing epoch count". x "Epochs", logarithmic base 2 (1, 2, 4, 8, 16, 32, 64, 128). y "Loss", linear, ticks 3.8 to 5.0. One red series with dots, values by eye: ≈4.99 at 1, ≈4.16 at 2, ≈3.82 at 4, ≈3.79 at 8, ≈3.94 at 16, ≈4.31 at 32, ≈4.66 at 64, ≈4.97 at 128.

Table under the chart:

| Tuned $H$ | 1 | 8 | 128 |
| --- | --- | --- | --- |
| Learning rate | 1e-3 | 1e-3 | 3e-3 |

The embedded image also holds a second, right-hand chart that is covered on this slide and shown from slide 32.

## Slide 32 — 1b. Current recipes: epoching + parameter scaling

![Slide 32 — 1b. Current recipes: epoching + parameter scaling](../images/15-regularization-fine-tuning-limited-data/slide-32.jpg)

**1b. Current recipes: epoching + parameter scaling**

Increasing the parameter count isn’t very helpful, even after tuning epoch count

**Figure:** two charts. Left: the same chart and table as on slide 31. Right, new: "Increasing parameter count". x "Parameter count", logarithmic (150M, 300M, 600M, 1.4B). y "Loss", linear, ticks 3.8 to 5.0. One red series, values by eye: ≈3.84 at 150M, ≈3.79 at 300M, ≈3.75 at 600M, ≈3.76 at 1.4B.

Table under the right chart:

| Tuned $H$ | 150M | 300M | 600M | 1.4B |
| --- | --- | --- | --- | --- |
| Learning rate | 3e-3 | 1e-3 | 1e-3 | 3e-4 |
| Epoch count | 8 | 8 | 4 | 4 |

## Slide 33 — 1b. Current recipes: epoching + parameter scaling (best point)

**1b. Current recipes: epoching + parameter scaling**

Is this the best possible performance under infinite compute?

**Figure:** same figure as slide 32, with a red circle and arrow added on the 600M point of the right chart (≈3.75).

## Slide 34 — 2. Regularized parameter scaling

Section title page:

2. Regularized parameter scaling
*can we get stronger/monotone/clean scaling?*

## Slide 35 — 2. Regularized parameter scaling (recall ridge)

**2. Regularized parameter scaling**

Recall our intuition that we simply need to regularize the norm of our model to prevent overfitting [Nakkiran et al, 2021]

**Figure:** the same chart as on slide 24, "Latent-space regression with ridge".

## Slide 36 — 2. Regularized parameter scaling (higher weight decay)

**2. Regularized parameter scaling**

We find that to get the best possible performance from these over-parameterized, epoched models, it is critical to regularize pre-training with much higher weight decay.

## Slide 37 — 2. Regularized parameter scaling (tuned hyperparameters)

**2. Regularized parameter scaling**

We first jointly tune learning rate, epoch count, and weight decay for each parameter count  by performing an expensive search for locally optimal hyper-parameters

**Figure:** a table, with a purple arrow pointing at its "Tuned H" header. The embedded image also holds a chart to the left of the table, covered on this slide and shown from slide 39.

| Tuned $H$ | 150M | 300M | 600M | 1.4B |
| --- | --- | --- | --- | --- |
| Learning rate | 3e-3 | 3e-3 | 1e-3 | 1e-3 |
| Epoch count | 16 | 16 | 8 | 8 |
| Weight decay | 0.8 | 1.6 | 3.2 | 3.2 |

## Slide 38 — 2. Regularized parameter scaling (optimal weight decay)

**2. Regularized parameter scaling**

The optimal weight decay can be **over 30 times** higher than standard practice of 0.1, likely because our models are now larger than the data and we epoch

**Figure:** same table as slide 37. The purple arrow now points at the weight decay of 3.2 in the 1.4B column.

## Slide 39 — 2. Regularized parameter scaling (power law)

![Slide 39 — 2. Regularized parameter scaling (power law)](../images/15-regularization-fine-tuning-limited-data/slide-39.jpg)

**2. Regularized parameter scaling**

After regularization, our loss follows clean power law scaling!

$$L = 0.05 / N^{1.02} + 3.43$$

**Figure:** the table of slide 37, the equation above, and a chart titled "Regularized parameter scaling", with a purple arrow pointing at the dashed curve. x "Parameter count", logarithmic (150M, 300M, 600M, 1.4B). y "Loss", linear, 3.45 to 3.85. Values by eye.

- Red solid with dots, "Epoched recipe": ≈3.84, ≈3.79, ≈3.75, ≈3.76.
- Purple dashed with dots, "Regularized recipe (Fit: 0.05/N^1.02 + 3.43)": ≈3.75, ≈3.59, ≈3.51, ≈3.46.

## Slide 40 — 2. Regularized parameter scaling (the exponent)

**2. Regularized parameter scaling**

Our law has a model scaling exponent that is much faster than Chinchilla (1.02 vs 0.34). Exponent 1 is predicted by data-constrained scaling theory [Bahri et al, 2021]

$$L = 0.05 / N^{1.02} + 3.43$$

**Figure:** same figure as slide 39; the purple arrow now points at the exponent 1.02.

## Slide 41 — 2. Exponent scaling intuition

**2. Exponent scaling intuition**

Our law has a model scaling exponent that is much faster than Chinchilla (1.02 vs 0.34)

$$L = 0.05 / N^{1.02} + 3.43$$

**Figure:** same figure as slide 40, with the arrow at the exponent.

## Slide 42 — 2. Exponent scaling intuition (variance-limited and resolution-limited)

![Slide 42 — 2. Exponent scaling intuition (variance-limited and resolution-limited)](../images/15-regularization-fine-tuning-limited-data/slide-42.jpg)

**2. Exponent scaling intuition**

Exponent 1 is predicted by data-constrained scaling theory [Bahri et al, 2021]. Specifically, when one resource is finite, the other resource scales with exponent 1, and when one is infinite, we expect a non-1 exponent

**Figure:** a pasted 2 by 2 grid of charts, all with logarithmic x and y axes. Each series is a set of dots with a fitted straight line, and the legend gives only the fitted exponent.

- Top left, "Variance-limited : Theory $\alpha_D = 1$". x "Dataset size (D)", $10^{1}$ to $10^{4}$; y "Loss - Loss(∞)", $10^{-8}$ to $10^{0}$. Eight falling series, $\alpha_D$: 1.02, 1.01, 0.98 (CNN), 1.01, 1.02, 1.10, 1.01, 1.11 (SGD).
- Top right, "Resolution-limited". x "Dataset size (D)", $10^{3}$ to about $6 \times 10^{4}$; y "Loss", $10^{-1}$ to above $10^{0}$. Four series, $\alpha_D$: 0.26, 0.37, 0.40, 0.58.
- Bottom left, "Resolution-limited". x "Width", about 2 to 200; y "Loss". Four series, $\alpha_W$: 0.46, 0.34, 0.62, 0.40. At large widths the dots level off above their fitted lines.
- Bottom right, "Variance-limited : Theory $\alpha_W$ = 1". x "Width", about 60 to $10^{4}$; y "Loss - Loss(∞)", $10^{-5}$ to $10^{0}$. Six series, $\alpha_W$: 0.98 (MSE), 1.03, 1.02 (ERF), 1.01, 1.00, 1.03 (ERF).

## Slide 43 — 2. Regularized parameter scaling (the asymptote)

**2. Regularized parameter scaling**

Thanks to our scaling law, we can estimate the best possible performance under infinite compute via the ***asymptote*** under infinite parameter count

$$L = 0.05 / N^{1.02} + 3.43$$

**Figure:** same figure as slide 39, with a purple arrow now pointing at the constant 3.43 and a second purple arrow running rightwards along the bottom of the chart, toward larger parameter counts.

## Slide 44 — Sensitivity analysis + Extrapolation

![Slide 44 — Sensitivity analysis + Extrapolation](../images/15-regularization-fine-tuning-limited-data/slide-44.jpg)

**Sensitivity analysis + Extrapolation**

**Figure:** two charts, each with x "Parameter count", logarithmic (150M, 300M, 600M, 1.4B), and y "Loss", linear. Values by eye.

Left, "Sensitivity analysis for regularized parameter scaling", y 3.45 to 3.75. Three nearly coincident dashed curves with dots, all ≈3.75 at 150M:

- Purple, "Main body power law (Fit: 0.05/N^1.02 + 3.43)": ≈3.59 at 300M, ≈3.51 at 600M, ≈3.46 at 1.4B.
- Light blue, "Seed 1 power law (Fit: 0.03/N^1.14 + 3.44)": ≈3.58, ≈3.51, ≈3.47.
- Green, "Seed 2 power law (Fit: 0.04/N^1.09 + 3.43)": ≈3.58, ≈3.50, ≈3.46.

Right, "Regularized parameter scaling", y 3.45 to 3.85:

- Red solid with dots, "Epoched recipe": ≈3.84, ≈3.79, ≈3.75, ≈3.76.
- Red stars, "Epoched extrapolation": ≈3.725 just past 1.4B, ≈3.745 at an unlabelled position at the far right (about 3B by the axis spacing).
- Purple dashed with dots, "Regularized recipe (Fit: 0.05/N^1.02 + 3.43)": ≈3.75, ≈3.59, ≈3.51, ≈3.46, continuing to ≈3.445 at the far right.
- Purple stars, "Regularized extrapolation": ≈3.466 just past 1.4B, ≈3.452 at the far right.

## Slide 45 — 2. What is weight decay doing?

![Slide 45 — 2. What is weight decay doing?](../images/15-regularization-fine-tuning-limited-data/slide-45.jpg)

**2. What is weight decay doing?**

From previous assignments, we know that weight decay is secretly just controlling optimization speed via norm. Is weight decay actually regularization?

In the assignment, you will build the relationship between weight decay, learning rate, and loss in the epoched regime. You will also test if Hyperball works well in this regime.

**Figure:** a contour plot titled "0.6144B tokens". x "Peak LR", with only two ticks and grid lines, .0015 and .006, so its scale cannot be read from the spacing; y "WD", logarithmic (.1, .2, .4 evenly spaced). Nine grey dots form a 3 by 3 grid; the middle LR column, unlabelled and without a grid line, sits exactly halfway, which is .003 if the axis is logarithmic (a factor-2 grid) and .00375 if linear. Blue contour lines, one labelled 0.005, are all cut off at the edges of the data; the innermost is a loop open at the top (WD .4), toward the upper left. An orange star inside it, about 30% of the way across at WD ≈.32 (LR ≈.0023 if the axis is logarithmic, ≈.0029 if linear), lies on a black dashed straight line that falls from WD .4 at low LR to WD ≈.12 at LR .006.

## Slide 46 — 3. Ensemble scaling

Section title page:

3. Ensemble scaling
*can we improve upon the parameter scaling asymptote?*

## Slide 47 — 3. Ensemble member scaling

**3. Ensemble member scaling**

Parameter scaling is only one possible limit, are there others?

We investigate ensembling: instead of training bigger models, we train multiple models with different data orders + initializations and average logits at inference

## Slide 48 — 3. Ensemble member scaling: better asymptotes

![Slide 48 — 3. Ensemble member scaling: better asymptotes](../images/15-regularization-fine-tuning-limited-data/slide-48.jpg)

**3. Ensemble member scaling: better asymptotes**

Increasing ensemble member count out-performs increasing parameter count! Instead of training bigger models, it’s better to train multiple models

**Figure:** a chart titled "Ensemble member scaling". x "Total parameter count", logarithmic (labelled ticks 150M, 300M, 600M, 1.4B; the axis continues to the right). y "Loss", linear, 3.35 to 3.75. A cyan arrow points down from the purple point at 1.4B to the cyan curve. Values by eye.

- Purple dashed with dots, "Model scaling: (Fit: 0.05/N^1.02 + 3.43)": ≈3.75 at 150M, ≈3.59 at 300M, ≈3.51 at 600M, ≈3.46 at 1.4B, ≈3.44 at the right end.
- Cyan dashed with ten dots, "300M ensembles (Fit: 0.25/K^1.02 + 3.34)": ≈3.59 at 300M, ≈3.46 at 600M, ≈3.42 at about 900M, ≈3.40 at about 1.2B, then ≈3.38, 3.375, 3.37, 3.367, 3.362 and ≈3.36 at about 3B; ≈3.345 at the right end.

## Slide 49 — 3. Ensemble member scaling: better asymptotes (power law)

**3. Ensemble member scaling: better asymptotes**

We also get power law scaling for ensembles. The exponents are similar and the asymptote is lower, making it better with infinite compute

**Figure:** same chart as slide 48 without the downward arrow. Two new cyan arrows: one points at the 3.34 in the ensemble fit, one runs rightwards along the bottom toward larger parameter counts.

## Slide 50 — 3. Ensemble member scaling: why are ensembles better? (multi-view data)

![Slide 50 — 3. Ensemble member scaling: why are ensembles better? (multi-view data)](../images/15-regularization-fine-tuning-limited-data/slide-50.jpg)

**3. Ensemble member scaling: why are ensembles better?**

Allen-Zhu and Li, 2023 suggest data is “multi-view”, where one of many different features correctly classifies the data, but the best performance comes from using all the features. Parameter scaling is biased to learning only one view of the data

**Figure:** a photograph of a white convertible on a road, with parts circled and labelled: "window", "headlight" and "wheel" in red and white, and a second pair of headlamps circled in blue and labelled "cat eye".

## Slide 51 — 3. Ensemble member scaling: why are ensembles better? (member hyperparameters)

![Slide 51 — 3. Ensemble member scaling: why are ensembles better? (member hyperparameters)](../images/15-regularization-fine-tuning-limited-data/slide-51.jpg)

**3. Ensemble member scaling: why are ensembles better?**

We find evidence for multi-view data when tuning ensemble members: we get better asymptotes when each member is trained with more epochs and less regularization, with each model over-fitting in a different way

**Figure:** three panels.

Left, "Varying ensemble hyper-parameters". x "Ensemble member count K", logarithmic (1 to 5). y "DCLM Loss", linear, 3.3 to 4.1. Twelve dashed curves with dots; ten are faded and have no legend entry, spanning ≈3.59 to ≈4.11 at K = 1 and ≈3.34 to ≈3.48 at K = 5. The two highlighted ones, by eye at K = 1, 2, 3, 4, 5:

- Pink, "Best asymptote: 32 epochs, 0.8 WD (Fit: 0.44/K^1.03 + 3.27)": 3.71, 3.485, 3.41, 3.375, 3.355.
- Black, "Best single model: 16 epochs, 1.6 WD (Fit: 0.25/K^1.02 + 3.34)": 3.587, 3.46, 3.42, 3.395, 3.385.

Middle, heatmap "Single member loss" (rows Epochs, columns Weight Decay); the cell for 16 epochs and 1.6 is boxed in black.

| Epochs | WD 0.4 | WD 0.8 | WD 1.6 |
| --- | --- | --- | --- |
| 8 | 3.656 | 3.595 | 3.607 |
| 16 | 3.684 | 3.589 | **3.587** |
| 32 | 3.870 | 3.710 | 3.643 |
| 64 | 4.111 | 3.903 | 3.768 |

Right, heatmap "Infinite member asymptote" (colour bar "Loss"); the cell for 32 epochs and 0.8 is boxed in pink.

| Epochs | WD 0.4 | WD 0.8 | WD 1.6 |
| --- | --- | --- | --- |
| 8 | 3.379 | 3.384 | 3.424 |
| 16 | 3.296 | 3.282 | 3.336 |
| 32 | 3.301 | **3.271** | 3.308 |
| 64 | 3.345 | 3.303 | 3.323 |

## Slide 52 — 3. Seed science

![Slide 52 — 3. Seed science](../images/15-regularization-fine-tuning-limited-data/slide-52.jpg)

**3. Seed science**

One source of variance is sufficient for almost all of the benefit!

**Figure:** a chart titled "Ensembles with different sources of randomness". x "Ensemble member count", linear, 1 to 5. y "Loss", linear, ticks 3.40 to 3.55. All series start at ≈3.587 at K = 1; values by eye at K = 2, 3, 4, 5.

- Black dashed, "Varying no seed": flat at ≈3.587.
- Purple dashed with dots, "Only train seed (fit: 0.20/K^1.13 + 3.38)": 3.476, 3.442, 3.426, 3.416.
- Green dashed with dots, "Only data seed (fit: 0.24/K^1.10 + 3.34)": 3.457, 3.415, 3.396, 3.385.
- Light blue dashed with dots, "Both seeds (fit: 0.26/K^0.97 + 3.32)": 3.460, 3.414, 3.393, 3.381.

## Slide 53 — 3. Dropout

![Slide 53 — 3. Dropout](../images/15-regularization-fine-tuning-limited-data/slide-53.jpg)

**3. Dropout**

Since ensembling is expensive, one can simulate ensembling by randomly masking a fraction of the activations every training step [Hinton et al, 2012]

**Figure:** two network diagrams. "(a) Standard Neural Net": fully connected layers of 5, 5 and 5 nodes feeding one output. "(b) After applying dropout.": the same layout with several nodes crossed out and their connections removed.

In the assignment, you will test the difference between dropout and ensembling

## Slide 54 — 4. Composing all recipes

Section title page:

4. Composing all recipes
*how far can we push data-efficiency with all of our recipes?*

## Slide 55 — 4. Composing both ensemble and parameter scaling

**4. Composing both ensemble and parameter scaling**

Previously, we were comparing parameter and ensemble scaling. However, there is nothing that stops us from composing them. We characterize the best possible performance of both by computing the double limit

## Slide 56 — 4. Composing both ensemble and parameter scaling (double limit)

**4. Composing both ensemble and parameter scaling**

Previously, we were comparing parameter and ensemble scaling. However, there is nothing that stops us from composing them. We characterize the best possible performance of both by computing the double limit

$$\hat{\mathcal{L}}_ D = \lim_{N \to \infty} \lim_{K \to \infty} \min_{H} \mathcal{L} \left( \mathcal{E}_ {\mathcal{A}} \left( D, N, K, H \right) \right)$$

D tokens
N parameters
K ensemble members
H hyperparams (wd, lr, epochs)

## Slide 57 — 4. Composing both ensemble and parameter scaling (K to infinity)

**4. Composing both ensemble and parameter scaling**

Left: We first send K → ∞ for fixed N, D with hparams selected for the asymptote

**Figure:** a chart titled "Taking member count K → ∞, 200M tokens". x "Ensemble member count K", logarithmic (1 to 5). y "Loss", linear, 3.1 to 3.8. Four dashed fits with dots, values by eye at K = 1, 2, 3, 4, 5:

- Blue, "150M params (Fit: 0.32/K^1.06 + 3.49)": 3.82, 3.65, 3.60, 3.57, 3.555.
- Cyan, "300M params (Fit: 0.44/K^1.03 + 3.27)": 3.71, 3.485, 3.41, 3.375, 3.355.
- Green, "600M params (Fit: 0.58/K^1.06 + 3.21)": 3.79, 3.49, 3.395, 3.345, 3.32.
- Orange, "1.4B params (Fit: 0.52/K^1.06 + 3.17)": 3.695, 3.42, 3.34, 3.295, 3.265.

## Slide 58 — 4. Composing both ensemble and parameter scaling (N to infinity)

![Slide 58 — 4. Composing both ensemble and parameter scaling (N to infinity)](../images/15-regularization-fine-tuning-limited-data/slide-58.jpg)

**4. Composing both ensemble and parameter scaling**

Left: We first send K → ∞ for fixed N, D with hparams selected for the asymptote

Right: We then send N → ∞ for fixed D and achieve a lower asymptote of 3.17

**Figure:** two charts. Left: the same chart as on slide 57. Right, new: "Taking parameter count N → ∞, 200M tokens". x "Parameter count N for ∞ ensembles", logarithmic (150M, 300M, 600M, 1.4B). y "Loss", linear, 3.1 to 3.8. Four black arrows run from the K = 5 end of each left-hand curve to the dot of the same colour on the right.

- Red dashed horizontal line, "Standard recipe": ≈3.75.
- Purple dashed horizontal line, "Regularized asymptote": ≈3.43.
- Grey dashed fit, legend "209M tokens (Fit: 0.01/N^1.62 + 3.17)", through dots at ≈3.495 (150M, blue), ≈3.27 (300M, cyan), ≈3.21 (600M, green) and ≈3.175 (1.4B, orange).

## Slide 59 — 4. Composing both ensemble and parameter scaling (both panels)

**4. Composing both ensemble and parameter scaling**

Left: We first send K → ∞ for fixed N, D with hparams selected for the asymptote

Right: We then send N → ∞ for fixed D and achieve a lower asymptote of 3.17

**Figure:** same two charts as slide 58, without the arrows.

## Slide 60 — Summary of scaling recipes at 200M tokens

**Summary of scaling recipes at 200M tokens**

**Figure:** the chart "Comparing scaling recipes with no compute constraints" from slide 27. On this page the right-hand "Data efficiency" axis and its multipliers are not shown, though the embedded image contains them.

Beside it, four colour-boxed statements, each level with the matching part of the chart:

1. Current approaches over-fit (red box)
2. Regularization has a scaling law + asymptote (purple box)
3. Ensembling has a lower asymptote (cyan box)
4. We can compose our recipes (gold box)

## Slide 61 — 5. Scaling seed token count (section title)

**5. Scaling seed token count**

*do our methods only help at small scale?*

## Slide 62 — 5. Scaling seed token count

**5. Scaling seed token count**

Do these interventions only help at 200M tokens, or do they also help at larger token counts?

We scale up our experiments by estimating the best possible loss of epoching, regularizing, and ensembling at each token scale. We can then measure how much better our method is at different token scales.

## Slide 63 — 5. Scaling seed token count (standard recipe)

**5. Scaling seed token count**

For each seed token count, we find the best possible loss of the standard recipe and regularized recipe (asymptote)

**Figure:** a line chart titled "Varying seed token count D". x "Seed token count D", ticks 209M, 419M, 839M, 1.67B, logarithmic (each step is a doubling, evenly spaced). y "Loss", 2.6 to 3.8 (ticks every 0.2), linear. One series is visible. The embedded image also holds a second series, "Regularized asymptotes", which white boxes cover on this slide.

- Red dashed, "Standard recipe (Fit: $1.30/D^{0.23} + 1.89$)", with a different marker at each token count: circle ≈3.75 at 209M, triangle ≈3.48 at 419M, square ≈3.25 at 839M, cross ≈3.05 at 1.67B.

## Slide 64 — 5. Scaling seed token count (first asymptote)

**5. Scaling seed token count**

For each seed token count, we find the best possible loss of the standard recipe and regularized recipe (asymptote)

**Figure:** two line charts side by side, with a black arrow from the left one to the right one.

Left, "Taking parameter count $N \to \infty$". x "Parameter count N", ticks 150M, 300M, 600M, 1.4B, logarithmic. y "Loss", 2.6 to 3.8, linear. Four grey dashed fitted curves, one per token count, told apart by marker shape. The marker colour encodes parameter count: blue at 150M, teal at 300M, green at 600M, orange at 1.4B. Values are approximate, at 150M, 300M, 600M, 1.4B.

- Circles, "209M tokens (fit: $0.05/N^{1.02} + 3.43$)": ≈3.75, ≈3.59, ≈3.51, ≈3.46.
- Triangles, "419M tokens (fit: $0.04/N^{1.16} + 3.22$)": ≈3.62, ≈3.40, ≈3.30, ≈3.25.
- Squares, "838M tokens (fit: $0.07/N^{1.02} + 3.03$)": ≈3.53, ≈3.28, ≈3.15, ≈3.08.
- Crosses, "1.7B tokens (fit: $0.09/N^{0.97} + 2.88$)": ≈3.47, ≈3.18, ≈3.03, ≈2.95.

Right, "Varying seed token count D", the chart of slide 63, now with the legend entry "Regularized asymptotes (Fit: $1.03/D^{0.23} + 1.96$)" (purple dashed) and one purple point: a circle ≈3.43 at 209M. The rest of the purple series is still covered.

The arrow runs from the 209M curve's point at 1.4B (left) to the purple circle (right).

## Slide 65 — 5. Scaling seed token count (second asymptote)

**5. Scaling seed token count**

For each seed token count, we find the best possible loss of the standard recipe and regularized recipe (asymptote)

**Figure:** same figure as slide 64. New on the right: a purple triangle ≈3.22 at 419M, joined to the 209M circle by the purple dashed line, and a second arrow from the end of the 419M curve on the left to it.

## Slide 66 — 5. Scaling seed token count (third asymptote)

**5. Scaling seed token count**

For each seed token count, we find the best possible loss of the standard recipe and regularized recipe (asymptote)

**Figure:** same figure as slide 65. New on the right: a purple square ≈3.03 at 839M, with a third arrow from the end of the 838M curve on the left.

## Slide 67 — 5. Scaling seed token count (all four asymptotes)

![Slide 67 — 5. Scaling seed token count (all four asymptotes)](../images/15-regularization-fine-tuning-limited-data/slide-67.jpg)

**5. Scaling seed token count**

For each seed token count, we find the best possible loss of the standard recipe and regularized recipe (asymptote)

**Figure:** same figure as slide 66. New on the right: a purple cross ≈2.88 at 1.67B, with a fourth arrow from the end of the 1.7B curve on the left. Both series are now complete:

| Seed token count D | 209M | 419M | 839M | 1.67B |
| --- | --- | --- | --- | --- |
| Standard recipe | ≈3.75 | ≈3.48 | ≈3.25 | ≈3.05 |
| Regularized asymptotes | ≈3.43 | ≈3.22 | ≈3.03 | ≈2.88 |

## Slide 68 — 5. Scaling seed token count (ensembles, 150M parameters)

**5. Scaling seed token count**

For ensembles, for each D, we first send K → ∞ for fixed N with hparams selected for the asymptote.

**Figure:** two line charts side by side, with four black arrows from the left one to the right one. y in both is "Loss", 2.6 to 3.8, linear. Marker shape gives the token count (circle 209M, triangle 419M, square 838M, cross 1.7B) and colour the parameter count.

Left, "Increasing ensemble member count (K → ∞)". x "Ensemble member count", 1 to 5, logarithmic. Four blue ("150M params") dashed curves. Approximate values at K = 1, 2, 3, 4, 5:

- 209M tokens: ≈3.82, ≈3.65, ≈3.60, ≈3.57, ≈3.55.
- 419M tokens: ≈3.64, ≈3.52, ≈3.48, ≈3.46, ≈3.45.
- 838M tokens: ≈3.54, ≈3.44, ≈3.40, ≈3.39, ≈3.38.
- 1.7B tokens: ≈3.46, ≈3.38, ≈3.35, ≈3.33, ≈3.33.

Right, "Member asymptote vs parameter count (N → ∞)". x "Parameter count for ∞ ensembles", ticks 150M, 300M, 600M, 1.4B, logarithmic. Legend:

- "209M tokens (fit: $0.01/N^{1.62} + 3.17$)"
- "419M tokens (fit: $0.04/N^{1.29} + 2.98$)"
- "838M tokens (fit: $0.06/N^{1.11} + 2.81$)"
- "1.7B tokens (fit: $0.10/N^{0.97} + 2.68$)"

The four grey dashed fitted curves are drawn over the whole range, but only the four blue points at 150M are shown: ≈3.50 (209M), ≈3.40 (419M), ≈3.34 (838M), ≈3.29 (1.7B). Each arrow runs from the K = 5 end of a left-hand curve to the matching blue point.

## Slide 69 — 5. Scaling seed token count (ensembles, 300M parameters added)

**5. Scaling seed token count**

For ensembles, for each D, we first send K → ∞ for fixed N with hparams selected for the asymptote.

**Figure:** same figure as slide 68, with the 150M series faded and teal "300M params" series added. Four new arrows run from the teal curves to teal points at 300M on the right.

| Tokens (300M params) | K = 1 | K = 2 | K = 3 | K = 4 | K = 5 | Asymptote (right panel) |
| --- | --- | --- | --- | --- | --- | --- |
| 209M | ≈3.71 | ≈3.48 | ≈3.41 | ≈3.38 | ≈3.36 | ≈3.27 |
| 419M | ≈3.47 | ≈3.31 | ≈3.25 | ≈3.23 | ≈3.21 | ≈3.15 |
| 838M | ≈3.30 | ≈3.18 | ≈3.14 | ≈3.12 | ≈3.11 | ≈3.07 |
| 1.7B | ≈3.20 | ≈3.10 | ≈3.07 | ≈3.05 | ≈3.04 | ≈3.00 |

## Slide 70 — 5. Scaling seed token count (ensembles, 600M parameters added)

**5. Scaling seed token count**

For ensembles, for each D, we first send K → ∞ for fixed N with hparams selected for the asymptote.

**Figure:** same figure as slide 69, with the 150M and 300M series faded and green "600M params" series added, with four arrows to green points at 600M on the right.

| Tokens (600M params) | K = 1 | K = 2 | K = 3 | K = 4 | K = 5 | Asymptote (right panel) |
| --- | --- | --- | --- | --- | --- | --- |
| 209M | ≈3.79 | ≈3.49 | ≈3.39 | ≈3.35 | ≈3.32 | ≈3.21 |
| 419M | ≈3.47 | ≈3.25 | ≈3.18 | ≈3.15 | ≈3.13 | ≈3.05 |
| 838M | ≈3.28 | ≈3.09 | ≈3.02 | ≈2.99 | ≈2.98 | ≈2.91 |
| 1.7B | ≈3.05 | ≈2.94 | ≈2.90 | ≈2.88 | ≈2.87 | ≈2.83 |

## Slide 71 — 5. Scaling seed token count (ensembles, 1.4B parameters added)

**5. Scaling seed token count**

For ensembles, for each D, we first send K → ∞ for fixed N with hparams selected for the asymptote.

**Figure:** same figure as slide 70, with the earlier series faded and orange "1.4B params" series added, with four arrows to orange points at 1.4B on the right.

| Tokens (1.4B params) | K = 1 | K = 2 | K = 3 | K = 4 | K = 5 | Asymptote (right panel) |
| --- | --- | --- | --- | --- | --- | --- |
| 209M | ≈3.70 | ≈3.42 | ≈3.34 | ≈3.30 | ≈3.27 | ≈3.17 |
| 419M | ≈3.48 | ≈3.23 | ≈3.15 | ≈3.11 | ≈3.09 | ≈3.00 |
| 838M | ≈3.22 | ≈3.04 | ≈2.98 | ≈2.95 | ≈2.93 | ≈2.86 |
| 1.7B | ≈3.02 | ≈2.88 | ≈2.84 | ≈2.82 | ≈2.80 | ≈2.75 |

## Slide 72 — 5. Scaling seed token count (three-panel summary)

![Slide 72 — 5. Scaling seed token count (three-panel summary)](../images/15-regularization-fine-tuning-limited-data/slide-72.jpg)

**5. Scaling seed token count**

**Figure:** three line charts in a row. y in all three is "Loss", 2.6 to 3.8, linear. All x axes are logarithmic.

- Left, "Taking member count K → ∞", x "Ensemble member count K" (1 to 5): the left panel of slide 71 with all sixteen curves (four parameter counts by four token counts) at full colour.
- Middle, "Taking parameter count N → ∞", x "Parameter count N for ∞ ensembles" (150M to 1.4B): the right panel of slide 71 with all sixteen points at full colour and the same four fits, labelled "Fit" here.
- Right, "Varying seed token count D", x "Seed token count D" (209M, 419M, 839M, 1.67B): the chart of slide 67 with a third, gold series.

The right panel's three series, each with circle, triangle, square and cross markers:

| Series (printed fit) | 209M | 419M | 839M | 1.67B |
| --- | --- | --- | --- | --- |
| Red, Standard recipe ($1.30/D^{0.23} + 1.89$) | ≈3.75 | ≈3.48 | ≈3.25 | ≈3.05 |
| Purple, Regularized asymptotes ($1.03/D^{0.23} + 1.96$) | ≈3.43 | ≈3.22 | ≈3.03 | ≈2.88 |
| Gold, Ensemble asymptotes ($0.88/D^{0.24} + 1.90$) | ≈3.17 | ≈2.98 | ≈2.81 | ≈2.68 |

## Slide 73 — 5. Scaling seed token count (summary of best possible loss)

**5. Scaling seed token count**

Summary of best possible loss for each method at each token count

**Figure:** the right panel of slide 72, enlarged: "Varying seed token count D" with the red "Standard recipe", purple "Regularized asymptotes" and gold "Ensemble asymptotes" series, same values and fits.

## Slide 74 — 5. Scaling seed token count (about 5 times more data)

**5. Scaling seed token count**

Summary of best possible loss for each method at each token count

Baseline needs ~5 times more data to match the performance of ensembling at 200M tokens

**Figure:** same figure as slide 73.

## Slide 75 — 5. Scaling seed token count (similar exponents)

**5. Scaling seed token count**

Summary of best possible loss for each method at each token count

Baseline needs ~5 times more data to match the performance of ensembling at 200M tokens

Asymptotes and exponents are weirdly similar across methods, suggesting that both methods are a constant data-efficiency win across token scales

**Figure:** same figure as slide 73.

## Slide 76 — 6. Distillation (section title)

**6. Distillation**

*do we need such large parameter counts at inference/training?*

## Slide 77 — 6. Distillation

**6. Distillation**

Are the large parameter counts necessary for the final model and during training?

We find that via distillation, we can achieve data-efficiency gains without largely increasing parameter count

## Slide 78 — 6. Distillation algorithm

**6. Distillation algorithm**

We opt for the simplest algorithm of Sequence KD [Kim and Rush, 2016]

1. Train a teacher model M’ on D tokens
2. Sample from M’ unconditionally (i.e. no prompt) to generate a dataset of D’ tokens
3. Train a student model M from scratch on the mixture of D and D’

## Slide 79 — 6a. Ensemble distillation

**6a. Ensemble distillation**

We follow this algorithm to distill an 8-ensemble into a single model, retaining most of the loss improvement and beating standard parameter scaling

**Figure:** a line chart titled "Distilling a 300M student (200M seed tokens)". x "Total parameter count (billions)", ticks 150M, 300M, 600M, 1.4B, logarithmic. y "DCLM Loss", about 3.27 to 3.77 (ticks 3.3 to 3.7), linear. A grey dotted vertical line marks 300M. White boxes cover the embedded image's self-distillation star, arrow and legend entry, and also hide a short piece of the purple curve just left of 300M.

- Purple dashed, "Regularized recipe (Fit: $0.05/N^{1.02} + 3.43$)", with points: ≈3.75 (150M), ≈3.59 (300M), ≈3.51 (600M), ≈3.46 (1.4B).
- Teal dashed, "300M ensembles (Fit: $0.44/K^{1.03} + 3.27$)", with eight points for 1 to 8 members, placed at total parameter count 300M times K: ≈3.71, ≈3.48, ≈3.41, ≈3.38, ≈3.35, ≈3.34, ≈3.33, ≈3.32.
- Pink star, "8-ensemble distill: 3.36", on the 300M line.

The legend also has a black arrow, "Distilling from teacher to student". A pink arrow runs from the 8-member teal point to the pink star.

## Slide 80 — 6a. Ensemble distillation (optimization dynamics)

**6a. Ensemble distillation**

Therefore, the benefit of ensembles + parameter scaling is more related to optimization dynamics rather than limited expressivity

**Figure:** same figure as slide 79.

## Slide 81 — 6b. Self-distillation

**6b. Self-distillation**

Ensemble distillation removes ensembles at inference time. Do we need them at train time?

At first glance, this seems unlikely assuming that student models can not out-perform their teachers. In fact, papers claim that training on self-generations results in mode collapse [Dohmatob et al, 2024 ; Gerstgrasser et al, 2024 ; Shumailov et al, 2024]

## Slide 82 — 6b. Self-distillation (it improves performance)

**6b. Self-distillation**

Ensemble distillation removes ensembles at inference time. Do we need them at train time?

At first glance, this seems unlikely assuming that student models can not out-perform their teachers. In fact, papers claim that training on self-generations results in mode collapse [Dohmatob et al, 2024 ; Gerstgrasser et al, 2024 ; Shumailov et al, 2024]

Surprisingly, we find that self-distillation (making the student and teacher exactly the same) *improves* performance!

## Slide 83 — 6b. Self-distillation (student beats teacher)

![Slide 83 — 6b. Self-distillation (student beats teacher)](../images/15-regularization-fine-tuning-limited-data/slide-83.jpg)

**6b. Self-distillation**

Even though the teacher has the same architecture and parameter count as the student, the student out-performs the teacher

**Figure:** same figure as slide 79, now uncovered. New: a green star, "Self-distill: 3.43", on the 300M line, with a curved green arrow to it from the single 300M model (teal point ≈3.71).

## Slide 84 — 6b. Self-distillation (implicit ensembling)

**6b. Self-distillation**

Allen-Zhu and Li, 2023 suggest that self-distillation can be seen as implicitly ensembling the trained teacher model and the fresh student model, suggesting a connection between distillation, synthetic data, and ensembling

## Slide 85 — 6b. Self-distillation (does not compose with ensembling)

![Slide 85 — 6b. Self-distillation (does not compose with ensembling)](../images/15-regularization-fine-tuning-limited-data/slide-85.jpg)

**6b. Self-distillation**

We can test this prediction by ensembling multiple independently self-distilled models [Kim et al, 2026]. We find that the self-distillation does NOT compose with ensembling, suggesting they are equivalent benefits

**Figure:** a line chart titled "Synthetic Data Ensembles". x "Ensemble member count", ticks 1 to 5, logarithmic, with the curves extending past 5 to the right edge. y "IID Loss", about 3.16 to 3.72 (ticks 3.2 to 3.7), linear. Five series, each with a dashed fitted curve, points at K = 1 to 5 and a faint horizontal dashed line at its fitted asymptote. Approximate values at K = 1, 2, 3, 4, 5:

- Teal, "300M Real Data Only (fit: $0.38/K^{1.12} + 3.31$)": ≈3.69, ≈3.48, ≈3.42, ≈3.39, ≈3.37.
- Green, "300M Self-Distill (fit: $0.15/K^{1.00} + 3.32$)": ≈3.48, ≈3.40, ≈3.37, ≈3.36, ≈3.35.
- Blue, "300M Stitched Rephrasing (G=32) (fit: $0.20/K^{1.02} + 3.19$)": ≈3.39, ≈3.29, ≈3.26, ≈3.24, ≈3.23.
- Orange, "300M Simple Rephrasing (G=32) (fit: $0.24/K^{1.04} + 3.18$)": ≈3.43, ≈3.30, ≈3.26, ≈3.24, ≈3.23.
- Dark navy, "300M Latent Thoughts (G=32) (fit: $0.19/K^{1.03} + 3.18$)": ≈3.37, ≈3.27, ≈3.24, ≈3.22, ≈3.21.

## Slide 86 — 7. Downstream benefits (section title)

**7. Downstream benefits**

*is it okay that we only looked at validation loss?*

## Slide 87 — 7: Out-of-distribution generalization

**7: Out-of-distribution generalization**

Does in-distribution loss map to out-of-distribution tasks we care about? Historically, many algorithms tried to improve out-of-distribution performance via explicit regularization

## Slide 88 — 7: Out-of-distribution generalization (ID and OOD accuracy)

**7: Out-of-distribution generalization**

One important intuition is that for most algorithms, OOD performance is strongly correlated with ID performance [Recht et al, 2019 ; Miller et al, 2021]

**Figure:** two pasted paper figures.

Left, a scatter plot titled "ImageNet". x "Original test accuracy (top-1, %)", 55 to 85; y "New test accuracy (top-1, %)", 40 to 85; both evenly spaced (linear). A black dashed diagonal $y = x$ and a red fitted line with a shaded band, from about (55, 41) to (85, 74). Blue points with error bars, one per model, follow the red line well below the diagonal: from about (56.5, 44) and (58, 45), through (66.5, 53) and a dense run from 69 to 81 original accuracy, up to about (83, 72).

Right, a grid of scatter plots, each of out-of-distribution accuracy (y) against in-distribution accuracy (x), with a black dashed $y = x$ line and a linear fit. Except in the first panel, the tick spacing is uneven (nonlinear accuracy axes).

| Panel title | x axis | y axis | What it shows |
| --- | --- | --- | --- |
| Sketch of theoretical bounds | In-distribution accuracy (linear, 10 to 90) | Out-of-distribution accuracy | question marks ("Potential model") scattered in a grey band around $y = x$; a green double arrow labelled "OOD / ID discrepancy measure" |
| CIFAR-10.2 | CIFAR-10 test accuracy | CIFAR-10.2 test accuracy | points of all model families on one red line below $y = x$ |
| fMoW-WILDS | In-distribution test accuracy | OOD test worst region accuracy | points on a red line below $y = x$ |
| ImageNetV2 | ImageNet accuracy | ImageNetV2 accuracy | points on a red line slightly below $y = x$ |
| CIFAR-10-C fog | CIFAR-10 test accuracy | Fog accuracy | points near a red line below $y = x$, with more scatter |
| iWildCam-WILDS | ID test macro F1 | OOD test macro F1 | two separate fits: a steep teal line (ImageNet pretrained networks) and a much flatter blue line (other neural networks) |
| YCB-Objects | YCB in-distribution accuracy | YCB OOD accuracy | points around a red line below $y = x$ |
| CINIC-10 | CIFAR-10 test accuracy | CINIC-10 test accuracy | points on a red line below $y = x$ |

Legend: $y = x$ (black dashed), Linear Fit (red), Neural Network (blue), ImageNet Pretrained Network (teal), Random Features (green), Random Forest (orange), KNN (purple), SVM (yellow-green), Linear Model (grey), AdaBoost (pink).

## Slide 89 — 7: Validation loss translates to downstream benchmarks

![Slide 89 — 7: Validation loss translates to downstream benchmarks](../images/15-regularization-fine-tuning-limited-data/slide-89.jpg)

**7: Validation loss translates to downstream benchmarks**

In our setting, better validation loss translates to better average performance on the small model benchmarks of ARC Easy, PiQA, and SciQ

**Figure:** two line charts side by side, sharing one legend: red "Epoched recipe", purple "Model scaling", blue "150M ensembles", teal "300M ensembles", green "600M ensembles", orange "1.4B ensembles", a green star "Self-distill" and a pink star "8-Ensemble distill". Both x axes are logarithmic (tick labels $10^0$ and $10^1$); both y axes are linear. Each ensemble series has five points, for 1 to 5 members, at total parameter count equal to member size times member count.

Left, "Validation loss": x "Total parameter count", y "DCLM Loss" (ticks 3.2 to 3.8). The epoched recipe is a solid line; the others are dashed fitted curves that continue past their points. Right, "Downstream benchmark error": x "Total parameter count (billions)", y "Average Error" (ticks 0.36 to 0.46), points joined by solid lines.

Approximate values, listed in order of increasing parameter count:

| Series | Parameter counts | DCLM loss | Average error |
| --- | --- | --- | --- |
| Epoched recipe | 0.15B, 0.3B, 0.6B, 1.4B | ≈3.84, ≈3.79, ≈3.75, ≈3.76 | ≈0.456, ≈0.447, ≈0.466, ≈0.459 |
| Model scaling | 0.15B, 0.3B, 0.6B, 1.4B | ≈3.75, ≈3.59, ≈3.51, ≈3.46 | ≈0.449, ≈0.416, ≈0.401, ≈0.393 |
| 150M ensembles | 0.15B to 0.75B | ≈3.82, ≈3.65, ≈3.60, ≈3.57, ≈3.55 | ≈0.438, ≈0.425, ≈0.416, ≈0.409, ≈0.406 |
| 300M ensembles | 0.3B to 1.5B | ≈3.71, ≈3.48, ≈3.41, ≈3.38, ≈3.35 | ≈0.415, ≈0.396, ≈0.382, ≈0.376, ≈0.370 |
| 600M ensembles | 0.6B to 3B | ≈3.79, ≈3.49, ≈3.39, ≈3.35, ≈3.32 | ≈0.409, ≈0.389, ≈0.380, ≈0.375, ≈0.365 |
| 1.4B ensembles | 1.4B to 7B | ≈3.70, ≈3.42, ≈3.34, ≈3.30, ≈3.27 | ≈0.412, ≈0.374, ≈0.363, ≈0.357, ≈0.356 |
| Self-distill | 0.3B | ≈3.43 | ≈0.395 |
| 8-Ensemble distill | 0.3B | ≈3.36 | ≈0.378 |

## Slide 90 — Summary (data-constrained regime)

**Summary**

We can compose various forms of regularization (limited epoch count, regularized parameter scaling, ensembling) to improve loss in the data-constrained regime

Suggests that a lot of the algorithms we developed for compute-efficient training may need to be reworked for the data-efficient setting. We will go over such algorithms next Tuesday

Next, we’ll figure out why we’re doing all this pre-training in the first place…

## Slide 91 — Fine-tuning concepts (section title)

**Fine-tuning concepts**

## Slide 92 — Training -> Pre-training

**Training -> Pre-training**

The main motivation for **pre**-training is to **pre**cede training on a target domain of interest (our “pre-training” has honestly just been “training” so far)

Though we’ve discussed how we can improve pre-training data efficiency, we’ll discuss how pre-training can improve fine-tuning data efficiency.

## Slide 93 — In-context learning

![Slide 93 — In-context learning](../images/15-regularization-fine-tuning-limited-data/slide-93.jpg)

**In-context learning**

For a simpler case, we will consider taking a pre-trained model and giving our fine-tuning data (as (x, y) pairs) in-context. Remarkably, people find pre-trained models capable of in-context learning in this fashion

**Figure:** a diagram. A long purple arrow to the right, "Learning via SGD during unsupervised pre-training", is braced as the "outer loop". Below it are three columns of examples, braced as the "inner loop", each with a downward blue arrow labelled "In-context learning".

| Line | sequence #1 | sequence #2 | sequence #3 |
| --- | --- | --- | --- |
| 1 | 5 + 8 = 13 | gaot => goat | thanks => merci |
| 2 | 7 + 2 = 9 | sakne => snake | hello => bonjour |
| 3 | 1 + 0 = 1 | brid => bird | mint => menthe |
| 4 | 3 + 4 = 7 | fsih => fish | wall => mur |
| 5 | 5 + 9 = 14 | dcuk => duck | otter => loutre |
| 6 | 9 + 8 = 17 | cmihp => chimp | bread => pain |

## Slide 94 — In-context learning (Bayesian inference)

![Slide 94 — In-context learning (Bayesian inference)](../images/15-regularization-fine-tuning-limited-data/slide-94.jpg)

**In-context learning**

When you provide samples in-context, optimal pre-trained models would perform Bayesian inference to infer the fine-tuning task + solve it [Xie et al, 2021]

$$p(\text{output} \vert \text{prompt}) = \int_{\text{concept}} p(\text{output} \vert \text{concept}, \text{prompt}) \thinspace p(\text{concept} \vert \text{prompt}) \thinspace d(\text{concept}).$$

**Figure:** a pasted three-step diagram.

1. "**Pretraining documents** are conditioned on a **latent concept** (e.g., biographical text)". An oval "Concept (e.g., wiki bio)" points to the text "Albert Einstein was a German theoretical physicist, widely acknowledged to be one of the greatest physicists of all time. Einstein is best known for developing the theory of relativity, but he also …."
2. "Create **independent examples** from a **shared concept.** If we focus on full names, wiki bios tend to relate them to nationalities." The same oval points to three rows under the headers "Input ($x$)", "Output ($y$)" and "Delimiter": "Albert Einstein was", "German", "\n"; "Mahatma Gandhi was", "Indian", "\n"; "Marie Curie was", "?", with "…brilliant? …Polish?" in red beside it.
3. "**Concatenate examples into a prompt** and predict next word(s). **Language model (LM) implicitly infers the shared concept** across examples despite the unnatural concatenation". The prompt "Albert Einstein was German \n Mahatma Gandhi was Indian \n Marie Curie was" goes into a box "LM", which outputs "Polish".

## Slide 95 — In-context learning (inference and capability)

**In-context learning**

Because we pre-trained a strong model, we can implement both

(1) Implicitly infer the concept of interest

(1) Solve the task conditioned on knowing the concept

Importantly, implicit inference (Part 1) can be done in much fewer samples than actually learning the capability (Part 2)

$$p(\text{output} \vert \text{prompt}) = \int_{\text{concept}} p(\text{output} \vert \text{concept}, \text{prompt}) \thinspace p(\text{concept} \vert \text{prompt}) \thinspace d(\text{concept}).$$

## Slide 96 — Fine-tuning

**Fine-tuning**

We can operationalize fine-tuning as performing the same implicit inference with gradient descent. We can think of our pre-trained model as implementing inference and capabilities

$$f_{\text{PT}}(y \vert x) = \Sigma_i \thinspace \alpha_i(x) \thinspace f_i(y \vert x)$$

for various capabilities $f_i$ (coding, writing, etc.) and $\alpha_i(x)$ that implicitly infers what capability x requires, ideally

$$\alpha_i(x) = P(\text{uses } f_i \thinspace \vert \thinspace x) \ast P(\text{uses } f_i)$$

## Slide 97 — Feature learning

**Feature learning**

$$f_{\text{PT}}(y \vert x) = \Sigma_i \thinspace \alpha_i(x) \thinspace f_i(y \vert x)$$

Fine-tuning can quickly improve loss by reweighting the mixture weights $\alpha_i(x)$ for the target task and also retaining many other general purpose capabilities.

We will soon see examples of how with the right methods, pre-training + fine-tuning can improve data efficiency in-distribution, retain prior capabilities, and improve performance out-of-distribution.

## Slide 98 — Fine-tuning empirics (section title)

**Fine-tuning empirics**

## Slide 99 — Fine-tuning increases effective samples

![Slide 99 — Fine-tuning increases effective samples](../images/15-regularization-fine-tuning-limited-data/slide-99.jpg)

**Fine-tuning increases effective samples**

We can compare training on data from a target task with and without pre-training. Kaplan et al, 2021 finds that pre-training transfers a large amount of effective samples to fine-tuning, improving data efficiency by orders of magnitude

**Figure:** a line chart titled "Visual Explanation of Effective Data Transferred". x "python characters in dataset", $10^4$ to about $3 \times 10^{10}$, logarithmic; y "test loss", about 0.7 to 4.9, logarithmic (labels $10^0$, $2 \times 10^0$, $3 \times 10^0$, $4 \times 10^0$). Two series with points at the same x positions, from about $3 \times 10^5$ to $2 \times 10^{10}$.

- Orange, "trained from scratch": ≈4.4 at $3 \times 10^5$, ≈3.8, ≈3.4, ≈2.7, ≈2.0 at about $9 \times 10^7$, ≈1.20 at about $3 \times 10^8$, ≈1.08, ≈0.96, ≈0.88, ≈0.79, ≈0.75, ≈0.75.
- Blue, "pre-trained on text": ≈1.59 at $3 \times 10^5$, ≈1.48, ≈1.37, ≈1.27, ≈1.20 at about $9 \times 10^7$, ≈1.08 at about $3 \times 10^8$, ≈1.02, ≈0.91, ≈0.86, ≈0.80, ≈0.77, ≈0.74.

The two curves come together above about $10^9$ characters.

Grey annotation arrows: $D_E$, "Total Effective Data" runs from about $1.6 \times 10^8$ (where the from-scratch curve reaches the pre-trained model's first loss) off to the left. It is split into $D_F$, "Fine-tuning dataset" (left of about $3 \times 10^5$) and $D_T$, "Effective Data Transfered" (from there to about $1.6 \times 10^8$).

## Slide 100 — Better pre-training leads to better fine-tuning

![Slide 100 — Better pre-training leads to better fine-tuning](../images/15-regularization-fine-tuning-limited-data/slide-100.jpg)

**Better pre-training leads to better fine-tuning**

Pre-training not only improves fine-tuning data efficiency, it improves it exponentially. In Han et al, 2026, different student models have better fine-tuning slopes and achieve > 100x data efficiency. Same for Chess RL [Shen et al, 2026]

**Figure:** two pasted charts.

Left, "Training Qwen3 family with our recipe". x "Number of synth training data tokens (million)", about 10 to 400, logarithmic; a top axis "#synth tokens / #original tokens" (ticks 10, 30, 100). y "QuaLITY Accuracy (%)", about 43 to 78, linear. Star points with dashed fitted lines, and one horizontal dashed RAG reference line per model. Approximate values at about 11, 22, 44, 88, 177 and 354 million tokens:

| Series (printed fit) | Points | RAG line |
| --- | --- | --- |
| Grey, Ours (Qwen3 1.7B), Fit: $2.21 \cdot \log(n) + 40.26$, $R^2 = 0.926$ | ≈44.6, ≈47.6, ≈49.2, ≈51.2, ≈50.9, ≈53.0 (all six) | 56.0% |
| Blue, Ours (Qwen3 4B), Fit: $3.90 \cdot \log(n) + 43.88$, $R^2 = 0.979$ | ≈53.1, ≈56.6, ≈58.2, ≈61.5 (to 88M) | 65.7% |
| Red, Ours (Qwen3 8B), Fit: $3.42 \cdot \log(n) + 50.81$, $R^2 = 0.972$ | ≈58.2, ≈61.7, ≈64.1, ≈67.2, ≈68.4, ≈70.1 (all six) | 69.2% |
| Teal, Ours (Qwen3 14B), Fit: $4.21 \cdot \log(n) + 51.66$, $R^2 = 0.994$ | ≈61.7, ≈64.8, ≈67.9, ≈70.3 (to 88M) | 72.9% |

The RAG lines are grey (1.7B), blue (4B), plum (8B) and teal (14B).

Right, "20M − Pass@1". x "Total Compute (Log-scale FLOPs)", ticks $10^{17}$, $10^{18}$, $10^{19}$, logarithmic; y "Pass@k (%)", ticks 10 to 40, linear. No legend. A thick black-outlined path of points rises from about 3% near $7.6 \times 10^{16}$ to about 32% near $7.5 \times 10^{18}$. Faded side branches in colours from black through purple to red start at open circles (about 4% to 11%, spread from about $2 \times 10^{17}$ to $6.5 \times 10^{18}$); the later, redder ones climb steeply, while several darker ones rise gradually, ending at about 17%, 20% and 23% to 24% near $4 \times 10^{18}$; a low grey branch reaches about 9% near $1.5 \times 10^{18}$. Blue percentage labels along the upper path read, left to right, 5%, 18%, 23%, 24%, 35%, 32% and 31%.

## Slide 101 — General data efficiency interventions

**General data efficiency interventions**

We can transfer our general data efficiency interventions from pre-training to fine-tuning as well. Kim et al, 2025 with 4B tokens outperforms standard training with 73B tokens (17.5x data-efficiency)

**Figure:** a pasted results table, with small icons above some columns: the Meta logo over "Llama 3B", a cartoon octopus in a graduation cap over CPT "Default" and over "CPT (73B tokens)", and an infinity symbol over $K = 8$.

| Benchmarks | Llama 3B | CPT 4B tokens: Default | CPT 4B: Lower BS | CPT 4B: Epoching ($K = 1$) | K-ensembles: $K = 2$ | $K = 4$ | $K = 8$ | CPT (73B tokens) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GSM8K (8-shot) | 28.23 | 38.44 | 44.50 | 44.05 | 49.28 | 51.80 | **52.99** | 49.51 |
| MATH (4-shot) | 6.90 | 14.38 | 17.64 | 19.74 | 21.84 | 23.04 | **23.50** | 23.40 |
| MATHQA (8-shot) | 35.07 | 38.96 | 41.31 | 42.58 | 45.12 | **46.06** | 45.26 | 44.79 |
| Average | 24.25 | 30.59 | 34.48 | 35.82 | 38.79 | 40.35 | **40.58** | 39.23 |

Boxes drawn on the Average row: black around 24.25 (Llama 3B), red around 30.59 (CPT 4B Default) and 39.23 (CPT 73B), teal around 40.58 ($K = 8$).

## Slide 102 — Challenges in fine-tuning

**Challenges in fine-tuning**

Fine-tuning comes with a unique set of issues

1. How can we best transfer pre-trained performance to the fine-tuned task?
2. How do we preserve our earlier pre-trained performance?
3. How do we improve performance on out-of-distribution evaluations?

## Slide 103 — 1. Transferring pre-trained performance (joint decay schedule)

![Slide 103 — 1. Transferring pre-trained performance (joint decay schedule)](../images/15-regularization-fine-tuning-limited-data/slide-103.jpg)

**1. Transferring pre-trained performance**

How should we handle optimization dynamics? If we kept a joint decay schedule for both stages, then fine-tuning data will be seen when loss is changing the least

**Figure:** a diagram titled "Standard fine-tuning": a long purple block, "Stage 1", followed by a short blue block marked $\gamma T$, "Stage 2". Under it, an unlabelled schedule sketch: a quick warmup, then one smooth cosine-shaped decay to zero spanning both stages.

## Slide 104 — 1. Transferring pre-trained performance (WSD)

![Slide 104 — 1. Transferring pre-trained performance (WSD)](../images/15-regularization-fine-tuning-limited-data/slide-104.jpg)

**1. Transferring pre-trained performance**

Ideally, you would use a WSD schedule for fine-tuning since the most progress happens during the final decay phase

**Figure:** same figure as slide 103, with the schedule sketch replaced: a quick warmup, a long flat stretch, then a straight linear decay to zero starting at about where Stage 2 begins.

## Slide 105 — 1. Transferring pre-trained performance (rewarming)

![Slide 105 — 1. Transferring pre-trained performance (rewarming)](../images/15-regularization-fine-tuning-limited-data/slide-105.jpg)

**1. Transferring pre-trained performance**

In practice, pre-trained models are mostly decayed and don’t release optimizer state. Therefore, we have to compromise by rewarming up the model.

**Figure:** same figure as slide 103, with the schedule sketch replaced: the smooth decay now reaches zero at the end of Stage 1, marked with a red cross, then the rate jumps back up to a lower peak and decays to zero again during Stage 2.

## Slide 106 — 1. Transferring pre-trained performance (flatter solutions)

![Slide 106 — 1. Transferring pre-trained performance (flatter solutions)](../images/15-regularization-fine-tuning-limited-data/slide-106.jpg)

**1. Transferring pre-trained performance**

Even after controlling for this, pre-training might not perfectly predict the fine-tunability of a model.

Watts et al, 2026 find flatter solutions (from higher LR) lead to better fine-tuning

**Figure:** two pasted panels. Colours run from dark purple (lowest LR) to light orange (highest LR).

- (a) "base model": x "Pretraining LR", logarithmic (1e-4, 3e-4, 6e-4, 1e-3, 3e-3); y "Pretraining loss" (ticks 3.42 to 3.46, linear), with a downward arrow. Five points joined by a black line: ≈3.437, ≈3.410, ≈3.412, ≈3.425, ≈3.469. The lowest loss is at 3e-4.
- (b) "base model + fine-tuning": x "Pretraining loss", about 3.5 to 5, linear, with an arrow pointing left; y "Fine-tuning loss", 2.5 to 2.8, linear, with a downward arrow. Five series with different markers and no legend, coloured as the LR points of (a). Dark purple circles lie highest (≈2.68 to 2.74); purple down triangles next (lowest ≈2.59), except at their left end, where one reaches ≈2.81 near pre-training loss 3.55, the highest point in the panel; mauve squares (lowest ≈2.56); salmon pentagons (≈2.54); light orange diamonds lowest (≈2.50 near pre-training loss 4.0 to 4.2).

## Slide 107 — 1. Transferring pre-trained performance (Muon and AdamW)

![Slide 107 — 1. Transferring pre-trained performance (Muon and AdamW)](../images/15-regularization-fine-tuning-limited-data/slide-107.jpg)

**1. Transferring pre-trained performance**

Even after controlling for this, pre-training might not perfectly predict the fine-tunability of a model.

Li et al, 2026 find that Muon can improve pre-training but hurt fine-tuning

**Figure:** four panels, "2.4B tokens", "9.6B tokens", "19.2B tokens" and "38.4B tokens". x "Forgetting", ticks 4 and 5, linear, with an arrow pointing left; y "Fine-tuning loss", about 1.5 to 2.35, linear, with a downward arrow. Two series: blue circles "AdamW" and pink triangles "Muon". Every curve falls from about 2.1 to 2.3 near forgetting 3.8 to 4.1 to about 1.6 to 1.7 near forgetting 4.8 to 5.3.

- 2.4B: Muon lies below and to the left of AdamW; at the right end Muon reaches ≈1.61 and AdamW ≈1.69.
- 9.6B, 19.2B and 38.4B: AdamW lies below Muon over most of the range. At their right ends the values are ≈1.60 (AdamW) and ≈1.57 (Muon) at 9.6B, ≈1.57 and ≈1.60 at 19.2B, and ≈1.58 and ≈1.60 at 38.4B.

## Slide 108 — 2. Catastrophic forgetting

![Slide 108 — 2. Catastrophic forgetting](../images/15-regularization-fine-tuning-limited-data/slide-108.jpg)

**2. Catastrophic forgetting**

Another concern is that fine-tuning on the target task may cause “catastrophic forgetting” of the original task [McCloskey and Cohen, 1989]

**Figure:** a schematic labelled "a", "Sequential training": a block of orange squares, a divider, then a block of blue squares. Below, a sketch of "Performance" against "Time" with no ticks. The orange curve rises to a high plateau, then drops to a low level once the second block starts; the blue curve stays at the bottom until then, then rises to the same high plateau.

## Slide 109 — 2. Catastrophic forgetting (replay)

![Slide 109 — 2. Catastrophic forgetting (replay)](../images/15-regularization-fine-tuning-limited-data/slide-109.jpg)

**2. Catastrophic forgetting**

However, forgetting is almost a non-issue if you replay the original data [Schaul et al, 2015]. Simple demonstration from Marek et al, 2026 using replay data generated from the current model.

**Figure:** two line charts, "Without replay" and "With self-generated replay". x "Training step", 0 to 8K, linear; y "Eval accuracy", 0% to 100%, linear. Four series: add (blue), reversal (orange), sort (green), modadd (red). Grey dashed vertical lines at 0, 2K, 4K and 6K mark where each task starts, in that order. Values are approximate.

- Without replay: each task reaches 100% soon after it starts. add falls after 2K to about 0% by 3.5K, then recovers to about 22% after 7K. reversal drops after 4K, sits at about 12% to 20% until 6K, then falls to near 0%. sort drops to near 0% after 6K. modadd stays at 100% apart from a brief dip to about 90%.
- With self-generated replay: each task reaches 100% after it starts and stays there.

The pasted caption reads: "Figure 3: **Replay mitigates forgetting of language models under shifting tasks.** A small (2M) transformer language model is sequentially trained to perform `add`, `reversal`, `sort`, and `modadd` on 3-digit decimal inputs. **Left:** Using standard training, as the model learns a new task, its accuracy on prior tasks completely degrades. **Right:** By adding self-generated replay data, forgetting is entirely eliminated."

## Slide 110 — 2. Catastrophic forgetting (capacity)

![Slide 110 — 2. Catastrophic forgetting (capacity)](../images/15-regularization-fine-tuning-limited-data/slide-110.jpg)

**2. Catastrophic forgetting**

Marek et al, 2026 further quantify how forgetting is mostly induced by capacity. For example, its most prevalent during pre-training and least prevalent when fine-tuning a model that has not seen many tokens

**Figure:** two panels of training trajectories. In both, a thick grey dashed frontier bounds a hatched region that no curve enters. Only the right panel labels its y axis.

Left, "Pretraining on mixed text": x "Spanish loss" (ticks 2.7, 2.9, 3.3, 4.8, 9.3) and y (ticks 2.9, 3.1, 3.6, 5.1, 9.2), both nonlinear (evenly spaced ticks for unevenly spaced values). A colour bar, "Fraction of Spanish text", runs from 1% (dark purple) to 99% (yellow). All curves start together at the top right, near (9, 9), and descend to end points along the frontier: yellow ones at Spanish loss about 2.8 with English loss about 3.7, dark purple ones at English loss about 2.9 with Spanish loss about 3.2 to 3.75. A dashed box marks the region enlarged on the right.

Right, "Finetuning on Spanish text": x "Spanish loss", 2.7 to 3.8, and y "English loss", about 2.9 to 3.85, both linear. A colour bar, "Regularization coefficient", runs logarithmically from 0.01 (dark blue) to 10 (orange-yellow). Curves start from a cross labelled "overtrained (17K TPP)" at about (3.74, 2.93) and move left toward lower Spanish loss. Their end dots rise in English loss as the coefficient falls, from about 2.97 (orange-yellow, at Spanish loss 3.2) to about 3.69 (dark blue, at 2.75). A row of grey dots lies along the dashed frontier. A separate, nearly flat thick curve starts from a cross labelled "Chinchilla (20 TPP)" at about (3.71, 3.69) and ends at about (2.75, 3.75).

## Slide 111 — 3. Out-of-distribution generalization

**3. Out-of-distribution generalization**

Recall the earlier plot for correlation between ID and OOD generalization. How does pre-training + fine-tuning influence this?

**Figure:** same figure as slide 88.

## Slide 112 — 3. Out-of-distribution generalization (an exception)

**3. Out-of-distribution generalization**

Notice an exception?

**Figure:** same figure as slide 88.

## Slide 113 — 3. Out-of-distribution generalization (iWildCam highlighted)

![Slide 113 — 3. Out-of-distribution generalization (iWildCam highlighted)](../images/15-regularization-fine-tuning-limited-data/slide-113.jpg)

**3. Out-of-distribution generalization**

Notice an exception?

**Figure:** same figure as slide 88, with a purple box drawn around the "iWildCam-WILDS" panel (ID test macro F1 against OOD test macro F1), where the ImageNet pretrained networks (teal) follow a much steeper line than the other neural networks (blue). The box covers the x-axis label of the fMoW-WILDS panel above it.

## Slide 114 — 3. Out-of-distribution generalization (diverse pre-training data)

![Slide 114 — 3. Out-of-distribution generalization (diverse pre-training data)](../images/15-regularization-fine-tuning-limited-data/slide-114.jpg)

**3. Out-of-distribution generalization**

In general, after many attempts at improving OOD generalization, the most robust intervention is pre-training on more diverse data [Fang et al, 2022]

**Figure:** a scatter plot titled "Robustness under distribution shift". x "ImageNet (top-1, %)", ticks 10 to 70; y "Average over 4 shifts (top-1, %)", ticks 5, 15, 25, 35, 45, 55, 65. Both axes are nonlinear (the tick spacing is uneven). A grey dashed $y = x$ line. Values are approximate, as (ImageNet, shifted).

- Blue circles, "ImageNet Classification", with a blue linear fit: from about (23, 9) through (49, 22) and (60, 26) to about (75, 40), well below $y = x$.
- Purple stars, "CLIP zero-shot", with a steeper purple linear fit: seven points from about (60, 47) to (75, 68).
- Pink squares, "YFCC CLIP": about (33, 19) and (38, 20).
- Green hexagons, "ImageNet-Captions CLIP": from about (15, 6) to (33, 12), on the blue fit.
- Yellow diamonds, "YFCC SimCLR + Classification": about (17, 9.8), (25, 11.5) and from 31 to 36 up to about 18. The first two lie at or above both fits (the first clearly above); only those from 31 to 36 lie between them.

## Slide 115 — Summary (fine-tuning)

**Summary**

Treating our modeling task as fine-tuning improves performance

We can squeeze more value if we are careful about the handoff between stages

Catastrophic forgetting may appear problematic but can often be mitigated

Pre-training can improve OOD performance in qualitatively different ways

## Slide 116 — Next week

**Next week**

We now know that we need to revisit all of the choices in the deep learning stack with a fresh eye for data efficiency.

How can we develop data-efficient optimizers? (minimize sharpness?)

How can we develop data-efficient architectures? (minimize description length?)

How should we process our data (keep it and make more?)
