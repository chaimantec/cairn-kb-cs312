---
title: "Lecture 5 — Loss Landscapes: Basins, River Valleys & Saddle Points (slide deck)"
lecture: 5
slides: 65
source_pdf: https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf
numbering: "the deck prints no slide numbers; slide N = PDF page N (1-65)"
figure_audit: "Transcribed by Claude Sonnet 5.6. All 65 slides were compared with page renders by Claude Opus 5.6 on 2026-12-27, 20 of the charts at higher zoom. Printed text, equations and tables had no errors; the axis scales of slides 14, 15, 17, 37 and 47 and values on slides 14, 15, 21, 28 and 47 were corrected. Values not printed on a chart are read by eye and approximate."
images: "38 slides are rendered and shown under their headings (2-5, 7-9, 12, 14-22, 25-28, 32, 36, 37, 41, 43-47, 49, 50, 54, 58-61, 63). Not rendered: title, section and text-only slides (1, 6, 10, 13, 24, 29, 30, 33, 38, 39, 42, 48, 51-53, 55-57, 62, 64, 65); slide 11, which repeats the chart of Lecture 2, slide 38; and slides 23, 31, 34, 35 and 40, whose table or equations are transcribed exactly below."
---

# Lecture 5 — Loss Landscapes: Basins, River Valleys & Saddle Points: slide-by-slide

Text and figures of the Stanford CS312 "Deep Learning Alchemy" (Fall 2026) Lecture 5 deck, "Loss Landscapes Part 1: Basins, River Valley, Critical Points", by Suhas Kotha, transcribed from the page images of the PDF. Cite these as "slide N", which is PDF page N. Diagrams, photographs, screenshots and plots are described in prose since the KB is read as text. Printed typos are kept as printed. Values read by eye from charts are approximate.

Companion pages: [wiki page for this lecture](../../wiki/07-loss-landscapes-basins-river-valleys-saddle-points.md) · [transcript](../transcripts/07-loss-landscapes-basins-river-valleys-saddle-points.md)

## Contents

| Slides | Section |
| ------ | ------- |
| 1–5 | Title, announcements, what the loss landscape is |
| 6–9 | High-dimensional intuitions and the three mental models |
| 10–13 | Basins and mode connectivity: the naive weight average fails |
| 14–23 | Averaging fine-tuned models: with the initialization, across runs, task arithmetic |
| 24–29 | Averaging pre-training runs, and the basins summary |
| 30–38 | Hessians, second-order optimizers, empirical spectra |
| 39–47 | River valley: theory, oscillation, learning rate schedules, model averaging |
| 48–52 | Case study on multiple token horizons, river valley summary |
| 53–59 | Critical points: local minima, saddle points, statistical physics |
| 60–65 | Theory of minima and saddles, synthesis, summary |

---

## Slide 1 — Loss Landscapes Part 1

Title page:

Loss Landscapes Part 1
Basins, River Valley, Critical Points

10/13

## Slide 2 — Announcements

![Slide 2 — Announcements](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-2.jpg)

**Announcements**

Quiz 2 scores are out! It was hard but y’alls average was good!

**Figure:** two grouped bar histograms of quiz scores with an overlaid curve, pasted on a white panel. Both have x "Score (of 140)", linear, ticks 0 to 140 every 10, and y "% of group", linear, ticks 0 to 35 every 5 (labelled on the left chart only; the right chart shares it). Bars are in bins 5 points wide. A thin grey vertical line marks about 55. Legend, in both: "Random guessing (mean 55.1)" (dark grey line with dot markers), "Has assignment (n=84, mean ...)" (blue bars), "No assignment (n=18, mean 80.7)" (orange bars). The random-guessing curve is the same in both: a bell from about 0 at score 7.5, through 1 at 22.5, 4.5 at 32.5, 10 at 42.5, a peak of about 13 at 52.5, 12.6 at 57.5, 9 at 67.5, 4.5 at 77.5, 1.5 at 87.5, to about 0 from 107.5.

Left chart, titled "Exam marks only (with off-by-one credit, no rationale credit)": blue mean 83.3.
Right chart, titled "Final total (current scheme)": blue mean 107.6. The orange bars are the same as on the left.

Bar heights in percent of group, read by eye:

| Score bin | Orange, both charts | Blue, left | Blue, right |
| --------- | ------------------- | ---------- | ----------- |
| 40–45 | 0 | 1.2 | 0 |
| 45–50 | 0 | 3.6 | 0 |
| 50–55 | 0 | 4.8 | 0 |
| 55–60 | 11.1 | 1.2 | 0 |
| 60–65 | 5.6 | 7.1 | 1.2 |
| 65–70 | 5.6 | 4.8 | 1.2 |
| 70–75 | 11.1 | 10.7 | 0 |
| 75–80 | 5.6 | 3.6 | 1.2 |
| 80–85 | 11.1 | 13.1 | 2.4 |
| 85–90 | 11.1 | 9.5 | 7.1 |
| 90–95 | 27.8 | 14.3 | 4.8 |
| 95–100 | 5.6 | 4.8 | 8.3 |
| 100–105 | 5.6 | 9.5 | 7.1 |
| 105–110 | 0 | 1.2 | 17.9 |
| 110–115 | 0 | 7.1 | 16.7 |
| 115–120 | 0 | 2.4 | 9.5 |
| 120–125 | 0 | 1.2 | 10.7 |
| 125–130 | 0 | 0 | 10.7 |
| 130–135 | 0 | 0 | 1.2 |

This week we will be having tutorial. You should have received an email suggesting what time to meet. Plan to ask questions about assignment/quiz 2 in addition to discussing a problem related to the last unit

## Slide 3 — Loss landscapes (open questions)

![Slide 3 — Loss landscapes (open questions)](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-3.png)

**Loss landscapes**

This assignment will be developing an intuition for the loss landscape, or the relationship between the loss and the parameters

Many suspicions remain

- How non-convex is the landscape?
- Do models get stuck anywhere?
- Do models end in the same minima?
- How sharp or flat is the landscape?

**Figure:** a hand-drawn style one-dimensional loss curve on axes labelled $L(\theta)$ (vertical) and $\theta$ (horizontal), with no ticks. From the left the curve falls to a deep minimum, rises to a peak, falls to a shallower minimum, then climbs steeply to the upper right. A purple dot labelled $\theta_t$ sits on the rising right-hand branch, and a second, unlabelled purple dot sits lower on the same branch near the shallower minimum. A thick white straight arrow starts at $\theta_t$ and points down and to the left, leaving the curve. Under it is the update rule

$$\theta_{t+1} = \theta_t - \alpha \nabla_\theta L(\theta)$$

## Slide 4 — Loss landscapes (skip connections)

![Slide 4 — Loss landscapes (skip connections)](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-4.jpg)

**Loss landscapes**

The real loss landscape is much more complicated than our cartoons. For example, the choice of architecture significantly affects the smoothness of the landscape [Li et al, 2018] (linked)

**Figure:** two 3D surface plots coloured from blue (low) to red (high), with no axes or numbers. "(a) without skip connections": a jagged surface with many peaks and ridges around a narrow, sharp pit. "(b) with skip connections": a smooth, nearly flat red sheet with one broad rounded bowl in the middle.

Footer: Visualizing the Loss Landscape of Neural Nets

## Slide 5 — Loss landscapes (literal cartoons)

![Slide 5 — Loss landscapes (literal cartoons)](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-5.jpg)

**Loss landscapes**

The real loss landscape is much more complicated than our cartoons. In fact, its possible to construct loss landscapes that would somewhat defy our intuitions, looking like literal cartoons [Skorokhodov and Burtsev et al, 2025] (linked)

**Figure:** a pasted paper figure of four square filled-contour maps, each with a colour bar from dark blue (low) through white to dark red (high), ticked at 0.4, 1, 4 and ">256". The low-loss (blue) regions form pictures: a bat shape, a skull with crossed bones, a cow-like animal, and a ringed planet. "(a) Loss surface on FashionMNIST dataset" labels the first two; "(b) Loss surface on CIFAR10 dataset" the last two. Caption:

> Figure 1: Examples of a loss landscape of a typical CNN model on FashionMNIST and CIFAR10 datasets found with MPO. Loss values are color-coded according to a logarithmic scale. We used a small VGG-like model which architecture is presented in appendix B; additional visualizations are presented in appendix D. Here we used *test* sets to compute the loss values.

Footer: Loss Patterns of Neural Networks

## Slide 6 — High-dimensional intuitions

**High-dimensional intuitions**

How do we even begin to analyze the landscape?

*“To deal with hyper-planes in a 14-dimensional space, visualize a 3-D space and say 'fourteen' to yourself very loudly. Everyone does it.”* - Geoffrey Hinton

Researchers have developed heuristics to visualize natural high dimensional landscapes via slices/projections of the training landscape, low-dimensional toy examples, and summary statistics of high-dimensional properties

In today’s lecture, we will go over a few mental models for the loss landscape ranging from empirical to theoretical

## Slide 7 — Loss landscape geometry (Model 1: basins)

![Slide 7 — Loss landscape geometry (Model 1: basins)](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-7.png)

**Loss landscape geometry**

Model 1 (Basins): In certain training regimes, the loss landscape is actually convex. If two models end up in the same basin, averaging their weights can result in an even better set of parameters

**Figure:** a purple U-shaped arc (a basin). A teal circle "A" sits on the left side and a teal circle "B" on the right side. A white arrow runs from each to a cyan circle at the bottom of the arc, which is captioned "model weight average".

## Slide 8 — Loss landscape geometry (Model 2: river valley)

![Slide 8 — Loss landscape geometry (Model 2: river valley)](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-8.jpg)

**Loss landscape geometry**

Model 2 (River Valley): Instead of smoothly descending the loss landscape, training oscillates between the valley while making progress along the river

("smoothly descending" is printed in red and "oscillates" in green.)

**Figure:** a V-shaped valley drawn as two tilted purple planes, with a long white arrow under it labelled "river direction", pointing right and slightly down. A chain of many short red arrows runs diagonally down the face of the near wall. A zigzag of long green arrows (rightward and up to the far wall, then short steps back down) advances along the top of the valley in the river direction.

## Slide 9 — Loss landscape geometry (Model 3: critical points)

![Slide 9 — Loss landscape geometry (Model 3: critical points)](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-9.jpg)

**Loss landscape geometry**

Model 3 (Critical points): Does training ever get stuck in local minima or saddle points? Are these points harmful for performance?

**Figure:** a 3D plot of a saddle-shaped surface (blue, with a black mesh) inside a wireframe box. The axes are labelled $V$, $T$ and, vertically, $F(T,V)$; there are no tick values.

## Slide 10 — Basins and Mode Connectivity

Section title page:

Basins and Mode Connectivity

## Slide 11 — Basins (chaotic landscape expectation)

**Basins**

Traditionally, deep learning is thought to have a very chaotic landscape with many local minima. Therefore, it may not be expected for training runs to end up in the same minima

**Figure:** a pasted paper figure of two panels.

Left panel: overlaid histograms of test-set accuracy on a broken x-axis, x "Test-set accuracy", with no y-axis labels. Legend: "Only vary model init" (blue), "Only vary data order" (orange), "Only vary data augs" (green), "Vary all three" (red).

- "CIFAR-10 epochs=1" (ticks 52% to 60% every 2%): four broad, largely overlapping bells centred near 56.5%, spanning about 52% to 60%. The "Vary all three" one is the widest and lowest.
- "epochs=64" (ticks 93.5%, 94.0%): four nearly identical bells centred near 93.75%, spanning about 93.2% to 94.4%.

Right panel, titled "Random factor isolation": line chart, x "Training epochs", logarithmic (base 2), ticks 1, 2, 4, 8, 16, 32, 64, 128; y "Accuracy std", linear, 0.0% to 1.4% every 0.2%. Approximate values at epochs 1, 2, 4, 8, 16, 32, 64, 128:

- Only vary model init (blue circles): 1.01%, 0.73%, 0.38%, 0.24%, 0.19%, 0.17%, 0.16%, 0.15%.
- Only vary data order (orange triangles): 1.15%, 0.83%, 0.42%, 0.25%, 0.19%, 0.17%, 0.16%, 0.15%.
- Only vary data augs (green squares): 1.02%, 0.71%, 0.37%, 0.23%, 0.19%, 0.17%, 0.16%, 0.15%.
- Vary all three (red diamonds): 1.33%, 0.92%, 0.45%, 0.26%, 0.19%, 0.17%, 0.16%, 0.15%.

## Slide 12 — Most simple example fails

![Slide 12 — Most simple example fails](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-12.jpg)

**Most simple example fails**

Initial experiment: train two default d8 models completely separately and average their weights. The average of their weights results in a totally nonsensical model. Since the intermediate models are worse, the endpoints are not in the same basin

**Figure:** line chart, x "Weight mixture $\alpha$: $\theta_\alpha = (1-\alpha)\theta_{42} + \alpha\theta_{43}$", linear, 0.0 to 1.0 every 0.2; y "Validation loss (nats/token)", linear, ticks 3 to 8. Legend: "Interpolated weights" (purple line with dots) and "Linear interpolation of endpoint losses" (grey dotted line, flat at about 2.94). The endpoints are red open circles, labelled "Seed 42: 2.942" (left) and "Seed 43: 2.939" (right). The peak is labelled "50/50 average: 7.795".

- Interpolated weights, at $\alpha$ = 0, 0.05, ..., 1.0: about 2.94, 2.96, 3.03, 3.2, 3.55, 4.19, 5.14, 6.2, 7.06, 7.63, 7.8, 7.69, 7.33, 6.46, 5.2, 4.17, 3.5, 3.18, 3.02, 2.96, 2.94.

## Slide 13 — Most simple example fails (but fine-tuning)

**Most simple example fails**

However, there are many examples where models do end up in the same minima. In addition to pre-training, we will look to the many examples in fine-tuning.

## Slide 14 — Averaging fine-tuning with initialization (WiSE-FT)

![Slide 14 — Averaging fine-tuning with initialization (WiSE-FT)](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-14.jpg)

**Averaging fine-tuning with initialization**

We first analyze averaging a fine-tune and its initialization [Wortsman and Ilharco et al, 2021] (linked). By averaging their weights, you can improve in-distribution (and out-of-distribution) performance.

**Figure:** three line-and-marker scatter plots, each with x "ImageNet (top-1, %)" and y "Avg. accuracy on 5 distribution shifts". The x tick spacing widens to the right, so the ImageNet axis is not linear. Legend: "Weight-space ensemble (end-to-end)" (pink line with small squares), "Weight-space ensemble with $\alpha = 0.5$" (cyan square), "BASIC-L zero-shot" (purple octagon), "BASIC-L fine-tuned end-to-end" (orange octagon), "ViT-H/14 (JFT) zero-shot" (brown-red pentagon), "ViT-H/14 (JFT) fine-tuned end-to-end" (orange pentagon), "ALIGN zero-shot" (green plus), "ALIGN fine-tuned end-to-end" (orange plus). In each, the pink curve runs from the zero-shot point to the fine-tuned point and bulges above and beyond the endpoints. Approximate (ImageNet, shifts) values:

- BASIC-L (x 85 to 88, y 76 to about 86): zero-shot (85.6, 84.1); highest shift accuracy about (87.3, 85.2); $\alpha = 0.5$ (87.85, 83.4); largest ImageNet about 87.9; fine-tuned (87.45, 76.3).
- ViT-H/14 (JFT) (x 70 to about 86, y 64 to about 73.5): zero-shot (72.9, 65.3); highest shift accuracy about (84.2, 72.6); $\alpha = 0.5$ (82.8, 72.1); fine-tuned (85.6, 69.8).
- ALIGN (x 75 to about 89, y 74 to 79): zero-shot (76.4, 74.6); $\alpha = 0.5$, also the highest shift accuracy, (86.3, 78.45); fine-tuned (88.1, 75.0).

Footer: Robust fine-tuning of zero-shot models

## Slide 15 — Averaging fine-tuning with initialization (vs hyperparameter tuning)

![Slide 15 — Averaging fine-tuning with initialization (vs hyperparameter tuning)](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-15.jpg)

**Averaging fine-tuning with initialization**

The hull induced by averaging can even outperform tuning various hyperparameters such as learning rate, epoch count, weight decay, etc.

**Figure:** a pasted paper figure of five scatter plots, each with x "ImageNet (top-1, %)" (ticks 65, 70, 75, 80, spaced wider to the right, so not linear) and y "Avg. accuracy on 5 distribution shifts" (linear, 50 to 65). A shared legend gives "CLIP zero-shot models" (large purple stars), "Linear fit (CLIP zero-shot models)" (thick light purple line) and "Weight-space ensemble (end-to-end)" (pink line with squares). All five show the stars at about (66.2, 53.7), (68.4, 58.2) and (70.7, 62.0). In the first four, the pink ensemble curve starts at the middle star, peaks at about (80, 63.3), turns at about 82.6% ImageNet and ends at about (81.4, 53.6); it lies above or to the right of almost all the other points.

- "Hyperparameter: Fix learning rate, vary number of epochs": series LR = $1\cdot10^{-7}$ (blue triangles, points annotated "2", "4", "10" "epochs"), $1\cdot10^{-6}$ (orange down-triangles), $3\cdot10^{-6}$ (green plus), $1\cdot10^{-5}$ (red hexagons), $2\cdot10^{-5}$ (purple crosses), $3\cdot10^{-5}$ (brown right-triangles).
- "Hyperparameter: Fix number of epochs, vary learning rate": series Epochs = 2 (green plus), 4 (orange down-triangles), 10 (blue triangles), with points annotated "1e-07", "1e-06", "3e-06", "1e-05", "2e-05", "3e-05" and "learning rate".
- "Hyperparameter: optimizer and regularization": AdamW (blue triangles), SGD (orange down-triangles), Adam no decay (green plus), Adam regularize to zero-shot (red hexagons). Printed in the panel: "Varying LR, number of epochs, and regularization coefficient." (the second line in red).
- "Hyperparameter: terminating training early": "Evaluation along optimization trajectory" (grey dashed lines), "Hyperparameter config (completed training)" (pink triangles), "Select early termination solutions" (grey down-triangles), annotated "Iteration 250", "1000", "2500".
- "Weight-space ensembles (varied hyperparameters)": "Weight-space ensemble" (many pale pink curves) and "Hyperparameter config" (pink triangles).

Footer: Robust fine-tuning of zero-shot models

## Slide 16 — Averaging fine-tuning with initialization (reasoning models)

![Slide 16 — Averaging fine-tuning with initialization (reasoning models)](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-16.jpg)

**Averaging fine-tuning with initialization**

This technique can be used with other performance tradeoffs such as accuracy and coverage for reasoning models [Dang et al, 2025] (linked)

**Figure:** three connected scatter plots, linear axes, with points annotated by interpolation coefficient.

- "WiSE-FT on GSM8k", Gemma-2-2B (cyan), x "Pass@1" (0.575, 0.600, 0.625), y "Pass@8" (0.78 to 0.84). Labelled points (x, y, approximate): 0.05 (0.609, 0.787), 0.25 (0.630, 0.82), 0.5 (0.628, 0.849), 0.75 (0.603, 0.850), 0.9 (0.565, 0.837).
- "WiSE-FT on MATH500", Qwen-2.5-0.5B (orange), x "Pass@1" (0.18 to 0.20), y "Pass@8" (0.42 to 0.47). Labelled points: 0.1 (0.181, 0.427), 0.25 (0.191, 0.439), 0.5 (0.199, 0.464), 0.75 (0.191, 0.457), 0.9 (0.180, 0.440).
- "WiSE-FT on AIME24", Qwen2.5-7B-Inst. (red), x "Pass@1" (0.28 to 0.32), y "Pass@16" (0.60 to 0.75). Points: 0.1 (0.294, 0.613), 0.2 (0.314, 0.697), 0.3 (0.312, 0.682), 0.4 (0.318, 0.726), 0.5 (0.312, 0.708), 0.6 (0.300, 0.690), 0.7 (0.303, 0.662), 0.8 (0.297, 0.656), 0.9 (0.285, 0.664).

Caption:

> **Figure 2: Pass@1 vs. Pass@K across Interpolation Coefficients** We perform WiSEFT with $\delta \in [0.1, 0.9]$ between the first and last checkpoints of model (in legend) finetuned on GSM8K, MATH, and OpenThoughts-114K, then evaluate on GSM8K, MATH500, and AIME24, respectively. Early SFT model observe higher Pass@K (y-axis) while later SFT model observes higher Pass@1 (x-axis). The interpolated model observe best of both metrics.

Footer: Weight Ensembling Improves Reasoning in Language Models

## Slide 17 — Averaging fine-tuning runs (Model Soups)

![Slide 17 — Averaging fine-tuning runs (Model Soups)](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-17.jpg)

**Averaging fine-tuning runs**

For fine-tuned models, you can average completely separate runs! One representative paper is Model Soups [Wortsman et al, 2022] (linked)

**Table:**

| | Method | Cost |
| --- | --- | --- |
| Best on val. set | $f(x, \arg\max_i \mathsf{ValAcc}(\theta_i))$ | $\mathcal{O}(1)$ |
| Ensemble | $\frac{1}{k}\sum_{i=1}^{k} f(x, \theta_i)$ | $\mathcal{O}(k)$ |
| Uniform soup | $f\left(x, \frac{1}{k}\sum_{i=1}^{k} \theta_i\right)$ | $\mathcal{O}(1)$ |
| Greedy soup | Recipe 1 | $\mathcal{O}(1)$ |
| Learned soup | Appendix I | $\mathcal{O}(1)$ |

**Algorithm:**

> **Recipe 1** GreedySoup
>
> **Input:** Potential soup ingredients $\lbrace \theta_1, ..., \theta_k \rbrace$ (sorted in decreasing order of ValAcc($\theta_i$)).
>
> ingredients $\leftarrow \lbrace\rbrace$
>
> **for** $i = 1$ **to** $k$ **do**
>
> &emsp;**if** ValAcc(average(ingredients $\cup \lbrace \theta_i \rbrace$)) $\geq$ ValAcc(average(ingredients)) **then**
>
> &emsp;&emsp;ingredients $\leftarrow$ ingredients $\cup \lbrace \theta_i \rbrace$
>
> **return** average(ingredients)

**Figure:** scatter plot, x "ImageNet Accuracy (top-1, %)", 75 to 81, with ticks slightly wider apart to the right; y "Avg. accuracy on 5 distribution shifts", linear, 35 to 55. Series:

- Greedy Soup (purple star): one point at about (81.0, 50.8).
- Uniform Soup (blue circle): one point at about (80.0, 51.4).
- Initialization (grey hexagon): one point at about (75.6, 47.0).
- Various hyperparameters (green diamonds): many points, mostly at 76 to 80.4 on ImageNet and 46 to 50.5 on the shifts, with a scatter of lower ones down to about 36.7. All are left of both soups.

## Slide 18 — Averaging fine-tuning runs (seeds)

![Slide 18 — Averaging fine-tuning runs (seeds)](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-18.jpg)

**Averaging fine-tuning runs**

Most controlled experiment: fine-tunes with different seeds can be averaged for better performance.

**Figure:** two line charts with x "Random seed / Number of models" (1 to 5). Left y "ImageNet (top-1, %)", linear, ticks 79.5, 80.0, 80.5; right y "Avg. accuracy on 5 distribution shifts", linear, 43 to 49. Shared legend of six series. Approximate values at 1, 2, 3, 4, 5:

| Series (colour, marker) | ImageNet | 5 distribution shifts |
| --- | --- | --- |
| Individual models (IN-22k pre-training) (blue circles) | 79.48, 79.36, 79.36, 79.36, 79.39 | 43.4, 43.5, 43.5, 43.2, 43.5 |
| Individual models (CLIP pre-training) (orange squares) | 80.31, 80.47, 80.38, 80.33, 80.45 | 47.8, 48.0, 48.0, 48.0, 48.1 |
| Uniform soup (IN-22k pre-training) (green triangles) | 79.48, 79.53, 79.51, 79.57, 79.55 | 43.4, 43.7, 43.8, 43.7, 43.8 |
| Uniform soup (CLIP pre-training) (red down-triangles) | 80.31, 80.67, 80.79, 80.91, 80.97 | 47.8, 48.75, 49.1, 49.15, 49.15 |
| Ensemble (IN-22k pre-training) (purple crosses) | 79.48, 79.57, 79.56, 79.56, 79.54 | 43.4, 43.5, 43.6, 43.55, 43.6 |
| Ensemble (CLIP pre-training) (brown plus) | 80.31, 80.70, 80.93, 81.03, 81.08 | 47.8, 48.5, 48.8, 48.9, 48.9 |

Footer: Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time

## Slide 19 — Averaging fine-tuning runs (geometric intuition)

![Slide 19 — Averaging fine-tuning runs (geometric intuition)](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-19.jpg)

**Averaging fine-tuning runs**

Geometric intuition: the weights are in a loss basin and averaging two weights gets closer to the bottom even though the models achieve similar loss

**Figure:** a 2 by 3 grid of filled contour plots on two-dimensional slices of weight space (red-brown is lowest, blue highest). Columns: "ImageNet train loss", "ImageNet test error", "Avg. error on 5 distribution shifts". The x-axis runs from 0 to 120 in all; the y-axis from 0 to about 23 in the top row and 0 to about 4 in the bottom row. Each plot has a star $\theta_0$ at the origin with grey arrows to two fine-tuned solutions. Legend: "Initialization" (star), "LR $= 3\cdot10^{-5}$ (seed 0)" (blue square, at about (120, 0)), "LR $= 3\cdot10^{-5}$ (seed 1)" (blue diamond, at about (118, 23), top row), "LR $= 3\cdot10^{-6}$" (pink circle, at about (12, 4.1), bottom row). The top-left plot labels the horizontal arrow "Fine-tuning". Colour bar levels:

- Train loss: 3.6e-04, 8.7e-04, 1.1e-03, 1.6e-03, 2.2e-03, 3.2e-03, 4.8e-03, 7.2e-03, 1.1e-02, above 1.1e-02.
- Test error: 21.5, 21.9, 22.4, 23.3, 25.2, 29.1, 37.2, 54.2, 89.4, above 89.4.
- Shift error: 46.2, 46.6, 47.0, 47.7, 49.2, 52.1, 57.9, 69.4, 92.2, above 92.2.

In the train-loss plots the lowest region is a broad area on the right. In the four error plots the lowest region is a closed patch between the fine-tuned solutions: around (95, 9) top test error, (50, 5) top shift error (the innermost level there is orange, not red-brown), (65, 1.8) bottom test error and (33, 1.7) bottom shift error.

Caption:

> Figure 2: The solution with the highest accuracy is often not a fine-tuned model but rather lies between fine-tuned models. This figure shows loss and error on a two dimensional slice of the loss and error landscapes. We use the zero-shot initialization $\theta_0$ and fine-tune twice (illustrated by the gray arrows), independently, to obtain solutions $\theta_1$ and $\theta_2$. As in Garipov et al. (2018), we obtain an orthonormal basis $u_1, u_2$ for the plane spanned by these models, and the $x$ and $y$-axis show movement in parameter space in these directions, respectively.

Footer: Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time

## Slide 20 — Averaging fine-tuning runs (angle between models)

![Slide 20 — Averaging fine-tuning runs (angle between models)](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-20.jpg)

**Averaging fine-tuning runs**

Paper suggests that models that are more different (higher angle between weights) increase gain from weight averaging. To get more variation, they aggregate over different hyperparameters (learning rates, augmentation strengths)

**Figure:** scatter plot, x "Angle between models $\phi$", linear, ticks 20 to 80; y "Accuracy gain $\mathrm{Acc}(\frac{1}{2}\theta_1 + \frac{1}{2}\theta_2) - \frac{1}{2}(\mathrm{Acc}(\theta_1) + \mathrm{Acc}(\theta_2))$", linear, 0 to 5. The points rise steadily with the angle.

- Vary seed (blue circles): from about (17, 0.03) to (60, 1.7), with the highest at about (58, 2.3).
- Vary learning rate (orange squares): from about (26, 0.25) to (72, 3.9).
- Vary augmentation (green triangles): from about (61, 1.8) to (78, 4.9), mostly between 68 and 78 degrees.

Caption:

> Figure 3: The advantage of averaging solutions ($y$-axis) is correlated with the angle $\phi$ between between solutions, while varying hyperparameter configurations between pairs enables a larger $\phi$. Each point corresponds to a pair of models $\theta_1, \theta_2$ that are fine-tuned independently from a shared initialization $\theta_0$ with different hyperparameter configurations. The angle $\phi$ between between solutions refers to the angle between $\theta_1 - \theta_0$ and $\theta_2 - \theta_0$ (i.e., the initialization is treated as the origin). Accuracy is averaged over ImageNet and the five distribution shifts described in Section 3.1.

Footer: Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time

## Slide 21 — Averaging fine-tuning runs (number of models)

![Slide 21 — Averaging fine-tuning runs (number of models)](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-21.jpg)

**Averaging fine-tuning runs**

Similar scaling trends when aggregating across different hyperparameters. Greedily keeping the best hyperparameters gets better performance may even be essential

**Figure:** two line charts with x "Number of models", linear, 0 to about 72. Left y "ImageNet (top-1, %)", 77.0 to 81.5 every 0.5; right y "Avg. accuracy on 5 distribution shifts", 45 to 52. Shared legend; each series also has faint lines of the same colour around it. Approximate values at about 1, 10, 30, 50, 72 models:

| Series (colour, style) | ImageNet | 5 distribution shifts |
| --- | --- | --- |
| Greedy soup (purple, stars) | 77.55, 80.3, 80.7, 80.7, 80.8 | 47.2, 50.1, 51.2, 51.2, 51.3 |
| Uniform soup (blue, circles) | 77.55, 79.4, 79.7, 80.0, 80.0 | 47.2, 49.3, 50.6, 51.4, 51.45 |
| Best individual model on ImageNet held-out val set (brown, crosses) | 77.55, 80.0, 80.2, 80.4, 80.4 | 47.2, 48.1, 48.0, 47.85, 47.85 |
| Ensemble (more compute) (red dashed, squares) | 77.55, 81.0, 81.15, 81.2, 81.2 | 47.2, 49.2, 50.2, 50.7, 50.8 |
| Avg. individual model (grey dashed, flat) | 77.9 | 46.55 |

At 1 model the four methods are the same single model, so their lines start from one point.

Footer: Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time

## Slide 22 — Averaging fine-tuning tasks (task arithmetic)

![Slide 22 — Averaging fine-tuning tasks (task arithmetic)](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-22.jpg)

**Averaging fine-tuning tasks**

The weight space around fine-tuning is so well-behaved that separate fine-tuned can be applied via addition/subtraction [Ilharco et al, 2022] (linked)

**Figure:** a pasted paper diagram in four panels, each with grey circles for models and arrows for weight differences.

- "a) Task vectors": a blue arrow from $\theta_{\mathrm{pre}}$ to $\theta_{\mathrm{ft}}$, with a wiggly dashed path between them; $\tau = \theta_{\mathrm{ft}} - \theta_{\mathrm{pre}}$.
- "b) Forgetting via negation": a faint blue arrow $\tau$ and an orange arrow in the opposite direction, $\tau_{\mathrm{new}} = -\tau$. "Example: making a language model produce less toxic content".
- "c) Learning via addition": $\tau_{\mathrm{new}} = \tau_A + \tau_B$, a parallelogram with faint arrows $\tau_A$, $\tau_B$ and a purple sum. "Example: building a multi-task model".
- "d) Task analogies": $\tau_{\mathrm{new}} = \tau_C + (\tau_B - \tau_A)$, with faint arrows $\tau_A$, $\tau_B$, $\tau_C$ and a purple result. "Example: improving domain generalization".

Footer: Editing Models with Task Arithmetic

## Slide 23 — Averaging fine-tuning tasks (forgetting by negation)

**Averaging fine-tuning tasks**

By fine-tuning the model on the task of interest and negating the task vector, we can remove the capability that we introduced into the model

**Table:** pasted from the paper, with this caption above it:

> Table 1: **Forgetting image classification tasks via negation**. Results are shown for CLIP models, reporting average accuracy (%) on the eight target tasks we wish to forget (Cars, DTD, EuroSAT, GTSRB, MNIST, RESISC45, SUN397 and SVHN), and the control task (ImageNet). Negating task vectors reduce the accuracy of a pre-trained ViT-L/14 by 45.8 percentage points on the target tasks, with little loss on the control task. Additional details and results are shown in Appendix B.

| Method | ViT-B/32 Target (↓) | ViT-B/32 Control (↑) | ViT-B/16 Target (↓) | ViT-B/16 Control (↑) | ViT-L/14 Target (↓) | ViT-L/14 Control (↑) |
| --- | --- | --- | --- | --- | --- | --- |
| Pre-trained | 48.3 | 63.4 | 55.2 | 68.3 | 64.8 | 75.5 |
| Fine-tuned | 90.2 | 48.2 | 92.5 | 58.3 | 94.0 | 72.6 |
| Gradient ascent | 2.73 | 0.25 | 1.93 | 0.68 | 3.93 | 16.3 |
| Random vector | 45.7 | 61.5 | 53.1 | 66.0 | 60.9 | 72.9 |
| Negative task vector | 24.0 | 60.9 | 21.3 | 65.4 | 19.0 | 72.9 |

No cell is bolded.

Footer: Editing Models with Task Arithmetic

## Slide 24 — Averaging two separate pre-training runs (question)

**Averaging two separate pre-training runs**

If weight averaging works so well for fine-tuning, why doesn’t it work for pre-training?

## Slide 25 — Averaging two separate pre-training runs (permutation symmetry)

![Slide 25 — Averaging two separate pre-training runs (permutation symmetry)](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-25.jpg)

**Averaging two separate pre-training runs**

Git Re-Basin [Ainsworth et al, 2022] (linked) and Model Fusion via OT [Singh and Jaggi 2019] (linked) believe that models belong to the same basin under permutation symmetry.

**Figure 1:** a diagram of a small three-layer network on the left and the same network on the right with its hidden neurons (light blue, green, orange) reordered, their coloured edges moving with them. A curved arrow between them is labelled "Permuting Neurons", and a large equals sign below is labelled "Invariant under Permutation".

**Figure 2:** a filled contour plot titled "Git Re-Basin" with two elongated red (low) basins on a blue background. $\Theta_{\mathbf{A}}$ is in the left basin and $\Theta_{\mathbf{B}}$ in the right one; the straight line between them passes through the high region between the basins, marked with a red cross. A dashed white arrow carries $\Theta_{\mathbf{B}}$ to $\pi(\Theta_{\mathbf{B}})$ in the left basin, and the straight line from $\Theta_{\mathbf{A}}$ to $\pi(\Theta_{\mathbf{B}})$ is marked with a green check mark.

Footer: Git Re-Basin: Merging Models modulo Permutation Symmetries

## Slide 26 — Averaging two separate pre-training runs (still below ensembling)

![Slide 26 — Averaging two separate pre-training runs (still below ensembling)](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-26.jpg)

**Averaging two separate pre-training runs**

Git Re-Basin [Ainsworth et al, 2022] (linked) and Model Fusion via OT [Singh and Jaggi 2019] (linked) believe that models belong to the same basin under permutation symmetry. However, feature matching still underperforms other methods like ensembling

**Figure:** line chart titled "Split data training", x $\lambda$, running from "Model $A$ Dataset $A$" to "Model $B$ Dataset $B$" (no numbers); y "Test loss", linear, 1 to 5. Approximate values at the left end, middle and right end:

- Naïve weight interp. (grey dashed): 2.1, a peak of about 4.9, 2.15; it dips to about 1.8 on either side before rising.
- Ensembling (purple dashed, small star-like markers): 2.1, 1.32, 2.15, a smooth U.
- Weight matching (green dashed, triangles): 2.1, 1.85 (a small bump, with dips to about 1.73 and 1.78 on either side), 2.15.
- Combined data training (blue dashed): flat at about 1.18.

Footer: Git Re-Basin: Merging Models modulo Permutation Symmetries

## Slide 27 — Averaging pre-training with initialization

![Slide 27 — Averaging pre-training with initialization](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-27.jpg)

**Averaging pre-training with initialization**

Within a run, it might be the case that the final checkpoints is mode-connected to the initialization [Lucas et al, 2021] (linked)

**Figure:** four line charts titled "Interpolated path for SimpleCNN", "... LeNet", "... VGG19" and "... ResNet18", each with x $\alpha$ (0.0 to 1.0) and y "loss" (linear), and many curves in two colours: SGD (blue) and Adam (red).

- SimpleCNN (y 0 to 10): all start near 2.4. The blue curves fall steadily. Several red curves also fall, but three rise to a hump of about 8 to 9.3 near $\alpha$ = 0.3 before falling.
- LeNet (y 0 to 2.5): all start at 2.3 and fall in an S shape to between 0 and 0.3; the red curves fall later than the blue, with one slight rise to about 2.35 near 0.2.
- VGG19 (y 0 to 2.5): all start at 2.3, stay flat to about 0.3 and fall; a few red curves have a shoulder of 1.0 to 1.65 near $\alpha$ = 0.65 to 0.8 before dropping.
- ResNet18 (y 0 to about 9): all start near 2.4. The blue curves fall steadily; two red curves rise to about 8.3 and 9.1 near $\alpha$ = 0.2, and a third has a small hump near 2.9.

Caption:

> *Figure 2.* Training loss over the linear interpolation connecting initial and final parameters. Each curve represents a network trained on CIFAR-10 with different hyperparameter configurations (achieving at least 1.0 training loss). The MLI property holds for networks trained with SGD, but often fails for networks trained with Adam.

Footer: Analyzing Monotonic Linear Interpolation in Neural Network Loss Landscapes

## Slide 28 — Averaging two forked pre-training runs

![Slide 28 — Averaging two forked pre-training runs](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-28.jpg)

**Averaging two forked pre-training runs**

Another way to get models to end up in the same basin is share the start of training and diverge runs later as explored in Fort et al, 2020 (linked), similar to fine-tuning. You will be doing a lot of this in your assignment!

**Figure:** two line charts, both axes linear, each with series Train (red) and Test (blue).

- "A  Error": x "Train Epoch" (0 to 160), y "Error" (0.0 to 1.0). Both fall from about 0.95 to about 0.2 by epoch 10. Train ends near 0.01 at epoch 160 and test near 0.08.
- "B  Child Error Barrier": x "Spawn Epoch" (0 to 60), y "Error Barrier" (0.0 to 1.0), with a dotted line at 0. Both fall from about 0.9 (train) and 0.8 (test) at epoch 0 to under 0.1 by epoch 2 and to about 0 by epoch 20; the curves end at about epoch 55.

Footer: Deep learning versus kernel learning: an empirical study of loss landscape geometry and the time evolution of the Neural Tangent Kernel

## Slide 29 — Summary (basins)

**Summary**

Fine-tuning often ends up in the same basin, enabling interesting properties from simply averaging model weights

Pre-training maintains mode connectivity within a training run but does not naturally permit averaging across different runs

However, pre-training can be made to enter the same run under modifications

## Slide 30 — Hessians

Section title page:

Hessians

## Slide 31 — Hessian (definition)

**Hessian**

For the next two mental models (river valley and critical points), we will want to reason about the curvature of the loss landscape. One core tool for this is the Hessian (second derivative) of the loss landscape

$$f: R^n \to R$$

$$H_f = \begin{bmatrix} \frac{\partial^2 f}{\partial x_1^2} & \frac{\partial^2 f}{\partial x_1 \partial x_2} & \cdots & \frac{\partial^2 f}{\partial x_1 \partial x_n} \cr \frac{\partial^2 f}{\partial x_2 \partial x_1} & \frac{\partial^2 f}{\partial x_2^2} & \cdots & \frac{\partial^2 f}{\partial x_2 \partial x_n} \cr \vdots & & & \cr \frac{\partial^2 f}{\partial x_n \partial x_1} & \frac{\partial^2 f}{\partial x_n \partial x_2} & \cdots & \frac{\partial^2 f}{\partial x_n^2} \end{bmatrix}$$

## Slide 32 — Hessian (eigenvalues)

![Slide 32 — Hessian (eigenvalues)](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-32.jpg)

**Hessian**

It is most natural to reason about the eigenvalues of the Hessian. The absolute value of the eigenvalue determines sharpness/flatness while the sign of the eigenvalue indicates whether the landscape faces up or down (under the eigenbasis)

**Figure:** four 3D surface plots of $f(x,y)$ for $x$ and $y$ from -2.0 to 2.0.

- "Positive Definite (Bowl - Minimum)": a green bowl, vertical axis 0 to 8.
- "Negative Definite (Dome - Maximum)": a red dome, vertical axis -8 to 0.
- "Indefinite (Saddle Point)": a blue-to-red saddle, vertical axis -4 to 4.
- "Semi-Definite (Flat Direction)": a yellow-to-red trough, curved in one direction and flat in the other, vertical axis 0.0 to 4.0.

We typically estimate the spectrum of the Hessian using Lancsoz iterations

## Slide 33 — Second-order optimizers using the Hessian (Newton's method)

**Second-order optimizers using the Hessian**

If we knew the full Hessian, we could exploit it to perform Newton’s method, equivalent to gradient descent preconditioned by the Hessian:

$$\theta_{t+1} = \theta_t - H^{-1}\nabla_\theta L(\theta)$$

In convex optimization theory, gradient descent achieves $O(1/T)$ error over steps whereas Newton’s method achieves $O(1/T^2)$

## Slide 34 — Second-order optimizers using the Hessian (noisy quadratic model)

**Second-order optimizers using the Hessian**

In the Noisy Quadratic Model, we can model pre-conditioning as p=1 below for Hessian eigenvalues $h_i$

Optimal preconditioning results in much faster convergence (at the cost of potentially increasing steady state risk)

$$\mathbb{E}\left[\mathcal{L}(\boldsymbol{\theta}(t))\right] \leq \sum_{i=1}^{d} (1 - \alpha h_i^{(1-p)})^{2t} \thinspace  \mathbb{E}\left[\ell(\theta_i(0))\right] + \sum_{i=1}^{d} \frac{\alpha c_i h_i^{-p}}{2B(2 - \alpha h_i^{1-p})}.$$

## Slide 35 — Second-order optimizers using the Hessian (Gauss-Newton)

**Second-order optimizers using the Hessian**

The Hessian may have negative eigenvalues which is a problem when using it for an update step. Instead of considering the Hessian, we can instead use the Gauss-Newton matrix

A pasted excerpt:

> The Gauss-Newton matrix is defined to be the first term of the following decomposition of the Hessian, where $z := f(x)$ denotes the pre-softmax outputs of the model $f$ and $a$ goes over the output dimensions of $f$:
>
> $$\nabla^2_\theta \mathcal{L}(\theta) = \underbrace{\nabla_\theta f(\theta)^{\mathsf{T}} \nabla^2_z \mathcal{L}(\theta) \nabla_\theta f(\theta)}_ {\text{Gauss-Newton matrix}} + \sum_a \frac{\delta \mathcal{L}}{\delta z_a} \nabla^2_\theta \left[f(\theta)\right]_ a$$

Intuitively, this keeps the Hessian with respect to the model outputs instead of keeping the Hessian with respect to model parameters

Gauss-Newton is PSD (nonnegative eigenvalues). Though it differs in eigenvalues from the Hessian, it agrees at the minima.

## Slide 36 — Empirical spectra

![Slide 36 — Empirical spectra](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-36.jpg)

**Empirical spectra**

Meterez et al, 2026 (linked) estimates eigenvalues of the Hessian and Gauss-Newtown matrix for different batch sizes. There is a smooth decay in the eigenvalues and most (but not all) are positive. The dominant part mostly agrees

**Figure:** a 3 by 3 grid, columns "B=1", "B=64", "B=1024", with x "estimated eigenvalue index", logarithmic (ticks $10^1$, $10^3$, $10^5$, $10^7$). A vertical dotted line in the top row sits near index $10^4$.

Top row, y "eigenvalue", symmetric logarithmic (ticks $10^3$, $10^0$, $10^{-3}$, $10^{-6}$, 0, $-10^{-6}$, $-10^{-3}$, $-10^0$, $-10^3$). Legend: "GN Adam" (blue) and "H Adam" (red), each with a pale band. Both curves decay smoothly; they nearly coincide left of the dotted line, and right of it the red lies above the blue until near the end of the index range, where red drops to negative values and blue drops to 0.

- B=1: both start at about 0.3 and are about $3\cdot10^{-3}$ at the dotted line.
- B=64: both start at about 2 and are about $3\cdot10^{-2}$ at the dotted line.
- B=1024: red starts at about 150 and blue at about 15; both are about 0.4 at the dotted line. Red's final negative tail goes furthest here, to about $-10^2$.

Middle row "GN evec share" and bottom row "H evec share", y 0.0 to 1.0: stacked area charts of the share of each eigenvector in each parameter group. Legend: embed (purple), attn q (dark blue), attn k (light blue), attn v (green), attn out (pink), mlp up (yellow), mlp down (orange), unembed (grey). At B=1 and B=64, unembed and mlp down take most of the share left of the dotted line, and the mix changes abruptly there to one with little unembed. In the H row, mlp up takes nearly all the share for the first few eigenvectors at B=64 and for about the first 15 at B=1024.

Footer: A Defense of the Quadratic Model

## Slide 37 — Second-order optimizers using the Hessian (Gauss-Newton training)

![Slide 37 — Second-order optimizers using the Hessian (Gauss-Newton training)](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-37.jpg)

**Second-order optimizers using the Hessian**

Training using second-order information from the Gauss-Newtown matrix can significantly accelerate convergence across steps at the cost of extra compute per step [Abreu et al, 2025] (linked)

**Figure:** line chart, x "Step", logarithmic, labelled ticks 10, 50, 300, 1000, 3000 (the curves start at step 1); y "Loss", logarithmic (the ticks 3.25, 3.75, 4.25 and 4.75 get closer together upwards). All runs end at about 3.25.

- AdamW (yellow): starts 4.58, spikes to 4.83 at step 2, then about 4.50 at step 10, 4.32 at 50, 3.98 at 300, 3.62 at 1000, ending at about step 3300.
- Muon (dark magenta): starts 4.58, spikes to 5.09 at step 2, about 4.45 at 10, 4.20 at 50, 3.64 at 300, ending at about step 900.
- SOAP (salmon red): starts 4.58, spikes to 5.13 at step 3, about 4.45 at 10, 3.85 at 50, ending at about step 300.
- Layerwise GN (purple): starts 4.47, about 3.93 at 10, 3.38 at 50, ending at about step 80.
- Gauss-Newton (green): starts 4.51, about 3.70 at 10, 3.27 at 50, ending at about step 55.

Footer: The Potential of Second-Order Optimization for LLMs: A Study with Full Gauss-Newton

## Slide 38 — Interaction with our mental models

**Interaction with our mental models**

In the River Valley mental model, we will argue that there is high oscillation in high curvature directions even though there is progress in low curvature directions

For critical points, we will reason about whether we are at saddle points (Hessian with positive and negative eigenvalues) or local minima (all negative)

For sharpness (Thursday lecture) we will discuss how the max eigenvalue of the Hessian behaves over training

## Slide 39 — River Valley

Section title page:

River Valley

## Slide 40 — Theoretical intuition for gradient descent

**Theoretical intuition for gradient descent**

If you recall the Noisy Quadratic Model, our loss obeys the following form for learning rate α, batch size B, Hessian eigenvalues $h_i$

$$\mathbb{E}\left[\ell(\theta_i(t))\right] = \underbrace{(1 - \alpha h_i)^{2t}}_ {\text{convergence rate}} \thinspace  \mathbb{E}\left[\ell(\theta_i(0))\right] + \left(1 - (1 - \alpha h_i)^{2t}\right) \underbrace{\frac{\alpha c_i}{2B(2 - \alpha h_i)}}_ {\text{steady state risk}},$$

This implies that if we train at a constant learning rate schedule we would converge to an irreducible steady state risk as $t \Rightarrow \infty$, seems undesirable

## Slide 41 — Theoretical intuition for gradient descent (decay or averaging)

![Slide 41 — Theoretical intuition for gradient descent (decay or averaging)](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-41.jpg)

**Theoretical intuition for gradient descent**

Theory offers two common paths for dealing with the steady state risk

- Reduce the step size over the course of training [Polyak, 1963] (linked)
- Average weights over training to cancel out noise [Polyak, 1990] (linked)

Analysis for a single direction with B = 1, $h_i$ = 1:

SGD

$$= \frac{\alpha\sigma^2}{2(2-\alpha)}\left(1 - (1 - 2\alpha + \alpha^2)^T\right) + \frac{1}{2}(1-\alpha)^{2T} w_0^2.$$

Polyak averaging

$$\bar{w}_ T = \frac{1}{T}\sum_{t=1}^{T} w_t$$

$$\mathbf{E}\left[f(\bar{w}_ T)\right] - f^\ast \leq \frac{f(w_0) - f^\ast}{\alpha^2 T^2} + \frac{\sigma^2}{2T}$$

**Figure:** a blue parabola with a vertical red dash-dot line through its minimum (red dot). Orange points $\theta_0, \theta_2, \theta_4$ on the left wall and $\theta_1, \theta_3, \theta_5$ on the right are joined by blue arrows that cross back and forth, each pair lower than the one before.

## Slide 42 — Theoretical intuition for gradient descent (in practice)

**Theoretical intuition for gradient descent**

How well does the theoretical intuition line up with practice?

We will cover deep-learning specific experiments to understand how reflective the Polyak mental model is and what other components we need to add

## Slide 43 — Averaging within a pre-training run (measuring oscillation)

![Slide 43 — Averaging within a pre-training run (measuring oscillation)](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-43.jpg)

**Averaging within a pre-training run**

To measure oscillation, we can measure the correlation between successive updates. [Xing et al, 2018] (linked) shows negative similarity for GD, suggesting oscillation rather than consistent progress in the same direction. (SGD may have weaker sign because of noise)

**Figure:** two pairs of line charts, labelled "GD" (left) and "SGD" (right). In each, the top panel is $\cos(g_{t-1}, g_t)$ and the bottom is "Parameter Distance", both against "Iteration" (0 to 40), linear.

- GD, cosine (-1 to 1): starts at 1, stays about 0.9 to iteration 7, about 0.75 at 10, crosses 0 at about 15, -0.7 at 20 and about -0.9 from 25 to 40.
- GD, parameter distance: rises steadily from about 0.05 to about 1.3.
- SGD, cosine: starts at 1.0, drops to about 0.07 at iteration 1, then jitters between about 0.1 and -0.3, mostly slightly negative after 15, ending near -0.3.
- SGD, parameter distance: rises steadily from about 0.2 to about 1.7.

Footer: A Walk with SGD

## Slide 44 — Implications for learning rate schedule (cooldowns)

![Slide 44 — Implications for learning rate schedule (cooldowns)](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-44.jpg)

**Implications for learning rate schedule**

Under this perspective, different learning rate schedules get different shapes and how high learning rates may still be making hidden progress [Hagele et al, 2024] (linked). Decreasing the learning rate reveals this hidden progress by entering the river

**Figure:** line chart titled "Validation (210M)", x "Steps", linear, 0 to about 45000; y "Perplexity", linear, 15 to 35. All curves fall together from above 35 to about 24 at step 10000.

- Cos 22k (light salmon): ends at about 22k steps, 18.7.
- Cos 33k (orange-red): ends at about 33k, 17.7.
- Cos 44k (dark red): ends at about 44k, 17.3.
- Cooldown to 22k (light blue): leaves the dark blue curve at about 18k (21.7) and drops to 18.7 at 22k, meeting the end of Cos 22k.
- Cooldown to 33k (medium blue): leaves at about 27k (20.8), drops to 17.8 at 33k, meeting Cos 33k.
- Cooldown to 44k (dark blue): the long upper curve, about 21.4 at 20k, 20.5 at 30k, 20.2 at 35.5k, then drops to 17.2 at 44k, meeting Cos 44k.

Footer: Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations

## Slide 45 — Implications for learning rate schedule (rewarming)

![Slide 45 — Implications for learning rate schedule (rewarming)](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-45.jpg)

**Implications for learning rate schedule**

If the river valley perspective was true, we could rewarmup our learning rate to make more progress [Wen et al, 2024] (linked). In your homework, you will analyze whether rewarming up does better or worse than a single learning rate schedule

**Figure 1:** line chart titled "1.2B Parameters", x "Step" (0, 25000, 50000), y "Loss", linear, 1.8 to 2.1. Series "WSD-S" (blue solid) and "Cosine" (orange dashed in the legend). Three orange stars at about (12500, 2.07), (25000, 1.95) and (50000, 1.85), each with a horizontal orange dashed line at its height. Faint pale orange curves fall through the first two stars and end at the third. The blue curve starts above the axis, passes through about 2.066 at 12500, jumps above 2.1 after it, falls to 1.95 at 25000, jumps to about 2.0, spikes to 2.05 near 32000, and falls to about 1.86 at 50000.

**Figure 2:** "Learning Rate" (ticks 0, min, peak) against "Step" (0 to 50000). WSD-S (blue) warms up to the peak, holds it, decays sharply to min, and jumps back to peak: decays end at about 12500, 25000 and 50000, beginning at about 11250, 22500 and 45000. Three cosine curves (orange) decay from the peak to min, reaching it at about 12500, 25000 and 50000.

Footer: Understanding Warmup-Stable-Decay Learning Rates: A River Valley Loss Landscape Perspective

## Slide 46 — Implications for model averaging

![Slide 46 — Implications for model averaging](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-46.jpg)

**Implications for model averaging**

Do the predictions of Polyak averaging also hold up in our mental model?

If the model is oscillating above the valley, we can estimate performance along the river by averaging the iterates (with EMA or Polyak)

In your assignment, you will assess what performance this achieves

**Figure:** an aerial photograph of a river winding through a steep green valley, with a diagram drawn over it. Blue dots joined by blue arrows zigzag from one side of the valley to the other (the segment labelled "Stable"), the last of them labelled $w$. White arrows run from four of these dots to a large purple dot over the river. A teal curved arrow labelled "Decay" leads from $w$ down to a teal dot on the river, followed by a blue arrow to a further blue dot downstream.

## Slide 47 — Disagreement with basins

![Slide 47 — Disagreement with basins](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-47.jpg)

**Disagreement with basins**

Interestingly, WiSE-FT suggests that the benefit of EMA is different from the benefit of averaging initialization and endpoint is different from the benefit of EMA.

**Figure:** scatter and line plot, x "ImageNet Accuracy (top-1, %)", 60 to about 82, with ticks spaced wider to the right, so not linear; y "Avg. accuracy on 5 distribution shifts", linear, 42 to 55. Legend: "Linear fit (CLIP zero-shot models)" (thick light purple line), "WiSE-FT Curves" (solid line, shown grey in the legend), "EMA throughout fine-tuning" (blue dashed), "CLIP zero-shot models" (purple stars), "Standard fine-tuning (No EMA)" (pink pentagon), "Fine-tuned with EMA (decay 0.99)" (orange plus), "(decay 0.999)" (green diamond), "(decay 0.9999)" (red cross), "(decay 0.99999)" (purple down-triangle), "(decay 0.999999)" (blue circle).

- WiSE-FT curve from standard fine-tuning (pink): from about (63.4, 48.3) up to a peak of about (75.6, 52.9), round to the right and down to about (76.1, 43.8).
- WiSE-FT curve from an EMA endpoint (blue solid): nearly the same up to a peak of about (75.1, 52.7), reaching further right (about 78.0, 48.6) and ending at about (77.6, 47.1).
- EMA throughout fine-tuning (blue dashed): from about (63.4, 48.3) to (68.5, 50.3), (70.6, 50.1), (75, 48.3), (77.6, 47.6); it lies well below both WiSE-FT curves.
- Endpoints: green diamond at about (76.1, 43.85), where the pink pentagon and orange plus are not separately visible; red cross at about (77.2, 45.6); blue circle at about (77.6, 47.1), largely covering the purple triangle.
- CLIP zero-shot stars at about (62.2, 47.9), (63.4, 48.3, with error bars) and (66.2, 53.7), and part of one at about (60, 42.3).

Footer: Robust fine-tuning of zero-shot models

## Slide 48 — Case study: multiple token horizons

**Case study: multiple token horizons**

In practice, one common concern is estimating the post-annealing performance of training across multiple token horizons. This is complicated because the naive approach would require a separate learning rate schedule per experiment.

We will use this practical desiderata as a case study for the predictivity of Polyak

## Slide 49 — Case study: multiple token horizons (MiniCPM)

![Slide 49 — Case study: multiple token horizons (MiniCPM)](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-49.jpg)

**Case study: multiple token horizons**

Option 1: MiniCPM keeps one long stable phase with multiple decay phases at different horizons [Hu et al, 2024] (linked)

Complication: as you find in assignment 2, optimal learning rate depends on horizon, incurring some regret from have a shared peak learning rate

**Figure:** line chart, x "Compute", linear, 0.0 to 2.5 ($\times 10^{19}$); y "Loss on C4", linear, ticks 3.4 to 4.4 every 0.2. A horizontal orange dashed line is labelled "3.32". Legend: "WSD(20N,2N)", "WSD(40N,4N)", "WSD(60N,6N)", "WSD(80N,8N)", "WSD(160N,16N)", "WSD(320N,32N)" (teal-grey lines, darker with length), "0.17B, WSD(40N,4N)" (red) and "Optimal Loss Envelope" (dark dashed).

- The WSD runs share one stable curve, from 4.5 down to about 3.63 at $0.2\times10^{19}$. Decay drops visibly leave it and end on the envelope at about (0.045, 3.72), (0.062, 3.62), (0.125, 3.52) and (0.25, 3.455), in units of $10^{19}$. The other legend entries cannot be told apart.
- 0.17B, WSD(40N,4N): starts later and higher, about 3.72 at 0.2 and 3.48 at 0.5, then decays to 3.32 at about 0.66.
- Optimal Loss Envelope: from about 4.05 near 0 to 3.39 at 0.5, 3.355 at 1.0, and about 3.325 at 2.48.

Footer: MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies

## Slide 50 — Case study: multiple token horizons (horizon-free schedules)

![Slide 50 — Case study: multiple token horizons (horizon-free schedules)](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-50.jpg)

**Case study: multiple token horizons**

Option 2: Horizon free learning rate schedules attempt to address the decreasing optimal learning rate. For example, decreasing peak learning rate as inverse square root of step count to scale the optimal peak learning rate. You will assess these in your assignment

**Figure 1:** two schematic learning-rate schedules against "iteration number $t$" (ticks 0, $T/2$, $T$), with no y values. Left: a short linear warmup, a flat plateau, and a linear decay to 0 at $T$. Right: the same warmup, then a curve that falls quickly and then slowly, and a final linear decay to 0.

**Figure 2:** line chart, x "Iterations", linear, 0 to 60000; y "Validation Loss", linear, 2.7 to 3.4. Legend: "WSD" (four shades of blue) and "WSqD" (four shades of orange to dark red). Each family has one long curve that changes shade every 12000 iterations, with a decay branch at each change; WSqD stays below WSD throughout. The stable phase of WSD is about 3.21 at 12000, 3.14 at 24000, 3.105 at 36000 and 3.09 at 48000; that of WSqD about 3.16, 3.065, 3.02 and 2.99. Four insets give the final values:

| End of run (iterations) | WSD | WSqD |
| --- | --- | --- |
| 15000 | 3.020 | 3.017 |
| 30000 | 2.926 | 2.920 |
| 45000 | 2.882 | 2.874 |
| 60000 | 2.86 | 2.84 |

The WSD and WSqD values are matched to the insets' two printed tick labels by line colour.

Footer: WSqD: A Horizon-Free Learning Rate Schedule for Large Model Training

## Slide 51 — Case study: multiple token horizons (Polyak averaging)

**Case study: multiple token horizons**

Option 3: Polyak averaging to estimate the performance at the bottom of the river

## Slide 52 — Summary (river valley)

**Summary**

The necessity of learning rate schedules or weight averaging schemes is predicted by classical convex optimization

We can geometrically visualize the classical theory as a river valley landscape where training oscillates

These mental models directly impact how we carry out training runs in practice

## Slide 53 — Critical points

Section title page:

Critical points

## Slide 54 — Fear of local minima and saddle points

![Slide 54 — Fear of local minima and saddle points](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-54.jpg)

**Fear of local minima and saddle points**

Deep learning researchers were/are constantly stressed about ending up in critical points (i.e. gradient is zero) where the objective is not fully optimized. These are either local minima (positive Hessian eigenvalues) or saddle points (some positive, some negative)

**Figure 1:** the one-dimensional loss curve of slide 3, without axes, points or formula: a deep minimum, a peak, a shallower minimum and a steep rise.

**Figure 2:** a cropped video screenshot, signed "Andrew Ng": a rainbow-coloured saddle surface on axes $J$ (vertical), $w_1$ and $w_2$, with a horse and a stick-figure rider hand-drawn around it and red strokes on the saddle point. The crop cuts through a heading at the top (only the lower part of "...neural networks" shows) and through a second plot at the left edge (a corner of a red mesh and an axis $w_1$).

Footer: Hyperparameter Tuning, Regularization and Optimization, Coursera

## Slide 55 — Overview (critical points)

**Overview**

In practice, people don’t really utilize methods to avoid local minima and saddle points. We’ll go over a series of folklore arguments suggesting that

- There are many more saddle points than local minima
- Local minima, if they existed, would get similar loss to global minima
- Gradient descent almost always avoids saddle points

This is an example of our low-dimensional intuitions being a poor proxy for what happens in high dimensions.

## Slide 56 — Statistical physics intuition (error and index)

**Statistical physics intuition**

One way to build intuition is to analyze the curvature of random matrices as a proxy for real models. This style of research is popular in statistical physics and related to our µP discussion in Optimization 1.

To start, Bray and Dean, 2006 (linked) analyze error $\varepsilon$ and index $\alpha$ (fraction of negative eigenvalues) at critical points for Gaussian random fields and find a monotonic relationship between both quantities.

Footer: The statistics of critical points of Gaussian fields on large-dimensional spaces

## Slide 57 — Statistical physics intuition (implications)

**Statistical physics intuition**

A tight correspondence between $\varepsilon$ and $\alpha$ suggests

1) Critical points with high error relative to global minimum are exponentially likely to be saddle points
2) Local minima with index 0 are guaranteed to have error close to global minimum

Footer: The statistics of critical points of Gaussian fields on large-dimensional spaces

## Slide 58 — Statistical physics intuition (random matrix theory)

![Slide 58 — Statistical physics intuition (random matrix theory)](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-58.jpg)

**Statistical physics intuition**

Intuition from random matrix theory:

- A random Gaussian matrix has eigenvalue distribution following Wigner’s semicircle law with mean 0. Each eigenvalue has probability 1/2 of pos/neg
- Bray and Dean, 2006 (linked) show that Hessian of a critical point follows same distribution but shifted by an amount determined by $\varepsilon$.
  - Global minimum shifts spectrum far right enough such that all eigenvalues are positive
  - High error shifts spectrum far left enough such that most eigenvalues are negative
- In this model with 1 dimension, an exact saddle is zero probability. As the number of parameters grows, local minima become exponentially less likely

**Figure:** a histogram with a fitted curve, x $\lambda$, linear, -2 to 2; y 0 to 0.35, linear. Legend: "data" (light blue bars) and $\tilde{\rho}_ 0(\lambda)$ (red line). Both form a semicircle from -2 to 2 with a peak of about 0.318 at 0.

Footer: The statistics of critical points of Gaussian fields on large-dimensional spaces

## Slide 59 — Statistical physics intuition (Dauphin et al)

![Slide 59 — Statistical physics intuition (Dauphin et al)](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-59.jpg)

**Statistical physics intuition**

Dauphin et al, 2014 (linked) performs an empirical analysis of this intuition, finding a strong correlation between $\varepsilon$ and $\alpha$ for deep neural network training

**Figure:** a pasted paper figure with two panels under "MNIST" and two under "CIFAR-10".

- (a) scatter, x "Index of critical point $\alpha$" (0.00, 0.12, 0.25), y "Train error $\epsilon$ (%)" (0 to 30). Black dots rise from about (0.01, 0.5) to (0.20, 10), then jump to a few points at $\alpha$ about 0.22 to 0.23 with errors of about 19 to 28.
- (b) distribution $p(\lambda)$ (logarithmic, $10^{-4}$ to $10^2$) against "Eigenvalue $\lambda$" (0.0 to 2.0), for "Error 0.32%" (red solid), "Error 23.49%" (green dotted), "Error 28.23%" (blue dotted). All peak sharply at 0. Only the 23.49% and 28.23% curves visibly extend below 0; the blue one reaches furthest right, to about 2.2.
- (c) scatter, x $\alpha$ (0.05 to 0.20), y error (40 to 60). Black dots rise from about (0.06, 43.5) to about (0.19, 61.5), with more spread than in (a).
- (d) $p(\lambda)$ (logarithmic, $10^{-5}$ to $10^2$) for "Error 43.54%" (red solid), "Error 48.08%" (green dotted), "Error 61.49%" (blue dotted). The blue curve has mass below 0, to about -0.2, and ends near 1.0; the red and green curves extend past 2.0.

Caption:

> Figure 1: (a) and (c) show how critical points are distributed in the $\epsilon\text{–}\alpha$ plane. Note that they concentrate along a monotonically increasing curve. (b) and (d) plot the distributions of eigenvalues of the Hessian at three different critical points. Note that the y axes are in logarithmic scale. The vertical lines in (b) and (d) depict the position of 0.

Footer: Identifying and attacking the saddle point problem in high-dimensional non-convex optimization

## Slide 60 — No local minima in theory

![Slide 60 — No local minima in theory](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-60.jpg)

**No local minima in theory**

In fact, there are nonconvex learning problems where you can show there are *no* local minima and there is only one global minimum

In nonconvex matrix multiplication, [Ge et al, 2016] (linked) shows no local minima

For 1-layer MLP, Baldi and Hornik 1989 (linked) show that there are only saddle points and no local minima

On the other hand, there are many examples where local minima do exist [Yun et al, 2018] (linked)

**Figure:** a scanned line drawing of a one-dimensional landscape that steps down through a series of flat ledges, each marked with a dot, to one lowest dot and climbs back up the same way. Arrows label two ledge points "Saddle points" and the lowest point "Unique minimum $W$". Caption: "FIGURE 2. The landscape of *E*."

Footer (two lines):
Matrix Completion has No Spurious Local Minimum
Neural Networks and Principal Component Analysis: Learning from Examples Without Local Minima

## Slide 61 — Fear of saddle points

![Slide 61 — Fear of saddle points](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-61.jpg)

**Fear of saddle points**

Now that we are not concerned about local minima, how should we handle saddle points? People have came up with many algorithms to escape saddle points. One general theme is perturbing the model with some noise to escape the saddle region [Jin et al, 2017] (linked)

**Figure:** two pasted paper figures.

- A translucent orange sphere cut by a thin, curved green disc. Caption: "Figure 1: Pertubation ball in 3D and “thin pancake” shape stuck region".
- A two-dimensional vector field of blue streamlines around a saddle, with an orange circle, a horizontal green band, a vertical purple line, and two red points $\mathbf{w}$ (just above the band) and $\mathbf{u}$ (inside it). Caption: "Figure 2: Pertubation ball in 2D and “narrow band” stuck region under gradient flow".

Footer: How to Escape Saddle Points Efficiently

## Slide 62 — Gradient Descent Converges to Minimizers

**Gradient Descent Converges to Minimizers**

Interestingly, there are theoretical statements that show that gradient descent will always converge to a global minima when all saddles are “strict” (have nonzero eigenvalues) [Lee et al, 2016, Lee et al, 2017] (both linked)

This suggests that deep learning may not get stuck in saddle points during training though it does not resolve rate of convergence

Footer (two lines):
Gradient Descent Converges to Minimizers
First-order Methods Almost Always Avoid Saddle Points

## Slide 63 — Saddle-to-Saddle

![Slide 63 — Saddle-to-Saddle](../images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-63.jpg)

**Saddle-to-Saddle**

Another theoretical perspective comes from analyzing how deep *linear* networks evolve over the course of training. In this setting, you can prove that training visits the neighborhoods of a sequence of saddles until finally converging to a global minimizer

**Figure:** a pasted paper figure of three panels.

- Left: a two-dimensional projection of paths in parameter space, with unlabelled ticks. A blue path zigzags upward from a blue "+", beside an orange, then a green, then a red segment that start from the origin ("0 +") and meet at black dots.
- Middle: "MC loss" (logarithmic, ticks $10^{-5}$ to $10^0$) against "iterations" (0 to 30000), "train" (solid) and "test" (dashed). Train starts near 2, drops to about 0.45 at about 4200, to about 0.08 at about 9000, and from about 17500 falls steeply and then steadily to about $4\cdot10^{-6}$. Test stays near 2, then 1.1, then falls from about 17500 to about $5\cdot10^{-3}$.
- Right: the same losses (ticks $10^{-6}$ to $10^0$) as three separate pieces in orange, green and red, with "..." between them and unlabelled iteration ticks. Train ends near $10^{-6}$ and test near $4\cdot10^{-3}$.

Caption:

> *Figure 1. Saddle-to-Saddle dynamics:* A DLN ($L = 4$, $w = 100$) with a small initialization ($\gamma = 2$) trained on a MC loss fitting a $10 \times 10$ matrix of rank 3. **Left:** Projection onto a plane of the gradient flow path $\theta_\alpha$ in parameter space (in blue) and of the sequence of 3 paths $\theta^1, \theta^2, \theta^3$ (in orange, green and red), described by Algorithm $\mathcal{A}_ {\epsilon,T,\eta}$, starting from the origin (+) and passing through 2 saddles ($\cdot$) before converging. **Middle:** Train (solid) and test (dashed) MC costs through training. We observe three plateaus, corresponding to the three saddles visited. **Right:** The train (solid) and test (dashed) losses of the three paths plotted sequentially, in the saddle-to-saddle limit; the dots represent an infinite amount of steps separating these paths.

Footer: Saddle-to-Saddle Dynamics in Deep Linear Networks: Small Initialization Training, Symmetry, and Sparsity

## Slide 64 — Synthesis

**Synthesis**

Putting all of these mental models together

- There are many more saddle points than local minima (if there are any local minima)
- If local minima exist, they likely have loss close to the global minima
- Gradient descent converges to one of these local minima, unblocked by saddle points

Overall, this set of mental models roughly tells us to chill out when doing gradient descent

## Slide 65 — Summary of today

**Summary of today**

Basins suggest that under the right conditions, model can be averaged to achieve stronger models than each of the endpoints

River Valley suggests that optimization proceeds by noisy oscillation, benefitting from eventual learning rate annealing or weight averaging within a trajectory

Critical point analysis suggests that local minima and saddle points are not as scary as naive intuition might suggest

Next week: How does sharpness (maximum eigenvalue of the Hessian) evolve over the course of training and how does neural network training stay stable?
