---
title: "Lecture 7 — Signal Propagation & Residual Connections (slide deck)"
lecture: 7
slides: 59
source_pdf: https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf
numbering: "the deck prints no slide numbers; slide N = PDF page N (1-59)"
figure_audit: "Transcribed by Claude Sonnet 5.6. Claude Opus 5.6 compared all 59 slides with page renders on 2026-12-27, and the charts and tables of slides 15, 17, 26, 29-32, 37-39, 41, 43, 47, 52, 53, 56 and 58 at higher zoom; no value needed correcting. Values not printed on a chart are read by eye and approximate."
images: "37 slides are rendered and shown under their headings (4-8, 10, 11, 13-17, 22-26, 28-32, 37-39, 41, 43, 45-47, 50, 52, 53 and 55-58). Not rendered: title and text-only slides (1, 2, 18, 33, 35, 48, 59); slides 3, 20, 36 and 42, which show pasted paper headings, an abstract and a table, all transcribed below; slides 21, 27, 44, 51 and 54, whose equations and tables are; the outline slides 9, 19 and 34, whose thumbnails are described under slide 9; slide 12, whose chart is in Lecture 1, slide 54; slide 40, whose heat maps are part of slide 24; and slide 49, which repeats slide 10."
---

# Lecture 7 — Signal Propagation & Residual Connections: slide-by-slide

Text and figures of the Stanford CS312 "Deep Learning Alchemy" (Fall 2026) Lecture 7 deck, "Architecture 1: Signal propagation in depth", by Tatsunori Hashimoto, transcribed from page images of the deck. Cite these as "slide N", which is PDF page N. Diagrams, photographs, screenshots and plots are described in prose since the KB is read as text. Printed typos are kept as printed. Values read by eye from charts are approximate.

Companion pages: [wiki page for this lecture](../../wiki/10-signal-propagation-residual-connections.md) · [transcript](../transcripts/10-signal-propagation-residual-connections.md)

## Contents

| Slides | Section |
| ------ | ------- |
| 1–2 | Title and logistics |
| 3–8 | Why depth was hard: initialization, normalization and residual connections |
| 9 | Lecture outline |
| 10–13 | Part 1: shortcut and batch norm interventions on ResNets |
| 14–18 | Small residual corrections, ensembles of short paths, summary |
| 19–24 | Part 2: signal propagation theory, phase diagram and trainable depth |
| 25–32 | Variance tracking: batch norm, LayerNorm placement, norm-free designs |
| 33 | Summary of the theory |
| 34–42 | Part 3: testing the theory with deep networks without residual connections |
| 43–48 | Skipless transformers, summary |
| 49–56 | Hyper-connections and manifold-constrained hyper-connections |
| 57–58 | Attention residuals |
| 59 | Recap |

---

## Slide 1 — Lecture 7

Title page:

Lecture 7
Architecture 1: Signal propagation in depth

CS312 / Tatsu H

## Slide 2 — Logistics

**Logistics**

**A4 (Transformers vs RNNs) is out;**

**Next quiz Thu 10/29.**

**Tutorial Expectations**

- First round of tutorials are now done
- Expectations will get higher further into the class
  - Know your quiz / assignment. Have thoughts on major concepts
  - Brush up on basics you might not be familiar with
  - Make sure to participate and talk.

## Slide 3 — Architectures

**Architectures**

**Reasoning about architectures is complicated!**

**Figure:** two pasted screenshots of papers.

Left, the title block and conclusion of a paper. Title "GLU Variants Improve Transformer", author "Noam Shazeer", "Google", "noam@google.com", "February 14, 2020". Then:

> **4 Conclusions**
>
> We have extended the GLU family of layers and proposed their use in Transformer. In a transfer-learning setup, the new variants seem to produce better perplexities for the de-noising objective used in pre-training, as well as better results on many downstream language-understanding tasks. These architectures are simple to implement, and have no apparent computational drawbacks. We offer no explanation as to why these architectures seem to work; we attribute their success, as all else, to divine benevolence.

Right, the title block of a second paper, "Do Transformer Modifications Transfer Across Implementations and Applications?", by Sharan Narang*, Hyung Won Chung, Yi Tay, William Fedus, Thibault Fevry†, Michael Matena †, Karishma Malkan†, Noah Fiedel, Noam Shazeer, Zhenzhong Lan†, Yanqi Zhou, Wei Li, Nan Ding, Jake Marcus, Adam Roberts, Colin Raffel, "Google Research". Below it is a results table (bold as printed). The screenshot is cut off at the bottom, where one more row begins but cannot be read.

| Model | Params | Ops | Step/s | Early loss | Final loss | SGLUE |
| --- | --- | --- | --- | --- | --- | --- |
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

## Slide 4 — Deep networks were hard to train for decades

![Slide 4 — Deep networks were hard to train for decades](../images/10-signal-propagation-residual-connections/slide-4.jpg)

**Deep networks were hard to train for decades**

**Early deep learning history: training 5 layers was hard!**

**Figure:** a chart with x "Epochs of 20k mini-batch updates", linear, 0 to 140 in ticks of 20, and y "Activation value", linear, 0 to 1 (ticks 0, 0.5, 1). Four series, each a solid mean line with dense vertical spread bars in the same colour. Values are read by eye.

- Layer 1 (red): about 0.50 at epoch 0 to 20, 0.55 at 80 to 95, a peak of about 0.66 at 105, then about 0.50 at 115 and 0.38 at 140. Its bars span about 0.42 to 0.60 early and widen after 100, to about 0.03 to 0.74 at 140.
- Layer 2 (green): about 0.52 at the start, 0.58 at 40, 0.60 at 80, falling to about 0.47 by 105 and about 0.38 at 140. Its bars reach roughly 0.2 to 0.57 at 140.
- Layer 3 (blue): rises quickly to about 0.73 by 10, about 0.79 at 40 and 0.80 at 70, drops sharply around 100 to 105 to about 0.42, and is about 0.35 at 140. Its bars reach about 0.9 before the drop.
- Layer 4 (black): falls from about 0.5 to about 0.05 within a few epochs, stays near 0.02 from 20 to 90, then rises to about 0.06 at 140 with bars up to about 0.13.

Citation: Glorot & Bengio 2010

## Slide 5 — Initial workarounds: build depth one layer at a time

![Slide 5 — Initial workarounds: build depth one layer at a time](../images/10-signal-propagation-residual-connections/slide-5.jpg)

**Initial workarounds: build depth one layer at a time**

**All sorts of non end-to-end workarounds. Example: Hinton, Osindero and Teh stacked Restricted Boltzmann Machines, trained them greedily layer by layer, then fine-tuned.**

**Figure:** two diagrams.

- Left: a box "2000 top-level units" at the top, joined by a double-headed arrow to a box "10 label units" (lower left) and by another to a box "500 units" (lower right). Below the right-hand "500 units" box is a second "500 units" box, and below that a box "28 x 28 pix el image"; each neighbouring pair in this column is joined by one up arrow and one down arrow. An up arrow points into "10 label units" from the note "This could be the top level of another sensory pathway".
- Right: a vertical stack of five boxes, with only the second from the bottom labelled, "H0". The bottom four boxes are joined pairwise by an up arrow and a down arrow, labelled from the bottom $W_0^T$ and $W_0$, $W_1^T$ and $W_1$, $W_2^T$ and $W_2$. The top two boxes are joined by one double-headed arrow labelled $W_3$.

General consensus for deep learning – reliable, end-to-end training of deep networks was hard but critical

## Slide 6 — Advancements in initialization and normalization

![Slide 6 — Advancements in initialization and normalization](../images/10-signal-propagation-residual-connections/slide-6.jpg)

**Advancements in initialization and normalization**

**Careful scaling (glorot, left), batch norm and ReLU activations pushed the trainable depth further. Still, Glorot style initialization had a hard time pushing to hundreds of layers..**

**Figure:** two pasted paper figures.

Left: two stacked plots of the distribution of activations, x "Activation value", linear, -1 to 1 in steps of 0.2, y linear with no label. Each has five solid series: Layer 1 (red), Layer 2 (green), Layer 3 (blue), Layer 4 (black), Layer 5 (cyan).

- Top, y 0 to 15. All series peak at 0 and get narrower and taller with depth. Peak heights, by eye: Layer 1 (red) about 1.3, spread over nearly the whole range; Layer 2 (green) about 2.5; Layer 3 (blue) about 4.3; Layer 4 (black) about 7.8; Layer 5 (cyan) about 13.8, confined to roughly -0.15 to 0.15.
- Bottom, y 0 to 2. The five series lie almost on top of each other, a broad bell from near 0 at -1 and 1. Peak heights at 0, by eye: Layer 1 (red) about 1.45; Layer 2 (green) about 1.4; Layer 3 (blue), Layer 4 (black) and Layer 5 (cyan) about 1.3. All are about 0.55 at -0.4 and 0.4.

Right: a three-row figure with rows marked A, B and C.

- Row A, first panel: x "Depth", linear, 0 to 100; y "Epochs to reach error threshold", linear, 0 to 200. Legend: Glorot (blue), Pretrained (green), Orthogonal (red), all solid. Glorot (blue) rises from about 5 near depth 3 to about 50 at depth 36, 87 at 54, 130 at 65, 150 at 94 and 170 at 100. Orthogonal (red) is flat near 0 to 3. Pretrained (green) cannot be told apart from the red line on the page.
- Row A, second panel: x "Depth", linear, 0 to 100; y "Optimal learning rate", linear, 0 to 2, times $10^{-5}$. No legend of its own. The red series is flat at 2. The blue series is about 1.6 at depth 3, 0.8 at 5 to 10, 0.4 at 20, 0.28 at 30, 0.2 at 45 to 55 and 0.08 from 65 to 100. No green line is visible.
- Row A, third panel: a scatter of red points lying on a unit circle, with x labelled "Imaginary" and y labelled "Real", both ticked -1, 0, 1.
- Row B: three red histograms, titled $N_l - 1 = 1$, $N_l - 1 = 5$ and $N_l - 1 = 100$. First: x 0 to 3, y 0 to 10000, a quarter-circle-like shape starting at about 6500 and reaching 0 at 2. Second: x 0 to 6, y 0 to 2 times $10^5$, a spike of about $1.5 \times 10^5$ at 0 with a thin decaying tail to about 4. Third: x 0 to 20, y 0 to 6 times $10^5$, a single spike of about $4.7 \times 10^5$ at 0 and an almost invisible tail to about 19.
- Row C: three 3-D histograms over a plane whose two axes run from about -1 to 1. First (heights 0 to 2000): a broad, nearly flat-topped cylinder filling a disc, about 1500 high. Second (0 to 2, times $10^4$): a narrow central tower of about 1.3 with a low ring around it. Third (0 to 2000): a narrow central tower of about 1900 with a low ring around it.

## Slide 7 — But, limits to this set of tricks

![Slide 7 — But, limits to this set of tricks](../images/10-signal-propagation-residual-connections/slide-7.jpg)

**But, limits to this set of tricks**

**Even then, the demands of modern, very deep training are high!**

With ReLU, BatchNorm and He init, a 34-layer plain net has higher training error than an 18-layer one, on ImageNet and on CIFAR-10.

**Figure:** three line charts of error against training iterations. All y axes are linear.

Left: x "iter. (1e4)", 0 to about 55; y "error (%)", 20 to about 63, with dashed gridlines at 30, 40, 50, 60. Legend: plain-18 (cyan), plain-34 (red). Each has a thick and a thin solid line of its colour (the page does not say which is training and which validation). Both drop in steps at 15 and 30.

- plain-18 (cyan), thick line: about 51 at 10, 37 at 20, 36.5 at 29, 31.5 at 50.
- plain-34 (red), thick line: about 55 at 10, 39 at 20, 38.5 at 29, 32.5 at 50.
- The thin lines are noisier and mostly a few points higher than the thick ones up to 30 (plain-34 about 61 at 10, 42 at 20); after 30 they run close to the thick lines.

Middle: x "iter. (1e4)", 0 to about 6.4; y "training error (%)", 0 to 20. Two solid series.

- 56-layer (red): enters from the top near 2, about 17 to 19 around 3, drops at about 3.2 to about 10, about 8 at 4.5, about 6 at 6.4.
- 20-layer (yellow-green): about 20 at 0.4, 10 at 2.5, 9 at 3.1, drops to about 4 at 3.3, about 1.3 at 5 to 6.4.

Right: x "iter. (1e4)", 0 to about 6.4; y "test error (%)", 0 to 20. Two solid series.

- 56-layer (red): about 18 to 20 from 2.3 to 3.2, drops to about 14, about 13.3 at 6.4.
- 20-layer (yellow-green): about 20 at 0.4, 13 at 2.5 to 3.1, drops to about 10, about 9.7 at 6.4.

Importantly, note that this is *training error* so this is purely a optimization issue!

## Slide 8 — One of the core modern advances: residual connections

![Slide 8 — One of the core modern advances: residual connections](../images/10-signal-propagation-residual-connections/slide-8.jpg)

**One of the core modern advances: residual connections**

**One of the most important advances in architecture design – residual connections**

ResNet-34 beats ResNet-18 (25.0 vs 27.9 top-1) with the same layers

**Figure:** a line chart and a block diagram.

Chart: x "iter. (1e4)", linear, 0 to about 55; y "error (%)", linear, 20 to about 63, with dashed gridlines at 30, 40, 50, 60. Legend: ResNet-18 (cyan), ResNet-34 (red); curve labels "18-layer" (cyan) and "34-layer" (red). Each has a thick and a thin solid line of its colour (the page does not say which is training and which validation). Values by eye; all drop in steps at 15 and 30.

- ResNet-18 (cyan), thick: about 47.5 at 10, 35.5 at 20 to 29, 31 at 50.
- ResNet-34 (red), thick: about 45 at 10, 32.3 at 20 to 29, 28 at 50.
- ResNet-18 (cyan), thin: about 52 at 10, 38 at 20, about 30 at 50.
- ResNet-34 (red), thin: about 49.5 at 10, 34 at 20, about 25 at 50.

Diagram: a residual block. A wide grey downward arrow runs from $\mathbf{x}_ l$ at the top to $\mathbf{x}_ {l+1}$ at the bottom. From $\mathbf{x}_ l$ one line goes straight down to a box "addition"; a branch goes through "weight", "BN", "ReLU", "weight", "BN" and rejoins at "addition". After "addition" comes "ReLU", then $\mathbf{x}_ {l+1}$.

## Slide 9 — Lecture today (Part 1 next)

**Lecture today**

Three columns:

- **Part 1** – **Empirical analysis of ResNets**
- **Part 2** – **Signal propagation theory**
- **Part 3** – **Testing the theory**

**Figure:** one thumbnail under each column.

Under Part 1, six diagrams of residual blocks, each with a grey downward arrow as the shortcut, a branch of "3x3 conv", "ReLU", "3x3 conv", an "addition" box and a "ReLU" after it: "(a) original"; "(b) constant scaling" (a multiplication by 0.5 on the shortcut and another on the branch); "(c) exclusive gating" (a "1x1 conv" with "sigmoid" gates both paths, the shortcut through "1-"); "(d) shortcut-only gating" (the same gate applied only to the shortcut); "(e) conv shortcut" ("1x1 conv" on the shortcut); "(f) dropout shortcut" ("dropout" on the shortcut).

Under Part 2, a heat map titled "tanh phase diagram: depth scale $\xi_c = -1/\log \chi_1$ diverges on the critical line". x $\sigma_w^2$, linear, ticks 0.5 to 4.0; y $\sigma_b^2$, linear, 0.0 to 0.5. A red curve labelled edge of chaos $\chi_1 = 1$ rises from about (1.0, 0) through about (2.0, 0.1) and (2.5, 0.3) to about (2.85, 0.5). Left of it, blue shading that darkens toward the curve, labelled "ordered, $\chi_1 \lt 1$, $c^\ast = 1$, vanishing gradients". Right of it, flat pale orange, labelled "chaotic, $\chi_1 \gt 1$, $c^\ast \lt 1$, exploding gradients". Colour bar from 0.0 to 3.0, labelled $\log_{10} \xi_c$ (ordered side).

Under Part 3, a line chart titled "Residual stream at init: $2^l$, $1 + l$, or $(1 + 1/L)^l \to e$ (dashed: closed forms)". x block $l$, linear, 0 to 64 (ticks every 10 to 60); y stream variance $\mathrm{Var}(x_l)$, logarithmic, ticks $10^{-1}$, $10^2$, $10^5$, $10^8$, $10^{11}$, $10^{14}$, $10^{17}$, $10^{20}$. Four solid series, with dashed reference lines for the closed forms. All start at 1.

- ResNet, $\alpha = 1$ (orange): a straight line to about $10^{19}$ at block 64.
- ResNet + BN on branch (purple): about 10 at block 10, about 60 at 64.
- ResNet, $\alpha = 1/\sqrt{L}$ (blue): slowly up to about 2.7 at 64.
- plain net, He init (grey): wanders around 1, about 2 near block 20, about 0.5 at 64.

## Slide 10 — Core to ResNets (v1 and v2) – residual stream

![Slide 10 — Core to ResNets (v1 and v2) – residual stream](../images/10-signal-propagation-residual-connections/slide-10.jpg)

**Core to ResNets (v1 and v2) – residual stream**

**ResNet** philosophy: modular ‘residual blocks’ (cf. transformers)

**V1: ReLU** after each merge.

**V2:** Addition only - **x_L = x_l + Σ F(x_i)** – gradients and signal both add straight through

**Figure:** top right, a pasted paper heading, "Identity Mappings in Deep Residual Networks", Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun, Microsoft Research, with the date "Jul 2016" printed sideways beside it.

Two block diagrams, each with a grey downward arrow from $\mathbf{x}_ l$ to $\mathbf{x}_ {l+1}$:

- "(a) original": the branch is weight, BN, ReLU, weight, BN; it joins at "addition", followed by ReLU on the main path.
- "(b) proposed": the branch is BN, ReLU, weight, BN, ReLU, weight; it joins at "addition", with nothing after it.

Chart: x "Iterations", linear, 0 to about 6.8 times $10^4$. Left y "Training Loss", logarithmic, 0.002, 0.02, 0.2, 2. Right y "Test Error (%)", linear, 0 to 20. Two models, each with a solid line (which follows the test-error values) and a noisy dash-dotted line (training loss). Legend: "ResNet−1001, original (error: 7.61%)" (yellow-olive) and "ResNet−1001, proposed (error: 4.92%)" (blue).

- original, test error (olive, solid, right axis): about 15 at 2, 12 at 3, 8.5 at 3.8, about 7.6 from 5 on.
- original, training loss (olive, dash-dotted, left axis): about 0.4 at 2, 0.25 at 3, 0.02 at 4, 0.006 at 5, 0.003 at 6.5.
- proposed, test error (blue, solid): about 11 at 1, 9.7 at 2, 9.2 at 3, about 5 from 4 on.
- proposed, training loss (blue, dash-dotted): about 0.2 at 1, 0.12 at 3, 0.006 at 4, reaching the bottom of the axis (0.002) at about 4.8.

## Slide 11 — What happens if we mess with the shortcuts?

![Slide 11 — What happens if we mess with the shortcuts?](../images/10-signal-propagation-residual-connections/slide-11.jpg)

**What happens if we mess with the shortcuts?**

**Interventions:**

- **Scaling**: λ gives λ^(L−l): gain 0.5 fails outright.
- **Conv**: 1×1 conv shortcut doubles the error.
- **Gating**: Fails unless init is trivial
- **Dropout**: Fails

**Figure (left):** the six residual-block diagrams of slide 9, "(a) original" to "(f) dropout shortcut".

**Table (right):**

| case | Fig. | on shortcut | on $\mathcal{F}$ | error (%) | remark |
| --- | --- | --- | --- | --- | --- |
| original [1] | Fig. 2(a) | 1 | 1 | **6.61** | |
| constant scaling | Fig. 2(b) | 0 | 1 | fail | This is a plain net |
| constant scaling | Fig. 2(b) | 0.5 | 1 | fail | |
| constant scaling | Fig. 2(b) | 0.5 | 0.5 | 12.35 | frozen gating |
| exclusive gating | Fig. 2(c) | $1 - g(\mathbf{x})$ | $g(\mathbf{x})$ | fail | init $b_g$=0 to −5 |
| exclusive gating | Fig. 2(c) | $1 - g(\mathbf{x})$ | $g(\mathbf{x})$ | 8.70 | init $b_g$=-6 |
| exclusive gating | Fig. 2(c) | $1 - g(\mathbf{x})$ | $g(\mathbf{x})$ | 9.81 | init $b_g$=-7 |
| shortcut-only gating | Fig. 2(d) | $1 - g(\mathbf{x})$ | 1 | 12.86 | init $b_g$=0 |
| shortcut-only gating | Fig. 2(d) | $1 - g(\mathbf{x})$ | 1 | 6.91 | init $b_g$=-6 |
| 1×1 conv shortcut | Fig. 2(e) | 1×1 conv | 1 | 12.22 | |
| dropout shortcut | Fig. 2(f) | dropout 0.5 | 1 | fail | |

## Slide 12 — Our own experiment (lecture 1)

**Our own experiment (lecture 1)**

**Similar issues** – scaling down fails.

Gaussian noise is surprisingly unimportant (maybe due to the SNR?)

**Figure:** two line charts, "Peak LR 0.003" (left) and "Peak LR 0.03" (right). x "Optimizer step", logarithmic, $10^2$ to $10^4$; y "Validation loss", linear, 3.0 to 7.0, shared. Five solid series: Baseline (dark purple), Skip scale 0.5 (teal), Skip scale 2 (green), Gaussian noise, std 0.1 (light blue), Gaussian noise, std 1 (orange). Curve values are by eye. Baseline is mostly hidden under the light blue line.

Peak LR 0.003, at steps about 95, $10^3$ and $9 \times 10^3$:

- Baseline (purple): 5.08, 3.5, 2.93.
- Skip scale 0.5 (teal): 6.6, 4.2, 3.22.
- Skip scale 2 (green): 4.98, 3.52, 2.95.
- Gaussian noise, std 0.1 (light blue): 5.08, 3.5, 2.93.
- Gaussian noise, std 1 (orange): 5.3, 3.55, 2.97.

Peak LR 0.03:

- Baseline (purple): 6.1, 3.9, 3.02.
- Skip scale 0.5 (teal): 6.83, 4.35, 3.18, with two sharp spikes to about 5.2 and 5.05 near steps 4700 and 5700.
- Skip scale 2 (green): 5.52, 3.8, 3.0.
- Gaussian noise, std 0.1 (light blue): 6.1, 3.9, 3.02.
- Gaussian noise, std 1 (orange): 5.75, 3.82, 3.0.

**Table** (values printed):

| Residual pathway | LR 0.003 | LR 0.03 |
| --- | --- | --- |
| Baseline | 2.9267 | 3.0214 |
| Skip scale 0.5 | 3.2269 | 3.1752 |
| Skip scale 2 | 2.9500 | 2.9993 |
| Gaussian noise, std 0.1 | 2.9280 | 3.0206 |
| Gaussian noise, std 1 | 2.9662 | 3.0016 |

## Slide 13 — What about the batch norm?

![Slide 13 — What about the batch norm?](../images/10-signal-propagation-residual-connections/slide-13.jpg)

**What about the batch norm?**

**Is ‘clean residual’ the only thing that matters?**

No, batch norm placements can be quite important!

**Figure:** five residual-block diagrams, each from $\mathbf{x}_ l$ to $\mathbf{x}_ {l+1}$ along a grey shortcut arrow.

- "(a) original": branch weight, BN, ReLU, weight, BN; addition; ReLU.
- "(b) BN after addition": branch weight, BN, ReLU, weight; addition; BN; ReLU.
- "(c) ReLU before addition": branch weight, BN, ReLU, weight, BN, ReLU; addition.
- "(d) ReLU-only pre-activation": branch ReLU, weight, BN, ReLU, weight, BN; addition.
- "(e) **full pre-activation**": branch BN, ReLU, weight, BN, ReLU, weight; addition.

**Table:**

| case | Fig. | ResNet-110 | ResNet-164 |
| --- | --- | --- | --- |
| original Residual Unit [1] | Fig. 4(a) | 6.61 | 5.93 |
| BN after addition | Fig. 4(b) | 8.17 | 6.50 |
| ReLU before addition | Fig. 4(c) | 7.84 | 6.14 |
| ReLU-only pre-activation | Fig. 4(d) | 6.71 | 5.91 |
| **full pre-activation** | Fig. 4(e) | **6.37** | **5.46** |

## Slide 14 — Residual blocks learn small corrections

![Slide 14 — Residual blocks learn small corrections](../images/10-signal-propagation-residual-connections/slide-14.jpg)

**Residual blocks learn small corrections**

**Observation:** not all residual layers contribute equally to the residual stream

**Figure:** two line charts, y "std", linear, ticks 1, 2, 3; x linear, 0 to about 110. Legend: plain-20 (yellow-olive, dashed), plain-56 (red, dashed), ResNet-20 (yellow-olive, solid), ResNet-56 (red, solid), ResNet-110 (black, solid). Values by eye.

Top, x "layer index (original)":

- plain-20 (olive dashed): around 1.7 to 2.1 over layers 1 to 17, about 1.3 at 18, 2.4 at 19.
- plain-56 (red dashed): about 2.4 at layer 2, 1.7 at 10, 2.2 at 20 to 23, down to about 1.05 by 30, about 1.0 to 1.2 to layer 54, 1.7 at 55.
- ResNet-20 (olive solid): zigzags between about 1.0 and 2.1, ending about 2.5 at 19.
- ResNet-56 (red solid): zigzags around 0.7 to 1.3 up to layer 30, rises to about 1.6 near 39, then about 0.9 to 1.5, 1.7 at 55.
- ResNet-110 (black): 3.4 at layer 1, about 0.7 to 1.2 through layer 30, peaks of about 2.0 and 1.85 at 37 and 39, about 0.8 to 1.2 from 40 to 108, 1.65 at 109.

Bottom, x "layer index (sorted by magnitude)" (the same curves sorted in decreasing order; the axis label is partly cut off at the bottom):

- plain-20 (olive dashed): about 2.5 falling to 2.0 at 5, 1.85 at 10, 1.3 at 19.
- plain-56 (red dashed): about 2.2 at 5, 1.85 at 15, 1.65 at 27, 1.2 at 30, about 1.0 at 55.
- ResNet-20 (olive solid): about 1.8 at 5, 1.55 at 10, 1.15 at 19.
- ResNet-56 (red solid): about 1.5 at 5, 1.25 at 15, 1.05 at 30, 0.65 at 55.
- ResNet-110 (black): 3.4 at 1, about 1.3 at 7, 1.1 at 20, 1.0 at 35, 0.9 at 60, 0.8 at 100, 0.65 at 109.

Note the long tail of (small) contributions, and comparison to plain networks

## Slide 15 — A ResNet is an ensemble of short paths

![Slide 15 — A ResNet is an ensemble of short paths](../images/10-signal-propagation-residual-connections/slide-15.jpg)

**A ResNet is an ensemble of short paths**

**Residual networks can be viewed as an ensemble / collection of blocks**

This suggests that each block will be ‘small’, and much of the signal takes short paths

**Figure:** top right, a pasted paper heading: "Residual Networks Behave Like Ensembles of Relatively Shallow Networks", Andreas Veit, Michael Wilber, Serge Belongie, Department of Computer Science & Cornell Tech, Cornell University, {av443, mjw285, sjb344}@cornell.edu.

Diagram: "(a) Conventional 3-block residual network", a chain $f_1$, $f_2$, $f_3$, each with a skip arc over it; the middle block is shaded and labelled "Building block", "Skip connection", "Residual module". An equals sign joins it to "(b) Unraveled view of (a)", four parallel routes from one input node to one output, which from top to bottom hold the modules $f_1$; $f_1$ then $f_2$; $f_1$; and $f_1$, $f_2$, $f_3$, each module with skip arcs over it, the routes merging at the summing nodes.

Two line charts, x "dropped layer index", both axes linear, y 0.0 to 1.0.

Left, "Test error when dropping any single block from residual network vs. VGG on CIFAR-10", y "Test classification error", x 0 to about 54. Two solid series, each with a dotted baseline in the same colour:

- residual network v2, 110 layers (blue): about 0.42 at index 1, then about 0.06 to 0.07, with bumps to about 0.11 to 0.12 at 11, 19 and 37. Its baseline is about 0.06.
- VGG network, 15 layers (orange): indices 2 to 13, between about 0.88 and 0.99. Its baseline is about 0.085.

Right, "Top-1 error when dropping any single block from 200-layer residual network on ImageNet", y "top 1 error", x 0 to about 65. One solid series with a dotted baseline:

- residual network v2, 200 layers (blue): about 0.26 at 1, 0.33 at 2, 0.25 at 3, 0.66 at 4, about 0.22 elsewhere, with spikes of about 0.61 at 28 and 0.49 at 64. Its baseline is about 0.22.

## Slide 16 — The gradient comes from the short paths

![Slide 16 — The gradient comes from the short paths](../images/10-signal-propagation-residual-connections/slide-16.jpg)

**The gradient comes from the short paths**

**Path lengths of this ‘ensemble’ follows a binomial**

Surprisingly, most of the gradients are on ‘short paths’ (5-15 blocks)

**Figure:** three panels, each with x "path length", linear, 0 to about 53, and one blue solid series.

- (a) "distribution of path length": y "number of paths", linear, 0.0 to 2.0 times 1e15. A bell curve, near 0 below 15 and above 40, peaking at about 1.95 at length 27.
- (b) "gradient magnitude per path length": y "grad magnitude at input", linear, 0.0 to 1.0 times 1e−5. About 1.0 at length 0, 0.26 at 1, 0.07 at 2, near 0 from about 5 on. Inset "log gradient magnitude", same quantity on a logarithmic y axis (the tick exponents are very small on the page; they read as $10^{-6}$ down to $10^{-26}$ in steps of two decades): a nearly straight falling line from just above the top tick at length 0, bending down to leave the bottom of the axis at about length 32.
- (c) "total gradient magnitude per path length": y "total gradient magnitude", linear, 0.0 to 0.5. Rises from near 0 at length 3 to about 0.4 at 9, about 0.42 at 11, 0.39 at 12, a peak of about 0.48 at 13, then falls to near 0 by about 22.

## Slide 17 — The same experiment on a 2025 LLM

![Slide 17 — The same experiment on a 2025 LLM](../images/10-signal-propagation-residual-connections/slide-17.jpg)

**The same experiment on a 2025 LLM**

**LLaMA-2, DeepSeek-7B and Qwen3: beyond layer ~18, removing any single layer barely moves MMLU**

**Figure:** top right, a pasted paper heading: "The Curse of Depth in Large Language Models", Wenfang Sun∗1, Xinyuan Song∗2, Pengxiang Li∗3, Lu Yin4, Yefeng Zheng1, Shiwei Liu†5; 1 Westlake University, China; 2 Emory University, USA; 3 Dalian University of Technology, China; 4 University of Surrey, UK; 5 University of Oxford, UK.

Eight panels in two rows. Top row: bar charts, x Layer Index $\ell$, y linear, each with a black dashed line at 0 ($P_{\text{original}}$) and bars for $\Delta P^{(\ell)}$. Each has one bar series; values are by eye.

- "(a) BERT-Large", y SQuAD $\Delta P^{(\ell)}$, 0.0 to about -1.1, layers 0 to 23 (blue bars): about -0.16 at layer 0, slightly positive at 1 and 2, -0.14 to -0.34 at layers 3 to 10, -0.72 to -0.86 at 11 to 16, -0.6 and -0.66 at 17 and 18, past the bottom of the axis at 19 and 20, -0.23, -0.19 and -0.34 at 21 to 23.
- "(b) DeepSeek-7B", y MMLU $\Delta P^{(\ell)}$, 0 to about -22, layers 0 to 29 (orange bars): about -21 at layers 0 and 1, -2 to -7 at layers 2 to 15, -9 at 16, -1 to -2 at 17 to 20, near 0 from 21 to 27 (about -1 at 27), -5.5 at 28, -0.8 at 29.
- "(c) Qwen3-8B", y MMLU $\Delta P^{(\ell)}$, 0 to about -52, layers 0 to 35 (lavender bars): about -49 at layer 0, -7 at 1, -35 at 6, -1 to -9 at the other layers up to 19, -6.5 at 23, near 0 from 24 on.
- "(d) LLaMa2-13B", y MMLU $\Delta P^{(\ell)}$, 0 to about -31, layers 0 to 39 (green bars): about -29 at layers 0 and 1, -9 at 2, -27.5 at 3, -2 to -7 at layers 4 to 16, -1 at 17, within about 2 of 0 from 18 to 39.

Bottom row: four triangular heat maps, x Layer Index $\ell$, y "Subsequent $n^{th}$ Layer", colour scale 0.0 (yellow) through green and teal to 1.0 (dark purple).

- "(e) BERT-Large Angular Distance" (y to about 19): the bottom row is mostly yellow-green, the next few rows teal, and most of the upper area dark purple, near 1.0.
- "(f) DeepSeek-7B Angular Distance" (y to about 24): bottom row yellow except near the last layers, grading upward from teal through blue to purple; the last few layers are dark.
- "(g) Qwen3-8B Angular Distance" (y to about 24): bottom row yellow, grading upward to teal and blue; the leftmost column is dark.
- "(h) LLaMa2-13B Angular Distance" (y to about 24): purple at upper left, fading to green and yellow toward the bottom right; the leftmost column is dark.

*Sun et al. 2025, The Curse of Depth, Fig. 2*

## Slide 18 — Summary

**Summary**

**Residual connections –** one of the most important innovations in architecture!

**What makes residual connections work** –‘clean’ residuals that allow signal propagation

**Subtleties in residual connections** – But! Stable training doesn’t mean all layers used

Much of the prediction signal in a ResNet comes through shallow paths

## Slide 19 — Lecture today (Part 2 next)

**Lecture today**

- **Part 1** – **Empirical analysis of ResNets**
- **Part 2** – **Signal propagation theory**
- **Part 3** – **Testing the theory**

**Figure:** the same page as slide 9: under Part 1 the six residual-block diagrams, under Part 2 the tanh phase diagram, under Part 3 the chart of residual-stream variance at initialization. Their contents are described under slide 9.

## Slide 20 — The return of the muP

**The return of the muP**

**What makes resnets good?**

- Can we go beyond ‘have a clean residual’?
- Can we explain detailed choices like norm placements?
- Are the requirements of a good network the same as the training ones for muP?
- Can we replicate the goodness of resnets without a residual connection?

**Figure:** two pasted paper headings.

- "Published as a conference paper at ICLR 2017", "DEEP INFORMATION PROPAGATION", Samuel S. Schoenholz∗ (Google Brain), Justin Gilmer∗ (Google Brain), Surya Ganguli (Stanford University), Jascha Sohl-Dickstein (Google Brain).
- "Mean Field Residual Networks: On the Edge of Chaos", Greg Yang∗ (Microsoft Research AI, gregyang@microsoft.com), Samuel S. Schoenholz (Google Brain, schsam@google.com).

## Slide 21 — Setup and notation

**Setup and notation**

**We’re going back to muP style analysis of ‘scaling’.**

**Setup:** Simple MLP style model parametrized by $(\sigma_w, \sigma_b)$

$$h^l = W^l \phi\left(h^{l-1}\right) + b^l, \text{ with } W^l_{ij} \sim N(0, \sigma_w^2/n) \text{ and } b^l_i \sim N(0, \sigma_b^2)$$

**What’s same as before:** tracking activation / gradient variances (magnitudes) $(q^l, \tilde{q}^l)$.

**Different:** tracking ‘geometry’ – how much the network keeps two signals apart

- Forward pass: $c^l = \dfrac{q^l_{ab}}{\sqrt{q^l_{aa} \cdot q^l_{bb}}}$ is the correlation of two inputs
- Backward pass: the Jacobian J shows how gradients propagate

| | Forward | Backward |
| --- | --- | --- |
| **Magnitude** | $q^l$ (activation variance) | $\tilde{q}^l$ (gradient variance) |
| **Geometry** | $c^l$ (correlation of two inputs) | spectrum of J |

## Slide 22 — What is our goal this time?

![Slide 22 — What is our goal this time?](../images/10-signal-propagation-residual-connections/slide-22.jpg)

**What is our goal this time?**

**The core analysis in the forward case:**

Want to ensure that magnitudes and angles across layers do not become degenerate!
Variables $\chi_1$ defines the multiplicative decay/growth of the angle.

**Figure:** a grid of arrow pairs. Columns are $l = 0$, $l = 1$, $l = 2$, $l = 4$, $l = 8$, $l = 16$, $l = 32$. Each cell shows two arrows from a common point, one dark grey and one coloured, with a small arc marking the angle between them. At the top left the arrow length is annotated $\sqrt{q^l}$ and the angle $c^l$.

- Row $\chi_1 \lt 1$ (blue): after $l = 0$ the arrows shorten and the angle closes; by $l = 16$ they nearly coincide and at $l = 32$ only one upward arrow is visible.
- Row $\chi_1 = 1$ (green): the arrows shorten after $l = 0$, then keep about the same length, and the angle stays open, narrowing gradually through $l = 32$.
- Row $\chi_1 \gt 1$ (orange): the length stays about the same and the angle widens with depth, widest at $l = 32$.

## Slide 23 — The phase diagram

![Slide 23 — The phase diagram](../images/10-signal-propagation-residual-connections/slide-23.jpg)

**The phase diagram**

**Ordered (χ₁ < 1): everything looks alike. Chaotic (χ₁ > 1): nothing looks alike.**

At the boundary where χ₁(σ_w, σ_b) = 1, information propagates across depth.

**Figure:** three panels.

- (a): x $\sigma_w^2$, linear, 0.5 to about 2.7; y $\sigma_b^2$, linear, 0.00 to 0.25. A black dashed boundary runs from a black dot at (1.0, 0.00) through about (1.45, 0.01), (1.75, 0.05), (2.0, 0.10) and (2.2, 0.17) to about (2.4, 0.25). The medium-blue region left of it is labelled "ordered", the dark-blue region right of it "chaotic".
- (b): x $l$, linear, 0 to 50; y $\lvert q^l_{aa} - q^\ast \rvert$, logarithmic, $10^{-9}$ to $10^0$. A family of solid curves shading from red to purple, with no legend, each falling in a nearly straight line. The steepest red one reaches $10^{-9}$ at about $l = 4$; the shallowest, purple, at about $l = 35$.
- (c): x $l$, linear, 0 to 300; y $\lvert c^l_{ab} - c^\ast \rvert$, logarithmic, $10^{-9}$ to $10^0$. A family of solid curves shading from red to purple, with no legend, all starting near 0.25. The steepest reach $10^{-9}$ within a few layers, others at about $l = 70$, 90, 120, 155 and 210; the three shallowest are still at about $5 \times 10^{-6}$, $2 \times 10^{-3}$ and $6 \times 10^{-3}$ at $l = 300$, and one reaches about $3 \times 10^{-9}$ there.

## Slide 24 — Prediction: trainable depth

![Slide 24 — Prediction: trainable depth](../images/10-signal-propagation-residual-connections/slide-24.jpg)

**Prediction: trainable depth**

**The $\chi_1$ multiplier maps to a ‘trainable depth’** $\xi_c = \dfrac{1}{-\log \chi_1}$ (kind of like a half life for layers)

**This maps surprisingly nicely to accuracies of trained, deep models on MNIST/CIFAR-10 for SGD/RMSprop**

**Figure:** seven heat maps. In all, x is $\sigma_w^2$, linear, 1.0 to 4.0, and y is depth $L$, logarithmic, from $10^1$ to above $10^2$. Brighter red against black is the accuracy on the benchmark (no colour bar is printed); white dashed lines are theory curves.

Right group of four, each with the dashed curves rising steeply from the left, peaking off the top near $\sigma_w^2$ about 1.75, and falling to the right:

- "MNIST SGD, 200", panel (a): curves labelled $\xi_c$, $2\xi_c$, $4\xi_c$, $6\xi_c$. The red region follows their shape.
- "CIFAR SGD, 2k", panel (b): the $6\xi_c$ curve; red extends somewhat above it on the right.
- "MNIST SGD 14k", panel (c): the $6\xi_c$ curve; a uniform bright red region that closely follows it, lying a little above it.
- "MNIST RMSprop, 300", panel (d): the $6\xi_c$ curve; the red region lies below it, well below on the right.

Left group, "MNIST SGD, now with varying dropout / keep rate", panels (a), (b), (c), each with a $6\xi_c$ curve that has a finite peak and bounds the red region. The peak is about $L = 85$ in (a), 63 in (b) and 37 in (c), all near $\sigma_w^2$ about 1.8, and the red region shrinks with it. The keep rates are not printed.

Dashed lines (theory predictions), red (accuracy on benchmark).

## Slide 25 — Understanding the batch norm via variance calculations

![Slide 25 — Understanding the batch norm via variance calculations](../images/10-signal-propagation-residual-connections/slide-25.jpg)

**Understanding the batch norm via variance calculations**

**Variances add as Var(x_l) = (1+α²)^l,**

- **Unnormalized**: $2^l$
- **Batch norm:** $1 + l$
- **Normalize by** $\dfrac{1}{\sqrt{L}}$: (1+1/L)^l → e

**Figure:** the residual-stream chart of slide 9, shown large. Title "Residual stream at init: $2^l$, $1 + l$, or $(1 + 1/L)^l \to e$ (dashed: closed forms)". x block $l$, linear, 0 to 64 (ticks every 10 to 60); y stream variance $\mathrm{Var}(x_l)$, logarithmic, ticks $10^{-1}$, $10^2$, $10^5$, $10^8$, $10^{11}$, $10^{14}$, $10^{17}$, $10^{20}$. Four solid series, all starting at 1, values by eye; dashed lines for the closed forms lie along them, plus a grey dashed line at 1.

- ResNet, $\alpha = 1$ (orange): straight line, about $10^3$ at block 10, $10^6$ at 20, $10^9$ at 30, $10^{15}$ at 50, about $10^{19}$ at 64.
- ResNet + BN on branch (purple): about 10 at 10, 25 at 20, 35 at 30, 60 at 64.
- ResNet, $\alpha = 1/\sqrt{L}$ (blue): about 1.3 at 10, 1.7 at 30, 2.7 at 64.
- plain net, He init (grey): about 1.2 at 10, about 2 at 20, 0.8 at 30, 0.4 at 50, 0.5 at 64.

## Slide 26 — Norms help because it shrinks the branch

![Slide 26 — Norms help because it shrinks the branch](../images/10-signal-propagation-residual-connections/slide-26.jpg)

**Norms help because it shrinks the branch**

**Why does batch norm (and layernorm) help us train much deeper models?**

- Batchnorm descreases the relative contribution of residual blocks
- The stream’s variance grows linearly (norm as sqrt)
- Batch norm keeps contributions O(1), so the relative contributions decay

**Figure:** top right, a pasted paper heading: "Batch Normalization Biases Residual Blocks Towards the Identity Function in Deep Networks", Soham De (DeepMind, London, sohamde@google.com), Samuel L. Smith (DeepMind, London, slsmith@google.com).

Three scatter plots, each with x "Network Depth (number of residual blocks)" on a base-2 logarithmic scale and y "Mean Scale of Batch Statistics" on a logarithmic scale; markers are crosses and dashed lines are references. Values by eye.

(a), captioned "No Norm resnet Gaussian data": x 1 to 64; y ticks $10^2$, $10^5$, $10^8$, $10^{11}$, $10^{14}$, $10^{17}$, $10^{20}$. Two series, coinciding, with the dashed green reference $y = 2^{x-1}$:

- Variance on Residual Branch (blue ×) and Variance on Skip Path (orange +): about 1 at 1, 2 at 2, 8 at 4, 130 at 8, $3 \times 10^4$ at 16, $2 \times 10^9$ at 32, $10^{19}$ at 64.

(b), captioned "ResNet on Gaussians": x 1 to 512; y 1 to 512 in powers of 2. Three series, with dashed references $y = 1$ and $y = x$:

- BatchNorm Moving Variance (blue ×): on $y = x$, from 1 at depth 1 to 512 at 512.
- Variance on Residual Branch (orange ×): 1 at every depth.
- Variance on Skip Path (green +): on $y = x$, the same points as the blue.

(c), captioned "CIFAR residual convnet": same axes as (b). Four series, with dashed references $y = 1$ and $y = x$:

- BatchNorm Moving Mean Squared (blue ×): about 1 at depth 4, 1.7 at 8, 3 at 16, 9 at 32, 13 at 64, 25 at 128, 40 at 256, 75 at 512.
- BatchNorm Moving Variance (orange ×): about 1.3 at 2, 2.5 at 4, 5 at 8, 10 at 16, 22 at 32, 42 at 64, 90 at 128, 170 at 256, 340 at 512.
- Variance on Residual Branch (green ×): about 0.7 at 1, then about 0.8 to 0.95 at every other depth.
- Variance on Skip Path (red ×): about 1 at 1, 1.8 at 2, 3.5 at 4, 7 at 8, 14 at 16, 31 at 32, 57 at 64, 110 at 128, 210 at 256, 430 at 512.

Two block diagrams on the right, each a branch added back to a straight line at a "+": "A)" BN, then ReLU, then Conv (bottom to top); "B)" ReLU, then Conv, then α.

## Slide 27 — The pass/fail table

**The pass/fail table**

**Early experiments into residual connection scaling (alpha)**

**Table:** a pasted screenshot of six small tables (a sliver of cut-off text shows above them). A dash is printed where there is no result.

**Batch Normalization**

| Depth | Test accuracy | Learning rate |
| --- | --- | --- |
| 16 | $93.5 \pm 0.1$ | $2^{-1}$ ($2^{-1}$ to $2^{-1}$) |
| 100 | $94.7 \pm 0.1$ | $2^{-1}$ ($2^{-2}$ to $2^{-0}$) |
| 1000 | $94.6 \pm 0.1$ | $2^{-2}$ ($2^{-3}$ to $2^{-0}$) |

**SkipInit ($\alpha = 1$)**

| Depth | Test accuracy | Learning rate |
| --- | --- | --- |
| 16 | $93.0 \pm 0.1$ | $2^{-2}$ ($2^{-2}$ to $2^{-1}$) |
| 100 | − | − |
| 1000 | − | − |

**SkipInit ($\alpha = 1/\sqrt{d}$)**

| Depth | Test accuracy | Learning rate |
| --- | --- | --- |
| 16 | $93.0 \pm 0.1$ | $2^{-2}$ ($2^{-2}$ to $2^{-1}$) |
| 100 | $94.2 \pm 0.1$ | $2^{-1}$ ($2^{-2}$ to $2^{-1}$) |
| 1000 | $94.2 \pm 0.0$ | $2^{-1}$ ($2^{-2}$ to $2^{-1}$) |

**Divide residual block by $\sqrt{2}$**

| Depth | Test accuracy | Learning rate |
| --- | --- | --- |
| 16 | $92.4 \pm 0.1$ | $2^{-2}$ ($2^{-2}$ to $2^{-1}$) |
| 100 | $88.9 \pm 0.4$ | $2^{-5}$ ($2^{-5}$ to $2^{-5}$) |
| 1000 | − | − |

**SkipInit ($\alpha = 0$)**

| Depth | Test accuracy | Learning rate |
| --- | --- | --- |
| 16 | $93.3 \pm 0.1$ | $2^{-2}$ ($2^{-2}$ to $2^{-2}$) |
| 100 | $94.2 \pm 0.1$ | $2^{-2}$ ($2^{-2}$ to $2^{-2}$) |
| 1000 | $94.3 \pm 0.2$ | $2^{-2}$ ($2^{-3}$ to $2^{-1}$) |

**SkipInit without L2 ($\alpha = 0$)**

| Depth | Test accuracy | Learning rate |
| --- | --- | --- |
| 16 | $89.8 \pm 0.2$ | $2^{-3}$ ($2^{-3}$ to $2^{-3}$) |
| 100 | $91.7 \pm 0.2$ | $2^{-2}$ ($2^{-2}$ to $2^{-2}$) |
| 1000 | $92.1 \pm 0.1$ | $2^{-2}$ ($2^{-2}$ to $2^{-2}$) |

Initializing the models with small, learnable scalers work (even without batchnorm!)

## Slide 28 — Similar logic in LMs for LayerNorm: Pre-LN vs Post-LN

![Slide 28 — Similar logic in LMs for LayerNorm: Pre-LN vs Post-LN](../images/10-signal-propagation-residual-connections/slide-28.jpg)

**Similar logic in LMs for LayerNorm: Pre-LN vs Post-LN**

**Pre-LN has a clean residual and the variance grows as $l$.**

**Post-LN normalises the stream, so each block multiplies the identity path by ‖x_l‖/‖x_l + F‖ ≈ 1/√(1 + Var F)**

Notice that early signals are repeatedly attenuated by the norm layer, as we divide the residuals repeatedly

**Figure:** two block diagrams and a line chart.

Diagrams, each a grey upward arrow from $x_l$ to $x_{l+1}$:

- (a): a branch through "Multi-Head Attention" joins at "addition", then "Layer Norm" sits on the main path; a branch through "FFN" joins at "addition", then "Layer Norm" on the main path.
- (b): a branch through "Layer Norm" then "Multi-Head Attention" joins at "addition"; a branch through "Layer Norm" then "FFN" joins at "addition". Nothing else sits on the main path.

Chart: "Random MLP-residual stack (width 512): where the normalization sits sets the stream scale". x layer $l$, linear, 0 to 32; y "RMS of the residual stream", logarithmic, $10^0$ to above $10^4$. Three solid series and a blue dashed reference $\sqrt{1 + l}$ that lies under the blue line.

- no pre-norm: $x + F(x)$ (orange): a straight line from 1, about 6 at layer 5, 35 at 10, 200 at 15, 1000 at 20, 5000 at 25, $5 \times 10^4$ at 32.
- Pre-LN: $x + F(\mathrm{Norm}(x))$ (blue): 1 at 0, about 2.5 at 5, 3.3 at 10, 4.1 at 15, 4.7 at 20, 6 at 32.
- Post-LN: $\mathrm{Norm}(x + F(x))$ (purple): flat at 1.

## Slide 29 — Gradients at init depend on norm placement

![Slide 29 — Gradients at init depend on norm placement](../images/10-signal-propagation-residual-connections/slide-29.jpg)

**Gradients at init depend on norm placement**

**This ‘repeated division’ effect leads to (at certain inits), gradients concentrated at the end**

Xiong et al note this gradient concentration, and link it to the need for warmup in their transformers

**Figure:** four pasted panels, all with y "Gradient Expectation" on a linear scale. Values by eye.

"(a) $W^1$ in the FFN sub-layers" and "(b) $W^2$ in the FFN sub-layers": grouped bar charts, x "Layer" 1 to 6, three series: Pre-LN (init) (blue), Post-LN (init) (orange), Post-LN (after warm-up) (green, too close to 0 to see more than a trace).

- (a), y 0.0 to about 1.3. Pre-LN (init) (blue): 0.22, 0.23, 0.22, 0.18, 0.17, 0.18 for layers 1 to 6. Post-LN (init) (orange): 0.07, 0.12, 0.27, 0.36, 0.76, 1.27. Post-LN (after warm-up) (green): about 0.
- (b), y 0.0 to about 1.7. Pre-LN (init) (blue): 0.55, 0.43, 0.41, 0.36, 0.31, 0.29. Post-LN (init) (orange): 0.13, 0.20, 0.36, 0.58, 1.10, 1.66. Post-LN (after warm-up) (green): about 0.

"(c) Pre-LN Transformer" and "(d) Post-LN Transformer": line charts with round markers, x "#Layer" 6 to 14, one blue solid series each.

- (c), y 0.0 to about 0.5, Pre-LN: 0.31 at 6, 0.175 at 8, 0.14 at 10, 0.13 at 12, 0.125 at 14.
- (d), y 0.0 to 2.0, Post-LN: 1.61 at 6, 1.71 at 8, 1.55 at 10, 1.78 at 12, 1.62 at 14.

## Slide 30 — Impact of layernorm on depth utilization

![Slide 30 — Impact of layernorm on depth utilization](../images/10-signal-propagation-residual-connections/slide-30.jpg)

**Impact of layernorm on depth utilization**

**Figure:** top right, the paper heading "The Curse of Depth in Large Language Models" with the authors and affiliations listed on slide 17. In the middle, the paper's four-panel figure.

- "(a) Post-LN Angular Distance" and "(b) Pre-LN Angular Distance": triangular heat maps, x Layer Index $\ell$ (ticks 0, 3, 6, 9), y "Subsequent $n^{th}$ Layer" (ticks 3, 5, 7). The colour bars run from yellow (low) to dark purple, with ticks 0.1 to 0.4; (b)'s reaches a little higher than (a)'s. In (a) the distance is small (yellow) at the bottom left, grows upward and to the right, and is largest along the upper diagonal edge. In (b) the column at layer 0 is dark purple all the way up, and the rest is smaller, yellow in the bottom row and teal at the top.
- "(c) Post-LN Performance Drop" and "(d) Pre-LN Performance Drop": bar charts, x Layer Index $\ell$ 0 to 11, y ARC $\Delta P^{(\ell)}$, linear, -15 to 5, green bars darkening with depth, a red dashed line at 0 labelled $P_{\text{original}}$. One bar series each, values by eye.
  - (c) Post-LN, layers 0 to 11: about -1.2, -1.2, -1.5, -1.4, -1.4, -1.3, -2.0, -0.6, -1.4, -2.2, -3.5, -7.5.
  - (d) Pre-LN, layers 0 to 11: about -14.2, -2.2, 0.4, -1.3, -0.1, -0.2, 0.3, -0.2, -1.3, -0.4, -0.1, -1.2.

Pasted caption:

> Figure 3: Results of in-house small-scale LLaMa-130M. **Angular Distance (a, b)**: Each column represents the angular distance from the initial layer $\ell$ (x-axis) and its subsequent $n^{th}$ layer (y-axis). The distance is scaled to the range [0, 1], where yellow indicates smaller distances and purple indicates larger distances. **Performance Drop (c, d)**: ARC-e performance drop of removing each single layer from LLaMa-130M.

**Post norm** – Early layers are ‘redundant’

**Pre norm** – Late layers are more redundant

Prenorm enables training deeper models, but not without its limitations..

## Slide 31 — Other tricks – layernorms both before and after.

![Slide 31 — Other tricks – layernorms both before and after.](../images/10-signal-propagation-residual-connections/slide-31.jpg)

**Other tricks – layernorms both before and after.**

**Norms both before and after (common in models like olmo, gemma) controls output growth**

**Figure:** top right, a pasted paper heading: "Peri-LN: Revisiting Normalization Layer in the Transformer Architecture", Jeonghoon Kim 1 2, Byeongchan Lee 2, Cheonbok Park 1 2, Yeontaek Oh 1, Beomjun Kim 2, Taehwan Yoo 1, Seongjin Shin 1, Dongyoon Han 3, Jinwoo Shin † 2, Kang Min Yoo † 1.

Two line charts, "Post-LN" and "Pre-LN", x "Model Depth (Layer Index)", linear, 0 to 23; y "Mean of Variance". Four series, told apart by marker: at Initialization (light ×), 2.1B Tokens Trained (circles), 4.2B Tokens Trained (triangles), 6.3B Tokens Trained (stars), in shades of green on the left and blue on the right, darker with more training. Values by eye.

Post-LN, y linear 0.95 to 1.15:

- at Initialization (×): 1.00 at all depths.
- 2.1B (circles): 1.00 through layer 22, then about 1.135 at 23.
- 4.2B (triangles): about 1.00 falling to about 0.99 to 1.00 through layer 22, then off the top of the chart.
- 6.3B (stars): about 0.998 at 0, 0.985 at 9, between about 0.968 and 0.99 from 10 to 22, then off the top of the chart.

Pre-LN, y with a broken axis: linear 0.00 to about 0.4 below the break, linear to 2500 above it:

- at Initialization (×): a straight line from about 0.01 at layer 0 to about 0.41 at 23.
- 2.1B (circles): about 130 at 10, 650 at 20, 1450 at 23.
- 4.2B (triangles): about 250 at 1, 520 at 5, 930 at 10, 1800 at 15, 2350 at 17, then off the top.
- 6.3B (stars): about 300 at 1, 680 at 5, 1330 at 10, 2100 at 13, 2380 at 14, then off the top.

A block diagram: the input goes up through an "Attention or MLP Module" to a "+" node, while a skip path carries the input around to the same node. $u_l$ labels the module's output, $x_l$ the skip input and $y_l$ the sum. Three red dashed lines mark positions: "A" before the module, "B" between the module and the sum, "C" after the sum.

| | A | B | C |
| --- | --- | --- | --- |
| Post-LN | × | × | ✓ |
| Pre-LN | ✓ | × | × |
| Peri-LN | ✓ | ✓ | × |

(One intuition – prenorm controls activation pass behavior, peri-norm also controls backwards)

## Slide 32 — Beyond batchnorm.

![Slide 32 — Beyond batchnorm.](../images/10-signal-propagation-residual-connections/slide-32.jpg)

**Beyond batchnorm.**

**Several ‘batch norm free’ architectures that have been successful.**

- SkipInit (already covered): Learnable scalar ($\alpha = 0$), forcing identity at init.
- Fixup: Zero init each branch + learnable scalar + shrink the branch to force $O\left(\dfrac{\eta}{L}\right)$ update size.
- ReZero: Learnable scalar ($\alpha = 0$),

**Figure:** a line chart and two histograms.

Chart: x depth, logarithmic, 10, 100, 1000, 10000 (the axis title is cut off at the bottom); y "First Epoch Test Accuracy (%)", linear, 25 to 55. Four solid series with error bars, values by eye:

- $\sqrt{1/2}$-scaling (blue): about 42.5 at depth 10, then falling off the bottom of the chart before 100.
- LSUV (orange): about 41 at 10, then likewise falling off the chart.
- BatchNorm (green): 49 at 10, 50.3 at 100, 47.5 at 1000, 35 at 10000.
- Fixup (red): 49.3 at 10, 49.8 at 100, 48 at 1000, 40.5 at 10000 (error bar about 35 to 46).

Histograms, both with x $\log(\lambda_{\text{io}})$ and no y axis:

- (a), x about -17 to 3. Three series: 4 layer (blue), a peak around -0.7 and a small bump near -15; 12 layer (green), broad, peaking around -2.5, with a small bump near -15; 64 layer (orange), a tall narrow peak around -15 and a low tail up to about -10.
- (b), x about -2 to 3.5. Three series: 0 epochs (blue), a single narrow spike at 0; 1 epochs (green), a tall peak at about 0 with a tail to about 2; 4 epochs (orange), a broad low hump peaking at about 0.3, from about -1.5 to 3.

## Slide 33 — Summary

**Summary**

**MuP-style analyses** justify ‘keeping the residual an identity’ – this is stable!

Generally, in toy systems the predictions line up with reality on trainability

**Some differences from the optimizer section** is the focus on ‘c’ (representation of pairs of signal), and less of a focus on optimizer dynamics and behavior.

**Variance tracking** also lets us understand the role of the norms and their placement

## Slide 34 — Lecture today (Part 3 next)

**Lecture today**

- **Part 1** – **Empirical analysis of ResNets**
- **Part 2** – **Signal propagation theory**
- **Part 3** – **Testing the theory**

**Figure:** the same page as slide 9: under Part 1 the six residual-block diagrams, under Part 2 the tanh phase diagram, under Part 3 the chart of residual-stream variance at initialization. Their contents are described under slide 9.

## Slide 35 — How can we test our ‘theory of signal propagation’

**How can we test our ‘theory of signal propagation’**

**Current hypothesis:**

Signal propagation involves controlling activation and gradient magnitudes in depth

If we have stable signal propagation, we can train a very very deep network.

**(So far)** Residual networks are an easy way of getting stable signal propagation

**What about other, more nontrivial networks that have good signal propagation?**

## Slide 36 — Residual less deep networks

**Residual less deep networks**

**Plain convnet**

**Transformer language models**

**Figure:** two pasted paper headings, each beside one of the labels.

- Beside "Plain convnet": "Dynamical Isometry and a Mean Field Theory of CNNs: How to Train 10,000-Layer Vanilla Convolutional Neural Networks", Lechao Xiao 1 2, Yasaman Bahri 1 2, Jascha Sohl-Dickstein 1, Samuel S. Schoenholz 1, Jeffrey Pennington 1.
- Beside "Transformer language models": "Published as a conference paper at ICLR 2023", "DEEP TRANSFORMERS WITHOUT SHORTCUTS: MODIFYING SELF-ATTENTION FOR FAITHFUL SIGNAL PROPAGATION", Bobby He1, James Martens2, Guodong Zhang2, Aleksandar Botev2, Andrew Brock2, Samuel L. Smith2, Yee Whye Teh1,2; 1University of Oxford, 2DeepMind; Correspondence to: bobby.he@stats.ox.ac.uk, jamesmartens@google.com.

## Slide 37 — One view: dynamical isometry

![Slide 37 — One view: dynamical isometry](../images/10-signal-propagation-residual-connections/slide-37.jpg)

**One view: dynamical isometry**

Consider the “end to end” jacobian

$$J_{ij}^{N_l, 1}(x^{N_l}) \equiv \left. \frac{\partial x_i^{N_l}}{\partial x_j^1} \right|_ {x^{N_l}}$$

This represents how gradients at the last layer propagate to the earlier (or first) layer.

*The spectrum of the Jacobian tell us how the matrix shrinks or explodes gradients across layers*

A pasted equation, top right:

$$x_i^{l+1} = \sum_j g\thinspace W_{ij}^{(l+1,l)} \thinspace \phi(x_j^l),$$

**Figure:** a grid of 15 histograms (dark blue bars), five rows for $g$ = 0.9, 0.95, 1, 1.05, 1.1 and three columns for $q$ = 0.2, 1, 4. The axes are linear and have no titles. Ranges and shapes, by eye (x is the singular value, per the caption):

| Row | $q = 0.2$ | $q = 1$ | $q = 4$ |
| --- | --- | --- | --- |
| $g = 0.9$ (x scale times $10^{-5}$) | x 0 to 3, y 0 to 100; rises to a peak of about 62 near 2.3, ends at 2.5 | x 0 to 3, y 0 to 40; rises to about 40 near 1.8, ends at 2.2 | x 0 to 3, y 0 to 40; broad, up to about 33 near 1.7, ends at 2.1 |
| $g = 0.95$ (x scale times $10^{-3}$) | x 0 to 6, y 0 to 60; peak about 48 near 3.9, ends at 4.5 | x 0 to 4, y 0 to 40; broad hump up to about 34, ends at 3.8 | x 0 to 4, y 0 to 30; flat-topped, about 27 to 30, ends at 3.5 |
| $g = 1$ | x 0 to 0.4, y 0 to 40; hump from 0.04 to 0.3, peak about 40 near 0.18 | x 0 to 0.4, y 0 to 40; from 0 to 0.23, peak about 34 near 0.08 | x 0 to 0.4, y 0 to 40; peak about 38 near 0.03, falls to 0.2 |
| $g = 1.05$ | x 0 to 2, y 0 to 100; peak about 78 near 0.1, decaying to 1.75 | x 0 to 1.5, y 0 to 100; peak about 96 near 0.04, decaying to 1.3 | x 0 to 1.5, y 0 to 150; about 150 at 0, decaying to 1.1 |
| $g = 1.1$ | x 0 to 6, y 0 to 400; about 350 at 0, long tail to 5 | x 0 to 4, y 0 to 400; about 400 at 0, long tail to 3.7 | x 0 to 3, y 0 to 600; about 430 at 0, long tail to 3 |

Pasted caption:

> Figure 7: Singular value distribution of the end to end Jacobian, defined in (22), for various values of the gain $g$ in (20) and the input layer population variance $q = q^1$ in (21). The network architecture consists of $N_l = 100$ layers with $N = 1000$ neurons per layer, as in the linear case in Fig. 6B.

## Slide 38 — Engineering the spectrum

![Slide 38 — Engineering the spectrum](../images/10-signal-propagation-residual-connections/slide-38.jpg)

**Engineering the spectrum**

**There are choices, such as orthogonal weights which do maintain units Jacobian throughout**

**Figure:** the three-row figure (A, B, C) that is the right half of slide 6, shown larger.

- Row A, "Epochs to reach error threshold" against "Depth" (linear, 0 to 100; y 0 to 200), legend Glorot (blue), Pretrained (green), Orthogonal (red): Glorot rises from about 5 to about 170 at depth 100 (about 50 at 36, 130 at 65); Orthogonal is flat near 0 to 3; Pretrained cannot be told apart from it.
- Row A, "Optimal learning rate" (times $10^{-5}$, linear 0 to 2) against "Depth": the red series is flat at 2; the blue one falls from about 1.6 to 0.8 at 10, 0.28 at 30 and 0.08 from 65 on.
- Row A, third panel: red points on a unit circle, axes "Imaginary" (x) and "Real" (y).
- Row B: red histograms titled $N_l - 1 = 1$, $N_l - 1 = 5$, $N_l - 1 = 100$: a quarter-circle-like shape from about 6500 at 0 to 0 at 2; a spike of about $1.5 \times 10^5$ at 0 with a tail to about 4; a single spike of about $4.7 \times 10^5$ at 0 on an axis to 20.
- Row C: 3-D histograms over a square from about -1 to 1 in both directions: a flat-topped disc about 1500 high; a central tower of about $1.3 \times 10^4$ with a low ring; a central tower of about 1900 with a low ring.

But this is a very very toy setting (random linear, or MNIST) experiments. Can this be made real?

## Slide 39 — Nonlinearities can be a key bottleneck

![Slide 39 — Nonlinearities can be a key bottleneck](../images/10-signal-propagation-residual-connections/slide-39.jpg)

**Nonlinearities can be a key bottleneck**

**Even orthogonal matrices are maybe not enough, looking at the spectrum.**

ReLU (unlike Tanh) can cause singular values to spread out – some explode and others vanish

**Figure:** top right, a pasted paper heading: "The Emergence of Spectral Universality in Deep Networks", Jeffrey Pennington (Google Brain), Samuel S. Schoenholz (Google Brain), Surya Ganguli (Google Brain; Applied Physics, Stanford University).

Four panels with x $s$ (linear) and y $P(s)$ (logarithmic, $10^{-4}$ to $10^1$, shared). Each has four series, one per depth $L$ = 2 (red), 8 (crimson), 32 (purple), 128 (blue-violet), each drawn as a solid line with a dashed line of the same colour (the page does not say what the two styles are). Cut-off positions are by eye.

- A, "Linear Gaussian", x 0 to 20. The distribution extends further as depth grows: $L = 2$ (red) ends near $s = 2.6$; 8 (crimson) near 5; 32 (purple) near 9.5 to 10; 128 (blue-violet) near 18.
- B, "ReLU Orthogonal", x 0 to 20. $L = 2$ (red) rises toward a spike at $s$ about 2; 8 (crimson) ends near 5; 32 (purple) near 9 to 10; 128 (blue-violet) near 18.
- C, "Hard-Tanh Orthogonal", x 0 to 5. $L = 2$ (red) ends near 0.45; 8 (crimson) near 1; 32 (purple) is nearly level around 0.3 to 0.4 and ends at 2; 128 (blue-violet) ends near 4.1 to 4.3. Two full-height solid vertical lines stand at about $s = 1$ and 1.17.
- D, "Erf Orthogonal", x 0 to 3. $L = 2$ (red) rises to a spike at about 1.07; 8 (crimson) ends near 1.25; 32 (purple) is a hump that ends near 1.65; 128 (blue-violet) runs from near 0 to about 2.6 to 2.7.

## Slide 40 — Key ideas for training a 10000 layer non-residual network

**Key ideas for training a 10000 layer non-residual network**

1. **Use a Tanh** – this has a linear region that can propagate gradients
2. **Keep preactivation small at init** – Keeps init near the linear region
3. **Pick weights and variances carefully** to be at ‘critical’ signal propagation
4. Carefully pick an orthogonal (or similar) initialization

**Figure:** two of the heat maps of slide 24: "MNIST SGD, 200", panel (a), with dashed curves $\xi_c$, $2\xi_c$, $4\xi_c$, $6\xi_c$; and "CIFAR SGD, 2k", panel (b), with the $6\xi_c$ curve. In both, x is $\sigma_w^2$ (1.0 to 4.0, linear) and y is $L$ (logarithmic, from $10^1$ to above $10^2$), with red on black.

## Slide 41 — Training a 10k layer network

![Slide 41 — Training a 10k layer network](../images/10-signal-propagation-residual-connections/slide-41.jpg)

**Training a 10k layer network**

**It trains! And not too slowly**

**Figure:** a pasted paper figure of heat maps (left) and two accuracy charts (right).

Left: four heat maps in a 2 by 2 grid. x $\sigma_\omega^2$ (as printed), linear, to 4.0 (ticks 0.5 to 4.0); y "depth", linear, up to 600 (ticks 100 to 600). Colour bar from black (0.00) to bright red (ticks to 0.90). Each panel has a white dashed boundary in two branches: one rising steeply near $\sigma_\omega^2 = 1$, one falling from about 1.35 at depth 600 to about 4.0 at depth 50. The bright region is a narrow column just above 1 with a base spreading along the bottom. It fills more of the space between the two branches from the first panel to the fourth.

Pasted caption:

> *Figure 2.* Mean field theory predicts the maximum trainable depth for CNNs. For fixed bias variance $\sigma_b^2 = 2 \times 10^{-5}$, the heat map shows the training accuracy on MNIST obtained for a given depth $L$ network and weight variance $\sigma_w$, after (a) 500, (b) 2,500, (c) 10,000, and (d) 100,000 training steps. Also plotted (white dashed line) is a multiple ($6\xi_c$) of the characteristic depth scale governing convergence to the fixed point.

Right: two line charts, x "Steps", logarithmic, from just under $10^3$ to above $10^6$; y "Accuracy", linear, 0.1 to 1.0. Four depths: depth=1250 (blue), depth=2500 (green), depth=5000 (orange), depth=10000 (red). Each depth has a solid line and a fainter dashed line of the same colour (the page does not say what the two styles are). The charts carry no dataset labels. Values by eye.

Top chart:

- depth=1250 (blue): solid about 0.52 at the left edge, 0.92 at $4 \times 10^3$, 0.97 at $10^4$, 0.99 from $10^5$.
- depth=2500 (green): about 0.45 at the left, 0.91 at $4 \times 10^3$, 0.99 from $10^5$.
- depth=5000 (orange): about 0.45 at the left, 0.89 at $4 \times 10^3$, with dips to about 0.83 near $6 \times 10^3$ and 0.89 near $9 \times 10^3$, then 0.99.
- depth=10000 (red): about 0.43 at the left, 0.93 at $4 \times 10^3$, 0.97 at $10^4$, 0.99 at $10^5$.

The dashed lines lag the solid ones up to about $10^4$, then meet them.

Bottom chart:

- depth=1250 (blue): solid about 0.24 at $10^3$, 0.40 at $10^4$, 0.67 at $10^5$, 0.82 at $10^6$.
- depth=2500 (green): about 0.24, 0.36, 0.65, 0.81 at the same points.
- depth=5000 (orange): about 0.26, 0.36, 0.65, 0.82, with a dip to about 0.36 near $5 \times 10^4$.
- depth=10000 (red): about 0.24, 0.36, 0.67, 0.83.

In the bottom chart the dashed lines are noisy and rise to about 0.98 past $10^6$, well above the solid ones.

**Caveats:** no gain beyond 1.2k layers

Basically starts out by being a big fat linear model

## Slide 42 — Beyond ‘basically linear’

**Beyond ‘basically linear’**

**Further improvements possible..**

- Start w/ resnet, remove the skips
- Remove batchnorm
- Use special, leakly relu w/ scale
- Orthogonal init + KFAC

Fundamentally similar tracking of variances / correlations

**Figure:** a pasted paper title and abstract: "DEEP LEARNING WITHOUT SHORTCUTS: SHAPING THE KERNEL WITH TAILORED RECTIFIERS", Guodong Zhang1,2, Aleksandar Botev3, James Martens3; 1University of Toronto, 2Vector Institute, 3DeepMind; gdzhang@cs.toronto.edu, {botev,jamesmartens}@google.com.

> **ABSTRACT**
>
> Training very deep neural networks is still an extremely challenging task. The common solution is to use shortcut connections and normalization layers, which are both crucial ingredients in the popular ResNet architecture. However, there is strong evidence to suggest that ResNets behave more like ensembles of shallower networks than truly deep ones. Recently, it was shown that deep vanilla networks (i.e. networks without normalization layers or shortcut connections) can be trained as fast as ResNets by applying certain transformations to their activation functions. However, this method (called Deep Kernel Shaping) isn’t fully compatible with ReLUs, and produces networks that overfit significantly more than ResNets on ImageNet. In this work, we rectify this situation by developing a new type of transformation that is fully compatible with a variant of ReLUs – Leaky ReLUs. We show in experiments that our method, which introduces negligible extra computational cost, achieves validation accuracies with deep vanilla networks that are competitive with ResNets (of the same width/depth), and significantly higher than those obtained with the Edge of Chaos (EOC) method. And unlike with EOC, the validation accuracies we obtain do not get worse with depth.

## Slide 43 — Back to language models + transformers..

![Slide 43 — Back to language models + transformers..](../images/10-signal-propagation-residual-connections/slide-43.jpg)

**Back to language models + transformers..**

**Skipless transformers are surprisingly hard – attention alone is ‘contractive’**

Rapidly collapses the token representations together (the correlation c goes to 1)

**Figure:** top right, a pasted paper heading: "Attention is not *all* you need: pure attention loses rank doubly exponentially with depth", Yihe Dong (Google, yihed@google.com), Jean-Baptiste Cordonnier (EPFL, jean-baptiste.cordonnier@epfl.ch), Andreas Loukas (EPFL, andreas.loukas@epfl.ch).

Six line charts in two rows, x layer index $l$, linear, 0 to 12; y $\lVert res(SAN_l(\mathbf{X})) \rVert_{1,\infty} \thinspace /\thinspace \lVert SAN_l(\mathbf{X}) \rVert_{1,\infty}$, linear, 0.0 to 1.0. Four series, with shaded bands: SAN (light green, dotted), SAN + MLP (green, dashed), SAN + skip (teal, dash-dotted), transformer (dark blue, solid). Columns are captioned "(a) Bert", "(b) Albert", "(c) XLNet". Values by eye, at layers 0, 3, 6 and 12 unless stated.

"BERT at initialization":

- SAN (light green): 0.6 at 0, about 0 from layer 1 or 2 (under the dashed line).
- SAN + MLP (green dashed): 0.6, then 0.02 at layer 1 and 0 afterwards.
- SAN + skip (teal): 0.60, 0.57, 0.53, 0.45.
- transformer (dark blue): 0.60, 0.57, 0.50, 0.35.

"Albert at initialization":

- SAN (light green): about 0.66 at 0, 0 from layer 1.
- SAN + MLP (green dashed): about 0.57 at 0, 0 from layer 1.
- SAN + skip (teal): 0.64, 0.55, 0.42, 0.26.
- transformer (dark blue): 0.63, 0.56, 0.42, 0.26.

"XLNet at initialization":

- SAN (light green): 1.0 at 0, 0 from layer 1.
- SAN + MLP (green dashed): 1.0 at 0, 0 from layer 1.
- SAN + skip (teal): 1.0, 0.99, 0.97, 0.93.
- transformer (dark blue): 0.99, 0.98, 0.84, 0.74.

"pretrained BERT":

- SAN (light green): 0.69, 0.14, about 0 by layer 5.
- SAN + MLP (green dashed): 0.69, 0.04, 0 from layer 4.
- SAN + skip (teal): 0.69, 0.50, 0.21, 0.08.
- transformer (dark blue): 0.69, 0.50, 0.38, 0.31.

"pretrained Albert":

- SAN (light green): 0.89, 0.30, about 0 by layer 6.
- SAN + MLP (green dashed): 0.89, 0.49 at layer 1, a peak of 0.88 at layer 2, 0.17 at 3, 0 from 5.
- SAN + skip (teal): 0.89, 0.34, 0.02, 0.
- transformer (dark blue): 0.89, 0.43, 0.41, 0.56.

"pretrained XLNet":

- SAN (light green): 0.72, 0.92 at layer 1, 0.42 at 3, 0.05 at 6, about 0.01 at 12.
- SAN + MLP (green dashed): 0.72, 0.83 at layer 1, 0.07 at 3, about 0 from 6.
- SAN + skip (teal): 0.72, 0.25 at 3, back up to 0.75 at 5 and 6, 0.50 at 10, 0.11 at 12.
- transformer (dark blue): 0.72, 0.99 at layer 1, 0.65 at 3, 0.22 at 6, 0.17 at 11, 0.51 at 12.

**SAN** - Network without MLP/skip

## Slide 44 — Walking through a simplified attention

**Walking through a simplified attention**

**Very simplified toy model of attention (at init)**

- For a layer l, we have that $X_l = A_l X_{l-1}$, with the attention matrix $A = \sigma\left(\frac{QK^\top}{\sqrt{d_k}} + B\right)$
- The token-token linear gram matrix is $\Sigma_l = \frac{1}{d} X_l X_l^\top$
- We can unroll this as $\Sigma_L = (A_L \ldots A_1) \Sigma_0 (A_L \ldots A_1)^\top$

**For this simple model – can we control the behavior of $\Sigma_l$? Yes, via the Cholesky Decomp.**

- Let $\Sigma_l = L_\ell L_\ell^\top$ be the Cholesky factors of the matrix $\Sigma$
- Initialize $A_\ell = L_\ell L_{\ell-1}^{-1}$
- Then the telescoping product above gives exactly the desired $\Sigma$

(The real method is more complicated.. Since $\mathrm{L}_ \ell \mathrm{L}_ {\ell-1}^{-1}$ is not a valid self-attention)

## Slide 45 — Initializing to force ‘reasonable’ attention maps in depth

![Slide 45 — Initializing to force ‘reasonable’ attention maps in depth](../images/10-signal-propagation-residual-connections/slide-45.jpg)

**Initializing to force ‘reasonable’ attention maps in depth**

**Solve for attention matrices A_l = L_l L_{l−1}^{-1} that realize a target kernel.**

In this case, pick a pattern that is exponentially decaying with token

**Figure:** a grid of 18 square heat maps of 100 by 100 (ticks 0 to 80 on both axes). Columns: Layer 1, Layer 5, Layer 10, Layer 20, Layer 50, Layer 100. Colour bar "Cosine similarity", 0.0 (dark purple) to 1.0 (yellow).

- Row "Standard vanilla": at Layer 1 a bright diagonal over a blue-green textured background; at Layer 5 mostly yellow, green toward two corners; at Layer 10 almost uniformly yellow; at Layers 20, 50 and 100 uniformly yellow.
- Row "Uniform SPA": a thin diagonal and scattered dots on dark purple at Layer 1; the background lightens slowly with depth, blue-purple at Layer 20, teal at 50 and light green at 100, with the diagonal and dots still visible.
- Row "Exponential SPA": a diagonal and scattered dots on dark purple at Layer 1; blocks around the dots and the diagonal widen through Layers 5, 10 and 20; at Layer 50 a broad bright diagonal band with block structure; at Layer 100 a wide yellow band fading to teal in the far corners.

## Slide 46 — Skipless transformers train…

![Slide 46 — Skipless transformers train…](../images/10-signal-propagation-residual-connections/slide-46.jpg)

**Skipless transformers train…**

**A 36-block transformer without skips goes from untrainable (loss ≈ 7.5) to 2.79 on WikiText-103 with these tricks**

**Figure:** a line chart. x "Training step", linear, 0K to 100K; y "WT103 Train loss", linear, about 1.6 to 7.3 (ticks 2 to 7). The legend lists seven entries: skip+LN (dark blue, solid), e-spa (red, dashed), u-spa (green, dash-dotted), value skipinit (purple, dashed), skipless (orange, dotted), skipless+LN (blue, dotted), skipless+LN+DKS (light green, dotted). Four curves can be seen; the three "skipless" entries show only, if at all, in the steep part above the top of the axis at the far left. Values by eye at 20K, 60K and 100K.

- skip+LN (dark blue): 3.05, 2.27, 1.75.
- e-spa (red): 3.8, 3.05, 2.8.
- u-spa (green): 4.0, 3.25, 3.0.
- value skipinit (purple): 4.2, 3.5, 3.28.

## Slide 47 — …about five times slower

![Slide 47 — …about five times slower](../images/10-signal-propagation-residual-connections/slide-47.jpg)

**…about five times slower**

**Skipless E-SPA needs ~5× the iterations to match Pre-LN's training loss**

Very far from useful, but surprising that this is possible at all!

**Figure:** two rows of charts.

"(a) Validation loss of vanilla transformers.": x "Training step", linear, 0K to 50K; y "C4 Eval loss", linear, 3 to about 7.2. Four series, values by eye at 10K, 30K and 50K:

- skip+LN (blue, solid): 3.75, 3.32, 3.2.
- e-spa (red, dashed): 4.55, 3.85, 3.68.
- u-spa (green, dash-dotted): 5.1, 4.3, 4.11.
- value skipinit (purple, dotted): 5.3, 4.3, 4.11.

"(b) Longer training.": x "Training step", linear, 0K to 400K; y "C4 Eval loss", linear, 3.0 to about 4.25. Five series, each stopping at its own length, plus a grey dashed reference line "default (50k)" at 3.21.

- 50k steps (blue, solid): ends at about 3.58.
- 100k steps (red, dashed): ends at about 3.42.
- 200k steps (green, solid): ends at about 3.25.
- 300k steps (purple, dashed): ends at about 3.17.
- 400k steps (teal, solid): about 3.47 at 100K, 3.28 at 200K, ends at about 3.12; it crosses the default line at about 250K.

Bottom: "Exponential SPA" (left) and "Standard" (right). x Shortcut weight $\alpha$, ticks 0.995, 0.99, 0.98, 0.97, 0.9, 0.7, 0, spaced unevenly (the spacing matches a logarithmic scale in $1 - \alpha$); y "WT103 Train loss", linear, 1.5 to 4.5. Two series with markers, LN=False (green, triangles) and LN=True (purple, circles), and a dashed reference "default (100k)" at about 1.76. Values by eye.

| $\alpha$ | Exp. SPA, LN=False | Exp. SPA, LN=True | Standard, LN=False | Standard, LN=True |
| --- | --- | --- | --- | --- |
| 0.995 | 1.99 | 1.91 | 1.94 | 1.82 |
| 0.99 | 1.70 | 1.73 | 1.91 | 1.76 |
| 0.98 | 1.75 | 1.73 | 1.97 | 1.79 |
| 0.97 | 1.81 | 1.84 | 1.97 | 1.85 |
| 0.9 | 2.18 | 2.22 | 2.58 | 2.20 |
| 0.7 | 2.56 | 2.59 | 4.21 | no point |
| 0 | 2.90 | 2.83 | no point | no point |

## Slide 48 — Summary

**Summary**

**Signal propagation theory (kind of ) works** – training *deep skipless* models

**The prescription is basically ‘track the Jacobian’** – Keep things close to the identity

This is both hard and tractable

**Hard** – this is the ‘end to end’ jacobian. We have to reason about multiple layers

**Tractable** – only care about the init + local behaviors

## Slide 49 — Can we improve upon the residual?

**Can we improve upon the residual?**

**Current logic:** the closer to ‘identity’ you are, the better

**Figure:** the block diagrams "(a) original" and "(b) proposed" and the ResNet-1001 chart of slide 10. In (a) the branch is weight, BN, ReLU, weight, BN, then addition and ReLU; in (b) it is BN, ReLU, weight, BN, ReLU, weight, then addition. The chart has x "Iterations" (times $10^4$), left y "Training Loss" (logarithmic, 0.002 to 2) and right y "Test Error (%)" (linear, 0 to 20), with legend "ResNet−1001, original (error: 7.61%)" (olive) and "ResNet−1001, proposed (error: 4.92%)" (blue); solid lines follow test error, dash-dotted lines training loss.

But is this *strictly* true? What about some emerging / modern residual ideas in LLMs?

## Slide 50 — Core idea: have ‘more’ residual streams

![Slide 50 — Core idea: have ‘more’ residual streams](../images/10-signal-propagation-residual-connections/slide-50.jpg)

**Core idea: have ‘more’ residual streams**

**Figure:** top right, a pasted paper heading: "Published as a conference paper at ICLR 2025", "HYPER-CONNECTIONS", Defa Zhu, Hongzhi Huang, Zihao Huang, Yutao Zeng, Yunyao Mao, Banggu Wu, Qiyang Min, Xun Zhou, Seed-Foundation-Model Team, ByteDance, {zhudefa,huanghongzhi.51,huangzihao.notabot,yutao.zeng, maoyunyao.myy,wubanggu,minqiyang,zhouxun}@bytedance.com.

A diagram with a legend: green, blue and yellow squares ": scalar, weights of hyper-connections"; blue and yellow bars ": hidden vectors"; a "layer" box ": attention or FFN". Four panels:

- "(a) Residual connections": $h$ feeds "layer" and also goes straight to a "+" node, where the layer output is added.
- "(b) Hyper-connections": two hidden vectors $\mathrm{h}_ 1$ and $\mathrm{h}_ 2$. The layer input is the sum of $\mathrm{h}_ 1$ weighted by $\alpha_{1,0}$ and $\mathrm{h}_ 2$ weighted by $\alpha_{2,0}$. The first output is a "+" of $\mathrm{h}_ 1$ through $\alpha_{1,1}$, $\mathrm{h}_ 2$ through $\alpha_{2,1}$ and the layer output through $\beta_1$. The second is a "+" of $\mathrm{h}_ 1$ through $\alpha_{1,2}$, $\mathrm{h}_ 2$ through $\alpha_{2,2}$ and the layer output through $\beta_2$.
- "(c) Depth-connections": only $\alpha_{1,1}$ ($\mathrm{h}_ 1$ to the first output) and $\alpha_{2,2}$ ($\mathrm{h}_ 2$ to the second), with $\beta_1$ and $\beta_2$ adding the layer output; no weighted paths into the layer are drawn.
- "(d) Width-connections": the $\alpha$ weights of (b), including the layer input $\alpha_{1,0}$ and $\alpha_{2,0}$, and no $\beta$ paths; the layer box has no line to either output.

**Hyper-connections:**

- Have multiple ‘residual streams’
- Streams have multiplicative weights on how information mixes in and out
- Weights can be learned, data independent scalars or data dependent gates
- From Kaiming’s paper – gating is risky! Have to be careful with gate weights.

## Slide 51 — Training tricks..

**Training tricks..**

**Initialization**

Pick the residual mixing A = I at initialization (unit jacobian)

Pick one residual stream for input mixing.

Pick output mixing B=1 at init (equal write into all residuals)

**This reduces to a initialization at the pre-norm residual network.**

**Learning**

Constrain the ‘learned matrix’ to be close to the init

$$\overline{\mathbf{H}} = \mathtt{norm}(\mathbf{H})$$

$$\mathcal{B}(\mathbf{H}) = s_\beta \circ \mathtt{tanh}(\overline{\mathbf{H}} \mathbf{W}_ \beta)^{\mathsf{T}} + \mathbf{B} \in \mathbb{R}^{1 \times n}$$

$$\mathcal{A}_ m(\mathbf{H}) = s_\alpha \circ \mathtt{tanh}(\overline{\mathbf{H}} \mathbf{W}_ m) + \mathbf{A}_ m \in \mathbb{R}^{n \times 1}$$

$$\mathcal{A}_ r(\mathbf{H}) = s_\alpha \circ \mathtt{tanh}(\overline{\mathbf{H}} \mathbf{W}_ r) + \mathbf{A}_ r \in \mathbb{R}^{n \times n}$$

**Figure:** top right, panel "(b) Hyper-connections" of slide 50's diagram.

## Slide 52 — Hyper connections in action

![Slide 52 — Hyper connections in action](../images/10-signal-propagation-residual-connections/slide-52.jpg)

**Hyper connections in action**

**Figure:** six line charts, all with x "Tokens (Billions)" and linear axes. Values are by eye except the printed annotations.

Top row, two series each: OLMoE-1B-7B (red) and OLMoE-1B-7B-DHCx4 (blue), solid.

"Training Loss", x 100 to 500, y "Loss" 2.275 to 2.400:

- OLMoE-1B-7B (red): about 2.415 at 100, 2.355 at 200, 2.33 at 300, 2.316 at 400, 2.306 at 500.
- OLMoE-1B-7B-DHCx4 (blue): about 2.38 at 100, 2.327 at 200, 2.303 at 300, 2.29 at 400, 2.279 at 500.

A green double arrow from the blue curve (about 285) to the end of the red one is labelled "x1.8"; a grey vertical double arrow between the ends is labelled "0.027".

"C4 en val. loss", x to 500, y "Loss" 2.65 to 2.85:

- OLMoE-1B-7B (red): about 2.87 at 50, 2.78 at 100, 2.72 at 200, 2.70 at 300, 2.685 at 400, 2.673 at 500.
- OLMoE-1B-7B-DHCx4 (blue): about 2.83 at 50, 2.75 at 100, 2.695 at 200, 2.669 at 300, 2.655 at 400, 2.646 at 500.

Annotations "x1.8" (green) and "0.028" (grey).

"HellaSwag Acc.", y "Accuracy (%)" 57.5 to 70.0:

- OLMoE-1B-7B (red): about 57.5 at 50, 63.5 at 100, 66.5 at 200, 68.2 at 300, 69 at 400, 69.5 at 500.
- OLMoE-1B-7B-DHCx4 (blue): about 60.3 at 50, 65 at 100, 68.3 at 200, 69.5 at 300, 70.3 at 400, 70.2 at 500 (noisy, peak about 70.9).

"ARC Challenge Acc.", y "Accuracy (%)" 32.5 to 47.5. Each model has a dark line with a faint noisy line of its colour behind it:

- OLMoE-1B-7B (red): dark line about 33 at 50, 34 at 100, 35.6 at 200, 38.5 at 300, 40 at 400, 39.8 at 500.
- OLMoE-1B-7B-DHCx4 (blue): dark line about 35 at 50, 36.5 at 100, 39.7 at 200, 41.8 at 300, 43 at 400, 45 at 500.

Bottom row, two charts titled "Training Loss vs Tokens", x 100 to 500, y "Training Loss" 2.40 to 2.60, five series each.

Left:

- OLMo-1B-baseline (red): about 2.59 at 100, 2.49 at 200, 2.448 at 300, 2.423 at 400, 2.405 at 500, with sharp spikes to about 2.55 near 245 and 2.48 near 338.
- OLMo-1B-DHCx1 (blue): about 2.60 at 100, 2.50 at 200, 2.46 at 300, 2.433 at 400, 2.415 at 500.
- OLMo-1B-DHCx2 (green): about 2.58, 2.485, 2.44, 2.415, 2.396 at the same points.
- OLMo-1B-DHCx4 (purple): about 2.56, 2.465, 2.424, 2.400, 2.382.
- OLMo-1B-DHCx8 (orange): about 2.57, 2.47, 2.426, 2.401, 2.383.

Right:

- OLMo-1B-baseline (red): as in the left chart.
- OLMo-1B-DHCx1 W/O tanh (blue): about 2.60 at 100, 2.504 at 200, 2.46 at 300, 2.433 at 400, 2.414 at 500.
- OLMo-1B-DHCx2 W/O tanh (green): about 2.58, 2.48, 2.435, 2.408, 2.390.
- OLMo-1B-DHCx4 W/O tanh (purple): about 2.565, 2.47, 2.423, 2.399, 2.383.
- OLMo-1B-DHCx8 W/O tanh (orange): about 2.57, 2.465, 2.421, 2.396, 2.381.

**Faster training of a mixture of experts model (olmoe).**

**Gains with more residual streams**

## Slide 53 — But, hyperconnections can be unstable

![Slide 53 — But, hyperconnections can be unstable](../images/10-signal-propagation-residual-connections/slide-53.jpg)

**But, hyperconnections can be unstable**

**Figure:** top right, a pasted paper heading with the deepseek logo: "*m*HC: Manifold-Constrained Hyper-Connections", Zhenda Xie∗†, Yixuan Wei∗, Huanqi Cao∗, Chenggang Zhao, Chengqi Deng, Jiashi Li, Damai Dai, Huazuo Gao, Jiang Chang, Kuai Yu, Liang Zhao, Shangyan Zhou, Zhean Xu, Zhengyan Zhang, Wangding Zeng, Shengding Hu, Yuqing Wang, Jingyang Yuan, Lean Wang, Wenfeng Liang, DeepSeek-AI.

A pasted passage:

> However, as the training scale increases, HC introduces potential risks of instability. The primary concern is that the unconstrained nature of HC compromises the identity mapping property when the architecture extends across multiple layers. In architectures comprising multiple parallel streams, an ideal identity mapping serves as a conservation mechanism. It ensures that the average signal intensity across streams remains invariant during both forward and backward propagation. Recursively extending HC to multiple layers via Eq. (3) yields:

$$\mathbf{x}_ L = \left( \prod_{i=1}^{L-l} \mathcal{H}^{\text{res}}_ {L-i} \right) \mathbf{x}_ l + \sum_{i=l}^{L-1} \left( \prod_{j=1}^{L-1-i} \mathcal{H}^{\text{res}}_ {L-j} \right) \mathcal{H}^{\text{post}\thinspace \top}_ i \mathcal{F}(\mathcal{H}^{\text{pre}}_ i \mathbf{x}_ i, \mathcal{W}_ i), \tag{4}$$

Two line charts, x Layer Index $l$, linear, 0 to 60; y "Amax Gain Magnitude", logarithmic. Two series each: Forward Signal Gain (grey) and Backward Gradient Gain (blue). Values by eye.

"(a) Single-Layer Mapping", y ticks $10^0$, $10^1$; legend $\mathcal{H}^{\text{res}}_ l$:

- Forward (grey): about 19 at layer 1, jagged between about 0.65 and 1.7 from 2 to 50, rising to 2.7 at 58 and 23 at 60.
- Backward (blue): about 7 at layer 1, jagged between about 0.7 and 1.8 from 2 to 50, rising to 2.7 at 58 and 12 at 60.

"(b) Composite Mapping", y ticks $10^1$ to $10^5$:

- Forward (grey): about 19 at layer 1, 29 at 4, 20 at 10, 10 at 20, 6.5 at 30, 5 at 42, 9 at 55, about 500 at 60.
- Backward (blue): about 260 at layer 1, 25 at 3, 40 at 10, 95 at 20, 400 at 30, 1300 at 40, a plateau of about 2500 to 2800 from 44 to 52, then falling to about 12 at 60.

The composite legend entries are products of $\mathcal{H}^{\text{res}}$ terms. Their small subscripts and limits are not fully rendered in the pasted image (gaps stand where operators would be): they read as $\prod_{i-1}^{l} \mathcal{H}^{\text{res}}_ {l+1 \thinspace i}$ (forward) and $\prod_{i-1}^{61 \thinspace l} \mathcal{H}^{\text{res}}_ {61 \thinspace i}$ (backward).

**Even with all this, training hyperconnections can result in ‘uneven’ gradient magnitudes**

## Slide 54 — Hyperconnections with signal propagation

**Hyperconnections with signal propagation**

**How can we maintain signal propagation?**

- Want to preserve the norm and relationships of vectors (Orthogonal)?
  No, though there is a paper about this

**Figure:** a pasted paper heading beside that line: "oHC: Orthogonal Hyper-Connections on $SO(4)$ via Quaternions", Haoqiang Guo1,2, Xuyi Chen2, Bo Ke2, Yishu Lei2, Ziyang Xu2, Shikun Feng2, Ximen2, Wenhan Luo†1; 1The Hong Kong University of Science and Technology, 2Baidu Inc.

- Use a doubly stochastic matrix: at least one eigenvalue is equal to 1, rest <= 1.

$$X = \frac{1}{12} \begin{pmatrix} 7 & 0 & 5 \cr 2 & 6 & 4 \cr 3 & 6 & 3 \end{pmatrix}$$

Prevents blow-up, though some directions may vanish over layers.

## Slide 55 — Manifold hyperconnections propagate signal

![Slide 55 — Manifold hyperconnections propagate signal](../images/10-signal-propagation-residual-connections/slide-55.jpg)

**Manifold hyperconnections propagate signal**

**Figure:** a pasted paper figure with two line charts, x Layer Index $l$, linear, 0 to 60; y "Amax Gain Magnitude", linear, 0.0 to 2.0. Two series each: Forward Signal Gain (grey) and Backward Gradient Gain (blue). Values by eye.

"(a) Single-Layer Mapping", legend $\mathcal{P}_ {\mathcal{M}^{\text{res}}}(\mathcal{H}^{\text{res}}_ l)$:

- Forward (grey): flat at 1.0.
- Backward (blue): about 1.01 to 1.06 at all layers, 1.0 at 60.

"(b) Composite Mapping":

- Forward (grey): flat at 1.0.
- Backward (blue): about 1.1 at layer 1, 1.53 at 10, a maximum of about 1.65 at 20 to 25, 1.55 at 30, 1.38 at 40, 1.23 at 50, 1.0 at 60.

As on slide 53, the small composite legends are not fully rendered: they read as $\prod_{i=1}^{l} \mathcal{P}_ {\mathcal{M}^{\text{res}}}(\mathcal{H}^{\text{res}}_ {l+1 \thinspace i})$ (forward) and $\prod_{i-1}^{61 \thinspace l} \mathcal{P}_ {\mathcal{M}^{\text{res}}}(\mathcal{H}^{\text{res}}_ {61 \thinspace i})$ (backward), with gaps where operators would be.

Pasted caption:

> Figure 7 | **Propagation Stability of Manifold-Constrained Hyper-Connections (*m*HC).** This figure illustrates the propagation dynamics of (a) the single-layer mapping $\mathcal{P}_ {\mathcal{M}^{\text{res}}}(\mathcal{H}^{\text{res}}_ l)$ and (b) the composite mapping $\prod_{i=1}^{L-l} \mathcal{P}_ {\mathcal{M}^{\text{res}}}(\mathcal{H}^{\text{res}}_ {L-i})$ within the 27B model. The results demonstrate that *m*HC significantly enhances propagation stability compared to HC.

**The same propagation diagrams now look quite well behaved with the doubly stochastic matrix constraint (the ‘birkhoff polytope’)**

## Slide 56 — Overall impact of this change

![Slide 56 — Overall impact of this change](../images/10-signal-propagation-residual-connections/slide-56.jpg)

**Overall impact of this change**

**Figure:** four line charts with circle markers, two series each: Baseline (grey) and *m*HC (blue). Values by eye.

"(a) Compute Scaling Curve": x "FLOPs", logarithmic, ticks $10^{21}$, $10^{22}$, three points per series at about $1.6 \times 10^{20}$, $1.2 \times 10^{21}$ and $8 \times 10^{21}$.

- "Absolute Loss Gap", linear, -0.04 to 0.02. Baseline (grey): 0.00 at all three. *m*HC (blue): about -0.029, -0.023, -0.021.
- "Relative Loss Ratio", linear, 98.0% to 101.0%. Baseline (grey): 100.0%. *m*HC (blue): about 98.5%, 98.7%, 98.7%.

"(b) Token Scaling Curve": x "FLOPs" $\times 10^{21}$, linear (ticks 2, 4), five points per series at about 0.9, 1.7, 2.6, 3.5 and 4.3.

- "Absolute Loss Gap", linear, -0.03 to about 0.015. Baseline (grey): 0.00. *m*HC (blue): about -0.024, -0.021, -0.019, -0.017, -0.015.
- "Relative Loss Ratio", linear, 98.0% to 101.0%. Baseline (grey): 100.0%. *m*HC (blue): about 98.7%, 98.9%, 99.0%, 99.05%, 99.1%.

A pasted passage (links as underlined blue text in the image):

> **2.2. Manifold-Constrained Hyper-Connections**
>
> As shown in Figure 2, DeepSeek-V4 series incorporate Manifold-Constrained Hyper-Connections (*m*HC) (Xie et al., 2026) to strengthen the conventional residual connections between adjacent Transformer blocks. Compared with naive Hyper-Connections (HC) (Zhu et al., 2025), the core idea of *m*HC is to constrain the residual mapping onto a specific manifold, and thus enhance the stability of signal propagation across layers while preserving model expressivity. This subsection briefly introduces the standard HC and describes how we design *m*HC for stable training.

Great scaling in the mHC paper, and used in Deepseek v4!

## Slide 57 — Last quick trick: attention residuals

![Slide 57 — Last quick trick: attention residuals](../images/10-signal-propagation-residual-connections/slide-57.jpg)

**Last quick trick: attention residuals**

Allow for weighted averages from the distant past

**Figure:** top right, a pasted paper heading: "ATTENTION RESIDUALS", "TECHNICAL REPORT OF ATTENTION RESIDUALS", Kimi Team, https://github.com/MoonshotAI/Attention-Residuals.

A diagram with three panels, each from an "Embedding" box at the bottom to "Output" at the top:

- "(a) Standard Residuals": Attention, MoE, Attention, MoE in a dashed box, each with a shortcut adding its input to its output at a "+" node.
- "(b) Full Attention Residuals": the same four modules with no "+" nodes; before each module, and before the output, a node $\alpha$ with a learned vector $w$ combines the outputs of the embedding and of all earlier modules.
- "(c) Block Attention Residuals": inside the current block, modules are joined by ordinary "+" shortcuts, and each module input has an $\alpha$ node with its own $w$ that attends over the embedding and the outputs of earlier blocks ("Block $n$-1", "Block $n$-2"); a final $\alpha$ sits before the output.

An inset, "*AttnRes Op* ($\alpha$)", shows Q (the vector $w$) multiplied with the stacked keys K, and the result multiplied with the stacked values V.

Pasted equations ($\alpha$ terms in red):

$$\boldsymbol{h}_ l = \alpha_{0 \to l} \cdot \boldsymbol{h}_ 1 + \sum_{i=1}^{l-1} \alpha_{i \to l} \cdot f_i(\boldsymbol{h}_ i)$$

$$\alpha_{i \to l} = \frac{\phi\left(\boldsymbol{q}_ l, \boldsymbol{k}_ i\right)}{\sum_{j=0}^{l-1} \phi\left(\boldsymbol{q}_ l, \boldsymbol{k}_ j\right)}$$

$$\boldsymbol{q}_ l = \boldsymbol{w}_ l, \qquad \boldsymbol{k}_ i = \boldsymbol{v}_ i = \begin{cases} \boldsymbol{h}_ 1 & i = 0 \cr f_i(\boldsymbol{h}_ i) & 1 \leq i \leq l-1 \end{cases}$$

Query is a learned vector per layer. Key and values are the ‘residual output’

## Slide 58 — Details with attention residuals

![Slide 58 — Details with attention residuals](../images/10-signal-propagation-residual-connections/slide-58.jpg)

**Details with attention residuals**

**No longer identity init**

Suggested initialization is *uniform* over previous layers. Very much not identity

**Could enable ‘dead layers’**

Softmax could concentrate on a few layers, or skip layers

**In practice, seems to works well**

**Figure:** three line charts under the running head "Attention Residuals / TECHNICAL REPORT", each with two solid series, Baseline (blue) and Block AttnRes (red), and linear axes. Values by eye.

"(a) Validation Loss", x "Step" about 10k to 120k, y 1.15 to 1.5:

- Baseline (blue): about 1.48 at 10k, 1.43 at 20k, 1.37 at 40k, 1.35 at 60k, 1.34 at 80k, 1.29 at 100k, 1.175 at the end.
- Block AttnRes (red): about 1.47, 1.415, 1.36, 1.338, 1.322, 1.27, 1.155 at the same points.

"(b) Output Magnitude", x "Transformer Block Index" 0 to 26, y 0 to 15:

- Baseline (blue): about 0 at block 0, 0.8 at 10, 3 at 20, 5.5 at 22, 12 at 26.
- Block AttnRes (red): zigzags between about 0.2 and 1.9 over all blocks.

"(c) Gradient Magnitude ($\times 10^{-5}$)", same x, y 0 to 3:

- Baseline (blue): about 2.45 at 0, 0.95 at 4, 0.37 at 10, 0.1 at 20, 0.08 at 26.
- Block AttnRes (red): about 0.7 at 0, then zigzags between about 0.1 and 0.4.

**Table** (pasted): "Table 4: Ablation on key components of AttnRes (16-layer model)."

| Variant | | Loss |
| --- | --- | --- |
| Baseline (PreNorm) | | 1.766 |
| DenseFormer [36] | | 1.767 |
| mHC [59] | | 1.747 |
| AttnRes | Full | 1.737 |
| AttnRes | *w/ input-dependent query* | 1.731 |
| AttnRes | *w/ input-independent mixing* | 1.749 |
| AttnRes | *w/* sigmoid | 1.741 |
| AttnRes | *w/o* RMSNorm | 1.743 |
| AttnRes | SWA ($W = 1 + 8$) | 1.764 |
| AttnRes | Block ($S = 4$) | 1.746 |
| AttnRes | *w/ multihead* ($H = 16$) | 1.752 |
| AttnRes | *w/o* RMSNorm | 1.750 |

In the image the first four variants under "Full" are indented beneath it, and the last two are indented beneath "Block ($S = 4$)".

**Chart** (pasted): "Figure 6: Effect of block size on validation loss (16-layer model)." x "Block size ($S$)", categories 32, 16, 8, 4, 2 (halving at even spacing); y "Validation loss", linear, 1.735 to 1.770. One series with printed point labels, plus two dashed reference lines.

- Block AttnRes (red, solid with circles): 1.757 at 32, 1.753 at 16, 1.748 at 8, 1.746 at 4, 1.746 at 2.

Reference lines: "Baseline (1.766)" (grey dashed) and "Full AttnRes i.e. S=1 (1.737)" (red dashed).

## Slide 59 — Recap

**Recap**

**Deep learning is about training deep networks**

But as we’ve seen, this can be surprisingly subtle.

**Residual networks are important for you to understand**

Empirically, one of the core innovations enabling ‘easy’ training

Theory wise, one of the few things we understand well

**Some tools, like variance tracking, end-to-end Jacobians**

Simplicity of depth-wise layers lead to simple tools for understanding

**But not fully predictive!** (AttnRes, mHC, etc)
