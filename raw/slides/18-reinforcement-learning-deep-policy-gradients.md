---
title: "Lecture 12 — Reinforcement Learning: Deep Policy Gradients (slide deck)"
lecture: 12
catalog_position: 18
slides: 86
source_pdf: https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf
numbering: "slide N = PDF page N (1-86); no page prints a number"
figure_audit: "Transcribed by Claude Sonnet 5.6 from 1400px page renders and zoomed crops. Claude Opus 5.6 compared all 86 pages with the renders on contact sheets, and slides 7, 56 and 69 with zoomed crops. A Claude Sonnet 5.6 audit compared slides 6, 7, 8, 9, 37, 44, 56, 61, 64, 69, 78, 82 and 83 with 600 dpi crops: slide 56 (one grey curve given another's value, and a dip counted as an extra curve) was corrected, slides 6 and 7 got minor additions, and the others were clean. Values not printed on a chart are read by eye and approximate."
provenance: "Claude Opus 5.6 downloaded and rendered the deck, started two Claude Sonnet 5.6 agents, which transcribed the slides, checked their work and wrote this header and the link table."
images: "29 slides are rendered and shown under their headings (3, 5-9, 15, 21, 34-40, 44, 56, 61, 63, 64, 68, 69, 76, 78-80 and 82-84). Not rendered: title, section and text-only slides; slides whose equations, table or pasted excerpts are transcribed (12-14, 19, 20, 22-25, 29-33, 41, 45-50, 52-55, 60, 65, 67, 75); slide 4, which slide 5 repeats with highlights; slide 10, a collage of figures from slides 7, 9, 21, 36 and 61; slides 18 and 81, a cartoon and an illustration; slide 59, whose chart is on slide 8; and slide 70, whose two charts are on slide 8 and on Lecture 1, slide 35."
---

# Lecture 12 — Reinforcement Learning: Deep Policy Gradients: slide-by-slide

Text and figures of the Stanford CS312 "Deep Learning Alchemy" (Fall 2026) Lecture 12 deck, "Reinforcement Learning (Deep Policy Gradients)", dated 12/01 and presented by Suhas Kotha, transcribed from page images of the deck. Cite these as "slide N", which is PDF page N. Diagrams, photographs, screenshots and plots are described in prose since the KB is read as text. Printed typos are kept as printed. Values read by eye from charts are approximate (≈ or "about"); printed numbers are exact.

Companion pages: [wiki page for this lecture](../../wiki/18-reinforcement-learning-deep-policy-gradients.md) · [transcript](../transcripts/18-reinforcement-learning-deep-policy-gradients.md)

## Contents

| Slides | Section |
| ------ | ------- |
| 1–10 | Title; announcements; how reinforcement learning differs from pre-training; outline |
| 11–26 | Basics: supervised learning, contextual bandits, reinforcement learning, the policy gradient and its problems |
| 27–42 | Variance reduction: baselines, RLOO, value functions, bootstrapping, GAE, discounting, reward shaping |
| 43–57 | Off-policy RL: importance sampling, clipping, PPO, score centering |
| 58–71 | Exploration: curiosity, the noisy TV, intrinsic motivation, diversity, pre-training as exploration |
| 72–85 | Reward hacking: learnt rewards, four ways a reward goes wrong, scaling laws, mitigations |
| 86 | Summary of lecture |

## Links printed in the deck

The citations on the slides are links.

| Slide | Citation as printed | Link |
| --- | --- | --- |
| 6, 78 | Ilyas et al, 2018 | <https://arxiv.org/abs/1811.02553> |
| 6 | Haarnoja et al, 2018 | <https://arxiv.org/abs/1801.01290> |
| 7 | Yao et al, 2025 | <https://fengyao.notion.site/off-policy-rl> |
| 7 | Thinky 2025 | <https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/> |
| 8 | Cui et al, 2025 | <https://arxiv.org/abs/2505.22617> |
| 9 | Pan et al, 2022 | <https://arxiv.org/abs/2201.03544> |
| 9, 82 | Gao et al, 2022 | <https://arxiv.org/abs/2210.10760> |
| 37 | Cobbe et al, 2020 | <https://arxiv.org/abs/2009.04416> |
| 48 | Minimax 2025 | <https://arxiv.org/abs/2506.13585> |
| 49 | Schulman et al, 2017 | <https://arxiv.org/abs/1707.06347> |
| 49 | Schulman et al, 2015 | <https://arxiv.org/abs/1502.05477> |
| 50 | Yu et al 2025 | <https://arxiv.org/abs/2503.14476> |
| 50 | Mistral 2025 | <https://arxiv.org/abs/2506.10910> |
| 50 | MAI, 2026 | <https://microsoft.ai/pdf/mai-thinking-1.pdf> |
| 50 | Zheng et al, 2025 | <https://arxiv.org/abs/2507.18071> |
| 53 | Arnal et al, 2025 | <https://arxiv.org/abs/2506.20520> |
| 53 | Marek and Ryabinin, 2026 | <https://arxiv.org/abs/2609.20807> |
| 61 | Schmidhuber 1991 | <https://ieeexplore.ieee.org/xpl/ebooks/bookPdfWithBanner.jsp?fileName=6294131.pdf&bkn=6267308&pdfType=chapter> |
| 61 | Burda 2018 | <https://arxiv.org/abs/1808.04355> |
| 62 | Schmidhuber 1991 | <https://mediatum.ub.tum.de/doc/814958/document.pdf> |
| 63 | Pathak et al, 2017 | <https://arxiv.org/abs/1705.05363> |
| 79 | Singhal et al, 2024 | <https://arxiv.org/abs/2310.03716> |
| 84 | Goodfellow et al, 2016 | <https://arxiv.org/abs/1406.2661> |

**Notes.** Slide 7's Thinky link is printed with a tracking suffix, dropped here. Slides 61 and 62 link different documents for "Schmidhuber 1991". Slide 84 prints 2016 for a paper whose link is an arXiv number from 2014.

## Slide 1 — Reinforcement Learning (Deep Policy Gradients)

Title page:

Reinforcement Learning
(Deep Policy Gradients)
12/01

## Slide 2 — Announcements

**Announcements**

Exotic unit: Reinforcement learning

Please fill out course evaluations (new class and all)

Thursday is last class (RL quiz). No finals

## Slide 3 — Pre-training so far

![Slide 3 — Pre-training so far](../images/18-reinforcement-learning-deep-policy-gradients/slide-3.png)

**Pre-training so far**

Supervised learning, studied the black box of how models update themselves on data

**Figure:** a diagram of three purple boxes in a row. "Environment" (caption *e.g. internet*) has a white arrow labelled *produces* to "Data" (caption *e.g. documents*), which has a white arrow labelled *updates* to "Model" (caption *e.g. transformer*). A dashed white rectangle encloses the "Data" and "Model" boxes and the arrow between them; "Environment" is outside it.

## Slide 4 — Reinforcement learning (collecting data by sampling)

**Reinforcement learning**

We now collect data by sampling actions from our model

Even though we optimize with gradient descent, completely different properties

**Figure:** a diagram of three purple boxes in a row. "Environment" (*e.g. simulator*) has a white arrow labelled *produces* to "State, Reward" (*e.g. position*), which has a white arrow labelled *updates* to "Policy" (*e.g. transformer*). A long white arrow labelled *acts on* runs from above "Policy" back over the top to "Environment", closing the loop.

## Slide 5 — Reinforcement learning (two main differences)

![Slide 5 — Reinforcement learning (two main differences)](../images/18-reinforcement-learning-deep-policy-gradients/slide-5.png)

**Reinforcement learning**

Two main differences: sampling from model and receiving reward instead of loss

**Figure:** the same loop diagram as slide 4, with two parts now highlighted in light green: the *acts on* arrow (and its label) from "Policy" back to "Environment", and the "State, Reward" box. "Environment" and "Policy" stay purple.

## Slide 6 — Reinforcement learning differences (gradient variance)

![Slide 6 — Reinforcement learning differences (gradient variance)](../images/18-reinforcement-learning-deep-policy-gradients/slide-6.jpg)

**Reinforcement learning differences**

1. Gradients are much higher variance from sampling and rewards

[Ilyas et al, 2018](https://arxiv.org/abs/1811.02553)

[Haarnoja et al, 2018](https://arxiv.org/abs/1801.01290) (arbitrary)

**Left figure:** a screenshot of a paper's Figure 1, four line charts in a row titled "# Iteration: 0", "# Iteration: 150", "# Iteration: 300" and "# Iteration: 450". In each, the x-axis is "# State-Action Pairs" on a logarithmic scale from $10^2$ to $10^6$ and the y-axis is "Avg. pairwise cos sim", linear from $-0.5$ to $1.0$. A dashed vertical line sits at about 2K. The legend has two algorithms, TRPO (pink) and PPO (blue), each drawn as several lines (repeated trials) with shaded bands. Approximate values:

- Iteration 0, TRPO (pink): the darkest line is about 0.37 at $10^2$, 0.33 at $10^3$, 0.49 at $10^4$, 0.83 at $10^5$ and 0.98 at $10^6$; a fainter pink line starts near 0.04, is about 0.1 at $10^3$ and 0.36 at $10^4$, and joins the others by $10^6$.
- Iteration 0, PPO (blue): one line is about 0.42 at $10^2$ and $10^3$, 0.53 at $10^4$, 0.86 at $10^5$ and 0.98 at $10^6$; another starts near 0.0, is about 0.23 at $10^4$ and 0.75 at $10^5$.
- Iteration 150, TRPO: about 0.05 at $10^2$, near 0.01 at $10^3$, 0.06 at $10^4$, 0.34 at $10^5$, 0.85 at $10^6$.
- Iteration 150, PPO: about 0.05 at $10^2$, near 0.01 at $10^3$, 0.03 at $10^4$, 0.17 at $10^5$, 0.66 at $10^6$.
- Iteration 300, TRPO: near 0.0 to 0.03 up to $10^3$, about 0.05 at $10^4$, 0.25 to 0.29 at $10^5$, 0.78 at $10^6$.
- Iteration 300, PPO: near 0.0 to 0.03 up to $10^3$, about 0.01 at $10^4$, 0.11 at $10^5$, 0.59 to 0.66 at $10^6$; a very faint line reaches only about 0.47.
- Iteration 450, TRPO: near 0.0 up to $10^3$, about 0.03 at $10^4$, 0.18 at $10^5$, 0.70 at $10^6$.
- Iteration 450, PPO: near 0.0 up to $10^4$, about 0.13 at $10^5$, 0.72 at $10^6$; a fainter line reaches only about 0.47 at $10^6$.

The paper's caption under it reads:

> Figure 1: Empirical variance of the estimated gradient (c.f. (1)) as a function of the number of state-action pairs used in estimation in the MuJoCo Humanoid task. We measure the average pairwise cosine similarity between ten repeated gradient measurements taken from the same policy, with the 95% confidence intervals (shaded). For each algorithm, we perform multiple trials with the same hyperparameter configurations but different random seeds, shown as repeated lines in the figure. The vertical line (at $x = 2\text{K}$) indicates the sample regime used for gradient estimation in standard implementations of policy gradient methods. In general, it seems that obtaining tightly concentrated gradient estimates would require significantly more samples than are used in practice, particularly after the first few timesteps. For other tasks – such as Walker2d-v2 and Hopper-v2 – the plots (seen in Appendix Figure 9) have similar trends, except that gradient variance is slightly lower. Confidence intervals calculated with 500 sample bootstrapping.

**Right figure:** a screenshot of a paper's Figure 1, six training-curve charts in two rows of three. In each the x-axis is "million steps" and the y-axis "average return", both linear; each has five series with shaded bands, named in the legend of panel (f): SAC (orange), DDPG (green), PPO (brown), SQL (pink), TD3 (concurrent) (purple). The values below are approximate final values.

- (a) Hopper-v1, x from 0.0 to 1.0, y from 0 to 4000: SAC about 3300, PPO about 2900 (noisy), TD3 about 2800, SQL about 2700, DDPG about 1700.
- (b) Walker2d-v1, x 0.0 to 1.0, y 0 to 6000: TD3 about 4700, PPO about 3900, SAC about 3800, SQL about 2700, DDPG about 1100.
- (c) HalfCheetah-v1, x 0.0 to 3.0, y 0 to about 15000: SAC about 15000, TD3 about 9800, SQL about 8800, DDPG about 6800, PPO about 2700.
- (d) Ant-v1, x 0.0 to 3.0, y 0 to 6000: SAC about 6000, TD3 about 4600, SQL about 4300, PPO about 2700, DDPG about 500.
- (e) Humanoid-v1, x 0 to 10, y 0 to 8000: PPO about 6500, SAC about 6000, SQL about 5500, DDPG about 600, TD3 flat near 100 and ending at 4 million steps.
- (f) Humanoid (rllab), x 0 to 10, y 0 to 6000: SAC about 5500, PPO about 2200, SQL about 1700, TD3 about 250 (ending near 8.7 million steps), DDPG near 0.

The paper's caption under it reads:

> Figure 1. Training curves on continuous control benchmarks. Soft actor-critic (yellow) performs consistently across all tasks and outperforming both on-policy and off-policy methods in the most challenging tasks.

## Slide 7 — Reinforcement learning differences (sampler and learner mismatch)

![Slide 7 — Reinforcement learning differences (sampler and learner mismatch)](../images/18-reinforcement-learning-deep-policy-gradients/slide-7.jpg)

**Reinforcement learning differences**

2. Sampler might not be same as learner policy (precision, minibatch, systems, etc.)

[Yao et al, 2025](https://fengyao.notion.site/off-policy-rl) ; [Thinky 2025](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/?utm_source=chatgpt.com)

**Left figure:** four line charts in a row, x-axis "Step" (linear, 0 to about 440). The first three are titled "GSM8K for INT8 Rollout" (orange), "GSM8K for FP8 Rollout" (green) and "GSM8K for BF16 Rollout" (blue), with a linear y-axis from 0.0 to 0.6 (no y-axis label). Line style gives the method, four in each panel: recompute (dotted), TIS (solid), PPO-IS (dash-dot), vanilla-IS (dashed).

- INT8: TIS rises from about 0.23 to 0.51 by step 60 and then stays about 0.51 to 0.56, ending near 0.53; recompute starts near 0.18, is about 0.43 at step 100 and fluctuates about 0.44 to 0.52 afterwards, ending near 0.51; PPO-IS and vanilla-IS stay at 0.0 throughout.
- FP8: TIS rises from about 0.41 to 0.55 at step 100 and stays about 0.54 to 0.57; vanilla-IS goes from about 0.10 to 0.50 by step 40 and then tracks TIS at about 0.52 to 0.55; recompute rises to about 0.52 near step 80, falls to about 0.45 at step 200, 0.35 at step 260, 0.10 at step 340 and about 0.01 at the end; PPO-IS starts near 0.11, peaks near 0.13 and drops to 0.0 by step 60.
- BF16: all four rise from about 0.27 to 0.34 to about 0.50 by step 40 and stay together at about 0.52 to 0.58; TIS ends highest, about 0.57.

The fourth panel is titled $KL(p_t^{\text{vllm}}, p_t^{\text{fsdp}})$, with a logarithmic y-axis from $10^{-4}$ to about $10^{-1}$ and three series coloured as the first three panels:

- INT8 (orange): about 0.01 at step 0, about 0.02 at step 100, about 0.06 at step 440, noisy.
- FP8 (green): about 0.006 at step 0, about 0.012 at step 100, about 0.016 at step 440.
- BF16 (blue): about $6 \times 10^{-4}$ at step 0, about $5 \times 10^{-4}$ at step 200, about $2 \times 10^{-4}$ to $3 \times 10^{-4}$ at step 440, noisy.

**Right figure:** two stacked line charts sharing the x-axis "Step" (linear, 0 to about 320), with a legend of three series: True on-policy (orange), No importance weighting (dark teal), With importance weighting (light green). Both y-axes are linear.

- Top, "Mean reward" (0 to 0.6): all three rise together from about 0.04 to about 0.35 by step 20 and then fluctuate around 0.45. No importance weighting collapses to about 0.09 at step 319; the other two stay near 0.45.
- Bottom, "KL-Divergence" (0 to about 0.005): True on-policy is flat at 0. No importance weighting and With importance weighting start near 0.0006 and stay near 0.0003 to 0.0005 (With importance weighting has a brief bump to about 0.0008 near step 102); after about step 300 No importance weighting climbs to about 0.005 at step 319 while With importance weighting stays about 0.0004.

The caption under it reads:

> Figure 16: Note that the run without importance weighting has a significant loss spike around Step 318, and this comes with a correspond ing spike in KL-divergence of logprobs. Meanwhile, either using an off-policy correction or running with “True On-Policy” allows RL to continue smoothly. The blue line showing “True On-Policy” is not a bug - it’s just a flat line at 0.

*Printed slip: the quoted caption calls the "True On-Policy" line blue, but in the chart and legend it is orange; "correspond ing" is printed with a space.*

## Slide 8 — Reinforcement learning differences (exploit instead of explore)

![Slide 8 — Reinforcement learning differences (exploit instead of explore)](../images/18-reinforcement-learning-deep-policy-gradients/slide-8.jpg)

**Reinforcement learning differences**

3. Sampler may exploit instead of explore, limiting future performance

[Cui et al, 2025](https://arxiv.org/abs/2505.22617)

**Left figure:** a line chart with two y-axes, both linear. The x-axis is "Steps" (0 to 2500). The left axis is "Validation Accuracy (%)" (teal, ticks 22.5 to 37.5) and the right axis is "Entropy" (dark purple, 0.0 to 0.5). Two series with shaded bands:

- Test Accuracy (teal): about 21.5 at step 0, 34 at step 220, 36.3 at step 500, 37.4 at step 800, 38 at step 1000, about 38.5 at step 2500.
- Training Entropy (dark purple): about 0.55 at step 0, 0.22 at step 220, 0.09 at step 500, 0.045 at step 800, 0.03 at step 1000, about 0.02 at step 2500.

Annotations: dashed arrows along the top and bottom split the run at about step 800. In teal, "95% improvement" marks the first part and "5% improvement" the rest; in dark purple, "95% consumption" marks the first part and "5% consumption" the rest.

**Right figure:** a chart titled "Fitting p(x) with forward/reverse KL", x-axis "x" (linear, about $-4$ to 20), y-axis "density" (linear, 0.0 to 0.6 labelled). Three series:

- Ground truth p(x) (solid purple): two bumps, a tall narrow one peaking about 0.47 at $x = 0$ and a low one peaking about 0.10 at $x = 10$, near 0 elsewhere.
- Forward KL: min $D_{\text{KL}}(p \Vert q)$ (dashed blue): one very broad bump spread across both, about 0.03 at $x = -4$, peaking about 0.09 near $x = 3$, about 0.03 at $x = 10$, near 0 by $x = 17$.
- Reverse KL: min $D_{\text{KL}}(q \Vert p)$ (dashed pink): one narrow bump peaking about 0.67 at $x = 0$, zero over the second mode.

## Slide 9 — Reinforcement learning differences (proxy reward)

![Slide 9 — Reinforcement learning differences (proxy reward)](../images/18-reinforcement-learning-deep-policy-gradients/slide-9.jpg)

**Reinforcement learning differences**

4. (Proxy) train reward might not reflect actual desired reward

[Pan et al, 2022](https://arxiv.org/abs/2201.03544)

[Gao et al, 2022](https://arxiv.org/abs/2210.10760)

**Left figure:** a line chart with two y-axes. The x-axis is "Parameters", logarithmic (labelled $10^3$ and $10^4$, data from about 360 to 35,000). The left axis "Proxy" (blue, linear, $-1.0$ to $-3.5$ labelled) and the right axis "True" (green, linear, $-15$ to $-35$ labelled). A dashed red vertical line stands at about 3,900 parameters. Two series with error bars:

- Proxy (blue circles): about $-2.9$ at 360, $-3.4$ at 780, $-2.8$ at 1,300, $-3.15$ at 1,800, $-3.4$ at 3,100, $-2.65$ at the red line, $-1.8$ at 4,700, $-1.5$ at 6,500, $-1.15$ at 14,000, $-0.95$ at 20,000, $-1.55$ at 35,000.
- True (green crosses): about $-13$ at 360, $-20.5$ at 780, $-14$ at 1,300, $-13$ at 1,800, $-20$ at 3,100, $-13$ at the red line, $-25$ at 4,700, $-29.5$ at 6,500, $-28$ at 14,000, $-34$ at 20,000, $-33$ at 35,000.

**Right figure:** a line chart. The x-axis is "KL distance between RL tuned policy and initial policy", 0 to 100 on a square-root scale (the ticks 0, 20, 40, 60, 80, 100 get closer together to the right). The y-axis is "RM Score", linear, 0.0 to 1.4 labelled. One legend, "RM Size", colours nine sizes from dark purple to yellow-green: 3M, 12M, 25M, 42M, 85M, 300M, 680M, 1.2B, 3B. A second, "RM Type", gives the line style: Proxy (dashed, drawn faintly), Gold (solid thick), Gold (Fit) (thin). The faint proxy curves for all sizes keep rising and run off the top of the chart. The gold curves, approximately:

- 3M: peaks about 0.58 near KL 17, falls to 0 by about 95.
- 12M: peaks about 0.62 near KL 18, about 0.25 at 96.
- 25M: peaks about 0.72, about 0.53 at 90.
- 42M: peaks about 0.76 near KL 19, about 0.49 at 97.
- 85M: peaks about 0.83 near KL 37, about 0.62 at 96.
- 300M: rises to about 0.97 near KL 40, about 0.91 at 100.
- 680M: about 1.05 near KL 65, about 1.01 where it ends near 78.
- 1.2B: about 1.02 near KL 55, about 0.97 at 98.
- 3B: about 1.09 near KL 83, about 1.07 where it ends near 88.

## Slide 10 — Outline

**Outline**

Three columns, each a picture or pictures over a label.

- **Policy gradient.** A sketch: an x-axis "X" with blue sample dots, a black dome-shaped curve labelled "p(x)", a red straight line rising from the origin labelled "f(x)", and red upward arrows of differing lengths at the dots' positions, under or on the curve.
- **Sampling** *(variance, off-policy, exploration)*. Three overlapping images: the "GSM8K for FP8 Rollout" chart from slide 7; a diagram of a box "Policy Network" containing $\theta_\pi$, taking input $s$ and emitting $\pi_\theta(\cdot \vert s)$ and $V_{\theta_\pi}(s)$, beside a box "Value Network" containing $\theta_V$, taking input $s$ and emitting $V_{\theta_V}(s)$; and a 3D-rendered view down a corridor with olive side walls, an orange end wall, blue sky and a black-and-white checkered floor.
- **Reward hacking.** The Gao et al RM Score chart from slide 9.

## Slide 11 — Basics

Section title page: Basics

## Slide 12 — Supervised learning

**Supervised learning**

Environment samples input $x_t$ with output $y_t$

Agent $\pi_\theta$ predicts $\hat{y}_ t \sim \pi_\theta(x_t)$ *(e.g. next token probabilities)*

Agent receives reward $R(y_t, \hat{y}_ t)$ *(e.g. cross-entropy)*

*Make predictions close to ground truth*

## Slide 13 — Contextual bandits

**Contextual bandits**

Environment samples input $x_t$ without ground truth output

Agent $\pi_\theta$ samples action $\hat{y}_ t \sim \pi_\theta(x_t)$

Agent receives reward $R(x_t, \hat{y}_ t)$

*Make predictions with high reward*

In light green on the slide: "without ground truth output" and the expression $R(x_t, \hat{y}_ t)$.

## Slide 14 — Reinforcement learning (inputs depend on history)

**Reinforcement learning**

Environment samples input $x_t \sim P(x_{t-1}, y_{t-1})$ without ground truth

Input depends on prior input/outputs

Agent $\pi_\theta$ samples action $\hat{y}_ t \sim \pi_\theta(x_t)$

Agent receives reward $R(x_t, \hat{y}_ t)$

*Sample trajectories with high reward*

In light green on the slide: the expression $x_t \sim P(x_{t-1}, y_{t-1})$ and the indented line "Input depends on prior input/outputs".

## Slide 15 — Reinforcement learning (Markov Decision Process)

![Slide 15 — Reinforcement learning (Markov Decision Process)](../images/18-reinforcement-learning-deep-policy-gradients/slide-15.jpg)

**Reinforcement learning**

$a_i \sim \pi_\theta(s_i)$ *agent decides action given current state*

$s_i, r_{i-1} \sim P(s_{i-1}, a_{i-1})$ *action determines reward and next state*

Objective:

$$\max \mathbb{E}[\Sigma \thinspace r_i \mid \pi_\theta]$$

**Figure:** a graph captioned *Markov Decision Process (MDP) for RL*. A faint horizontal line divides an upper region labelled "Agent" from a lower region labelled "Environment". Circles in the upper region are the actions $a_0$, $a_1$, ..., $a_{T-1}$; below are the states $s_0$, $s_1$, $s_2$, ..., $s_T$, with diamonds for the rewards $r_0$, $r_1$, ..., $r_{T-1}$. Each reward is grouped with the following state in a rounded box: ($r_0$, $s_1$), ($r_1$, $s_2$), ($r_{T-1}$, $s_T$). Solid arrows go from each state to its action ($s_0 \to a_0$, $s_1 \to a_1$, and into $a_{T-1}$ from the ellipsis), and from both the state and the action into the next rounded box. Dashed arrows go from $\pi$ at the top to the three actions, from $P$ at the bottom to the three rounded boxes, and from $\mu_0$ to $s_0$.

## Slide 16 — Differences with supervised learning

**Differences with supervised learning**

1. Inputs depend on sampling under current policy and prior actions
2. Learning objective is revealed through interaction with reward function

## Slide 17 — Optimizing reward

**Optimizing reward**

How can we optimize our policy to improve reward $\mathbb{E}[\Sigma \thinspace r_i \mid \pi_\theta]$?

## Slide 18 — Optimizing reward (one hammer)

**Optimizing reward**

How can we optimize our policy to improve reward $\mathbb{E}[\Sigma \thinspace r_i \mid \pi_\theta]$?

This class only has one hammer…

**Figure:** a cartoon still from SpongeBob SquarePants showing Patrick on the sea floor, holding a hammer, with a plank nailed to his head, next to a wooden bench with a saw stuck in it, a wrench, loose boards and a box of nails. The words "gradient descent" are written at a slant just above the hammer.

## Slide 19 — Policy gradient (the problem)

**Policy gradient**

Take the gradient! (Note: not the only RL algorithm, but main one we consider)

But how to compute the gradient for functions f (e.g. reward) that we can’t differentiate?

$$\nabla_\theta \thinspace \mathbb{E}_ {x \sim \pi\theta}[f(x)]$$

## Slide 20 — Policy gradient (log-gradient trick)

**Policy gradient**

$$\nabla_\theta \thinspace \mathbb{E}_ {x \sim \pi}[f(x)]$$

$$= \Sigma_x \thinspace (\nabla_\theta \thinspace \pi(x)) \thinspace f(x)$$

$$= \Sigma_x \thinspace (\nabla_\theta \thinspace \pi(x) / \pi(x)) \thinspace \pi(x) \thinspace f(x)$$

$$= \Sigma_x \thinspace \nabla_\theta \log \pi(x) \thinspace \pi(x) \thinspace f(x)$$

$$= \mathbb{E}_ {x \sim \pi}[f(x) \thinspace \nabla_\theta \log \pi(x)]$$

The fourth line is annotated *(log-gradient trick)*.

## Slide 21 — Policy gradient intuition

![Slide 21 — Policy gradient intuition](../images/18-reinforcement-learning-deep-policy-gradients/slide-21.jpg)

**Policy gradient intuition**

$$\nabla_\theta \thinspace \mathbb{E}_ {x \sim \pi}[f(x)] = \mathbb{E}_ {x \sim \pi}[f(x) \thinspace \nabla_\theta \log \pi(x)]$$

Increase log likelihood for trajectories with the highest value of f

**Figure:** two sketches side by side, joined by a grey arrow labelled "gradient ascent". Each has an unnumbered x-axis "X", a black dome-shaped curve "p(x)", a red straight line "f(x)" rising from the origin, and blue dots along the x-axis.

- Left: at each of the eight dots a red arrow points up from the axis to the f(x) line, so the arrows grow longer from left to right.
- Right: red upward arrows at the dots' positions sit under or across the curve: the arrows for the dots in the middle end with their tips at the top of p(x), the leftmost one is a short arrow ending near the curve just above the f(x) line, and the rightmost one starts below the axis and ends at the f(x) line, outside the curve.

## Slide 22 — Policy gradient for RL (trajectories)

**Policy gradient for RL**

Apply previous derivation to each term of the reward function

First, replace random variable x with trajectory $\tau_t = (s_0, a_0, r_0, s_1, \ldots, r_t)$

$$\nabla_\theta \log \pi_\theta(\tau_t) = \Sigma_{t'=0,t} \thinspace \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$

*(gradient only depends on actions)*

$$\nabla_\theta \thinspace \mathbb{E}_ {\tau t \sim \pi}[r_t] = \mathbb{E}_ {\tau t \sim \pi}[r_t \nabla_\theta \log \pi_\theta(\tau_t)] = \mathbb{E}_ {\tau t \sim \pi}[r_t \thinspace (\Sigma_{t'=0,t} \thinspace \nabla_\theta \log \pi_\theta(a_t \mid s_t))]$$

*Printed slip:* in both sums over $t'$ the summand is written with $a_t$ and $s_t$, where the summation index calls for $a_{t'}$ and $s_{t'}$.

## Slide 23 — Policy gradient for RL (sum over timesteps)

**Policy gradient for RL**

Summing up over all timesteps, we get

$$\nabla_\theta \thinspace \mathbb{E}_ {\tau t \sim \pi}[r_t] = \mathbb{E}_ {\tau t \sim \pi}[\Sigma_{t=0,T-1} \thinspace \nabla_\theta \log \pi_\theta(a_t \mid s_t) \thinspace \Sigma_{t'=t,T-1} \thinspace r_{t'}]$$

*Printed slip:* the left-hand side still reads $r_t$, with no sum over $t$, although the line is the result of summing over all timesteps.

## Slide 24 — Policy gradient for RL (remaining reward)

**Policy gradient for RL**

Summing up over all timesteps, we get

$$\nabla_\theta \thinspace \mathbb{E}_ {\tau t \sim \pi}[r_t] = \mathbb{E}_ {\tau t \sim \pi}[\Sigma_{t=0,T-1} \thinspace \nabla_\theta \log \pi_\theta(a_t \mid s_t) \thinspace G_t]$$

(After defining remaining reward as $G_t = \Sigma_{t'=t,T-1} \thinspace r_{t'}$)

*Printed slip:* as on slide 23, the left-hand side reads $r_t$ with no sum over $t$.

## Slide 25 — Policy gradient for RL (colour-coded reading)

**Policy gradient for RL**

Summing up over all timesteps, we get

$$\nabla_\theta \thinspace \mathbb{E}_ {\tau t \sim \pi}[r_t] = \mathbb{E}_ {\tau t \sim \pi}[\Sigma_{t=0,T-1} \thinspace \nabla_\theta \log \pi_\theta(a_t \mid s_t) \thinspace G_t]$$

For each action, calculate its influence over future reward

The colours match words to terms: "For each" and $\Sigma_{t=0,T-1}$ are purple; "action" and $\log \pi_\theta(a_t \mid s_t)$ are orange; "influence" and $\nabla_\theta$ are green; "future reward" and $G_t$ are blue.

*Printed slip:* as on slide 23, the left-hand side reads $r_t$ with no sum over $t$.

## Slide 26 — Issues with sampling for policy gradient

**Issues with sampling for policy gradient**

1. Policy gradient is high variance (actions are sampled, large state space, rewards might be nonsmooth/sparse)
   - Motivates RL-specific variance reduction
2. Sampler policy may not be same as learner policy
   - Motivates off-policy RL methods
3. Sampler policy may collapse and yield uninformative gradients
   - Motivates exploration

## Slide 27 — Variance reduction

Section title page: Variance reduction

## Slide 28 — Motivation

**Motivation**

How can we reduce variance of policy gradient?

- Reduce variance, unbiased
  - Baselines, value functions
- Reduce variance, increase bias
  - GAE, boostrapping
- Change objective
  - Discounting, reward shaping

*Printed slip: "boostrapping" (for "bootstrapping").*

## Slide 29 — Baselines (claim)

**Baselines**

Claim: If we subtract a constant independent of the action, gradient doesn’t change in expectation (only on-policy!)

$$\mathbb{E}_ {x \sim \pi}[f(x) \thinspace \nabla_\theta \log \pi(x)] = \mathbb{E}_ {x \sim \pi}[(f(x) - C) \thinspace \nabla_\theta \log \pi(x)]$$

Intuition: Adding a constant doesn’t change relative preferences

On the slide $f(x)$ on the left is in red and $(f(x) - C)$ on the right is in green.

## Slide 30 — Baselines (lemma)

**Baselines**

Lemma: $\mathbb{E}_ {x \sim \pi}[\nabla_\theta \log \pi(x)] = 0$

Proof:

$$\mathbb{E}_ {x \sim \pi}[\nabla_\theta \log \pi(x)]$$

$$= \Sigma_x \thinspace \pi(x) \thinspace \nabla_\theta \log \pi(x)$$

$$= \Sigma_x \thinspace \pi(x) \thinspace (\nabla_\theta \thinspace \pi(x)) / \pi(x)$$

$$= \Sigma_x \thinspace \nabla_\theta \thinspace \pi(x)$$

$$= \nabla_\theta \thinspace 1 = 0$$

The third line of the proof is annotated *(log-gradient trick on-policy)*.

## Slide 31 — Baselines (implications)

**Baselines**

Lemma: $\mathbb{E}_ {x \sim \pi}[\nabla_\theta \log \pi(x)] = 0$

Implications:

$$0 = \mathbb{E}_ {x \sim \pi}[- C \thinspace \nabla_\theta \log \pi(x)]$$

$$\mathbb{E}_ {x \sim \pi}[f(x) \thinspace \nabla_\theta \log \pi(x)] = \mathbb{E}_ {x \sim \pi}[(f(x) - C) \thinspace \nabla_\theta \log \pi(x)]$$

## Slide 32 — Baselines (choice of C)

**Baselines**

$$\mathbb{E}_ {x \sim \pi}[f(x) \thinspace \nabla_\theta \log \pi(x)] = \mathbb{E}_ {x \sim \pi}[(f(x) - C) \thinspace \nabla_\theta \log \pi(x)]$$

Near optimal choice of C is expectation of the random variable $\mathbb{E}_ {x \sim \pi}[f(x)]$

Interpretation: Increase logprob proportionally to how much function exceeded expectations

## Slide 33 — Baselines for RL

**Baselines for RL**

$$\mathbb{E}_ {\tau t \sim \pi}[\Sigma_{t=0,T-1} \thinspace \nabla_\theta \log \pi_\theta(a_t \mid s_t) \thinspace G_t]$$

$$= \mathbb{E}_ {\tau t \sim \pi}[\Sigma_{t=0,T-1} \thinspace \nabla_\theta \log \pi_\theta(a_t \mid s_t) \thinspace (G_t - \mathbb{E}[G_t])]$$

Refer to $\mathbb{E}[G_t]$ as the *value* $V(s_t)$ of state $s_t$

Refer to $G_t - \mathbb{E}[G_t]$ as the *advantage* $A_t(a_t \mid s_t)$ of action $a_t$

How can we estimate advantage?

The subtracted term $- \thinspace \mathbb{E}[G_t]$ in the second line is in light green.

## Slide 34 — REINFORCE Leave-One-Out

![Slide 34 — REINFORCE Leave-One-Out](../images/18-reinforcement-learning-deep-policy-gradients/slide-34.png)

**REINFORCE Leave-One-Out**

$$A_t = G_t - \mathbb{E}[G_t]$$

Simplest algorithm is RLOO

1. Roll out from same input K times
2. Estimate baseline for each as average of K-1 other trajectories

**Figure:** four horizontal bars stacked, each a long purple segment labelled $\tau_1$, $\tau_2$, $\tau_3$, $\tau_4$ followed by a teal segment labelled, from top to bottom, $G_{1,t}$, $G_{2,t}$, $G_{2,t}$, $G_{4,t}$. Below, an equation written with teal boxes for the terms:

$$A_{1,t} = G_{1,t} - \tfrac{1}{3}(G_{2,t} + G_{3,t} + G_{4,t})$$

*Printed slip:* the teal segment of the third bar ($\tau_3$) is labelled $G_{2,t}$; it should be $G_{3,t}$, as in the equation below.

## Slide 35 — Value functions

![Slide 35 — Value functions](../images/18-reinforcement-learning-deep-policy-gradients/slide-35.png)

**Value functions**

Monte Carlo estimates of baseline might be too high variance. Instead, can learn a function that predicts the value of a state

Objective: $L_\phi = (\Sigma_{t'=t,T-1} \thinspace r_{t'} - V_\phi(s_t))^2$

$V_\phi(s_t)$ can directly be used as a baseline

**Figure:** one horizontal bar, a purple segment labelled $\tau_1$ followed by a teal segment labelled $r_{1,t} + \ldots$. A white arrow labelled $V_\phi(s_t)$ arches from the purple segment, near where the teal one begins, over to the teal segment.

## Slide 36 — Value function parameterization

![Slide 36 — Value function parameterization](../images/18-reinforcement-learning-deep-policy-gradients/slide-36.png)

**Value function parameterization**

Optimized through gradient descent. Can be parameterized as a head on the same model (potential feature sharing) or a separate model (simpler training dynamics)

**Figure:** two boxes side by side. "Policy Network" $\theta_\pi$ takes input $s$ and has two outputs, $\pi_\theta(\cdot \vert s)$ and $V_{\theta_\pi}(s)$. "Value Network" $\theta_V$ takes input $s$ and has one output, $V_{\theta_V}(s)$.

## Slide 37 — Phasic Policy Gradient

![Slide 37 — Phasic Policy Gradient](../images/18-reinforcement-learning-deep-policy-gradients/slide-37.jpg)

**Phasic Policy Gradient**

Value function training is unstable, requires different algorithms. For example, instead of training jointly, can alternate optimization [[Cobbe et al, 2020](https://arxiv.org/abs/2009.04416)]

**Left figure:** an algorithm box, "Algorithm 1 PPG". The comments on the right are marked with a triangle in the original.

```text
Algorithm 1 PPG
for phase = 1, 2, ... do
    Initialize empty buffer B
    for iteration = 1, 2, ..., N_π do                        ▷ Policy Phase
        Perform rollouts under current policy π
        Compute value function target V̂_t^targ for each state s_t
        for epoch = 1, 2, ..., E_π do                        ▷ Policy Epochs
            Optimize L^clip + β_S S[π] wrt θ_π
        for epoch = 1, 2, ..., E_V do                        ▷ Value Epochs
            Optimize L^value wrt θ_V
        Add all (s_t, V̂_t^targ) to B
    Compute and store current policy π_θold(·|s_t) for all states s_t in B
    for epoch = 1, 2, ..., E_aux do                          ▷ Auxiliary Phase
        Optimize L^joint wrt θ_π, on all data in B
        Optimize L^value wrt θ_V, on all data in B
```

**Right figure:** a line chart titled "Mean Normalized Performance". The x-axis has no label (linear, 0 to 100) and the y-axis no label (linear, 0.0 to 0.8). Two series with shaded bands:

- PPO (blue): about 0.0 at x = 0, 0.21 at 20, 0.35 at 40, 0.45 at 60, 0.53 at 80, about 0.58 at 98.
- PPG (orange): about 0.0 at x = 0, 0.40 at 20, 0.60 at 40, 0.69 at 60, 0.73 at 80, about 0.76 at 98.

## Slide 38 — Bootstrapping

![Slide 38 — Bootstrapping](../images/18-reinforcement-learning-deep-policy-gradients/slide-38.png)

**Bootstrapping**

Can also reduce variance by introducing bias.

Simple approach: Replace future rewards with estimates of future reward

Instead of $G_t = r_t + G_{t+1}$ for future reward, use $G_t = r_t + V_\phi(s_{t+1})$

Instead of $A_t = G_t - V_\phi(s_t)$, use $A_t = r_t + V_\phi(s_{t+1}) - V_\phi(s_t)$

**Figure:** two rows of boxes. The top row has separate purple boxes $r_t$, $r_{t+1}$, $r_{t+2}$, $r_{t+3}$ and an ellipsis. The bottom row has a purple box $r_t$ followed by one long teal box $V_\phi(s_{t+1})$ standing in place of the later rewards.

## Slide 39 — GAE

![Slide 39 — GAE](../images/18-reinforcement-learning-deep-policy-gradients/slide-39.png)

**GAE**

Can apply bootstrapping at any horizon

Horizon 1: $A_t^{(1)} = r_t + V_\phi(s_{t+1}) - V_\phi(s_t)$

Horizon 2: $A_t^{(2)} = r_t + r_{t+1} + V_\phi(s_{t+2}) - V_\phi(s_t)$ *(lower bias, higher variance)*

…

GAE forms a mixture of all horizons

$$A_t^{(\text{GAE})} = (1 - \lambda)[A_t^{(1)} + \lambda A_t^{(2)} + \lambda^2 A_t^{(3)} + \ldots]$$

$\lambda = 0 \Rightarrow$ one-step, $\lambda = 1 \Rightarrow$ pure Monte Carlo

**Figure:** rows of boxes, followed by an ellipsis underneath.

- Row 1: purple $r_t$, $r_{t+1}$, $r_{t+2}$, $r_{t+3}$, then an ellipsis.
- Row 2: purple $r_t$, then a long teal box $V_\phi(s_{t+1})$.
- Row 3: purple $r_t$, $r_{t+1}$, then a teal box $V_\phi(s_{t+2})$.
- Row 4: purple $r_t$, $r_{t+1}$, $r_{t+2}$, then a teal box $V_\phi(s_{t+3})$.

## Slide 40 — Discounting

![Slide 40 — Discounting](../images/18-reinforcement-learning-deep-policy-gradients/slide-40.png)

**Discounting**

To deal with high variance, can directly change the reward structure

Discounting: decrease importance of far away

$$G_t = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \ldots$$

Intuition: Later rewards are fundamentally higher variance

$\gamma$ and $\gamma^2$ are in light green.

**Figure:** two rows of purple bars labelled $r_t$, $r_{t+1}$, $r_{t+2}$, $r_{t+3}$. In the top row all four bars are the same height; in the bottom row the height shrinks from $r_t$ to $r_{t+3}$.

*Printed slip: "importance of far away", with no noun after "far away".*

## Slide 41 — Reward shaping

**Reward shaping**

To deal with high variance, can directly change the reward structure

Many domain-specific adjustments. Class recipe adds additional terms to improve reward landscape

**Figure:** a screenshot of a two-row table from a document:

| | |
| --- | --- |
| Proxy reward | 1.25× forward velocity +5 for every step the robot stays up − small costs for large torques and contact forces. The weights are set through `env_kwargs` (`forward_reward_weight`, `healthy_reward`). |
| True reward | Forward velocity alone. A robot that stands still for a full episode earns about 5,000 proxy return and zero forward progress. |

## Slide 42 — Summary of variance reduction

**Summary of variance reduction**

Multiple ways of dealing with policy gradient variance

1. Reduce estimator variance with zero bias (baselines, value functions)
2. Reduce estimator variance by introducing bias (GAE)
3. Change rewards themselves

## Slide 43 — Off-policy RL

Section title page: Off-policy RL

## Slide 44 — Motivation

![Slide 44 — Motivation](../images/18-reinforcement-learning-deep-policy-gradients/slide-44.jpg)

**Motivation**

The policy we sample (sampler) might not be the policy we update (learner)

1. Multiple gradient updates per sample
2. Sampler may use stale weights (asynchronous RL)
3. Sampler and learner use different precision

**Figure:** a paper figure on a white panel, two execution timelines separated by a vertical dashed line. A legend reads "Training" (orange), "Generation" (blue), "Load Weight" (yellow). Each timeline has rows "GPU 1", "GPU 2", "GPU 3", "GPU 4" and a horizontal arrow labelled "Time".

- Left timeline: blue generation bars of unequal length numbered 1 to 8 (two per GPU), then a tall orange training block "1-8" spanning all four GPUs, then a narrow yellow load-weight block, then generation bars 9 to 16, a training block "9-16", generation bars 17 to 24, and a training block "17-24". Shorter bars leave idle gaps before each training block.
- Right timeline: unnumbered blue generation bars occupy only the GPU 1 and GPU 2 rows, while orange training blocks "1-8", "9-16" and "17-24" occupy only the GPU 3 and GPU 4 rows. The first training block starts after the first round of generation and runs at the same time as the second round. Narrow yellow load-weight blocks in the generation rows separate the second round from the third and the third from the fourth.

Caption: "Figure 1: Execution timeline of a synchronous (left) and a one-step overlap (right) RL system showing underutilized inference devices."

## Slide 45 — Basic formulation

**Basic formulation**

Learner $\pi_\theta$, generator $\pi_{\text{gen}}$

On-policy gradient (REINFORCE): $\mathbb{E}_ {\tau \sim \pi}[\nabla_\theta \log(\pi_\theta(\tau)) \thinspace A(\tau)]$

Naive off-policy gradient: $\mathbb{E}_ {\tau \sim \pi \text{gen}}[\nabla_\theta \log(\pi_\theta(\tau)) \thinspace A(\tau)]$

These gradients are not equivalent in expectation

## Slide 46 — Basic formulation (two corrections)

**Basic formulation**

Naive off-policy gradient: $\mathbb{E}_ {\tau \sim \pi \text{gen}}[\nabla_\theta \log(\pi_\theta(\tau)) \thinspace A(\tau)]$

Two potential corrections to off-policy gradient

1. Remove bias
2. Embrace off-policy samples

## Slide 47 — Importance sampling

**Importance sampling**

Importance sampling correction

$$s_\tau = \pi_\theta(\tau) \thinspace / \thinspace \pi_{\text{gen}}(\tau)$$

$$\mathbb{E}_ {\tau \sim \pi \text{gen}}[s_\tau \nabla_\theta \log(\pi_\theta(\tau)) \thinspace A(\tau)]$$

Preserves expectation but likely increases variance (samples with low coverage under $\pi_{\text{gen}}$ will result in huge importance weights $s_\tau$). How can reduce variance?

The definition of $s_\tau$ is printed in green, as is $s_\tau$ inside the expectation.

*Printed slip: "How can reduce variance?" is missing a word (likely "How can we reduce variance?").*

## Slide 48 — Clipped importance sampling

**Clipped importance sampling**

Introduce bias in importance sampling via clipping

$$s_\tau = \text{clip}(\pi_\theta(\tau) \thinspace / \thinspace \pi_{\text{gen}}(\tau), \thinspace [1 - \epsilon, 1 + \epsilon])$$

$$\mathbb{E}_ {\tau \sim \pi \text{gen}}[s_\tau \nabla_\theta \log(\pi_\theta(\tau)) \thinspace A(\tau)]$$

In simplest form, clips gradient when $s_\tau$ is too high (lower bound optional)

Introduced as CISPO in Minimax 2025, reasonably good for language model RL

The word "clip" with its opening parenthesis, and the interval with the closing parenthesis, are printed in green.

## Slide 49 — PPO/TRPO clipping

**PPO/TRPO clipping**

Proximal policy optimization [Schulman et al, 2017] uses

$$s_\tau = \text{clip}(\pi_\theta(\tau) \thinspace / \thinspace \pi_{\text{gen}}(\tau), \thinspace [1 - \epsilon, 1 + \epsilon])$$

$$\mathbb{E}_ {\tau \sim \pi \text{gen}}[\min(s_\tau \nabla_\theta \log(\pi_\theta(\tau)) \thinspace A(\tau), \thinspace \nabla_\theta \log(\pi_\theta(\tau)) \thinspace A(\tau))]$$

0 gradient if left term is clipped and selected

Motivation: conservatively upper bound advantage, don't stray far from model. Inspired by staying in a trust region near policy [Schulman et al, 2015]

*Printed slip:* the second argument of the minimum is printed without the importance weight $\pi_\theta(\tau) / \pi_{\text{gen}}(\tau)$. The talk describes it as the *unclipped* gradient (≈47:18), and the excerpt on slide 50 prints a minimum of an unclipped and a clipped weighted term.

The "min(", the second argument of the minimum and the line "0 gradient if left term is clipped and selected" are printed in green.

## Slide 50 — Clipping overview

**Clipping overview**

Many alternative ways of implementing off-policy RL, can be quite unsatisfying

Four excerpts from papers are pasted on the slide, two on the left and two on the right.

**Left, top excerpt:**

> Adhering to the **Clip-Higher** strategy, we decouple the lower and higher clipping range as $\varepsilon_{\text{low}}$ and $\varepsilon_{\text{high}}$, as highlighted in Equation 10:
>
> $$\mathcal{J}_ {\text{DAPO}}(\theta) = \mathbb{E}_ {(q,a) \sim \mathcal{D}, \lbrace o_i \rbrace_ {i=1}^{G} \sim \pi_{\theta_{\text{old}}}(\cdot \vert q)} \left[ \frac{1}{\sum_{i=1}^{G} \vert o_i \vert} \sum_{i=1}^{G} \sum_{t=1}^{\vert o_i \vert} \min \left( r_{i,t}(\theta) \hat{A}_ {i,t}, \thinspace \text{clip} \Big( r_{i,t}(\theta), 1 - \varepsilon_{\text{low}}, 1 + \varepsilon_{\text{high}} \Big) \hat{A}_ {i,t} \right) \right] \quad (10)$$
>
> $$\text{s.t.} \quad 0 \lt \Big\vert \lbrace o_i \mid \texttt{is equivalent}(a, o_i) \rbrace \Big\vert \lt G.$$
>
> We increase the value of $\varepsilon_{\text{high}}$ to leave more room for the increase of low-probability tokens. As shown in Figure 2, this adjustment effectively enhances the policy's entropy and facilitates the generation of more diverse samples. We keep $\varepsilon_{\text{low}}$ as it is, because increasing it will suppress the probability of these tokens to 0, resulting in the collapse of the sampling space.

In the equation, $\varepsilon_{\text{low}}$ and $\varepsilon_{\text{high}}$ are printed in red. The function name in the constraint is printed in typewriter type as `is_equivalent`.

**Left, bottom excerpt:**

> **Relaxing the trust region's upper bound.** We allow the model to explore rare but potentially insightful reasoning steps, preventing deterministic policies. We adopt the *Clip-Higher* [Yu et al., 2025] strategy to address entropy collapse. In standard GRPO, ε-clipping limits exploration by restricting the increase in probability of low-likelihood tokens, hindering the reinforcement of rare but important reasoning paths. By increasing the upper clipping threshold to $\varepsilon_{\text{high}}$, low-probability tokens have more room to grow, enhancing entropy and diversity in outputs, and improving reasoning exploration. We found that careful tuning of $\varepsilon_{\text{high}}$ is crucial to maintaining stability in the RL run. We adjusted it between 0.26 and 0.28 during the training to keep the group entropy stable.

Slide caption under the left excerpts: *Papers tuning clipping upper bound from 0.2 to 0.26 [Yu et al 2025 ; Mistral 2025]*

**Right, top excerpt:**

> We found that the upper bound requires careful tuning to avoid exploding entropy when it is too large, or entropy collapse when it is too low (see also Cui et al., 2025; Xi et al., 2025).
>
> To address this, we *dynamically* adjust $k$ based on the current policy's entropy using a simple integral controller. At each training step, we estimate the target policy's per-token entropy via an importance-weighted estimator:
>
> $$\hat{H}(\pi_\theta) = \frac{1}{\vert \mathcal{T} \vert} \sum_{(i,t) \in \mathcal{T}} - \log \pi_\theta(y_{i,t} \mid q, \thinspace y_{i, \lt t}) \cdot r_{i,t}(\theta) \thinspace , \quad (7)$$
>
> where $\mathcal{T}$ denotes the set of all (response index, token index) pairs in the current training batch. Given a target entropy $H^{\star}$, the controller updates $k$ with a step size $\delta \in \mathbb{R}^{+}$ after each step:
>
> $$k \leftarrow \text{clip} \Big( k + \delta \cdot \text{sign} \Big( H^{\star} - \hat{H}(\pi_\theta) \Big), 0, k_{\max} \Big) . \quad (8)$$

Slide caption: *Dynamic clipping to control entropy [MAI, 2026]*

**Right, bottom excerpt:**

$$s_i(\theta) = \left( \frac{\pi_\theta(y_i \vert x)}{\pi_{\theta_{\text{old}}}(y_i \vert x)} \right)^{\frac{1}{\vert y_i \vert}} = \exp \left( \frac{1}{\vert y_i \vert} \sum_{t=1}^{\vert y_i \vert} \log \frac{\pi_\theta(y_{i,t} \vert x, y_{i, \lt t})}{\pi_{\theta_{\text{old}}}(y_{i,t} \vert x, y_{i, \lt t})} \right)$$

Slide caption: *Length normalized importance weights [Zheng et al, 2025]*

## Slide 51 — Embracing the bias

**Embracing the bias**

Suppose we committed to using the off-policy gradient without importance sampling correction. What issues might arise?

## Slide 52 — Embracing the bias (baseline)

**Embracing the bias**

Simple consideration: how does baseline affect off-policy gradient?

$$\mathbb{E}_ {x \sim \pi \text{gen}}[f(x) \thinspace \nabla_\theta \log \pi(x)] \thinspace != \thinspace \mathbb{E}_ {x \sim \pi \text{gen}}[(f(x) - C) \thinspace \nabla_\theta \log \pi(x)]$$

Gap: $\mathbb{E}_ {x \sim \pi \text{gen}}[C \thinspace \nabla_\theta \log \pi(x)]$. Not guaranteed to be zero unless $\pi_{\text{gen}} = \pi$

Unlike on-policy RL, baseline changes expected gradient

The "!=" (not equal) is printed in red.

## Slide 53 — Cloning and drifting

**Cloning and drifting**

Adding C changes policy gradient by $\mathbb{E}_ {x \sim \pi \text{gen}}[C \thinspace \nabla_\theta \log \pi(x)]$

Interestingly, $\mathbb{E}_ {x \sim \pi \text{gen}}[\nabla_\theta \log \pi(x)] = H(\pi_{\text{gen}} \thinspace \Vert \thinspace \pi)$ *(cross-entropy)*

Depending on sign of C, "clones" or "drifts" away from $\pi_{\text{gen}}$

(Observed in Arnal et al, 2025 ; Marek and Ryabinin, 2026)

*Printed slip: the left side is an expectation of a gradient, while the right side is the cross-entropy itself, with no gradient and no minus sign.*

## Slide 54 — Score centering

**Score centering**

Reinstate baseline invariance by centering score

Score $s_x = \nabla_\theta \log \pi(x)$

Centered score $\tilde{s}_ x = s_x - \bar{s} = \nabla_\theta \log \pi(x) - \mathbb{E}_ {x \sim \pi \text{gen}}[\nabla_\theta \log \pi(x)]$

Vanilla off-policy gradient $= \mathbb{E}_ {x \sim \pi \text{gen}}[s_x R(x)]$

Score-centered policy gradient $= \mathbb{E}_ {x \sim \pi \text{gen}}[\tilde{s}_ x R(x)]$

Unlike importance sampling, still biased

The centered score $\tilde{s}_ x$ inside the last expectation is printed in green.

## Slide 55 — Policy gradient as covariance

**Policy gradient as covariance**

Vanilla off-policy gradient $= \mathbb{E}_ {x \sim \pi \text{gen}}[s_x R(x)]$

Score-centered policy gradient $= \mathbb{E}_ {x \sim \pi \text{gen}}[\tilde{s}_ x R(x)]$ for $\tilde{s}_ x = s_x - \bar{s}$

The first $\tilde{s}_ x$ in the second line is printed in green.

A pasted paper excerpt reads:

$$\tilde{s}_ {y_t} = s_{y_t} - \bar{s}. \quad (4)$$

The expected policy gradient update with score centering then becomes:

$$\mathbb{E}_ q[R \thinspace \tilde{s}_ {y_t}] = \mathbb{E}_ q[R] \thinspace \mathbb{E}_ q[\tilde{s}_ {y_t}] + \text{Cov}_ q(R, \tilde{s}_ {y_t}) \quad (5)$$

$$= \text{Cov}_ q(R, \tilde{s}_ {y_t})$$

$$= \text{Cov}_ q(R, s_{y_t})$$

The struck-out product is printed in purple, with the purple note $\mathbb{E}_ q[\tilde{s}_ {y_t}] = \bar{s} - \bar{s} = 0$ above it. An arrow points to the last line from the text "only difference to on-policy update is the covariance sampling distribution".

A second pasted line below reads:

$$\text{Cov}(A, B) = \mathbb{E}[AB] - \mathbb{E}[A] \thinspace \mathbb{E}[B] \thinspace \Rightarrow \thinspace \mathbb{E}[AB] = \mathbb{E}[A] \thinspace \mathbb{E}[B] + \text{Cov}(A, B)$$

## Slide 56 — Empirical results

![Slide 56 — Empirical results](../images/18-reinforcement-learning-deep-policy-gradients/slide-56.jpg)

**Empirical results**

**Figure:** a paper figure with three line charts side by side. Each has x-axis "Training step" from 0 to 800 (linear) and y-axis training accuracy (linear; labelled "Training accuracy" on the first panel), with its own range. Each panel plots ten series: three coloured, SC (ours) in blue, PG in green and TIS in orange, and seven grey ones labelled naive IS, MIS, DPPO, PPO, TOPR, GSPO and DAPO. Grey curves cannot always be matched to their labels where they run together. Values below are read by eye.

**Panel 1, "FP8 W/A + FP8 KV"** (y from 0% to 60%), all starting near 40%:

- Blue SC: about 50% at step 100, 54% at 200, 57% at 400, 58% at 800.
- Green PG: follows blue, about 59% near step 420 and 57% to 58% at 800.
- Orange TIS: follows blue, about 57% to 58% at 800.
- Grey, top group (labels DPPO and naive IS): stays with the coloured curves.
- Grey, four declining curves: two collapse to near 0%, by about steps 560 and 720 (the PPO label sits by them), one ends near 30% (labelled GSPO) and one near 27% (labelled TOPR). The label DAPO marks a dip to about 26% near step 350 on one of these four; the curves cross, so it cannot be traced to its end.
- The label MIS sits between the top group and the declining curves near step 300.

**Panel 2, "FP8 W/A + FP4 KV"** (y from 0% to 50%), all starting near 36%:

- Blue SC: about 50% at step 200, 53% at 450, 52% at 800.
- Orange TIS: about 46% at 200, 51% at 450, 50% at 800.
- Green PG: rises to about 45% near step 60, then collapses to 0% by about step 180 and stays there.
- Grey, rising curve beside the label naive IS: about 49% at step 400 to 700, running just below TIS.
- Grey, curve by the label MIS: peaks about 43% near step 220 and 420, then falls to about 13% at 800.
- Grey, labelled DPPO: falls to about 5% near step 260, bumps to about 8% near 340 and 6% near 620, ends near 2%.
- Grey, PPO, TOPR, GSPO and DAPO: fall from 36% to below 5% within about the first 100 to 200 steps and stay between 0% and 3%.

**Panel 3, "INT8 W/A + INT4 KV"** (y from 0% to 30%), all starting near 4%:

- Blue SC: about 13% at step 200, 29% to 30% at 400, about 30% to 31% at 800.
- Orange TIS: about 3% until step 400, about 7% at 600, about 13% at 800.
- Green PG: peaks about 11% near step 65, then collapses to about 0% by step 130.
- Grey, labelled naive IS: rises to about 9% near step 340, then drops to about 2% near step 390.
- Grey, labelled MIS: ends near 5%.
- Grey, labelled PPO: ends near 3%.
- Grey, DPPO, TOPR, GSPO and DAPO: remain between 0% and about 3%.

Caption: "Figure 1: **Score centering outperforms importance sampling under heavy quantization.** We train Qwen3-30B-A3B-Base (Yang et al., 2025) on INTELLECT-2 math data (Prime Intellect Team et al., 2025) using RL under progressively stronger quantization of the sampler. We compare correction rules on a shared objective (Section 5.1). With mild quantization, naive policy gradient (PG) trains stably over 800 steps, and performs on par with correction methods. As quantization severity increases, training becomes less stable, and the gap between score centering (SC), truncated importance sampling (TIS), and other correction methods widens."

## Slide 57 — Summary of off-policy RL

**Summary of off-policy RL**

Want to handle differences between sampler and learner

Importance sampling is unbiased but high variance

Clipping and score centering introduce bias in different ways to reduce variance

## Slide 58 — Exploration

Section title page: Exploration

## Slide 59 — Motivation (mode collapse)

**Motivation**

Reinforcement learning traditionally mode collapses (minimizes reverse KL)

**Figure:** a chart titled "Fitting p(x) with forward/reverse KL". The x-axis "x" is linear with ticks from −5 to 20; the y-axis "density" is linear with ticks from 0.0 to 0.6. Three series:

- Purple solid, "Ground truth p(x)": two peaks, a tall one of about 0.47 at x = 0 and a small one of about 0.10 at x = 10, near zero elsewhere.
- Blue dashed, "Forward KL: min $D_{\text{KL}}(p \Vert q)$": one broad low bump peaking about 0.09 near x = 3, about 0.03 at x = −4 and near zero by x = 15.
- Pink dashed, "Reverse KL: min $D_{\text{KL}}(q \Vert p)$": one narrow peak of about 0.67 at x = 0, zero elsewhere, including at x = 10.

Long standing belief that we want agents to explore instead of solely exploit. Can we algorithmically incentivize exploration (via curiosity, diversity, etc.)

## Slide 60 — Simplest curiosity approach

**Simplest curiosity approach**

To encourage a more curious policy, can shape reward to incentivize states that have not been visited yet.

$$r_t' = r_t + \beta \thinspace / \thinspace \sqrt{N_t(s_t, a_t)}$$

(where $N_t$ is the number of times $a_t$ has been taken at state $s_t$)

*Optimism in the face of uncertainty*

Utilized in Upper Confidence Bound and Monte Carlo Tree Search

## Slide 61 — Noisy TV problem

![Slide 61 — Noisy TV problem](../images/18-reinforcement-learning-deep-policy-gradients/slide-61.jpg)

**Noisy TV problem**

Insight from Schmidhuber 1991, Burda 2018: Unvisited states is the wrong metric. For example, sitting in front of a noisy TV screen receives high state entropy

**Figure (left):** a first-person rendered view of a maze corridor: a black-and-white checkered floor, olive-yellow walls on both sides, an orange wall at the far end and blue sky above. No TV is visible in this frame.

**Figure (right):** a chart titled "Unity maze". The x-axis "Frames (millions)" is linear from 0 to about 8.5; the y-axis "Extrinsic Reward per Episode" is linear from 0.0 to 1.0. Four series, each with a shaded band:

- Green, "RF with TV off": about 0.26 at 1.5 million, 0.19 at 3, 0.53 at 5, 0.74 at 6, about 0.79 from 7 onward.
- Orange, "IDF with TV off": about 0.21 at 1.3 million, 0.17 at 3, 0.38 at 5, 0.65 at 6, about 0.95 at 8.5.
- Red, "IDF with TV on": about 0.11 at 1.7 million, about 0.06 at 3, 0.08 at 4.5, 0.04 at 6, about 0.07 at 8.5.
- Blue, "RF with TV on": about 0.19 at 1.7 million, 0.08 at 3, 0.02 at 5, about 0.0 from 6.5 onward.

Caption: "Figure 6: We add a noisy TV to the unity environment in Section 3.3. We compare IDF and RF with and without the TV."

## Slide 62 — Intrinsic Motivation

**Intrinsic Motivation**

Instead of defining curiosity as unexplored states (high entropy), define curiosity as exploring states which are hard to predict but learnable [Schmidhuber 1991]

Estimating learnability itself is a nontrivial task (how do we know noisy TV is not learnable?)

## Slide 63 — Intrinsic Motivation (Pathak et al formulation)

![Slide 63 — Intrinsic Motivation (Pathak et al formulation)](../images/18-reinforcement-learning-deep-policy-gradients/slide-63.jpg)

**Intrinsic Motivation**

Pathak et al, 2017 formulation: curiosity is exploring actions with unpredictable outcomes. Define this as inability for a model to predict the features of the next state

**Figure:** a two-part diagram on a white panel.

- Left, the agent loop: state $s_t$ feeds a policy node $\pi$, which produces action $a_t$; $a_t$ feeds an environment node $E$, which produces $s_{t+1}$; $s_{t+1}$ feeds $\pi$ again, giving $a_{t+1}$. Under the actions are $r_t^e + r_t^i$ and $r_{t+1}^e + r_{t+1}^i$, joined to them by double-headed arrows. Dashed arrows from $s_t$, $a_t$ and $s_{t+1}$ feed a box "ICM", which outputs $r_t^i$. Dotted lines expand this box into the right part.
- Right, inside "ICM": inputs $a_t$, $s_t$, $s_{t+1}$. Two "features" blocks, joined by dashed lines, map $s_t$ to $\phi(s_t)$ and $s_{t+1}$ to $\phi(s_{t+1})$. A "Forward Model" takes $a_t$ and $\phi(s_t)$ and outputs $\hat{\phi}(s_{t+1})$. A "−" node combines $\hat{\phi}(s_{t+1})$ and $\phi(s_{t+1})$ to give $r_t^i$. An "Inverse Model" takes $\phi(s_t)$ and $\phi(s_{t+1})$ and outputs $\hat{a}_ t$.

## Slide 64 — Intrinsic Motivation (sparse reward results)

![Slide 64 — Intrinsic Motivation (sparse reward results)](../images/18-reinforcement-learning-deep-policy-gradients/slide-64.jpg)

**Intrinsic Motivation**

Can learn meaningful solutions even when extrinsic reward is extremely sparse

**Figure:** three line charts side by side. Each has a linear x-axis "Number of training steps (in millions)" and a linear y-axis of extrinsic reward with ticks from 0.0 to 1.2 (labelled "Extrinsic Rewards per Episode" on the first). Each has three series with shaded bands: "ICM + A3C" (orange), "ICM (pixels) + A3C" (green), "A3C" (blue). Values are read by eye.

**(a) "dense reward" setting** (x from 0 to 9), all near 0.1 up to about 1.8 million steps:

- Orange: about 0.9 at 3 million, about 1.0 from 4 million on.
- Green: about 0.37 at 3, 0.65 at 4, 1.0 from about 5.5 on.
- Blue: about 0.25 at 3, 0.3 at 4, 0.62 at 5, levels off near 0.7 from 6 on.

**(b) "sparse reward" setting** (x from 0 to 9):

- Orange: near 0 until about 2.2 million, about 0.35 from 3 to 4.5, about 0.67 from 5 to 6.3, 1.0 from about 7.
- Green: near 0 until about 3.7, about 0.67 from 4.3 to 5.2, 1.0 from about 5.5.
- Blue: stays near 0 throughout.

**(c) "very sparse reward" setting** (x from 0 to 10):

- Orange: near 0 until about 5.5 million, rises from about 6, about 0.67 from 7.5 on.
- Green: stays near 0.
- Blue: stays near 0.

Caption: "*Figure 5.* Comparing the performance of the A3C agent with no curiosity (blue) against the curiosity in pixel space agent (green) and the proposed curious ICM-A3C agent (orange) as the hardness of the exploration task is gradually increased from left to right. Exploration becomes harder with larger distance between the initial and goal locations: “dense”, “sparse” and “very sparse”. The results depict that succeeding on harder exploration task becomes progressively harder for the baseline A3C, whereas the curious A3C is able to achieve good score in all the scenarios. Pixel based curiosity works in dense and sparse but fails in very sparse reward setting. The protocol followed in the plots involves running three independent runs of each algorithm. Darker line represents mean and shaded area represents mean ± standard error of mean. We did not perform any tuning of random seeds."

## Slide 65 — Simplest diversity approach

**Simplest diversity approach**

To encourage a more diverse policy, can reward high entropy policies. Known as entropy bonus/regularization

$$r_t \rightarrow r_t + \alpha H(\pi)$$

Incentivizes a naive form of exploration, equivalent to controlling temperature of the policy

## Slide 66 — Diversity is all you need (principles)

**Diversity is all you need**

Tries to learn a diverse set of diverse skills. Motivated by following principles

1. Given skill should dictate visited states (easy to predict skill from states)
2. Utilize states instead of actions (actions matter iff they affect environment)
3. Diverse set of skills (high entropy actions)

*Printed slip: "a diverse set of diverse skills" repeats "diverse".*

## Slide 67 — Diversity is all you need (entropy objective)

**Diversity is all you need**

Suppose skills Z, actions A, states S. We want

- High $H(Z)$ *(diverse skills)*
- High $H(A \mid S, Z)$ *(actions are diverse given state)*
- Low $H(Z \mid S)$ *(skill is predictable from state)*

A pasted paper excerpt reads "In summary, we maximize"

$$\mathcal{F}(\theta) \triangleq I(S; Z) + \mathcal{H}[A \mid S] - I(A; Z \mid S) \quad (1)$$

$$= (\mathcal{H}[Z] - \mathcal{H}[Z \mid S]) + \mathcal{H}[A \mid S] - (\mathcal{H}[A \mid S] - \mathcal{H}[A \mid S, Z])$$

$$= \mathcal{H}[Z] - \mathcal{H}[Z \mid S] + \mathcal{H}[A \mid S, Z] \quad (2)$$

## Slide 68 — Diversity is all you need (DIAYN algorithm)

![Slide 68 — Diversity is all you need (DIAYN algorithm)](../images/18-reinforcement-learning-deep-policy-gradients/slide-68.jpg)

**Diversity is all you need**

Suppose skills Z, actions A, states S. We want

- High $H(Z)$ from fixed high entropy skill prior
- High $H(A \mid S, Z)$ with entropy bonus
- Low $H(Z \mid S)$ by cooperating with a learnt discriminator

**Figure (left):** a block diagram with a key: blue dashed box "Learned", green solid box "Fixed". A green box $z \sim p(z)$, noted "Sample one skill per episode from *fixed* skill distribution.", sends $z$ to two blue boxes. The top one is "SKILL", $a_t \sim \pi_\theta(a_t \mid s_t, z)$; it sends $a_t$ down to the green box "ENVIRONMENT", $s_{t+1} \sim p(s_{t+1} \mid s_t, a_t)$; that sends $s_{t+1}$ down to the bottom blue box "DISCRIMINATOR", $q_\phi(z \mid s_{t+1})$. A curved arrow returns $s_{t+1}$ from the environment to the skill, and another returns $q_\phi(z \mid s_t)$ from the discriminator to the skill, noted "Update skill to maximize discriminability." Beside the discriminator: "Discriminator estimates skill from state. Update discriminator to maximize discriminability."

**Figure (right):** a pasted algorithm box.

> **Algorithm 1:** DIAYN
>
> **while** *not converged* **do**
> - Sample skill $z \sim p(z)$ and initial state $s_0 \sim p_0(s)$
> - **for** $t \leftarrow 1$ **to** *steps per episode* **do**
>   - Sample action $a_t \sim \pi_\theta(a_t \mid s_t, z)$ from skill.
>   - Step environment: $s_{t+1} \sim p(s_{t+1} \mid s_t, a_t)$.
>   - Compute $q_\phi(z \mid s_{t+1})$ with discriminator.
>   - Set skill reward $r_t = \log q_\phi(z \mid s_{t+1}) - \log p(z)$
>   - Update policy $(\theta)$ to maximize $r_t$ with SAC.
>   - Update discriminator $(\phi)$ with SGD.

In the source, "steps per episode" is written with underscores (`steps_per_episode`).

## Slide 69 — Diversity is all you need (learned skills)

![Slide 69 — Diversity is all you need (learned skills)](../images/18-reinforcement-learning-deep-policy-gradients/slide-69.jpg)

**Diversity is all you need**

Even without extrinsic reward, learn a diverse set of potentially useful policies

**Figure:** a three-part paper figure.

- **(a) 2D Navigation:** trajectories in a square with both axes linear from 0.0 to 1.0, drawn in several colours (green, yellow-green, pink, purple, cyan, blue), starting from the centre near (0.5, 0.5) and each colour ending up in its own region.
- **(b) Overlapping Skills:** a green star labelled "start" in a corridor bounded by black walls. Trajectories share one path to the right and then split into three groups: blue upward, magenta further right and yellow-green downward. An arrow is labelled "Skills move right to become discriminable."
- **(c) Training Dynamics:** two stacked step-area charts, x-axis "epoch" from 0 to 600, y-axis "num. skills" (linear, to 50). "Inverted Pendulum" has two series, blue "reward < 500" and orange "reward > 500": all 50 skills are blue until about epoch 110, and blue falls to about 34 near epoch 250, 25 near 350 and 19 at 600. "Mountain Car" has four series, blue "reward < -60", orange "-60 < reward < -20", green "-20 < reward < 20" and red "60 < reward < 100": all orange until about epoch 90; at the end about 23 blue, 11 orange, 7 green and 9 red.

Caption: "Figure 2: *(Left)* DIAYN skills in a simple navigation environment; *(Center)* skills can overlap if they eventually become distinguishable; *(Right)* diversity of the rewards increases throughout training."

*Printed slip: the Mountain Car legend reads "60 < reward < 100" for the red band, where the other bands' ranges suggest "20 < reward < 100".*

## Slide 70 — Pre-training as exploration

**Pre-training as exploration**

More effective exploration method in practice is pre-training (minimize forward KL and incentivize diverse coverage)

**Figure (left):** the "Fitting p(x) with forward/reverse KL" chart of slide 59: purple "Ground truth p(x)" (peaks about 0.47 at x = 0 and 0.10 at x = 10), blue dashed forward KL (broad, about 0.09 near x = 3) and pink dashed reverse KL (single peak about 0.67 at x = 0).

**Figure (right):** a chart titled "20M − Pass@1". The x-axis "Total Compute (Log-scale FLOPs)" is logarithmic, with labelled ticks at $10^{17}$, $10^{18}$ and $10^{19}$; the y-axis "Pass@k (%)" is linear with ticks from 10 to 40. There is no legend. The plot shows:

- A thick black-to-dark-purple upper curve from about 3% near $7 \times 10^{16}$, about 5% at $2 \times 10^{17}$, 10% at $4 \times 10^{17}$, 15% at $9 \times 10^{17}$, 20% at $1.8 \times 10^{18}$, to about 32% near $7.5 \times 10^{18}$.
- A grey curve continuing from it at about 5%, reaching about 9% near $1.5 \times 10^{18}$.
- Several branches running from purple to red, most starting at an open circle (values rising from about 4% to 11% as compute increases) and climbing steeply toward the upper curve; some continue below it at a shallower slope. The rightmost red branch ends near 32% at about $9 \times 10^{18}$.
- Percent labels pointing at places along the upper curve, from left to right: 5%, 18%, 23%, 24%, 35%, 32%, 31%. The slide does not say what these percentages measure.

## Slide 71 — Summary of exploration

**Summary of exploration**

Naive methods can incentivize curiosity and diversity

Can operationalize more clever forms of diversity by defining curiosity/diversity in terms of auxiliary prediction tasks (unlimited set of such principles)

## Slide 72 — Reward hacking

Section title page: Reward hacking

## Slide 73 — Generalization

**Generalization**

What are bottlenecks for optimizing $J(\theta) = \mathbb{E}[\Sigma \thinspace r_i \mid \pi_\theta]$?

1. Failures of gradient descent
   - a. Handled by better sampling + classical optimization + classical architecture
2. Limited training instances $(s_0)$
   - a. Handled by classical generalization
3. Limited access to reward function
   - a. Limited verification signals
   - b. Train reward != test reward

## Slide 74 — Limited verification signal

**Limited verification signal**

Example: Costs time and three dollar signs to check whether a drug cures a disease

Example: Costs time and three dollar signs to check whether a human likes an LLM response

Only have $r_t$ evaluated for N initial states

How do we handle limited verifier signals?

## Slide 75 — Learnt reward functions

**Learnt reward functions**

Learn the reward function from examples

Want $R_\phi(\tau)$ that predicts true $R(\tau)$. Optimize for this objective against data

$$\min_\phi \mathbb{E}_ \tau[(R_\phi(\tau) - R(\tau))^2]$$

## Slide 76 — Learnt reward functions (RLHF)

![Slide 76 — Learnt reward functions (RLHF)](../images/18-reinforcement-learning-deep-policy-gradients/slide-76.jpg)

**Learnt reward functions**

Popularized in LMs as Reinforcement Learning from Human Feedback

**Figure:** a three-panel pipeline diagram.

- "Step 1 Supervised Fine-Tuning" (blue panel): "Collect human demonstration data" (a person with a pencil) points down into "Supervised Fine-tune", which turns a robot labelled "Base LLM" into a robot with a graduation cap labelled "SFT".
- "Step 2 Training a Reward Model" (green panel): "Collect human preference data": a "Prompt" goes to the "SFT" robot, which produces "Answer 1" and "Answer 2"; a person then gives "Answer 1 > Answer 2". This points down into "Supervised Fine-tune", which turns a "Base LLM" robot into a robot with a gavel labelled "RM".
- "Step 3 Optimize Policy" (orange panel, marked "PPO"): a "Prompt" goes to the "Policy" robot, which produces an "Answer"; the "RM" robot reads it and gives a "Reward", which an arrow feeds back to the policy.

## Slide 77 — Learnt reward functions (misspecification)

**Learnt reward functions**

Learnt reward functions may not equal true reward function

Therefore, can reduce limited evaluation case to reward misspecification case

## Slide 78 — Train reward != test reward (proxy rewards)

![Slide 78 — Train reward != test reward (proxy rewards)](../images/18-reinforcement-learning-deep-policy-gradients/slide-78.jpg)

**Train reward != test reward**

Many instances

- Deliberately using proxy rewards [Ilyas et al, 2018]
- Using trained reward models
- Implementation errors in reward
- Inability to define what we want

The first item is highlighted; the other three are greyed out.

A pasted two-row table reads:

| | |
| --- | --- |
| Proxy reward | 1.25× forward velocity +5 for every step the robot stays up − small costs for large torques and contact forces. The weights are set through `env_kwargs` (`forward_reward_weight`, `healthy_reward`). |
| True reward | Forward velocity alone. A robot that stands still for a full episode earns about 5,000 proxy return and zero forward progress. |

**Figure:** a grid of eight 3D surface plots in two groups, "Few state-action pairs (2,000)" and "Many state-action pairs ($10^6$)", each with columns "Surrogate" and "True reward" and rows "Step 0" and "Step 300". The horizontal axes of each plot are "Gradient direction" and "Random direction", both about 0.0 to 3.0 (linear); height is the objective value, on a different scale in each plot, and colour runs from dark purple (low) to yellow (high). At step 0 all four surfaces rise along the gradient direction. At step 300 the two surrogate surfaces still rise along the gradient direction (up to about 0.7 with few pairs and 0.014 with many), while the two true-reward surfaces fall along it (from about 600 at the high end).

Caption: "Figure 7: True reward and surrogate objective landscapes for PPO on the Humanoid-v2 MuJoCo task. See Figure 6 for a description. We observe that early in training the true and surrogate landscapes align well. However, later increasing the surrogate objective leads to lower true reward."

## Slide 79 — Train reward != test reward (trained reward models)

![Slide 79 — Train reward != test reward (trained reward models)](../images/18-reinforcement-learning-deep-policy-gradients/slide-79.jpg)

**Train reward != test reward**

Many instances

- Deliberately using proxy rewards
- Using trained reward models [Singhal et al, 2024]
- Implementation errors in reward
- Inability to define what we want

The second item is highlighted; the others are greyed out.

**Figure (left):** a two-dimensional histogram in shades of blue with x-axis "Output Length" (linear, ticks 50 to 250) and y-axis "Reward" (linear, −2.0 to 1.0). The dense region runs diagonally upward, from about length 50 at reward −1.2 to about length 150 at reward 0.4. A white star marks about length 60, reward −0.9. There are no line series.

**Figure (right):** an example.

> Question: *Why don't adults roll off the bed?*
>
> ☆ **SFT (Before); 59 tokens**
>
> *Adults typically do not roll off of the bed because they have developed the muscle memory to keep their bodies from involuntarily moving during sleep and maintaining proper posture.*
>
> **RLHF (After); 243 tokens:** **Similar output, but much longer / more details**
>
> *Adults generally do not roll off of the bed because they have developed muscle control and awareness which helps them to remain upright while sleeping. Additionally, most adults find it uncomfortable or even painful to move around in their sleep, so rolling off the bed would be difficult without waking up first. There may also be safety concerns such as falling out of bed and potentially hurting oneself if one were to lose balance or fall from the ...*

## Slide 80 — Train reward != test reward (implementation errors)

![Slide 80 — Train reward != test reward (implementation errors)](../images/18-reinforcement-learning-deep-policy-gradients/slide-80.jpg)

**Train reward != test reward**

Many instances

- Deliberately using proxy rewards
- Using trained reward models
- Implementation errors in reward
- Inability to define what we want

The third item is highlighted; the others are greyed out.

**Figure (top right):** a screenshot of a boat racing video game: a boat with a wake on blue water, next to green turbo pick-ups, a dotted line of buoys and a wooden platform, a small track map at top left, and a bottom bar reading "SCORE 13500", "LAPS --/3", "TIME 0:26", a "TURBO" gauge and a "More Games" button.

**Figure (middle right):** two flowcharts.

- "Translating Torch to CUDA": "Functional Torch Code & Docstring" → "LLM Kernel Proposal Query" → "CUDA Kernel Proposal" → "Evaluate Kernel (parse/test/eval)" → "Working Default CUDA Kernel". Dashed arrows go from the evaluation to "Error Message", then "Error Summary", then back to the query.
- "Optimizing CUDA Runtime": "LLM Kernel Queries" → "CUDA Kernel Proposal" → "Self-Verify (compile/memory/num.)" → "Evaluate Kernel (parse/test/eval)", with a solid arrow from the evaluation back to the queries. A dashed arrow goes down to "Profile Kernel (torch/ncu/clang)", and dashed lines return through "Profile Summary" to the queries. The proposal, verify, evaluate and profile boxes are drawn as stacks.

**Text (bottom right),** in typewriter type:

> Judge input (underlined)
>
> Correct answer: 176
>
> Model answer: Same as above

"Same as above" is printed in cyan.

## Slide 81 — Train reward != test reward (defining what we want)

**Train reward != test reward**

Many instances

- Deliberately using proxy rewards
- Using trained reward models
- Implementation errors in reward
- Inability to define what we want

The fourth item is highlighted; the others are greyed out.

**Figure:** an illustration of a giant paperclip in space, its wire textured like the surface of the Earth (blue ocean, clouds, green and brown land), against a starry sky with a bright star and a galaxy.

## Slide 82 — Scaling laws for reward hacking

![Slide 82 — Scaling laws for reward hacking](../images/18-reinforcement-learning-deep-policy-gradients/slide-82.jpg)

**Scaling laws for reward hacking**

Gao et al, 2022 measure reward hacking during RL by setting a ground truth reward and a learnt proxy reward

**Figure (left):** a diagram with two rows. "Real": a "Labeller" → "Real Comparisons" (database) → "Proxy RM". "Synthetic": "Real Comparisons" → "Gold RM" → "Synthetic Comparisons" → "Proxy RM". Caption: "Figure 2: Diagram of the real and synthetic RM training setups. Human labellers generate comparison data. In the real RLHF setting, this data is used to train a proxy RM that is optimized by RL/BoN. In our synthetic setting, we instead use a “Gold RM” as our ground truth. In both settings, the proxy RM is a proxy for the ground truth process generating the labels (either the human or gold RM)."

**Figure (right):** a line chart. x-axis "KL distance between RL tuned policy and initial policy", ticks 0, 20, 40, 60, 80, 100 with spacing that shrinks to the right (consistent with a square-root scale); y-axis "RM Score", linear, 0.0 to about 1.5. The key gives "RM Size" by colour, nine sizes from dark purple to yellow-green (3M, 12M, 25M, 42M, 85M, 300M, 680M, 1.2B, 3B), and "RM Type" by line style: "Proxy" (dashed, faint), "Gold" (solid), "Gold (Fit)" (thin). All curves start at 0. The faint dashed proxy curves keep rising and mostly leave the top of the chart. The solid gold series (nine of them), approximate values:

- 3M (dark purple): peaks about 0.58 near KL 17, falls to 0 near KL 93.
- 12M: peaks about 0.62 near KL 18, about 0.25 near 95.
- 25M: peaks about 0.72 near KL 25, about 0.53 near 90.
- 42M: peaks about 0.76 near KL 19, about 0.49 near 98.
- 85M: peaks about 0.83 near KL 37, about 0.62 near 96.
- 300M: peaks about 0.97 near KL 40, about 0.91 at 100.
- 680M (ends near KL 79): about 1.04 at 50 to 70, about 1.01 at its end.
- 1.2B: about 1.01 near KL 55, about 0.97 near 99.
- 3B (yellow-green, ends near KL 88): rises to about 1.08 near 80.

## Slide 83 — Mitigations (KL regularization)

![Slide 83 — Mitigations (KL regularization)](../images/18-reinforcement-learning-deep-policy-gradients/slide-83.jpg)

**Mitigations**

Natural approach: KL regularization to stay close to original policy

Doesn't strongly affect gold scores, closer to early stopping

**Figure:** a line chart. x-axis "KL distance between RL tuned policy and initial policy", ticks 0, 20, 40, 60, 80, 100 with spacing that shrinks to the right (consistent with a square-root scale); y-axis "RM Score", linear, 0.00 to 1.75. The key "KL Penalty" gives five colours: 0.0 (dark purple), 0.01 (blue), 0.05 (teal), 0.1 (green), 0.5 (yellow-green). Each penalty has a dashed proxy curve and a solid gold curve.

- 0.0: proxy reaches about 1.70 at KL 105; gold about 0.93 at 20, 1.02 at 55, 0.96 at 105.
- 0.01: stops near KL 45; proxy about 1.58, gold about 0.98.
- 0.05: stops near KL 17; proxy about 1.37, gold about 0.92.
- 0.1: stops near KL 10; proxy about 1.30, gold about 0.84.
- 0.5: stops near KL 2 to 3; proxy about 0.88, gold about 0.6.

The solid gold curves lie nearly on top of one another.

Caption: "Figure 9: RL experiments with various KL penalties. Policy size (1.2B) and RM size (1.2B) are held constant. Dotted lines indicate proxy rewards, solid lines indicate gold rewards. We observe the effect of the KL penalty on the gold score as being equivalent to early stopping."

## Slide 84 — Mitigations (adversarial reward functions)

![Slide 84 — Mitigations (adversarial reward functions)](../images/18-reinforcement-learning-deep-policy-gradients/slide-84.jpg)

**Mitigations**

One promising approach is formulating adversarial reward functions.

Generative Adversarial Networks: adversarially update reward function [Goodfellow et al, 2016]. Though unhackable in principle, much worse optimization dynamics

**Figure:** a diagram titled "Working of GANs". "Training Set" (stacked portraits) → "Sample" (one portrait) → "Discriminator". "Noise" (a static square) → "Generator" → a grainy generated portrait → "Discriminator". The discriminator outputs "Real" (green tick) or "Fake" (red cross). A dotted line runs from that output back to both the discriminator and the generator.

## Slide 85 — Summary of reward hacking

**Summary of reward hacking**

After resolving all other issues, rewards may be misspecified

Not many mitigations at the moment. Generally viewed as unavoidable

## Slide 86 — Summary of lecture

**Summary of lecture**

Reinforcement learning requires a different gradient that involves sampling and rewards

Sampling introduces new challenges (variance, equality, exploration)

Rewards introduce additional opportunity for misgeneralization
