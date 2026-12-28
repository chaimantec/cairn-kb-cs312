# The d8 model organism

"d8" is the small language model that every experiment in the course starts from. Hashimoto calls it a
*model organism*: like yeast in biology, it is simple enough to understand completely, and like yeast it is
not the thing you ultimately care about (≈15:32–16:18). Source:
[Lecture 1](01-intro-deep-learning-by-prediction.md); slide numbers are PDF pages.

## At a glance

- **Model:** an 8-layer Llama-style transformer with about 35M parameters (Lecture 1, slide 43). Kotha says 30
  million aloud (≈43:16).
- **Training:** 600,000 sequences of 1024 tokens, about 600 million tokens, in batches of 64. That works out
  to 9,375 optimizer steps, which Kotha rounds to 10,000 (≈48:42).
- **Cost:** about 10 minutes on one H100 GPU. The slide says 0.50 dollars; Kotha updates it to around 1
  dollar, because more metrics are now logged (≈43:16).
- **Result to remember:** a final validation loss of about **2.93** at the default learning rate, 0.003
  (≈49:27). Random guessing is about 8 ([Lecture 5](07-loss-landscapes-basins-river-valleys-saddle-points.md), ≈8:38).

## Default configuration

Transcribed from the table on slide 43 of Lecture 1.

| Hyperparameter | Default | Notes |
| --- | --- | --- |
| **Optimizer** | | |
| `learning_rate` | 0.003 | peak learning rate |
| `optimizer_name` | `adamw` | `adamw` or `sgd` |
| `beta1` | 0.9 | Adam $\beta_1$ (momentum) |
| `beta2` | 0.95 | Adam $\beta_2$ |
| `lr_schedule` | `linear` | `linear`, `cos`, `constant`, or `wsd<frac>` (e.g. `wsd0.2`: stable, then linear decay over the last 20%) |
| `warmup_percent` | 0.01 | linear warmup, as a fraction of total steps |
| `weight_decay` | 0.1 | masked: no decay on embeddings, norms or biases |
| `grad_norm` | 1.0 | gradient-clipping threshold; `None` disables it |
| **Data** | | |
| `num_train_sequences` | 600,000 | training horizon; each sequence is 1024 tokens |
| `num_epochs` | 1.0 | fractional values allowed; more than 1 repeats data |
| `batch_size` | 64 | sequences per optimizer step |
| context length | 1024 | fixed by the preprocessed dataset |
| `data_seed` | 42 | shuffle order of training sequences |
| **Model** | | |
| depth (`d4`–`d18`) | `d8` | layers = depth, hidden = $64 \times$ depth, heads = hidden / 64, MLP = $3.5 \times$ hidden, `head_dim` = 64, `vocab_size` = 4096 |
| `qk_norm` | true | normalize queries and keys before attention dot products |
| `tie_word_embeddings` | false | share input and output embedding weights when true |
| `model_seed` | 42 | initialization randomness |
| `dropout` | 0.0 | shared attention and residual-branch dropout probability |
| **Systems** | | |
| `num_micro_batches` | 1 | gradient accumulation chunks per step; usually only needed above batch size 256 |
| `deterministic` | false | request deterministic PyTorch behavior when possible |
| `precision` | `mp` | `mp`, `bf16` or `fp32` |

The name gives the depth, and the ladder from d4 to d18 grows width along with it. By the rule in the
table, d8 has a hidden size of 512 and 8 attention heads. Slide 45 of Lecture 1 describes this as training deeper models
"with a fixed aspect ratio".

![Slide 45 — Default architecture](../raw/images/01-intro-deep-learning-by-prediction/slide-45.png)

*Slide 45 — the default architecture, read from bottom to top; the block in the middle repeats eight times. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

## Architecture

The details follow Meta's Llama models (≈44:49). Tokens are embedded as vectors, pass through eight identical
layers, and are mapped by an unembedding layer and softmax to a distribution over the next token (Lecture 1, slide 45).
Each layer contains

- **attention**, which mixes information across tokens, with rotary position embeddings (RoPE) and
  normalized queries and keys;
- an **MLP** with a SwiGLU activation, which computes on each token separately;
- **residual connections** and **prenorm** (RMS norm before the attention and before the MLP), which Kotha
  describes as "stability tricks" (≈45:34).

What each of these is worth is measured on [component ablations](component-ablations.md).

## Objective

The model $Q_\theta$ with parameters $\theta$ gives a sequence $x$ the likelihood
$\prod_i Q_\theta(x_i \mid x_{\lt i})$, one factor per token given the tokens before it. The loss is the
expected negative log-likelihood of samples from the data distribution $P$ (Lecture 1, slide 44, ≈44:02).

$$L(\theta) = \mathbb{E}_ {x \sim P} \left[ - \sum_i \log Q_\theta(x_i \mid x_{\lt i}) \right]$$

It is divided by the sequence length, so reported losses are per token, usually on held-out validation data.

## Optimization

The basic step is gradient descent, where $\alpha$ is the learning rate (≈46:22).

$$\theta_{t+1} = \theta_t - \alpha \nabla_\theta L(\theta)$$

In practice the optimizer is AdamW with batches of 64 sequences. The learning rate warms up quickly and then
decays linearly to the end of training. Weight decay and gradient clipping add stability (Lecture 1, slide 46, ≈47:09).
The one-dimensional loss curve drawn there is labelled as not to be trusted. AdamW's update is written out on
[optimizers](optimizers.md), and [weight decay and the effective learning rate](weight-decay-and-effective-learning-rate.md) explains what the decay does.
The default 1% warmup turned out to be shorter than the best for this model, about 20-30%; see
[warmup and learning-rate schedules](warmup-and-schedules.md).

![Slide 46 — Default optimization](../raw/images/01-intro-deep-learning-by-prediction/slide-46.jpg)

*Slide 46 — one gradient-descent step on a schematic loss curve that the slide itself says not to trust. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

## Data

The text is DCLM, curated from web crawls (Lecture 1, slide 47, ≈47:09). The figure reproduced there shows how much curation that is:
only 1.4% of the original documents survive into DCLM-Baseline, after heuristic cleaning (19.9% left),
deduplication (13.7% left) and a model-based filter. For the course the text is encoded with 4096 tokens,
concatenated and cut into 1024-token sequences. Assignments almost never change the data (≈47:56). The exception is the generalization assignment, which trains on 30M tokens of DNA ([Lecture 10](15-regularization-fine-tuning-limited-data.md), ≈22:29–23:15). There d8 has a vocabulary of 19, its defaults are 32 epochs, peak learning rate 0.003 and weight decay 3.2, and its loss is about 1.262, not 2.93 ([Quiz 6 review](17-dropout-learning-rate-schedules-ema-quiz.md), quiz paper, page 1, and slide 50). Whether such heavy filtering is right when data is scarce is a subject of [Lecture 11](16-compression-description-length-generalization.md); see [data filtering and augmentation](data-filtering-and-augmentation.md).

![Slide 47 — Default data (fixed)](../raw/images/01-intro-deep-learning-by-prediction/slide-47.jpg)

*Slide 47 — how DCLM is filtered: 1.4% of the original documents reach DCLM-Baseline. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

## What it is and is not good for

The setting "is not perfect": it does not show every aspect of large-scale training, still less other kinds
of deep learning (≈43:16). Two safeguards are built in. Scaling laws let small runs predict larger ones; see
[scaling laws](scaling-laws.md). And the final part of the course moves to a different modality, so that
students find out which of their intuitions were only about this model (≈16:18).

Hashimoto adds a warning in Lecture 2: not every effect reported in papers appears in this small system, so check it
here before relying on it (Lecture 2, ≈0:05–0:52). Its run-to-run standard deviation is not given in the lectures so far;
measuring it is part of Assignment 1 (Lecture 2, ≈49:44).

## Related pages

[Rank bottlenecks](rank-bottlenecks.md) · [Depth versus width](depth-versus-width.md) · [Hyperparameter tuning](hyperparameter-tuning.md) · [Learning-rate sweeps](learning-rate-sweeps.md) · [Residual connections](residual-connections.md) ·
[Prediction as understanding](prediction-as-understanding.md)
