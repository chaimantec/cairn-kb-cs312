# Memory capacity of sequence models

How much of what a model has read can it still use? Attention keeps everything. A recurrent model has a state of fixed size and must compress. This page collects what Lecture 8 says about the limits. Hashimoto calls it the fuzziest and least formalized part of the subject (≈1:16:48). Sources: [Lecture 8](11-time-mixing-lstms-attention-ssms.md), to which the slides and times below belong unless another is named, and [Lecture 9](13-depth-vs-width-transformer-bottlenecks.md).

## Three kinds of memory

| State | Models | Size | How it grows |
| --- | --- | --- | --- |
| Vector | RNN, LSTM, GRU | $d$ | only with the network, at quadratic compute |
| Matrix | linear attention, DeltaNet, Mamba-2 | $d \times N$ | $N$ can be chosen separately |
| KV cache | attention | $2dt$ after $t$ tokens | with every token read |

(Slide 47, ≈1:03:39–1:04:27.)

![Slide 47 — Capacity for different types of state](../raw/images/11-time-mixing-lstms-attention-ssms/slide-47.png)

*Lecture 8, slide 47 — vector, matrix and cache; only the cache grows with time. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

**The upper limit** is simple accounting: a state of $N$ numbers holds at most $N$ numbers (slide 53). In a 2017 study, tuned recurrent networks of every type reached it, at about one number per unit, plus about 3 to 5 bits of task information per parameter. The types differed in how easy they were to train, not in what they could hold (slide 48, ≈1:10:33–1:11:18).

## Signal and interference

Matrix states usually stay below that limit, because they are read linearly. If the state is $S = \sum_i v_i k_i^\top$, reading with key $k_j$ gives (slide 49, ≈1:12:06)

$$S k_j = v_j (k_j^\top k_j) + \sum_{i \ne j} v_i (k_i^\top k_j)$$

that is, the wanted value plus **interference** from every key that is not orthogonal to $k_j$. With $d_k$-dimensional keys, up to $d_k$ orthogonal ones fit perfectly. Beyond that they disturb each other, and it matters most when similar keys hold different values (≈1:02:07–1:02:54).

With random keys of size $d_k = 64$, the number of pairs at which interference equals signal is about 64 for linear attention, 128 for the best possible linear store, and an estimated 1.2 million for softmax attention (slide 50, ≈1:12:51–1:13:41). Nonlinear read-outs separate many more keys. The softmax also has a cache that keeps
every pair, so the comparison counts pairs and not bytes.

![Slide 50 — How many memories fit?](../raw/images/11-time-mixing-lstms-attention-ssms/slide-50.png)

*Lecture 8, slide 50 — interference over signal, on log scales: linear stores (green, grey) reach 1 at 64 to 128 pairs, softmax (blue) stays far below. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

## Measured on tasks

- **Copying and look-up.** Transformers learn to copy strings from under a tenth of the examples an SSM needs, and generalize to longer ones. A pre-trained Mamba copies worse even when its perplexity is equal (slide 46, ≈1:09:00–1:09:48).
- **MQAR**, recalling several values by key, plots accuracy against bytes of state. Mamba and the linear-attention model Based give the best accuracy for their size, sliding windows and the convolutional Hyena need far more, and full attention is perfect but large (slide 51, ≈1:14:27–1:15:16).

![Slide 51 — A modern take on probing-based capacity measures](../raw/images/11-time-mixing-lstms-attention-ssms/slide-51.jpg)

*Lecture 8, slide 51 — recall accuracy against state size in bytes (log scale), with the task and the model types explained below. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

## What can be proved

Lecture 9 adds the theory (slide 43, ≈1:04:19–1:05:52). To average $q$ items that are named only at the end of a sequence of length $N$, a recurrent model needs $\Omega(N)$ bits of state, because any item might be asked for. Attention needs only a rank of about $q \log N$. Repeating a string is the same story: attention looks it up, and a recurrent
model must have stored all of it. More on [what sequence models can compute](what-sequence-models-can-compute.md).

## Two cautions

- **Tune the learning rate finely.** On MQAR with sequence length 512, attention trains over a wide range, while Mamba at width 512 succeeds only at 0.0002 and 0.0003. A coarse grid would report that it cannot do the task. Capacity should mean the best result (slide 52, ≈1:16:01–1:16:48). This is the course's standard warning about
  [untuned comparisons](hyperparameter-tuning.md).
- **Do not trust one toy task.** Papers have been optimized to do well on these probes, and that need not carry over to real use (≈1:16:01).

![Slide 52 — Pitfalls in probe based capacity measures](../raw/images/11-time-mixing-lstms-attention-ssms/slide-52.jpg)

*Lecture 8, slide 52 — Mamba (orange) works only in a narrow window that falls between the dashed lines of a typical grid. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

## Related pages

[What sequence models can compute](what-sequence-models-can-compute.md) · [Linear attention and state space models](linear-attention-and-state-space-models.md) · [Recurrent networks](recurrent-networks.md) · [Attention and attention sinks](attention-and-attention-sinks.md) · [Learning-rate sweeps](learning-rate-sweeps.md) · [Hyperparameter tuning](hyperparameter-tuning.md)
