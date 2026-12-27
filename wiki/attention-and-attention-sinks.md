# Attention and attention sinks

Attention lets every position read directly from every earlier one. It is very good at finding and averaging information and strangely bad at doing nothing, and that weakness explains the odd behaviour known as the *attention sink*. Sources: [Lecture 8](11-time-mixing-lstms-attention-ssms.md), to which the slides and times below belong unless another is named, and [Lecture 9](13-depth-vs-width-transformer-bottlenecks.md).

## What attention computes

$$y_t = \sum_{s \le t} A_{ts} v_s, \qquad A_{ts} = \frac{e^{q_t \cdot k_s / \sqrt{d}}}{\sum_{r \le t} e^{q_t \cdot k_r / \sqrt{d}}}$$

The output $y_t$ is an average of the values $v_s$ of past positions, weighted by how well the query $q_t$ matches each key $k_s$; $d$ is their size (slide 26, ≈37:17). The weights are never negative and sum to 1. One way to see it: start with a plain average of all past vectors, then let the content decide the weights (≈48:55–49:42).

**Why it replaced recurrence.** A deep network has to process in sequence, but a text does not. Attention connects any two positions in one step, so there is no long path for the signal to die on (≈34:13–34:59). The price is a cost that grows with the square of the length (≈38:04).

## Three things a layer may want

| | Example | Softmax attention |
| --- | --- | --- |
| Sharp retrieval | look up the name at position 7 | easy |
| Averaging | is this a movie review? | easy |
| No-op | nothing needed from the past | impossible directly |

(Slide 27, ≈38:52–40:24.) A no-op is a normal wish. After a few layers, the residual stream of a token already contains what it needs, and only the MLP still has work to do (≈39:39–40:24).

![Slide 27 — What do we want to mix?](../raw/images/11-time-mixing-lstms-attention-ssms/slide-27.png)

*Lecture 8, slide 27 — softmax can produce the first two patterns but not the empty third one, because its weights must sum to 1. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

**The scores have low rank.** Each head's score matrix has rank at most the head size, 64 in the d8 model. That is plenty for pointing at one or two positions, and too little only for random, diffuse patterns (Lecture 9, slide 41, ≈1:01:15–1:02:01). See [rank bottlenecks](rank-bottlenecks.md#attention-low-rank-small-harm).

## The sink

A trained model finds a way around this: it picks a token that carries nothing and sends its attention there. In BERT it is the separator [SEP] (slide 28, ≈40:24–41:11). In language models it is the first token, whose value is close to zero, from about the third layer on (slide 31, ≈42:43–43:30).

![Slide 31 — Attention sink (2023)](../raw/images/11-time-mixing-lstms-attention-ssms/slide-31.jpg)

*Lecture 8, slide 31 — a normal pattern in layer 0, then a dark red first column: the sink. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

Three consequences:

- **You cannot evict the first token.** With a sliding window over the KV cache, perplexity jumps to 5,158. If the first tokens are kept, it is 5.40 (slide 32, ≈43:30–44:15).
- **Massive activations.** A few coordinates of the first token reach values around 1,000 and swamp whatever later layers add. Its key therefore looks the same at every layer, which makes it easy to attend to (slide 33, ≈44:15–45:03).
- **Many heads look idle.** In a translation model, 38 of 48 heads could be removed for 0.15 BLEU (slide 29, ≈41:11). Hashimoto reads much of this as heads doing no-ops (≈41:56). Other heads are vital, such as the *induction heads* that copy earlier patterns (slide 30).

**Seen in a gradient.** In the [Quiz 4 review](12-architecture-stability-depth-time-quiz.md#q3-rnns-and-transformers-across-time), the transformer's
gradient of the last target's loss with respect to each input is about ten times larger at the first position than elsewhere: "that's
because there's an attention sink over there" (Quiz 4 review, slide 20, ≈13:14).

## The cause and the repairs

It is the normalization. A softmax gives a sink, and so does a sigmoid divided by its sum. A sigmoid that is not normalized has almost none (18.2% and 30.2% against 0.4%), at nearly the same loss (slide 34, ≈45:50–47:21). The repairs all allow the total to be less than 1, or give it a harmless place to go (slide 35, ≈47:21–48:09):

- a **sink logit**, an extra term in the softmax's denominator (gpt-oss);
- a learnable **sink token** with value 0;
- **sigmoid attention**, without normalization;
- **gated attention**, a gate on attention like an LSTM's input gate (Qwen3), which takes the sink from 46.7% to 4.8%.

**Does removing sinks improve the model?** Not clearly. Without normalization the loss is 3.70 against 3.73 in the small model and 3.10 against 3.07 at 1B parameters. Hashimoto does not consider sinks critical to performance, while a second instructor argues for building in explicitly what the model does anyway, and expects gated attention to help
(≈49:42–51:14). The course's Assignment 4 has students try it (≈48:55). One large run in Lecture 2 shows a new risk: the norm of its attention gates grew without limit, see [debugging training](debugging-training.md).

## Related pages

[Rank bottlenecks](rank-bottlenecks.md) · [What sequence models can compute](what-sequence-models-can-compute.md) · [Linear attention and state space models](linear-attention-and-state-space-models.md) · [Recurrent networks](recurrent-networks.md) · [Memory capacity of sequence models](sequence-memory-capacity.md) · [Hyper-connections and attention residuals](hyper-connections-and-attention-residuals.md) · [Component ablations](component-ablations.md)
