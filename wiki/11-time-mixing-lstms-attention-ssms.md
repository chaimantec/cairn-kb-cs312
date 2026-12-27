# Lecture 8 — Time Mixing: LSTMs, Attention & SSMs

Tatsunori Hashimoto, Stanford CS312, Fall 2026 (Tuesday, October 27) ·
[video](https://www.youtube.com/watch?v=9lrkGaHZbJk) (80 min) ·
[slides (PDF)](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf) ·
[slide-by-slide text](../raw/slides/11-time-mixing-lstms-attention-ssms.md) ·
[transcript](../raw/transcripts/11-time-mixing-lstms-attention-ssms.md)

**What this lecture establishes.** [Lecture 7](10-signal-propagation-residual-connections.md) asked how signals survive many layers. This lecture asks how information travels across a long *sequence*. The first answers look the same: recurrent networks have exploding and vanishing gradients, and the LSTM fixes them with what is
in effect a residual connection through time. Then the two subjects part. Every position brings a new input that must not be lost, so a sequence model also has to choose what to read (**mixing**) and has a limit on how much it can remember (**capacity**). Attention solves the first problem with direct connections, at a cost that is
quadratic in length. State space models such as Mamba-2 and the Gated DeltaNet try to get close to attention at linear cost, and current models combine the two.

This is the course's Lecture 8 and the eleventh recording in the catalog. The deck prints no slide numbers, so "slide N" means PDF page N. Timestamps (≈M:SS) point into the video and the [transcript](../raw/transcripts/11-time-mixing-lstms-attention-ssms.md). The results come from published papers with other models, not from the course's own
[d8 model](d8-model-organism.md). Hashimoto closes by calling state-based models "still a work in progress" (≈1:19:52), so expect less settled answers than in earlier lectures.

## Contents

1. [Left over from Lecture 7: attention residuals](#left-over-from-lecture-7-attention-residuals)
2. [Why time is not just another depth](#why-time-is-not-just-another-depth)
3. [Three questions: retention, mixing, capacity](#three-questions-retention-mixing-capacity)
4. [Part 1: recurrent networks and why they fail](#part-1-recurrent-networks-and-why-they-fail)
5. [The LSTM: a residual connection in time](#the-lstm-a-residual-connection-in-time)
6. [The GRU, and what actually matters](#the-gru-and-what-actually-matters)
7. [Attention: skip the path altogether](#attention-skip-the-path-altogether)
8. [Part 2: what attention can and cannot mix](#part-2-what-attention-can-and-cannot-mix)
9. [Attention sinks](#attention-sinks)
10. [Fixing the sink](#fixing-the-sink)
11. [Linear attention: moving the parentheses](#linear-attention-moving-the-parentheses)
12. [Mamba-2 and the Gated DeltaNet](#mamba-2-and-the-gated-deltanet)
13. [Mixing compared](#mixing-compared)
14. [Part 3: how much can a state hold?](#part-3-how-much-can-a-state-hold)
15. [Measuring capacity, and a trap](#measuring-capacity-and-a-trap)
16. [In practice: hybrids](#in-practice-hybrids)
17. [Summary](#summary)
18. [Questions from the class](#questions-from-the-class)

## Left over from Lecture 7: attention residuals

Lecture 7 ended before this topic. In an ordinary network each layer reads one shared residual stream. With **attention residuals**, each layer takes a weighted average of the outputs of all earlier layers, so it can read directly from any of them (slide 3, ≈0:52–1:37).

There are two worries. Gating the main path is dangerous, as Lecture 7 showed: if no layer reads from some module, its gradient is zero and it is never used again (≈1:37). And the suggested starting point is a uniform average over all earlier layers, which is nothing like the identity (slide 4, ≈3:08). Started carefully, it still works well, and
Hashimoto says it is used in the large Kimi models (≈3:54). To save memory during backpropagation, the practical version attends over blocks of layers and not over every layer (≈2:23–3:08). The figures and numbers are on
[hyper-connections and attention residuals](hyper-connections-and-attention-residuals.md#attention-residuals-choosing-among-all-earlier-layers).

## Why time is not just another depth

Unrolled over a sequence, a recurrent network looks like a deep network lying on its side. Both have to carry a signal a long way. Two differences change everything (slide 5, ≈5:27–7:00):

- **Each position has its own input.** If block 3 of a deep network does nothing, block 4 can do the work. If a sequence model ignores step 3, whatever word was there is gone. Depth can afford dead layers, and time cannot.
- **The weights are shared.** The same step is applied at every position, so that the model can run on sequences of any length.

![Slide 5 — Today’s lecture: signal propagation (and mixing) in time](../raw/images/11-time-mixing-lstms-attention-ssms/slide-5.png)

*Slide 5 — the same picture turned sideways: a deep network has one input at the bottom, a recurrent one has a new input at every step. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

## Three questions: retention, mixing, capacity

Lecture 7 used the end-to-end Jacobian, the derivative of the last layer with respect to the first (slide 7). A sequence model has many inputs $x_s$ and many outputs $y_t$, so there is now one Jacobian for each pair (slide 8, ≈8:32–9:17):

$$M_{ts} = \frac{\partial y_t}{\partial x_s} \in \mathbb{R}^{d \times d}$$

where $d$ is the size of each vector. An output sees only inputs at or before its own position, so the big matrix $M$ made of these blocks is lower-triangular. The lecture asks three questions about it (slide 9, ≈9:17–10:49):

- **Retention:** can one input still influence an output far away? This is the question of Lecture 7.
- **Mixing:** how are the different inputs weighted against each other in one output?
- **Capacity:** how many different inputs can influence the output, or in other words, how much can the model remember?

![Slide 8 — A generalized end-to-end Jacobian](../raw/images/11-time-mixing-lstms-attention-ssms/slide-8.png)

*Slide 8 — on the right, the matrix M: retention runs away from the diagonal, mixing is one row, and capacity is a whole block of old inputs. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

## Part 1: recurrent networks and why they fail

The basic recurrent neural network (RNN) updates a hidden state $h_t$ from the previous state and the new input $x_t$ (slide 11, ≈12:21):

$$h_t = \tanh(W_x x_t + W_h h_{t-1}), \qquad \frac{\partial h_t}{\partial h_s} = \prod_{r=s+1}^{t} \mathrm{diag}(\tanh'(a_r)) W_h$$

Here $W_x$ and $W_h$ are weight matrices and $a_r$ is the input to the tanh at step $r$ (the slide does not define it). It is a deep tanh network, and Lecture 7 already showed that such a stack is unstable. In the paper's experiment, plain SGD and SGD with gradient clipping both drop to a success rate of zero once the log of the sequence length reaches about 3.
"There is a point" up to which you can tune your way to stability, "and after that, we're just out of luck" (≈13:53).

![Slide 11 — The RNN is a very deep network across time](../raw/images/11-time-mixing-lstms-attention-ssms/slide-11.jpg)

*Slide 11 — bottom right, success rate against sequence length (log): plain SGD (red) and clipped SGD (blue) fall off a cliff at 3, while the paper's own fix (green) holds. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

The gradient over $t - k$ steps is bounded by a power (slide 12):

$$\left\Vert \frac{\partial h_t}{\partial h_k} \right\Vert \le (\gamma \thinspace \sigma_{\max}(W_h))^{t-k}$$

with $\sigma_{\max}(W_h)$ the largest singular value of the recurrent weights and $\gamma$ a bound on the slope of the activation (not defined on the slide). Below 1 the gradient vanishes, and well above 1 it can explode. As with depth, only a thin slice in between is stable.

**It is worse than depth.** In a deep network the layers differ, so you can hope that they do not all stretch the same direction. An RNN multiplies by the *same* matrix each time, and errors add up in the same directions (≈15:30–16:15).

**The old trick was gradient clipping:** run in the unstable regime and cut large gradients down. It is a poor cure, because a clipped gradient is by then nearly meaningless, and clipping does nothing for gradients that vanish (slide 12, ≈15:30). Typically the loss then stalls early, at 6 or 7 where a healthy run reaches about 3 (≈16:15–17:01).

![Slide 12 — Similar failure modes as depth](../raw/images/11-time-mixing-lstms-attention-ssms/slide-12.jpg)

*Slide 12 — the error surface has a cliff. The solid blue path is thrown far away from it, and the dashed one lands nearby. The slide does not label them; they are presumably training without and with clipping. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

## The LSTM: a residual connection in time

Hochreiter and Schmidhuber's 1997 design, which came before the residual connection in depth, adds a second state $c_t$ that is carried forward unchanged (slide 13, ≈17:01–17:48):

$$c_t = c_{t-1} + i_t \odot g_t, \qquad h_t = o_t \odot \tanh(c_t)$$

Here $g_t$ is the proposed new content, the **input gate** $i_t$ decides how much of it is written, the **output gate** $o_t$ decides how much of the state is shown, and $\odot$ multiplies element by element. The gates depend on the current input and on the previous output. The path along $c$, the "constant error carousel", is a ResNet through time,
and on toy tasks it learns dependencies over thousands of steps (≈17:48).

![Slide 13 — Why not have a ‘residual’?](../raw/images/11-time-mixing-lstms-attention-ssms/slide-13.jpg)

*Slide 13 — an LSTM cell. The figure is of the later version with a forget gate at the bottom, which the equation on this slide does not have yet. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

**The missing piece.** A clean path is not enough. If the model keeps adding to $c$, the state grows and grows, and each new input becomes small beside it. Pre-norm ResNets have the same habit, and there it only wastes some late layers. Here the late steps are the most recent inputs, the ones you need most, so it is "pretty fatal" (≈18:34–19:19).
Gers, Schmidhuber and Cummins added the **forget gate** $f_t$, which can shrink the state before writing (slide 14, ≈20:53, ≈23:09):

$$c_t = f_t \odot c_{t-1} + i_t \odot g_t$$

This is the LSTM as people now know it. Layer normalization came from the same problem: it was first proposed for RNNs (≈20:07).

![Slide 14 — Variance growth and branch ratios](../raw/images/11-time-mixing-lstms-attention-ssms/slide-14.jpg)

*Slide 14 — the argument in one box: in depth a dead unit wastes compute, in time it is an input you dropped. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

**The same idea today.** Mamba, a modern state space model, has the same form, a decay on the old state plus a gated write (slide 15, ≈23:55–24:42):

$$\text{LSTM: } c_t = f_t \odot c_{t-1} + i_t \odot g_t \qquad \text{Mamba: } h_t = e^{-\Delta_t A} \odot h_{t-1} + \Delta_t B x_t$$

The key difference is what the gates depend on. LSTM gates read the previous output, so step $t$ cannot start before step $t-1$ is finished. In newer models the gates read only the input, and the state enters linearly. That makes training parallel.

![Slide 15 — These ideas are the foundation of today’s recurrent models](../raw/images/11-time-mixing-lstms-attention-ssms/slide-15.jpg)

*Slide 15 — an LSTM cell beside Mamba's selective state space model: both pass a state along with a decay and an input-controlled write. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

**Can the tricks of Lecture 7 replace gating?** People have tried, and the results hold on toy tasks but not on language (slide 16, ≈25:30):

| Method | Idea | Toy tasks | Gains for language models |
| --- | --- | --- | --- |
| IRNN, unitary RNN | orthogonal or unitary $W_h$ | yes, 1,000+ steps | no |
| Critical initialization | start at the edge of chaos | yes, 784 steps | no: 89.9 against 83.8 on PTB |
| S4, LRU | diagonal timescales | yes, including Path-X | no (until Mamba) |

## The GRU, and what actually matters

By about 2015 LSTMs could write handwriting and text, with single cells that track readable features such as the position in a line or being inside quotes (slide 17, ≈26:16).

![Slide 17 — Advances in sequence models with LSTMs](../raw/images/11-time-mixing-lstms-attention-ssms/slide-17.jpg)

*Slide 17 — left, handwriting generated by an LSTM; right, text coloured by the activation of one cell, for cells that track line position, quotes or nesting. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

The **GRU** simplifies the LSTM. If you forget only to make room for something new, one gate can do both jobs, and the two states can be merged into one (slide 18, ≈27:05–27:53):

$$h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_ t, \qquad \tilde{h}_ t = \tanh(W x_t + U(r_t \odot h_{t-1}))$$

where $z_t$ is the update gate, $r_t$ the reset gate and $\tilde{h}_ t$ the new content. It is a weighted average, so the state keeps a steady size. The price is that every erasure is tied to a write: the GRU cannot simply clear its memory. Hashimoto calls it "the minimal, working, recurrent architecture" (≈29:29).

![Slide 18 — Simplifying the LSTM (GRU)](../raw/images/11-time-mixing-lstms-attention-ssms/slide-18.jpg)

*Slide 18 — the LSTM (left) has separate switches f and i for forgetting and writing; the GRU (right) has a single switch z. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

**Large searches found nothing much better** (slides 19 and 20, ≈28:41–29:29). In Greff et al., coupling the input and forget gates (CIFG) or dropping the peephole connections (NP) changes nothing, while removing the forget gate (NFG) or the output tanh (NOAF) clearly hurts.

| Study | Scale | Lesson |
| --- | --- | --- |
| Jozefowicz et al. 2015 | 10,000 runs | search rediscovers the GRU; forget-gate bias of 1 |
| Greff et al. 2015/17 | 5,400 runs | tune the learning rate first; the rest barely interacts |
| Britz et al. 2017 | 250k GPU-hours | report seed variance; deep decoders need residuals |
| Melis et al. 2017 | large tuning budget | a tuned LSTM beats the newer cells |

![Slide 19 — So, what actually matters?](../raw/images/11-time-mixing-lstms-attention-ssms/slide-19.jpg)

*Slide 19 — the two variants in red boxes, no forget gate and no output tanh, are the ones that raise the error on all three tasks. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

**Why nobody trains them now** (≈30:19, ≈31:50–32:37). First, LSTM language models use only a few hundred tokens of context. In one ablation the loss stops improving at about 200 tokens, and word order matters only within the last 50 or so (slide 21). Second, they are serial. Each step waits for the one before, forward and backward,
and GPUs need parallel work.

![Slide 21 — How much context does a LSTM LM use in practice?](../raw/images/11-time-mixing-lstms-attention-ssms/slide-21.jpg)

*Slide 21 — left, the loss added by cutting the context: almost nothing beyond 200 tokens (dashed line); right, the same plateau for every LSTM variant. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

## Attention: skip the path altogether

Attention came from machine translation, where people had long aligned words in the output with words in the input. When producing each output word, the network takes a weighted average over all positions of the input, with weights that depend on the content (slide 22, ≈32:37–33:24).

This is where time and depth part. The point of depth is to process step by step. A sequence has no such need: "we don't actually need to be sequential" (≈34:13). If the right word can be looked up directly, it should be. So for time you want something very shallow, with direct connections from every input to every output (≈34:59).

![Slide 22 — Solving propagation (at a cost)](../raw/images/11-time-mixing-lstms-attention-ssms/slide-22.png)

*Slide 22 — the original attention diagram: the decoder state at step t reads a weighted sum of all encoder states, with weights a. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

The result scales much better. In Kaplan et al., transformers reach lower loss than LSTMs at every size shown, and the gap grows. An LSTM stops gaining from more context before about 100 tokens, while a transformer gains all the way to 1,000 (slide 23, ≈34:59).

![Slide 23 — Significant improvements in scaling](../raw/images/11-time-mixing-lstms-attention-ssms/slide-23.jpg)

*Slide 23 — left, loss against model size; right, loss against position in the context, where the LSTMs (red) go flat and the transformers (blue) keep falling. The axis labels 4 and 5 on the right chart are swapped on the slide. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

## Part 2: what attention can and cannot mix

The output at position $t$ is a weighted average of the values $v_s$ at all positions up to $t$ (slide 26, ≈37:17):

$$y_t = \sum_{s \le t} A_{ts} v_s, \qquad A_{ts} = \frac{e^{q_t \cdot k_s / \sqrt{d}}}{\sum_{r \le t} e^{q_t \cdot k_r / \sqrt{d}}}, \qquad \sum_{s \le t} A_{ts} = 1, \quad A_{ts} \ge 0$$

where $q_t$ is the query of position $t$ and $k_s$ the key of position $s$. Any input is one step away from any output, but the cost grows with the square of the length $n$:

| Layer | Complexity per layer | Sequential operations | Maximum path length |
| --- | --- | --- | --- |
| Self-attention | $O(n^2 \cdot d)$ | $O(1)$ | $O(1)$ |
| Recurrent | $O(n \cdot d^2)$ | $O(n)$ | $O(n)$ |
| Convolutional (kernel size $k$) | $O(k \cdot n \cdot d^2)$ | $O(1)$ | $O(\log_k(n))$ |
| Self-attention, restricted (window $r$) | $O(r \cdot n \cdot d)$ | $O(1)$ | $O(n/r)$ |

A layer may want to do three kinds of mixing (slide 27, ≈38:52–40:24):

- **Sharp retrieval:** fetch one item, such as a name seen at position 7.
- **Averaging:** gather diffuse evidence, such as whether this is a movie review.
- **No-op:** take nothing. In upper layers the earlier layers have already brought in what is needed, and the token only needs its MLP.

Softmax attention does the first two easily. It cannot do the third, because its weights must sum to 1. It has to look *somewhere*.

![Slide 27 — What do we want to mix?](../raw/images/11-time-mixing-lstms-attention-ssms/slide-27.png)

*Slide 27 — the three patterns as attention weights over past positions; softmax cannot produce the empty one on the right. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

## Attention sinks

**The first signs, in 2019.** In the middle layers of BERT, over half of all attention goes to the separator token [SEP], which carries no meaning (slide 28, ≈40:24–41:11). In a translation model, 38 of 48 attention heads could be removed for a loss of only 0.15 BLEU (slide 29, ≈41:11).

![Slide 28 — What are attention heads looking at? (2019)](../raw/images/11-time-mixing-lstms-attention-ssms/slide-28.jpg)

*Slide 28 — top, average attention by layer: [SEP] (blue) takes about half of it in layers 5 to 10; bottom, [SEP] itself attends almost only to [SEP] (green). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

![Slide 29 — Heads are redundant in a translation model (2019)](../raw/images/11-time-mixing-lstms-attention-ssms/slide-29.jpg)

*Slide 29 — most heads matter little (pale cells); the right panel marks the few with a known job, such as tracking a position relative to the current token (−1, +1). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

**Other heads matter a great deal.** *Induction heads* find an earlier occurrence of the current pattern and copy what followed it. This is easy for attention and very hard for LSTM-style models (slide 30, ≈41:56–42:43). They need at least two layers, and they appear suddenly during training.

![Slide 30 — But some heads do very important work..](../raw/images/11-time-mixing-lstms-attention-ssms/slide-30.jpg)

*Slide 30 — in-context learning score during training (lower is better): one layer never makes the jump, two and three layers do, in the shaded stretch. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

**The sink in language models.** In 2023 the same pattern was found in LLMs. Layer 0 looks normal, with attention on nearby tokens. From about layer 2 on, most of the weight goes to the very first token, whose value vector is close to zero (slide 31, ≈42:43–43:30). The model has built itself a no-op: attend to something that adds nothing.

![Slide 31 — Attention sink (2023)](../raw/images/11-time-mixing-lstms-attention-ssms/slide-31.jpg)

*Slide 31 — layer 0 attends near the diagonal; from layer 2 on, the first column (dark red) takes nearly everything. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

**It has consequences.**

- *Dropping old tokens breaks the model.* When a long generation outgrows its KV cache (the stored keys and values of past tokens), a natural choice is to evict the oldest. Doing so throws away the sink, and perplexity goes to 5,158. Keeping just the first tokens brings it back to 5.40 (slide 32, ≈43:30–44:15).
- *Massive activations.* A few coordinates of the first token's hidden state become enormous, around 1,000 or more. They drown out anything later layers write there, so this position has a fixed, recognizable key at every layer, a "universal key" to attend to (slide 33, ≈44:15–45:03).

![Slide 32 — StreamingLLM: implications for KV cache eviction](../raw/images/11-time-mixing-lstms-attention-ssms/slide-32.jpg)

*Slide 32 — the four ways to handle a long text; (b) evicts the first token and breaks, (d) keeps it (yellow column) and works at the same cost. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

![Slide 33 — Side effects and causes of the sink](../raw/images/11-time-mixing-lstms-attention-ssms/slide-33.jpg)

*Slide 33 — spikes in two or so coordinates of the first token only; in GPT-2 a dedicated sink token moves them to itself, and an attention bias removes them. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

## Fixing the sink

The cause is the constraint that weights sum to 1. Gu et al. test this directly (slide 34, ≈45:50–47:21):

| Attention operation | Sink on token 1 | Validation loss |
| --- | --- | --- |
| softmax | 18.2% | 3.73 |
| sigmoid, still divided by the sum | 30.2% | 3.74 |
| sigmoid, no normalization | 0.4% | 3.70 |
| softmax, 1B parameters | 45.1% | 3.07 |
| sigmoid, no normalization, 1B parameters | 2.5% | 3.10 |

The softmax itself is not to blame, since a normalized sigmoid has the sink too. Without normalization it disappears. The loss hardly changes: a little better in the small model, a little worse at 1B.

Once the cause is known there are several repairs (slide 35, ≈47:21–48:09):

| Method | How it allows a no-op | Effect given on the slide |
| --- | --- | --- |
| Sink logits (gpt-oss) | an extra term makes the denominator larger than the sum | downscaled softmax |
| Learnable sink token | a slot with value 0 to attend to | the sink token takes the activations |
| Sigmoid attention | no normalization | sink 0.4–2.5%, same loss |
| Attention gating (Qwen3) | a gate can switch the output off | sink 46.7% → 4.8% |

The last one, gated attention, is an LSTM-style gate placed on attention. Students try it in the assignment (≈48:55).

## Linear attention: moving the parentheses

Now the cost. Write attention for the whole sequence as $\rho(QK^\top)V$, where $Q$ and $K$ are $n \times d_k$ matrices of queries and keys, $V$ is the $n \times d_v$ matrix of values, and $\rho$ is the softmax. Building $QK^\top$ costs $n^2 d_k$, which hurts more and more as contexts grow. But if $\rho$ is dropped, matrix multiplication lets you
move the parentheses (slide 36, ≈53:32–54:18):

$$(QK^\top)V = Q(K^\top V)$$

The cost falls from $n^2 d_k + n^2 d_v$ to $2 n d_v d_k$. Hashimoto calls it silly but important: $n$ may be in the millions and the $d$'s in the thousands.

The right-hand side can be read as an RNN whose state $S_t$ is a *matrix* (slide 37, ≈55:04):

$$S_t = S_{t-1} + k_t v_t^\top \qquad \text{and} \qquad y_t = q_t^\top S_t$$

Each step adds one key–value pair, and a query reads from the sum. The two forms give the same answer, a **duality** you can use both ways: train with the parallel form, and generate text with the serial one, which needs only a fixed-size state (≈55:04–55:51).

## Mamba-2 and the Gated DeltaNet

Plain linear attention only ever adds. The next models put the gates back, and keep the gates dependent on the input alone, so that the parallel form survives.

**Mamba-2** adds a forget gate $\gamma_t$ and a direct path from the current value to the output through a matrix $D$ (slide 38, ≈56:38–57:25):

$$S_t = \gamma_t S_{t-1} + k_t v_t^\top, \qquad y_t = q_t^\top S_t + v_t^\top D, \qquad \gamma_t = f(x_t)$$

![Slide 38 — From linear attention to Mamba-2](../raw/images/11-time-mixing-lstms-attention-ssms/slide-38.png)

*Slide 38 — the slide's "sequential" and "parallel" Mamba blocks: a short convolution, the sequence layer (SSM), and a gating branch on the side. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

**The Gated DeltaNet** also gates the write with $\beta_t$ and erases selectively (slide 39, ≈57:25–59:47):

$$S_t = \gamma_t (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top, \qquad y_t = q_t^\top S_t$$

The factor $I - \beta_t k_t k_t^\top$ removes from the state whatever was stored in the direction of the new key. For a unit-length key and $\beta_t = 1$ it is exactly a projection (our remark; the lecture says that it looks like one). So a new value *replaces* the old value of the same key, and other keys are left alone. This is the GRU's idea, erase as you write, applied to one direction and not
to the whole state. With $\beta_t = 0$ the input is ignored, a true no-op.

![Slide 40 — What happens with mixing in a recurrent model?](../raw/images/11-time-mixing-lstms-attention-ssms/slide-40.png)

*Slide 40 — what one step does to the state: a vector state is averaged, linear attention piles new on old (brown), Mamba-2 fades everything first, and DeltaNet replaces only the column of key k (orange). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

Slides 40, 41 and 55 write the state transposed, $v_t k_t^\top$, and call the forget gate $\alpha_t$. The meaning is the same.

**Vector and matrix states.** In a GRU or LSTM, a bigger state means a bigger network. In these models the size of the state is separate from the compute spent per step, so it can be much larger (≈1:03:39–1:04:27).

## Mixing compared

Every recurrent model must choose between forgetting and storing. Retrieval accuracy of 1.3B models shows how each choice fails as the text gets longer (slide 41, ≈1:04:27–1:05:12):

| Model | Passkey in synthetic text: 1K | 2K | 4K | 8K | Number in essays: 1K | 2K | 4K | 8K | UUID in essays: 1K | 2K | 4K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mamba2 | 99.2 | 98.8 | 65.4 | 30.4 | 99.4 | 98.8 | 56.2 | 17.0 | 64.4 | 47.6 | 4.6 |
| DeltaNet | 97.4 | 96.8 | 99.0 | 98.8 | 98.4 | 45.6 | 18.6 | 14.4 | 85.2 | 47.0 | 22.4 |
| Gated DeltaNet | 98.4 | 88.4 | 91.4 | 91.8 | 100 | 99.8 | 92.2 | 29.6 | 86.6 | 84.2 | 27.6 |

Mamba-2 can only fade the whole state, so old items die. DeltaNet has no forget gate and no way to skip an input, so long, noisy essays overwrite what mattered. The Gated DeltaNet handles both better, though it is somewhat behind DeltaNet on the synthetic text, and all three fail on the hardest cases.

| | No-op | Averaging | Sharp retrieval |
| --- | --- | --- | --- |
| **Attention** | hard: rows sum to one, needs a sink | easy: uniform weights | easy: one large inner product |
| **Gated recurrence** (GRU, LSTM, Mamba) | easy: close the gate | easy: a moving average | bad: erasing one token erases the older ones too |
| **Delta recurrence** (DeltaNet, Gated DeltaNet) | easy: close the gate | only with a decay gate | partly: up to $d$ linearly independent items |

(Slide 42, ≈1:05:12–1:06:43.) Note that "no-op" means two things here: attention reads nothing, while a recurrent model keeps its state unchanged (≈1:06:43–1:07:28). On top of this comes the systems cost, which is attention's real weakness.

## Part 3: how much can a state hold?

Attention keeps every token in its cache. A fixed-size state has to compress. The effect is large in copying tasks (slide 46, ≈1:09:00–1:09:48).

![Slide 46 — Limitations for state-based models (LSTMs, SSMs)](../raw/images/11-time-mixing-lstms-attention-ssms/slide-46.jpg)

*Slide 46 — blue is transformers, red is SSMs: SSMs need over ten times the examples to learn copying (left), fail on longer strings (middle), and lose a phone book as it grows (right). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

There are three kinds of state (slide 47):

- a **vector** (RNN, LSTM) holds $d$ numbers, and enlarging it costs quadratic compute;
- a **matrix** (linear attention, DeltaNet, Mamba-2) holds $d \times N$, and $N$ can grow separately;
- a **KV cache** (attention) holds $2dt$ after $t$ tokens, so it grows for as long as you read.

![Slide 47 — Capacity for different types of state](../raw/images/11-time-mixing-lstms-attention-ssms/slide-47.png)

*Slide 47 — the three kinds of memory; only the cache on the right keeps growing with time. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

**For vectors the rule is simple:** about one number per unit. Collins et al. (2017) found this for every recurrent design they tried, along with roughly 3 to 5 bits of task information per parameter. The designs differ mainly in how easily they train (slide 48, ≈1:10:33–1:11:18).

![Slide 48 — What is the capacity of a LSTM? (2017)](../raw/images/11-time-mixing-lstms-attention-ssms/slide-48.jpg)

*Slide 48 — (c), top right: loss falls in a straight line as units are added and reaches zero near 64, on one shared line for all designs; bottom, the plain RNN and IRNN stay far worse however long you tune. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

**For matrices, look at one read.** Store pairs $(k_i, v_i)$ as a sum and read with key $k_j$ (slide 49, ≈1:12:06):

$$S = \sum_i v_i k_i^\top, \qquad S k_j = v_j (k_j^\top k_j) + \sum_{i \ne j} v_i (k_i^\top k_j)$$

The first term is the **signal**, the value you wanted. The second is **interference** from every other pair whose key is not orthogonal to $k_j$. In $d$ dimensions only $d$ keys can be orthogonal, so up to that number storage can be perfect, and beyond it the pairs get in each other's way (≈1:02:07).

Slide 50 stores $M$ random pairs with keys of size $d_k = 64$ and calls the memory full when interference equals signal (≈1:12:51–1:13:41):

| Store | Where it appears | Pairs that fit |
| --- | --- | --- |
| Outer product | linear attention | ≈ $d_k$ = 64 |
| Best linear (least squares) | an idealized delta rule | ≈ $2d_k$ = 128 |
| ReLU MLP | feed-forward layers | ≈ $2d_k$ = 128 |
| Squared-ReLU MLP | | ≈ $2d_k^2/3$ ≈ 2,700 |
| Cubed-ReLU MLP | | ≈ $2d_k^3/15$ ≈ 35,000 |
| Softmax over a cache | attention | ≈ $e^{14}$ ≈ 1.2 million |

![Slide 50 — How many memories fit?](../raw/images/11-time-mixing-lstms-attention-ssms/slide-50.png)

*Slide 50 — interference relative to signal as pairs are added: the linear stores cross 1 (dashed) near 64 to 128, softmax (blue) stays far below it. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

A nonlinear read-out separates many more keys. The comparison is not quite fair, as Hashimoto says: the softmax also keeps every pair, so it uses far more memory (≈1:13:41). Two cautions about the chart. He says that the best linear store is exact up to 128, but by the slide's own definition 128 is where interference has already caught up with the signal.
And the one-pass delta rule (dashed green) is slightly better than plain addition for few pairs but clearly worse beyond 64, a point he does not discuss.

## Measuring capacity, and a trap

There is no complete theory, so people measure. In the MQAR task the model reads key–value pairs and is then asked for the values of several keys (slide 51, ≈1:14:27–1:15:16). Full attention is perfect, with a large state. Sliding-window attention and the convolutional model Hyena need far more state for the same accuracy than Mamba or the linear-attention model
Based, which trace the best trade-off. But this is a toy task, and papers have been tuned to do well on it (≈1:16:01).

![Slide 51 — A modern take on probing-based capacity measures](../raw/images/11-time-mixing-lstms-attention-ssms/slide-51.jpg)

*Slide 51 — accuracy against memory: up and to the left is better. Based (brown) and Mamba (yellow) lead, sliding windows (light blue) and Hyena (dark red) lag. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

**The trap is the learning rate again**, as in Lecture 2. On this task attention trains over a very wide range. With model dimension 512, Mamba reaches 1.0 at a learning rate of 0.0003 and 0 at 0.0005. A sweep in large steps, such as the dashed grid on the slide, misses the window and concludes that Mamba cannot do the task (slide 52, ≈1:16:01–1:16:48).
If you want the capacity of an architecture, take the best result over a fine sweep. If you want something easy to use, a narrow window is a real drawback. See [learning-rate sweeps](learning-rate-sweeps.md#choosing-the-grid-and-knowing-when-to-stop).

![Slide 52 — Pitfalls in probe based capacity measures](../raw/images/11-time-mixing-lstms-attention-ssms/slide-52.jpg)

*Slide 52 — accuracy against learning rate: attention (green) is a plateau, Mamba (orange) a spike that falls between two dashed grid lines. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

## In practice: hybrids

Current large models mix the two kinds of layer. Qwen3-Next has three Gated DeltaNet layers for each gated-attention layer. Its text generation speeds up, relative to Qwen3-32B, from about 3 times at 4K tokens of context to about 11 times at 128K, with benchmark scores at or near the top of the group shown (slide 54, ≈1:17:34–1:18:19). (Hashimoto puts the attention
cost at a third. With one attention layer in four, a quarter would be the natural count; that is our note.)

![Slide 54 — Sequence mixing in practice – Qwen Next](../raw/images/11-time-mixing-lstms-attention-ssms/slide-54.jpg)

*Slide 54 — left, three blocks with Gated DeltaNet to one with gated attention; right, generation speed relative to Qwen3-32B: the hybrid (purple) pulls away as the context grows. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

Controlled comparisons are few. In one study of recall, some hybrids with 3 or 6 linear layers per attention layer match the pure transformer, and accuracy falls, unevenly, as attention becomes rarer. "You need some attention. But you don't need that much attention" (slide 55, ≈1:18:19).

![Slide 55 — Hybrid performance](../raw/images/11-time-mixing-lstms-attention-ssms/slide-55.jpg)

*Slide 55 — bottom right, recall against the ratio of linear to full attention: near the transformer (dashed) at 3-1 and 6-1, much lower for some models with no attention at all. That chart has no legend for its four lines. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

## Summary

Retention is signal propagation along one more axis, and the LSTM solves it as the ResNet does, with a straight path plus gates (slide 24). But a sequence does not have to be processed step by step, so attention replaces the long path with short, direct ones. After that the interesting questions are what to mix and how much to store, and the
trade-offs are set by hardware: attention mixes and remembers better, state-based models are cheaper, and the goal is attention's trainability and memory without its cost (slide 56, ≈1:19:05). "Architecture design is a systems and deep learning co-design exercise" (≈31:50).

## Questions from the class

- **Does "degenerate" gradient mean collapse?** Here it means anything that stops training. Unclipped, the gradients overflow. Clipped, they often no longer point downhill, and the loss stalls (≈16:15).
- **Are there norms in the LSTM?** Not in the standard one; there is a layer-norm variant (≈21:38).
- **Could you use post-norm in place of the forget gate?** You could, but it shrinks every step alike. With new input at each step you want control that depends on the data, so that an important input can be let in (≈22:24–23:09).
- **Can't a GRU clear its state by fully writing, with** $z_t = 1$**?** It then holds the new content instead, and to remove that it must write again. It never gets a blank start. In practice this is not a big problem, which is why the GRU competes well (≈31:05–31:50).
- **Why would anyone want to get rid of attention?** Its cost is quadratic in the length, and the standard version has fixable flaws such as sinks (≈36:31).
- **What are "convex weights"?** Attention is an average of the values with non-negative weights that sum to 1. Start from averaging all past vectors, a bag of words, and make the weights depend on content (≈48:55–49:42).
- **Why bother removing sinks?** A second instructor answers that when a model keeps doing something by itself, it is cleaner to build it in, as [Hyperball](hyperball.md) does with weight norms. Hashimoto does not think sinks are critical to performance: in the table, removing them helps in one case and not in the other (≈49:42–51:14).
- **Why is a no-op useful?** In upper layers the token has already gathered what it needs, and more mixing would only distract. Layer 0 has no use for one, and shows no sink (≈51:14–52:00).
- **How does the second token know not to have huge activations?** The first token is usually a special beginning-of-sequence token, and position embeddings tell the model where it is (≈52:00–52:46).
- **What is** $D$ **for in Mamba-2?** It passes the current (briefly convolved) input straight to the output. It helps in practice, without a clean explanation (≈1:00:33–1:01:20).
- **Are** $\gamma_t$ **and** $\beta_t$ **the same?** No. $\gamma_t$ shrinks the whole state, while $\beta_t$ controls the write and the erasure along the key. Both are computed from the input, and Hashimoto believes by separate small networks (≈1:01:20–1:02:07).
- **Doesn't squeezing everything into one state hurt retrieval?** Up to the rank of the matrix, orthogonal keys are stored without loss. Past that they interfere, and the models differ in how they spend the limited room (≈1:02:07–1:02:54).

## Related pages

[Lecture 9](13-depth-vs-width-transformer-bottlenecks.md), which asks what these models can compute in principle · [Recurrent networks](recurrent-networks.md) · [Attention and attention sinks](attention-and-attention-sinks.md) · [Linear attention and state space models](linear-attention-and-state-space-models.md) · [Memory capacity of sequence models](sequence-memory-capacity.md) ·
[Signal propagation](signal-propagation.md) · [Residual connections](residual-connections.md) · [Hyper-connections and attention residuals](hyper-connections-and-attention-residuals.md) · [Learning-rate sweeps](learning-rate-sweeps.md) ·
[Quiz 4 review](12-architecture-stability-depth-time-quiz.md), whose questions test RNNs, GRUs and transformers across time
