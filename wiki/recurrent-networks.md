# Recurrent networks: RNN, LSTM and GRU

A recurrent network reads a sequence one step at a time and carries a state forward. It is the natural first design for sequences, and its history mirrors that of [residual connections](residual-connections.md): plain stacks could not be trained, and a straight path for the signal fixed them. Source:
[Lecture 8](11-time-mixing-lstms-attention-ssms.md).

## The plain RNN

$$h_t = \tanh(W_x x_t + W_h h_{t-1})$$

The state $h_t$ depends on the new input $x_t$ and on the previous state, through the same matrices $W_x$ and $W_h$ at every step (slide 11, ≈12:21). Over many steps the gradient is a product of per-step Jacobians, so it shrinks or grows exponentially, exactly as in a [deep network](signal-propagation.md). It is worse here, because
the shared matrix stretches the same directions every time (≈15:30–16:15).

![Slide 11 — The RNN is a very deep network across time](../raw/images/11-time-mixing-lstms-attention-ssms/slide-11.jpg)

*Lecture 8, slide 11 — bottom right: beyond a certain length, plain SGD (red) and SGD with clipping (blue) never succeed. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

**Gradient clipping** was the standard remedy: cut large gradients to a fixed size. It stops overflow but not vanishing, and a clipped gradient from an exploding network is often no longer a useful direction, so the loss stalls early (slide 12, ≈15:30–17:01).

## The LSTM

The LSTM adds a second state $c_t$ that is passed on by addition, with gates around it (slides 13 and 14, ≈17:01–20:53):

$$c_t = f_t \odot c_{t-1} + i_t \odot g_t, \qquad h_t = o_t \odot \tanh(c_t)$$

| Part | Role |
| --- | --- |
| $c_t$, the cell | the straight path, like a residual stream running through time |
| $i_t$, input gate | how much of the new content $g_t$ to write |
| $f_t$, forget gate | how much of the old state to keep |
| $o_t$, output gate | how much of the state to show |

The 1997 version had no forget gate, and its state could only grow. Each new input then counted for less and less. In depth that would waste a few layers. In time it loses the most recent inputs. The forget gate came in 2000 and is what makes the LSTM work: "Without the forget gate, you're not getting anywhere near the performance of a modern
LSTM" (≈23:09).

![Slide 14 — Variance growth and branch ratios](../raw/images/11-time-mixing-lstms-attention-ssms/slide-14.jpg)

*Lecture 8, slide 14 — why a forget gate is needed in time and not in depth. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

**Why gates, when Lecture 7 warned against them?** In depth, all the input arrives at the bottom, and a clean path is best. In time, new input arrives at each step, and the network must be able to say that *this* one matters. A normalization layer treats every step alike, while a gate depends on the data (≈22:24–23:09). Attempts to drop the gates and rely on
careful initialization worked on toy tasks and failed on language (slide 16, ≈25:30).

## The GRU

The GRU uses one gate $z_t$ for both forgetting and writing, and one state (slide 18, ≈27:05–27:53):

$$h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_ t$$

where $\tilde{h}_ t$ is the new content. A weighted average keeps the size of the state steady. The model cannot erase without writing something, but in practice that is a small loss (≈31:05–31:50).

![Slide 18 — Simplifying the LSTM (GRU)](../raw/images/11-time-mixing-lstms-attention-ssms/slide-18.jpg)

*Lecture 8, slide 18 — LSTM (left) and GRU (right) as circuits: two switches, f and i, become one, z. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

## What matters in the design

Between 2015 and 2017, searches of up to 10,000 runs looked for something better and mostly came back to the LSTM and GRU (slides 19 and 20, ≈28:41–29:29). The forget gate and the output tanh are essential. Coupled gates and peephole connections make no difference. Starting the LSTM's forget gate with a bias of 1 makes it about as good as a GRU.
And tuning matters more than design: a well-tuned LSTM beat newer cells, a lesson familiar from [hyperparameter tuning](hyperparameter-tuning.md).

**Tested in the [Quiz 4 review](12-architecture-stability-depth-time-quiz.md#q6-changing-the-recurrent-update).** On the assignment's four-block
models, tuned over the same learning rates, the GRU reaches 3.1813 and the plain tanh RNN 3.5160. Adding a residual in time,
$h_t = h_{t-1} + c_t$, ruins it (5.4757), because the state grows with every step; normalizing the state repairs the gradients but still
ends at 3.5565 (Quiz 4 review, slides 32 to 36). Replacing the GRU's learned write gate by one constant, tuned over 0 to 1, costs 0.1982:
the learned gate's mean differs by layer, from 0.726 in layer 1 to 0.228 in layer 4, it varies with the input, and it is often close to 0
or 1, so what matters is "its ability to turn on/off ... not just its average value" (Quiz 4 review, slides 38 to 40).

![Slide 32 — Problem 6: Changing the recurrent update](../raw/images/12-architecture-stability-depth-time-quiz/slide-32.jpg)

*Quiz 4 review, slide 32 — four recurrent updates at three learning rates: the GRU (purple) is best, the time residual (red) far worst. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

How much each model uses its context shows in the same review. Keeping only the last input instead of all 1,023 raises the final
target's loss by about 6.2 for the transformer, 2.2 for the GRU and 1.9 for the tanh RNN, and the RNN's gradient on early hidden states
decays to about $10^{-17}$ of its value at the last token (Quiz 4 review, slides 16 and 18).

## Why they were replaced

- **Short memory in practice.** LSTM language models gain almost nothing from context beyond about 200 tokens (slide 21, ≈30:19), and larger ones flatten out in the same way, while transformers keep improving (slide 23, ≈34:59).
- **No parallelism.** The gates at step $t$ need the output of step $t-1$, so training has to run step by step, which wastes a GPU (≈31:50–32:37).

[Attention](attention-and-attention-sinks.md) removes both limits at a quadratic cost. [State space models](linear-attention-and-state-space-models.md) go back to recurrence, with gates that depend only on the input, so that training is parallel again. They keep the LSTM's plan: a state passed on almost unchanged, a forget gate and a gated write
(slide 15, ≈23:55–24:42).

## Related pages

[What sequence models can compute](what-sequence-models-can-compute.md) · [Attention and attention sinks](attention-and-attention-sinks.md) · [Linear attention and state space models](linear-attention-and-state-space-models.md) · [Memory capacity of sequence models](sequence-memory-capacity.md) · [Signal propagation](signal-propagation.md) · [Residual connections](residual-connections.md)
