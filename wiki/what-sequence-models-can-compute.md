# What sequence models can compute

Which tasks can a transformer, an RNN or a state space model solve *in principle*, and with how many layers? This page covers the proofs and the experiments that show how far to trust them. For how much a model can remember, see [memory capacity](sequence-memory-capacity.md). Source: [Lecture 9](13-depth-vs-width-transformer-bottlenecks.md), part 3.

## Look-up tasks: attention wins

Two tasks separate attention from recurrent models (slide 43, ≈1:04:19–1:05:52). In **$q$-sparse averaging**, a query at the end names $q$ of $N$ earlier items to average. In **string repetition**, the model has to copy an earlier passage. Attention finds what it needs when it is asked, with rank about $q \log N$ for the first task. A recurrent model does not know in advance what will be asked, so its state has to
hold everything, $\Omega(N)$ bits. Attention pays for this with its growing memory (≈1:05:52).

## Automata: transformers find shortcuts

A **finite automaton** has a fixed set of states and changes state with each symbol it reads. Parity, whether a bit string has an odd number of ones, is the simplest example. It looks like an RNN's home ground, one update per symbol. But the updates are associative: each symbol acts like a matrix, and a product of matrices can be grouped into a tree. So a transformer needs only about $\log T$
layers for $T$ symbols, and for some automata ("solvable" ones) a number that does not depend on $T$ at all (slides 45 and 46, ≈1:08:13–1:12:03).

![Slide 45 — Low depth shortcuts](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-45.jpg)

*Lecture 9, slide 45 — the same computation as a chain, as a tree, and in one step for solvable automata. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

**They are learned, and they are brittle.** Transformers with far fewer layers than symbols reach about 99% on sequences of 100 symbols, though the hardest automaton shown needs 12 or more layers (slide 47, ≈1:12:48). On sequences longer than those in training, accuracy falls quickly, while an LSTM stays at 100%. A counting solution depends on the lengths it was trained on (slide 48, ≈1:12:48–1:13:35).

![Slide 48 — … but these strategies are brittle](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-48.jpg)

*Lecture 9, slide 48 — two tasks trained up to length 40 (dashed line) and tested beyond it: the GPT variants drop, the LSTM does not. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

## The complexity ladder

For inputs of length $n$ (slide 49, ≈1:13:35–1:15:07):

- **Constant precision:** transformers stay inside $\mathsf{AC}^0$, circuits of fixed depth made of ANDs and ORs. They cannot even do parity.
- **Fixed depth, precision growing like** $\log n$**:** $\mathsf{TC}^0$, circuits that can also count. Parity and majority are possible, but not every finite automaton, unless $\mathsf{TC}^0 = \mathsf{NC}^1$. S4 and Mamba are in the same class.
- **Growing depth, or a nonlinear RNN:** every finite automaton. Depth $\log n$ is enough for graph connectivity.
- **Polynomial depth:** everything in $\mathsf{P}$. Depth that grows only like a power of $\log n$ is not enough, unless $\mathsf{P} = \mathsf{NC}$.

Of the steps from $\mathsf{AC}^0$ up to $\mathsf{P}$, only the first is known to be a real gap (≈1:15:54).

## Chain of thought stands in for depth

A model that writes intermediate tokens before answering gains what extra layers would give it (slide 50, ≈1:16:40–1:17:28). With about $n$ tokens a transformer can recognize all regular languages, and so simulate any finite automaton. With polynomially many it reaches exactly $\mathsf{P}$. About $\log n$ tokens are not known to help with anything.

![Slide 50 — Chain of thought can substitute for depth](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-50.png)

*Lecture 9, slide 50 — what each budget of extra tokens allows. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

## How to use these results

They say what is impossible, and that is reliable. They do not say what training will find. A solution that exists may never be learned, or may be learned in a form that fails on longer inputs, the same gap as in [realized expressivity](realized-expressivity.md) (≈1:12:48, ≈1:18:16).

## Related pages

[Memory capacity of sequence models](sequence-memory-capacity.md) · [Attention and attention sinks](attention-and-attention-sinks.md) · [Recurrent networks](recurrent-networks.md) · [Linear attention and state space models](linear-attention-and-state-space-models.md) · [Realized expressivity](realized-expressivity.md) · [Depth versus width](depth-versus-width.md)
