# Realized expressivity

A network could represent wildly complicated functions. The ones it has at initialization, and after training, are much simpler. This page collects the evidence: fragile constructions, counts of linear regions, and the tendency to learn simple functions first. Source: [Lecture 9](13-depth-vs-width-transformer-bottlenecks.md), part 2.

## Exponential constructions are fragile

The standard example of a function that needs depth is a sawtooth, built by folding an interval $k$ times ([depth versus width](depth-versus-width.md)). Every fold has slope 2 or −2, so an error at fold $j$ is multiplied by $2^{k-j}$ on its way out. With parameter noise of size $\sigma$ the output is off by about $2^k \sigma$, and only noise below about $2^{-k}$ leaves the sawtooth
standing (slide 26, ≈32:35–33:21).

![Slide 26 — The sawtooth construction is fragile](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-26.jpg)

*Lecture 9, slide 26 — the sawtooth before (left) and after (right) a little noise in the parameters. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

Whether a network *can* represent a function and whether training will *find* it are different questions.

## Counting linear regions

A ReLU network is linear in pieces, and the number of pieces measures how complicated it is. Along a line through the input space they can be counted exactly: find where each first-layer unit crosses zero, then repeat inside each interval for the next layer (slide 27, ≈34:07–36:26). In the worst case the count doubles with each layer.

Hanin and Rolnick (2019) show what happens at a random initialization (slide 28, ≈36:26–37:11): the expected count is proportional to the length of the line and to the *total number of neurons*. Depth has no exponential effect. In the simulation shown, networks with 1, 2, 4 and 8 layers all stay below one region per neuron, and the deepest has the fewest.

![Slide 28 — Model complexity at init (for a 1d slice)](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-28.png)

*Lecture 9, slide 28 — the number of regions grows in proportion to the number of neurons, for every depth. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

Training leaves this in place. On MNIST the count per neuron drops early, then recovers, and stays near its starting value for 20 epochs (slide 29, ≈37:57–38:43). Two warnings from the lecture: this is only MNIST, and most regions probably are not used by the data, so small movements of the count should not be interpreted (≈39:29).

This agrees with what language models show, that the number of parameters matters much more than the shape (slide 28).

## Simplicity bias

Among the functions a network can represent, training reaches some much sooner. In an experiment after Rahaman et al. (2019), a ReLU network is fitted to a sum of sine waves. It learns the lowest frequency first. After 30,000 steps the lowest is complete, the next one nearly so, and the higher ones only in part (slide 30, ≈40:59–41:45).

![Slide 30 — Other observations: low frequency bias of deep nets](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-30.jpg)

*Lecture 9, slide 30 — left, the share of each frequency learned, over training steps; the lowest rows darken first. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

The slide's explanation: a high-frequency function needs many regions or large weights, while a network starts with few regions and gradient descent grows its weights slowly.

**What carries over to language?** Not the frequencies, which have no clear meaning for text. What carries over is that each architecture has some notion of simple and learns simple things first (≈42:31–43:18). In a toy hierarchical language, transformers learn one-grams, then two-grams, then longer ones (≈48:45–49:31). Which functions count as simple is
an open question, and it depends on the data as well as on the architecture (≈40:14, ≈49:31).

**It is not a recipe for ordering data.** Showing easy examples first has a "quite mixed" record in ordinary settings. What does help is ending with high-quality data close to the intended use (≈46:27–47:13).

## Related pages

[Depth versus width](depth-versus-width.md) · [What sequence models can compute](what-sequence-models-can-compute.md), where learned shortcuts turn out to be just as brittle · [Signal propagation](signal-propagation.md) · [Flat minima and SAM](flat-minima-and-sam.md) · [Scaling laws](scaling-laws.md)
