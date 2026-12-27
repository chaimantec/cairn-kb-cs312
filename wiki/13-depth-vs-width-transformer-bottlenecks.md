# Lecture 9 — Depth vs. Width & Transformer Bottlenecks

Tatsunori Hashimoto, Stanford CS312, Fall 2026 (Thursday, November 5) ·
[video](https://www.youtube.com/watch?v=yKqgZnT3OSk) (79 min) ·
[slides (PDF)](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf) ·
[slide-by-slide text](../raw/slides/13-depth-vs-width-transformer-bottlenecks.md) ·
[transcript](../raw/transcripts/13-depth-vs-width-transformer-bottlenecks.md)

**What this lecture establishes.** Lectures 7 and 8 asked how to train a network at all. This one asks what a network can *represent*, its **expressivity**. In theory the answer is almost too generous: one hidden layer can approximate anything, and depth is exponentially more powerful than width. In practice neither shows up.
Loss depends mostly on the number of parameters, because the functions that need depth are so fragile that training does not find them. What does limit real transformers is more mundane: matrix multiplications of low rank, above all the output layer. The same pattern returns for sequences. Transformers can compute sequential
things in very few layers, but the solutions they learn break on longer inputs.

This is the course's Lecture 9 and the thirteenth recording in the catalog. The deck, titled "Architecture 2: Expressivity", prints no slide numbers, so "slide N" means PDF page N. Timestamps (≈M:SS) point into the video and the [transcript](../raw/transcripts/13-depth-vs-width-transformer-bottlenecks.md). The results come from published papers with other models, and
not from the course's own [d8 model](d8-model-organism.md). Hashimoto calls it "a little bit more of a theory-oriented lecture" (≈0:05).

## Contents

1. [Two meanings of expressivity](#two-meanings-of-expressivity)
2. [Universal approximation, and why it is not enough](#universal-approximation-and-why-it-is-not-enough)
3. [Part 1: depth beats width, on paper](#part-1-depth-beats-width-on-paper)
4. [Depth against width in real models](#depth-against-width-in-real-models)
5. [More parameters without more compute: mixture of experts](#more-parameters-without-more-compute-mixture-of-experts)
6. [Part 2: why the theory does not show up](#part-2-why-the-theory-does-not-show-up)
7. [Counting the pieces of a real network](#counting-the-pieces-of-a-real-network)
8. [Simple functions first](#simple-functions-first)
9. [Part 3: where a transformer is narrow](#part-3-where-a-transformer-is-narrow)
10. [The softmax bottleneck](#the-softmax-bottleneck)
11. [The attention bottleneck](#the-attention-bottleneck)
12. [Expressivity over sequences](#expressivity-over-sequences)
13. [Shortcuts: sequential tasks in few layers](#shortcuts-sequential-tasks-in-few-layers)
14. [Hard limits, and chain of thought](#hard-limits-and-chain-of-thought)
15. [Summary](#summary)
16. [Questions from the class](#questions-from-the-class)

## Two meanings of expressivity

A network with free parameters stands for a whole class of functions. There are two questions to ask about that class (slide 3, ≈0:05–1:40):

- **Theoretical:** what functions *can* the network represent?
- **Practical:** what functions does it *prefer* to represent?

The lecture spends its time on the gap between the two.

## Universal approximation, and why it is not enough

The classic result is that "neural nets are universal function approximators" (slide 4). For any activation $\sigma$ that is not a polynomial, and any continuous function $f$ on a compact set (slide 5, ≈2:25),

$$f(x) \approx \sum_{i=1}^{N} a_i \thinspace \sigma(w_i^\top x + b_i)$$

where $N$ is the number of hidden units, $w_i$ and $b_i$ are the weights and bias of unit $i$, and $a_i$ its output weight. One hidden layer is enough, if it may be as wide as needed.

**Why it is true, in one dimension.** Take ReLU units and lay a grid over the input. At each grid point, a "knot", place one ReLU that changes the slope by the right amount. The sum is a broken line that follows the target as closely as the grid is fine (≈3:11–3:57). With knots $t_i$ and slopes $s_i$ between them (slide 5):

$$\hat{g}(t) = g(t_0) + s_0 \thinspace \sigma(t - t_0) + \sum_{i=1}^{N-1} (s_i - s_{i-1}) \thinspace \sigma(t - t_i)$$

Polynomial activations are the exception, because sums of polynomials of a given degree are again polynomials of that degree.

![Slide 5 — Universal approximation: one hidden layer is enough](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-5.png)

*Slide 5 — left, one hinge per knot, each bending up or down; right, their sum (red) follows the smooth target (grey). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

**In** $d$ **dimensions**, first approximate $f$ by a polynomial, which can be written as a sum of powers of one-dimensional projections, $\sum_j c_j (w_j^\top x)^{k_j}$. Then replace each power by its one-dimensional broken line (slide 6, ≈4:45–5:30).

![Slide 6 — Step 2: from one input to d inputs](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-6.png)

*Slide 6 — the d-dimensional case as many one-dimensional ones: project, bend, and add up. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

**Why it says little.** The grid needs $(L/\varepsilon)^d$ units for error $\varepsilon$ ($L$ is the function's Lipschitz constant, how steep it may be), and even the best construction needs at least about $\varepsilon^{-d/2}$ weights for functions with Lipschitz constant 1. Both are exponential in the input dimension $d$. And a function that can be represented
may still be brittle, or hard for training to find (slide 7, ≈6:16–7:04). A useful theory should tell you which of two networks to pick (≈9:23).

## Part 1: depth beats width, on paper

**Telgarsky's theorem** gives such an answer. For every $k$ there is a ReLU network $f$ of depth $2k^3 + 8$ and width 3 that no network $g$ of depth at most $k$ and width below $2^k$ can approximate (slide 10, ≈10:09–11:42):

$$\int_{[0,1]^d} \vert f - g \vert \thinspace dx \ge \frac{1}{64}$$

The error does not shrink as $k$ grows. To match the deep network, the shallow one needs exponentially more neurons.

**The construction is a sawtooth.** Two layers of ReLUs can fold the interval onto itself (slide 11, ≈12:29):

$$f(z) = \sigma(2\sigma(z) - 4\sigma(z - 0.5)) = \min(2z, 2 - 2z) \quad \text{on } [0, 1]$$

Apply it again and the single tooth is copied and mirrored into two. After $k$ applications there are $2^{k-1}$ teeth and $2^k$ straight pieces, from only $2k$ ReLUs. A one-hidden-layer network gains just one breakpoint per unit, so it needs about $2^k$ of them. Breakpoints are linear in width and exponential in depth (≈13:15).

![Slide 11 — Proof: depth allows for ‘high frequency’ constructions](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-11.png)

*Slide 11 — each extra fold doubles the number of teeth: 1, 2, 4, 8. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

**Why an approximation cannot sneak through.** A function with few pieces crosses a horizontal line only a few times. The sawtooth crosses the height ½ about $2^k$ times. So on a fixed share of the teeth the shallow network is on the wrong side of the line, and each of those teeth adds error (slide 12, ≈14:03–14:49).

![Slide 12 — No shallow approximation is possible](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-12.jpg)

*Slide 12 — bottom right, the argument in a picture: g (red) crosses the line rarely, so it misses the shaded teeth of f (blue). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

**Two relatives of this result.**

- *Folding in* more dimensions. A deep network can fold its input space along an axis and reuse one decision boundary on both sides, so the number of linear regions again grows exponentially with depth (slide 13, ≈14:49–15:37).
- *Two layers against three.* A radial function, which depends only on the distance from the origin, needs a width polynomial in $d$ with three layers. With two, it needs a width of at least $c \thinspace e^{cd}$, for a constant $c$, to get the error below $c$ (slide 14, ≈16:26–17:13).

![Slide 13 — In d dimensions, similar folding arguments](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-13.jpg)

*Slide 13 — folding along a symmetry: on the right, two halves of a boundary become one after the fold. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

![Slide 14 — Exponential separation even between 2 and 3 layers](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-14.jpg)

*Slide 14 — a two-layer network adds up ridges (left and middle), and rings around the origin (right) are hard to build out of ridges. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

## Depth against width in real models

If the theory described practice, everyone would build the deepest network they could. They do not.

**Language models: the parameter count matters, the shape hardly does.** In Kaplan et al. the *aspect ratio*, width divided by depth ($d_{\text{model}} / n_{\text{layer}}$), can vary over a wide range, marked on the chart from about 10 to about 300, with nearly the same loss. Only models with no layer or one layer are clearly worse (slide 15, ≈18:46–20:18).

![Slide 15 — Depth vs width empirically](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-15.jpg)

*Slide 15 — left, loss against aspect ratio (log scale): a wide flat basin for three model sizes; right, loss against parameters falls on nearly one line for two layers and more. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

**Vision: balance wins.** (Slide 16, ≈21:04–21:52.) At about 10 million parameters on CIFAR-100, Wide ResNets of 16 and 40 layers have errors of roughly 20 to 21%, against roughly 23% for a 1,001-layer ResNet and 28% for a 1,202-layer one (read from the chart). EfficientNet compares ways of scaling up at about equal compute, in ImageNet top-1 accuracy (%):

| Model scaled | Baseline | Depth ×4 | Width ×2 | Resolution ×2 | All three ("compound") |
| --- | --- | --- | --- | --- | --- |
| ResNet-50 | 76.0 | 78.1 | 77.7 | 77.5 | 78.8 |
| EfficientNet-B0 | 77.3 | 79.0 | 78.9 | 79.1 | 81.1 |

![Slide 16 — Depth vs width in vision](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-16.png)

*Slide 16 — left, wide and shallow networks (red) sit below thin, very deep ones (grey) of the same size; right, scaling depth, width and resolution together beats scaling one. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

**Two cautions.**

- *Downstream tasks can disagree with the loss.* In Tay et al., making models deeper broadly raises pre-training quality and SuperGLUE accuracy together. Widening the feed-forward layers improves perplexity steadily, but accuracy follows less regularly: for the standard transformer, going from 2K to 6K improves perplexity a lot and accuracy hardly at all. Hashimoto warns that the plots are noisy
  (slide 17, ≈21:52–22:37).
- *Hardware changes the answer.* For a model that must run on a phone, MobileLLM goes "deep and thin" (accuracy 43.9 → 44.8 at about the same size), shares the input and output embeddings (135.0M → 118.6M parameters, 44.6), and repeats layers with shared weights (45.0 → 46.1 at 124.6M) (slide 18, ≈22:37–23:23). Repeating layers is much like the *looping* in the assignment students were working on (Assignment 5, by the dates on slide 2).

![Slide 17 — Depth vs width downstream](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-17.jpg)

*Slide 17 — left pair, scaling depth: loss and accuracy rise together; right pair, scaling feed-forward width: the blue line climbs in (a) but starts flat in (b). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

![Slide 18 — Aside: systems concerns and architecture shapes](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-18.png)

*Slide 18 — MobileLLM step by step: solid bars are accuracy, the dashed purple line is the parameter count, which drops when embeddings are shared. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

## More parameters without more compute: mixture of experts

If parameters are what counts, the natural question is how to get more of them cheaply. A **mixture of experts** (MoE) replaces the one feed-forward network of a block with several, the "experts", and lets each token use only a few. Total parameters grow, while the parameters active for any one token, and so the compute, stay the same (slide 19, ≈24:54–25:41).

![Slide 19 — Advanced: more parameters without cost](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-19.png)

*Slide 19 — a dense block sends every token through the same FFN; the sparse one sends "The" to FFN 2 and "Dog" to FFN 1. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

In Fedus et al., going from 1 to 256 experts takes the test loss from 6.0 to about 4.85 (slide 20, ≈26:28). It is not free, since all the experts have to be kept in memory.

![Slide 20 — Why MoE?](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-20.jpg)

*Slide 20 — left, test loss falls as experts are added ("256e" is 256 experts); right, MoE models (top four lines) learn faster than the dense T5-Base (purple). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

**Routing.** Each expert $i$ has a learned vector $\mathbf{e}_ i$, a "preferred sort of direction" (≈28:01). A token's input $\mathbf{u}_ t$ is scored against all of them, and only the best $K$ experts run (slide 21, ≈27:13–28:01):

$$s_{i,t} = \text{Softmax}_ i(\mathbf{u}_ t^\top \mathbf{e}_ i), \qquad g_{i,t} = s_{i,t} \text{ if it is among the top } K, \text{ else } 0, \qquad \mathbf{h}_ t = \mathbf{u}_ t + \sum_{i=1}^{N} g_{i,t} \thinspace \text{FFN}_ i(\mathbf{u}_ t)$$

**The hard part is training.** An expert that was not chosen tells you nothing about how well it would have done, and running it to find out would cost the compute you wanted to save (≈29:33). The working answer is a heuristic loss that spreads tokens evenly (slide 22, ≈29:33–31:04):

$$\text{loss} = \alpha \cdot N \cdot \sum_{i=1}^{N} f_i \cdot P_i$$

where $f_i$ is the fraction of tokens sent to expert $i$, $P_i$ the average router probability given to it, and $\alpha$ a coefficient. The gradient with respect to the router's probability for expert $i$ is proportional to $f_i$, so the more an expert is used, the harder it is pushed down. Hashimoto calls MoE "one of the more alchemical parts" of architecture design (≈27:13).
More on the [mixture of experts](mixture-of-experts.md) page.

## Part 2: why the theory does not show up

A student asks the obvious question: the depth result is a proof about real networks, so why does it not hold? "The proofs are true" (≈20:18). But the network in the proof is extremely fragile.

Each fold has slope 2 or −2, so an error made at fold $j$ of $k$ is doubled at every later fold, $2^{k-j}$ times in all. For noise of size $\sigma$ in the parameters (slide 26, ≈32:35–33:21),

$$\sup_x \vert f_\varepsilon^k(x) - f^k(x) \vert \approx 2^k \sigma$$

with $f_\varepsilon^k$ the noisy network. The sawtooth survives only if $\sigma$ is below about $2^{-k}$. In the language of [Lecture 7](10-signal-propagation-residual-connections.md), every layer's Jacobian has size 2, the exploding case (≈33:21). The construction exists, but nothing noisy, such as training, will land on it.

![Slide 26 — The sawtooth construction is fragile](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-26.jpg)

*Slide 26 — left, the exact sawtooth; right, the same network with a little noise in its parameters: four spikes are left. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

## Counting the pieces of a real network

If the worst case is misleading, measure the typical one. A ReLU network is piecewise linear, so its complexity can be counted as its number of linear pieces. Counting in the full input space is hard, but along a line $x = vt + c$, for a direction $v$ and an offset $c$, it is easy (slide 27, ≈34:07–36:26):

1. In the first layer, each unit is a straight line in $t$. Where it crosses zero, there is a breakpoint.
2. Between breakpoints the output is linear, so repeat the search for zeros inside each interval for the next layer.

Every layer *could* cut every interval in two, which would be exponential.

![Slide 27 — Let’s count the complexity of models in practice](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-27.png)

*Slide 27 — three breakpoints from layer 1 (black dots) and four from layer 2 (red squares) cut the line into eight regions. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

**At initialization it does not happen.** Hanin and Rolnick (2019) show that the expected number of regions along a segment $I$ is (slide 28, ≈36:26–37:11)

$$\mathbb{E} \thinspace \text{number of regions} \approx \vert I \vert \cdot \text{number of neurons} \cdot C_{\text{grad}} \thinspace C_{\text{bias}}$$

where the two constants depend on the gradients and biases at initialization. It is *linear in the total number of neurons*, however they are arranged. In the slide's simulation, networks of depth 1 to 8 all stay below one region per neuron. With 256 neurons the depth-8 network has the fewest regions, roughly 150 against 200 for depth 1 (read from the chart; the lecture does not comment on the order).

![Slide 28 — Model complexity at init (for a 1d slice)](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-28.png)

*Slide 28 — regions against total neurons: straight lines for every depth, below the dashed line of one region per neuron. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

**Training does not change it.** Over 20 epochs on MNIST, the number of regions per neuron dips at first and then climbs back towards its starting value, staying between about 0.8 and 1.1 for all eight networks shown (slide 29, ≈37:57–38:43). Hashimoto cautions that MNIST may not represent other training.

![Slide 29 — Complexity after training resembles those at init](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-29.jpg)

*Slide 29 — top, regions per neuron early in training (left) and over the whole run (right); bottom, the regions of a two-dimensional slice: 9,744 at the start, 4,196 after one epoch, 8,541 after twenty. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

## Simple functions first

Linear regions say how much a network can do. Which functions it *prefers*, its inductive bias, is "the million dollar question" (≈40:14). One clean experiment trains a ReLU network on a sum of sine waves of different frequencies. The lowest frequencies are learned first, and the high ones slowly and later (slide 30, ≈40:59–41:45).
High frequencies need many regions or large weights. At initialization there are few regions, and gradient descent grows the weights only slowly.

![Slide 30 — Other observations: low frequency bias of deep nets](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-30.jpg)

*Slide 30 — left, how much of each frequency has been learned (dark is all): the bottom rows fill in first; right, the fit at step 300 is nearly flat and at step 30,000 follows the target only in part. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

This is a toy, and frequency has no clear meaning for text. The general statement is the one to keep: every architecture has its own notion of simple, and it learns simple things first (≈42:31–43:18). For language, a toy study found that transformers learn one-grams first, then two-grams, then longer ones (≈48:45–49:31).

**Summary of parts 1 and 2** (slide 31, ≈49:31): complexity in theory is exponential in depth, and in practice it is close to linear in neurons, because the exponential functions break under any noise. See [realized expressivity](realized-expressivity.md).

## Part 3: where a transformer is narrow

![Slide 33 — Expressivity in transformers](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-33.jpg)

*Slide 33 — from stacked ReLUs to two questions about transformers: which layers constrain them, and how they handle dependence over time. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

Which parts of a transformer limit what it can express? Blocks can only add to the residual stream, and the input embedding is finite, but later layers can repair both. The output embedding is different: nothing comes after it (slide 34, ≈51:04–51:50).

![Slide 34 — Bottlenecks in transformers](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-34.png)

*Slide 34 — the last learned step before the softmax is one linear layer, the output embedding (purple). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

Listing the matrix multiplications of the d8 model shows two places where a small vector has to produce a large output, so that the result has low *rank* (slide 35, ≈51:50–52:39):

- **Attention scores** $QK^\top$: rank at most $d_{\text{head}} = 64$, less than the sequence length $n$.
- **Output logits:** rank at most 512, the hidden size, for a vocabulary of 4,096.

![Slide 35 — A closer look at the transformer matmuls](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-35.png)

*Slide 35 — the two narrow places in red; the MLP first expands and is "full rank". The slide gives the MLP's inner size as 2048; Lecture 1's configuration table gives 3.5 times 512, which is 1792. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

## The softmax bottleneck

Let $H$ hold the final hidden states, one row of size $d$ per context, and let $W$ be the output embedding. The logits $HW^\top$ have rank at most $d$. Turning them into log-probabilities subtracts one constant per row, $\log Z$, which adds at most one to the rank (slide 36, ≈53:25–54:12):

$$\text{rank}(HW^\top) \le d \quad \Rightarrow \quad \text{rank}(HW^\top - \log Z \thinspace \mathbf{1}^\top) \le d + 1$$

Nothing says that the true log-probabilities of language have such a low rank. If they do not, no amount of computation in the layers below can fix it. The only cure is a wider stream (≈54:12–54:58).

**It narrows the gradient too.** In the backward pass the gradient is projected onto the same $d$-dimensional subspace, and Godey and Artzi (2026) find that 95 to 99% of its norm is lost in GPT-2, Pythia, Llama-3 and Qwen-3 (slide 37, ≈54:58–55:45). So the bottleneck can hurt the learning of the whole network, and not only its last layer.

![Slide 37 — A representation bottleneck is a gradient bottleneck](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-37.jpg)

*Slide 37 — left, the model's log-probabilities (blue) can only lie on a plane, while the true ones (orange) do not; right, only the part of the gradient inside that plane (blue arrow) gets back into the network. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

**How much it matters.** In models of about 2B parameters whose output head was limited to rank $D$, higher rank learns much faster; the slide says 16 times. After about 10 billion tokens the validation loss is roughly 3.51 at rank 32, 3.15 at rank 128, 3.02 at rank 512 and 2.99 at rank 4,096 (read from the chart; slide 38, ≈55:45). The gains shrink quickly
as rank grows, because real language does not have unlimited rank either: few words are possible in any given place (≈57:22–58:10).

![Slide 38 — Impacts of changing the head rank](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-38.jpg)

*Slide 38 — left, loss during training for ranks 32 (dark) to 4,096 (yellow); right, the same order in average benchmark score. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

There is a lesson for reading experiments. If a wider model does better, the reason may be neither more computation nor more parameters, but a relieved output layer, "in a very computationally inefficient way" (≈56:32). "You have to respect your output layers" (≈56:32).

## The attention bottleneck

Attention has the same weakness in the middle of the network. Queries and keys are projected down to the head size to keep the cost manageable (≈59:44). In standard scaling, more heads means smaller heads. Bhojanapalli et al. (2020) compare that with keeping the head size fixed (slide 40, ≈59:44–1:00:30). SQuAD F1 for BERT-large:

| | 8 heads | 12 heads | 16 heads | 32 heads |
| --- | --- | --- | --- | --- |
| standard: $d$ = 1024, $d_{\text{head}} = d/h$ (336M parameters) | 90.89 | — | 90.61 | 90.45 |
| fixed $d_{\text{head}}$ = 128, $d$ = 512 | 89.6 (168M) | 90.25 (193M) | 90.43 (218M) | 90.95 (319M) |

Here $h$ is the number of heads. With shrinking heads the score falls as heads are added. With fixed heads it rises, though the model grows too.

![Slide 40 — The low-rank bottleneck in attention](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-40.jpg)

*Slide 40 — left, perplexity: the standard models with 8, 16 or 32 heads lie on top of each other, while fixed-size heads improve with their number (green, dark blue); right, larger heads help too. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

**Yet practice has mostly ignored it** (≈1:00:30). The likely reason is what attention is used for. To point at a single position among $n = 128$ keys, a head of about 16 dimensions is enough, and two positions need little more. Only a random, spread-out pattern needs about as many dimensions as there are keys (slide 41, ≈1:01:15–1:02:01). If attention
mostly retrieves a few items, low rank is no real handicap.

![Slide 41 — Understanding the low rank attention bottleneck](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-41.png)

*Slide 41 — error in matching a target pattern against head size, both on log scales: one or two positions (blue, red) become easy by 16 to 32, a diffuse pattern (green) is still poorly matched at 128. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

This gives a general method: find the low-rank multiplications, then ask what each does to the work the network has to do (≈1:02:47). See [rank bottlenecks](rank-bottlenecks.md).

## Expressivity over sequences

So far each step was considered alone. What can a whole sequence model compute? [Lecture 8](11-time-mixing-lstms-attention-ssms.md#part-3-how-much-can-a-state-hold) measured the memory of recurrent models, and there are proofs to go with it (slide 43, ≈1:04:19–1:05:52):

- **$q$-sparse averaging:** at the end of the sequence a query names $q$ positions, and the model must average them. Attention looks them up, with rank about $q \log N$ for a sequence of length $N$. An RNN learns only at the end which items mattered, so it must have stored everything: $\Omega(N)$ bits of state.
- **Repeating a string:** attention finds the earlier copy and reads on. An RNN again has to store the whole string.

![Slide 43 — Capacity bottlenecks in RNNs/SSM](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-43.png)

*Slide 43 — attention reaches back to the three items it needs; the RNN has to carry all nine along. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

In theory, then, transformers are generally more expressive than RNNs and SSMs, though the comparison is "kind of cheating", since attention uses much more memory (≈1:05:52).

## Shortcuts: sequential tasks in few layers

Those tasks suit attention. What about tasks made for an RNN? **Simulating a finite automaton** is one: a machine with a few states reads symbols one at a time and changes state by a fixed rule. Tracking whether a string of bits has an even or odd number of ones (*parity*) is the simplest example, and following a character around a grid is another
(slide 44, ≈1:06:39–1:07:27).

![Slide 44 — Expressivity in ‘naturally sequential’ tasks](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-44.png)

*Slide 44 — automata from a parity counter to a Rubik's cube; Q lists the states and Σ the input symbols. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

An RNN needs $T$ steps for an input of length $T$. A transformer can do with far fewer, where a step is now one layer (slide 45, ≈1:08:13–1:08:59):

| Method | Steps | Why it works |
| --- | --- | --- |
| Follow the definition | $T$ | one update per symbol, as an RNN does |
| Tree | $O(\log T)$ | updates can be combined in pairs, by associativity |
| Krohn–Rhodes theory | $\tilde{O}(\vert Q \vert^2)$, where $\vert Q \vert$ is the number of states | independent of the length, but only for "solvable" automata |

![Slide 45 — Low depth shortcuts](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-45.jpg)

*Slide 45 — a chain, a tree and a single gathering step for the same computation. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

The idea behind the tree is that each symbol acts on the states like a matrix. A run of the automaton is a product of matrices, and a product can be grouped in any way. Parity is simpler still: add up the bits and take the sum modulo 2, which attention can do in one go (slide 46, ≈1:11:16–1:12:03).

![Slide 46 — Example: parity computation](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-46.jpg)

*Slide 46 — parity as a chain of flips (left) or as one sum (right). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

**Do transformers learn these?** On sequences of length 100, yes: most of the automata shown are solved to 99% or better with 7 layers or fewer. Harder ones need more. The hardest shown, $S_5$, is at 51.8% with 8 layers and 97.2% with 12 (slide 47, ≈1:12:48).

![Slide 47 — Do transformers actually learn ‘shortcut’ low depth solns?](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-47.jpg)

*Slide 47 — left, accuracy by automaton (rows) and number of layers (columns); right, attention patterns on the grid task: a uniform sum, then a look at each boundary. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

**But the solutions are brittle**, "kind of like that sawtooth construction" (≈1:12:48). In this test the training lengths end at 40. Beyond that the transformer's accuracy falls away, and the LSTM stays perfect. The only transformer that matches it is the one labelled "Scratchpad+recency", which writes out its steps and, going by the label, favours recent tokens
(slide 48, ≈1:12:48–1:13:35).

![Slide 48 — … but these strategies are brittle](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-48.jpg)

*Slide 48 — accuracy against length, with training lengths left of the dashed line: only the LSTM and "Scratchpad+recency" (both along the top) keep working. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

## Hard limits, and chain of thought

Work by Will Merrill and others places transformers in the hierarchy of computational complexity, for inputs of length $n$ (slide 49, ≈1:13:35–1:15:07):

| Model | Class | Can do |
| --- | --- | --- |
| Transformer with constant precision | $\mathsf{AC}^0$ | not even parity |
| Fixed-depth transformer; S4, Mamba | $\mathsf{TC}^0$ | parity, counting, majority; not every finite automaton, if $\mathsf{TC}^0 \ne \mathsf{NC}^1$ |
| Nonlinear RNN, or transformer whose depth grows | | every finite automaton |
| Transformer with depth $\log n$ | | also graph connectivity |
| Transformer with polynomial depth | | all of $\mathsf{P}$ |

![Slide 49 — Hard limits to sequence expressibility](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-49.png)

*Slide 49 — the classes from small to large, each with a typical problem; only the first inclusion is known to be strict. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

$\mathsf{AC}^0$ and $\mathsf{TC}^0$ are known to be different, and whether the later classes are is open (≈1:15:54). The fixed-depth result assumes that numerical precision grows with the logarithm of the input length. Constant precision is the natural assumption for real computers and the wrong one for this theory, which asks about arbitrarily long inputs (≈1:16:40).

**Chain of thought can replace depth.** A model that writes extra tokens before its answer climbs the same ladder (slide 50, ≈1:16:40–1:17:28):

| Extra tokens | What it can do |
| --- | --- |
| none | $\mathsf{TC}^0$: parity yes, $S_5$ no |
| $O(\log n)$ | stays within $\mathsf{L}$; the slide notes "no known problem it helps" |
| $O(n)$ | all regular languages, so any finite automaton |
| polynomial in $n$ | exactly $\mathsf{P}$ |

![Slide 50 — Chain of thought can substitute for depth](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-50.png)

*Slide 50 — four rungs, from no chain of thought to a polynomial number of steps. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

(In the talk, logarithmically many tokens "can get into L", which sounds like a gain, ≈1:17:28. The slide gives $\mathsf{L}$ only as an upper limit.) See [what sequence models can compute](what-sequence-models-can-compute.md).

## Summary

Theoretical expressivity is elegant and strongly favours depth. It does not capture what happens in trained models, where complexity is closer to linear in the number of neurons and the clever constructions are too fragile to be learned or to generalize. The limits that matter are specific to the architecture, such as low rank at the output and in attention, and
finding them takes experiments (slide 51, ≈1:17:28–1:18:16).

## Questions from the class

- **Is a deep network strictly better than a shallow one?** In terms of expressiveness, yes, it is generally more expressive (≈18:00–18:46).
- **The proofs are about real networks, so why don't they apply?** Networks in practice are transformers and the proof is not about those, but that is not the main reason. The construction does not survive noise (≈20:18, answered at ≈32:35).
- **What is** $\mathbf{e}_ i$ **in the router?** An extra learned vector per expert: the direction of input it prefers (≈28:01).
- **Are only the MLPs turned into experts?** Yes, as standard. MoE attention has been tried, is not popular, and is reportedly painful to train (≈28:48).
- **What does it mean that the number of regions falls and then rises during training?** Hashimoto would not read much into it. Probably only a few of the thousands of regions do active work, and the data does not constrain the rest (≈38:43–39:29).
- **How relevant are high frequencies to real deep learning?** The broad claim, that networks learn simple functions first, is probably true in general. The sine-wave version should not be taken literally: do not Fourier-transform your data (≈42:31–43:18).
- **Doesn't width also give exponentially many concepts?** With step functions, $n$ units can encode $2^n$ combinations, but they can be combined only in very limited ways. The number of breakpoints stays linear in width, while depth multiplies them (≈44:03–45:41).
- **If simple things are learned first, should easy data come first?** Results on such curricula are "very mixed". Data order does help when quality varies and the best data, closest to the intended use, comes last, as in mid-training (≈46:27–47:13).
- **What is the low-frequency bias of a language model?** There is no clean story. Someone in the room suggests n-grams: features that look only at the last token are the low frequencies (≈48:00–49:31).
- **Why do returns diminish as the output rank grows?** Because natural language itself has limited rank: grammar and meaning leave few options in each position. The tokenizer matters as well, since it sets the vocabulary (≈57:22–58:10).
- **Would a still higher rank hurt?** Not the loss, but it costs compute (≈58:58).
- **Couldn't an SSM use the same shortcut?** Probably. Rewriting its serial computation in parallel form uses the same trick, associativity (≈1:10:31–1:11:16).
- **What does constant precision mean?** That the number of bits does not grow with the length of the input (≈1:15:54).

## Related pages

[Depth versus width](depth-versus-width.md) · [Realized expressivity](realized-expressivity.md) · [Mixture of experts](mixture-of-experts.md) · [Rank bottlenecks](rank-bottlenecks.md) ·
[What sequence models can compute](what-sequence-models-can-compute.md) · [Scaling laws](scaling-laws.md) · [Memory capacity of sequence models](sequence-memory-capacity.md) · [Signal propagation](signal-propagation.md) ·
[Lecture 7](10-signal-propagation-residual-connections.md) · [Lecture 8](11-time-mixing-lstms-attention-ssms.md) · [Quiz 5 review](14-depth-width-looped-transformers-moe-quiz.md), which tests depth against width, looping, the softmax bottleneck and MoE routing on the course's model
