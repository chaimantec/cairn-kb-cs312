# Mixture of experts

A mixture of experts (MoE) gives a model more parameters without more compute per token. It matters in this course because loss depends mostly on the total number of parameters ([depth versus width](depth-versus-width.md)). Lecture 9 gives a short overview (≈24:08–31:50). Hashimoto points to CS336 for a fuller treatment; [SEE_ALSO](../SEE_ALSO.md) says how to reach that
course's knowledge base. Source: [Lecture 9](13-depth-vs-width-transformer-bottlenecks.md).

## The idea

Replace the feed-forward network of a transformer block with $N$ separate ones, the **experts**, and a router that sends each token to a few of them. The *total* number of parameters grows with $N$. The number *active* for a token, and so the compute, does not (slide 19, ≈25:41). Normally only the MLPs are split. Versions with attention experts exist but are not popular (≈28:48).

![Slide 19 — Advanced: more parameters without cost](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-19.png)

*Lecture 9, slide 19 — a dense block and a sparse one; in the sparse block two tokens go to different FFNs. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

**The gain.** In the Switch Transformer paper (Fedus et al. 2022), test loss falls from 6.0 with one expert to about 4.85 with 256, as total parameters grow from a few hundred million to over ten billion. MoE versions of a base model also reach a given quality in far fewer steps than the dense one (slide 20, ≈26:28). **The price** is memory: every expert has to be stored.

![Slide 20 — Why MoE?](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-20.jpg)

*Lecture 9, slide 20 — left, loss against total parameters, labelled by the number of experts; right, learning curves for 16 to 128 experts above the dense T5-Base. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

## Routing

For token $t$ with input $\mathbf{u}_ t$, each expert $i$ gets a score from the inner product with its learned vector $\mathbf{e}_ i$. The $K$ best are run, weighted by their scores, and added to the residual stream (slide 21, from Dai et al. 2024, ≈27:13–28:01):

$$s_{i,t} = \text{Softmax}_ i(\mathbf{u}_ t^\top \mathbf{e}_ i), \qquad \mathbf{h}_ t = \mathbf{u}_ t + \sum_{i \in \text{top-}K} s_{i,t} \thinspace \text{FFN}_ i(\mathbf{u}_ t)$$

(The slide writes the same thing with a gate that is zero for every expert outside the top $K$.)

## Balancing the load

Two problems meet here. The router gets no information about experts it did not choose, and running them to find out would cost what the method is meant to save (≈29:33). And hardware is used well only if the experts get similar amounts of work, which training does not bring about by itself (slide 22).

The usual cure is an auxiliary loss. For a batch of $T$ tokens, with router probabilities $p_i(x)$ for token $x$ (slide 22, ≈29:33–31:04):

$$\text{loss} = \alpha \cdot N \cdot \sum_{i=1}^{N} f_i \cdot P_i, \qquad P_i = \frac{1}{T} \sum_x p_i(x)$$

where $f_i$ is the fraction of tokens that were actually sent to expert $i$ and $\alpha$ sets the strength. Its derivative with respect to $p_i(x)$ is $\alpha N f_i / T$ (the slide's formula, written with $f_i$). A popular expert is therefore pushed down harder than an idle one, and tokens spread out.

This is "a very heuristic process for the most part", but it works well in practice (≈31:04).

## Related pages

[Depth versus width](depth-versus-width.md) · [Scaling laws](scaling-laws.md) · [Rank bottlenecks](rank-bottlenecks.md) · [Hyper-connections and attention residuals](hyper-connections-and-attention-residuals.md), tested on an MoE model · [The d8 model](d8-model-organism.md), which is dense
