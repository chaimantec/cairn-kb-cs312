# Mixture of experts

A mixture of experts (MoE) gives a model more parameters without more compute per token. It matters in this course because loss depends mostly on the total number of parameters ([depth versus width](depth-versus-width.md)). Lecture 9 gives a short overview (≈24:08–31:50). Hashimoto points to CS336 for a fuller treatment; [SEE_ALSO](../SEE_ALSO.md) says how to reach that
course's knowledge base. Source: [Lecture 9](13-depth-vs-width-transformer-bottlenecks.md). The measurements on the course's own model come from the [Quiz 5 review](14-depth-width-looped-transformers-moe-quiz.md), and their citations name it.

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

## On the course's model

Assignment 5 replaces every MLP of the [d8 model](d8-model-organism.md) with four full-size experts and top-1 routing, the chosen expert's
output multiplied by four times its router probability. That stores 100.7M parameters against d8's 34.6M at about the same compute per
token, and lowers the loss from 2.9318 to 2.8916 at learning rate .003 (Quiz 5 review, slide 40). The
[Quiz 5 review](14-depth-width-looped-transformers-moe-quiz.md#q4-moe-routing-methods) asked what the router contributes to that.

**A frozen router is as good as a learned one; a random one is much worse.** With the router matrix fixed at its random initialization,
the loss is 2.8917, against 2.8916 for the learned router; routing every token to a fresh random expert gives 3.0818, worse than dense
(Quiz 5 review, slide 22). Random routing fails because the experts cannot specialize and each receives only a quarter of the gradient
(Quiz 5 review, slide 23). A frozen router still sends the same inputs to the same expert, like the hash layers of Roller et al. (2021),
and it still reads the embeddings, so "Even if router is frozen, model can adapt embeddings to match router" (Quiz 5 review, slide 24).
Fan et al. (2024) found the same in a multilingual model (Quiz 5 review, slide 23).

**The balancing loss above wins.** Four fixes to the learned router were each tuned over seven learning rates: an auxiliary balancing loss of
the form above with coefficient .01 reached 2.8690, quantile balancing (per-expert biases reset after every step to equalize the load)
2.8940, starting all experts from the same weights 2.9140, and dropping the router probability from the combine weight 2.9456 (Quiz 5
review, slide 26; quiz paper, appendix A.4). The auxiliary loss is a softer penalty that lets the model find its own allocation, while
quantile balancing enforces it and is the safer choice when routing is unstable; "Marin uses QB" (Quiz 5 review, slide 28, ≈11:32–12:18).

**Without balancing, the load is erratic across layers.** The coefficient of variation of the experts' load (0 for an even load, 1.73 when
every token goes to one expert) is 1.730, 0.152, 0.706, 1.604, 1.284, 1.640, 0.824 and 1.732 over the eight layers of the unbalanced
router: the first and last layers have nearly collapsed onto one expert, and there is no trend (Quiz 5 review, slide 30). With either
balancing method it stays below about 0.16 in every layer (Quiz 5 review, slide 31). Some MoE models make the first layer a dense MLP to
stabilize training (Quiz 5 review, ≈15:29).

![Slide 32](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-32.jpg)

*Quiz 5 review, slide 32 — load imbalance by layer: the unbalanced router (thick red) and cloned experts (purple) swing between layers, while auxiliary (green) and quantile (blue) balancing stay near zero. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

**Routers grow more confident with depth.** The normalized entropy of the unbalanced router's probabilities stays between about 0.6 and
0.8 for the first four layers and falls to 0.13 at the eighth (Quiz 5 review, slide 34), and every trained router shows the same fall
(Quiz 5 review, slide 36): "Later layers have more available information from better embeddings, so they can make more confident
predictions about routing" (Quiz 5 review, slide 35).

**Experts do not pay for shared layers.** At d8's memory and compute, a model can loop a shared core of blocks and spend the saved
parameters on experts. On the course's recipes the plain dense model still wins, 2.9324 against 2.9555 for the best looped MoE (Quiz 5
review, slide 38): looping costs about 0.02 per pass, while each doubling of the experts gains about 0.02 (Quiz 5 review, slides 39 and
40). Tian et al. (2025) measure how much compute a dense model needs to match an MoE, and find the advantage growing as fewer experts are
active per token (Quiz 5 review, slide 41). With better recipes the gap shrinks to under 0.005 but does not close (Quiz 5 review, slide 42).

## When data is repeated

All of the above is one-pass training. [Lecture 11](16-compression-description-length-generalization.md) looks at experts from the side of [description length](minimum-description-length.md): they lengthen the model's description at a fixed runtime, the opposite of looping (Lecture 11, slide 58, ≈36:40–37:27). That suggests they should do worse when data is scarce, and there is "(limited) evidence" for it.
In Jha et al. (2026), with compute and active parameters matched, sparser models win when data is seen a few times, but overfit sooner: at 32 repetitions the sparsest model measured has a loss near 7.0, against about 5.3 for the dense one. With dropout of 0.4, sparser models stay ahead at every repetition rate (Lecture 11, slide 60). Kotha doubts how much that
second result means, because dropout seems to hurt the dense model too (Lecture 11, ≈38:13).

**On the course's model** the [Quiz 6 review](17-dropout-learning-rate-schedules-ema-quiz.md) finds the same direction. With 30M tokens of DNA repeated 32 times and all hyperparameters left at the dense model's values, the loss rises with every added expert, from 1.262 with one (the dense model) to about 1.270 with eight (Quiz 6 review, slide 4).
A recipe with more regularization might do better, but "at least a naive recipe doesn't benefit" (Quiz 6 review, ≈1:38).

![Lecture 11, slide 60 — Mixture of Experts](../raw/images/16-compression-description-length-generalization/slide-60.jpg)

*Lecture 11, slide 60 — loss against how often the data is repeated: without dropout (left) the sparser models (green) blow up at 32 repetitions; with it (right) they do not. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

## Related pages

[Lecture 11](16-compression-description-length-generalization.md) · [Quiz 5 review](14-depth-width-looped-transformers-moe-quiz.md) · [Depth versus width](depth-versus-width.md) · [Scaling laws](scaling-laws.md) · [Rank bottlenecks](rank-bottlenecks.md) · [Hyper-connections and attention residuals](hyper-connections-and-attention-residuals.md), tested on an MoE model · [The d8 model](d8-model-organism.md), which is dense
