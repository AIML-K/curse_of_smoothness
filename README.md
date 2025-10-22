# Code for "**Curse of Smoothness in Functional Neural Networks**" in *IEEE Signal Processing Letters*

### Abstract

Functional neural networks (FNNs) have emerged as powerful tools for modeling complex relationships in functional data, leveraging the flexibility of deep learning to capture non-linear patterns.
However, most components of FNNs are directly borrowed from standard deep neural networks, such as element-wise non-linear activation functions and gradient-based optimization strategies.
In this study, we investigate how the functional nature of FNNs affects gradient-based optimization.
Analogous to the well-known vanishing gradient problem, we theoretically show that the smoothness of the hidden state function bounds the weight gradient norm, a phenomenon we call the *curse of smoothness*.
Empirically, we demonstrate that FNN optimization becomes significantly more difficult as model depth increases, compared to conventional deep neural networks.
In particular, we verify that gradients in FNNs vanish in deeper layers as the hidden state functions become smoother.
These findings suggest that applying standard deep learning techniques to functional data without accounting for the unique properties of functional data can lead to misleading or suboptimal results.

[Paper](https://github.com/cth127/cth127.github.io/blob/main/assets/pdf/2025/IEEE2025_Paper.pdf)

### To reproduce the results

1. Download BCI Competition Dataset from [here](https://www.bbci.de/competition/iv/#dataset2a)
2. Install requirements according to `requirements.txt`.
3. Download BCI dataset and place it on `/data/` folder.
4. Run `run.sh` to obtain Table 1.
5. Run notebooks in `/notebook/` folder to obtain the Figure 1.


