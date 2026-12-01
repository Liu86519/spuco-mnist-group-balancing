# SpuCoMNIST: ERM, clustering, group balancing

Coding assignment for the BigML research application at UCLA. The notebook implements a three-step pipeline against spurious correlations on SpuCoMNIST with the [SpuCo](https://github.com/BigML-CS-UCLA/SpuCo) package:

1. train a model with ERM,
2. cluster the training inputs by the output of that model to infer groups,
3. retrain with group-balanced batches built from the inferred groups.

**Notebook (code and outputs):** [`spuco_mnist_george.ipynb`](spuco_mnist_george.ipynb) · [open in Colab](https://colab.research.google.com/github/Liu86519/spuco-mnist-group-balancing/blob/main/spuco_mnist_george.ipynb)

## What is in it

- **Part 1** runs the pipeline with the settings of the SpuCo quickstart: `ERM`, `Cluster` (K-means on the logits, 2 clusters per class), `GroupBalanceBatchERM`, `Evaluator`.
- **Part 2** inspects the inferred groups against the true background colours, clusters the softmax outputs instead of the logits with the number of clusters chosen by the silhouette score, and compares both groupings under two retraining recipes with 3 seeds each.
- **Part 3** adds a random shift of up to 2 pixels to the training images of the retraining stage and compares it with the same recipe without the shift, 3 seeds each.

## Running it

Open the notebook in Colab with a T4 GPU and run all cells; it takes about 30 minutes. The only dependency beyond the Colab defaults is `spuco==2.0.3`.

## References

- SpuCo package and benchmark: Joshi et al., [arXiv:2306.11957](https://arxiv.org/abs/2306.11957)
- GEORGE: Sohoni et al., *No Subclass Left Behind*, NeurIPS 2020, [arXiv:2011.12945](https://arxiv.org/abs/2011.12945)
