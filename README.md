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

## Results

Test accuracy in percent, mean ± standard deviation over 3 retraining seeds, from the run saved in the notebook. Worst-group accuracy is the lowest of the 25 (class, background colour) group accuracies.

| Groups from step 2 | Retraining in step 3 | Worst-group | Mean over groups |
| --- | --- | --- | --- |
| K-means on logits, 2 clusters per class (quickstart) | quickstart: 5 epochs, lr 1e-3, wd 5e-4 | 0.2 ± 0.2 | 44.0 ± 4.2 |
| same | 10 epochs, lr 1e-2, wd 1e-2, early stopping | 5.1 ± 6.1 | 54.2 ± 6.1 |
| K-means on softmax outputs, number of clusters by silhouette score | quickstart: 5 epochs, lr 1e-3, wd 5e-4 | 44.7 ± 33.3 | 72.1 ± 15.3 |
| same | 10 epochs, lr 1e-2, wd 1e-2, early stopping | 76.7 ± 1.3 | 90.2 ± 0.7 |
| same | 5 epochs, lr 1e-2, wd 5e-4, early stopping | 57.9 ± 6.0 | 84.5 ± 0.4 |
| same | 5 epochs, lr 1e-2, wd 5e-4, early stopping, random shift | 79.3 ± 0.5 | 92.2 ± 1.0 |

The softmax clusters coincide exactly with the true groups in this run. The ERM model and the inferred groups come from a single seed, early stopping uses group labels on the validation set, and the recipes beyond the quickstart were chosen in exploratory runs on the same benchmark; the notebook's Notes section lists these caveats.

## Running it

Open the notebook in Colab with a T4 GPU and run all cells; it takes about 30 minutes. The only dependency beyond the Colab defaults is `spuco==2.0.3`.

## References

- SpuCo package and benchmark: Joshi et al., [arXiv:2306.11957](https://arxiv.org/abs/2306.11957)
- GEORGE: Sohoni et al., *No Subclass Left Behind*, NeurIPS 2020, [arXiv:2011.12945](https://arxiv.org/abs/2011.12945)
