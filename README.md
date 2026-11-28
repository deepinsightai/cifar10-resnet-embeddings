# Image Classification with Pretrained ResNet-18 Embeddings (CIFAR-10)

Uses a frozen ImageNet-pretrained ResNet-18 as a feature extractor for CIFAR-10 and compares simple classifiers on the 512-d embeddings.

- Embedding extraction in PyTorch, with alignment checks and a negative control
- t-SNE of the embedding space, with neighborhood-purity analysis
- Nearest-centroid classifiers (Euclidean vs cosine) vs logistic regression (86.3% vs 74.8% / 75.5% test accuracy), compared with McNemar tests
- PCA to 50 and 10 dimensions, and a multi-prototype (e-means) classifier checked against scikit-learn k-means

Run `cifar10_resnet_embeddings.ipynb` top to bottom. CIFAR-10 downloads automatically via torchvision.

```
pip install -r requirements.txt
```
