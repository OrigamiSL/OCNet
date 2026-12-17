# OCNet: Multivariate Load Forecasting With Orthogonal Channel Representations and Classification-Guided Adaptive Sharing

This repository contains the core model implementation of **OCNet** for multivariate load forecasting.

## Release status

This is a **partial source release** containing the model architecture and core methods. The complete training and testing interfaces, data-loading pipeline, experiment entry points, and reproduction scripts will be released **after the paper is accepted**. Datasets, trained checkpoints, and prediction outputs are not included in this release.

## Method

OCNet combines three components:

- **Classification-guided adaptive sharing (CAS):** learns channel-independent representations using channel identities as supervision. Correct-identity confidence selects relatively distinctive patterns for exclusion from shared interactions, while retaining their local forecasting paths.
- **Parallel channel orthogonalization:** masked channel cross-attention generates a compact set of public channel representations. Soft orthogonality and masked ridge reconstruction encourage distinct basis directions and coverage of the channels selected for sharing.
- **Comprehensive forecasting:** temporal cross-attention extracts local information from historical patches, and channel cross-attention incorporates the public representations. Excluded channels bypass the shared increment.

## Included code

```text
CAS/
  Model.py       # Channel-identity classification model
  Modules.py     # Channel-independent MLP blocks
  sharing.py     # Correct-identity confidence and sharing exclusion mask
OCNet/
  Model.py       # Public representation generator and forecasting model
  Modules.py     # Temporal/channel attention and decoder blocks
  losses.py      # Soft orthogonality and masked ridge reconstruction
utils/
  embed.py       # Sequence embedding
  RevIN.py       # Reversible instance normalization
```

The released modules require PyTorch 2.1 or later. The development environment used Python 3.11 and PyTorch 2.1.0. Install the core dependency with `pip install -r requirements.txt`.

## Model interfaces

Inputs use shape `[batch, input_length, channels]`. `CAS_model` returns channel representations `[batch, channels, hidden_dimension]` and identity logits `[batch, channels, channels]`. `sharing_mask` converts these logits into correct-identity scores and a Boolean exclusion mask; `True` indicates exclusion. The default threshold is `gamma=0.8`.

The forecasting model `OCNet` accepts the historical input, CAS representations, and exclusion mask, and returns predictions, public representations, the orthogonality loss, and the reconstruction loss. Its `dec_in` argument specifies the number of public bases. Input and prediction lengths must be divisible by `patch_size`. The forecasting decoder contains `2 * layer_num` stages, and the public-representation generator contains `layer_num` stages.

The method uses two training stages: CAS is trained using channel-identity cross entropy, then frozen while the remaining model is optimized. This release provides the modules and auxiliary objectives; the experiment-level training and testing interfaces will accompany the full release after acceptance.

## Acknowledgements

The implementation uses reversible instance normalization (RevIN), GeGLU activation, standard soft orthogonality regularization, and ridge least-squares reconstruction:

- [RevIN](https://openreview.net/forum?id=cGDAkQo1C0p), ICLR 2022.
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202), 2020.
- [Can We Gain More from Orthogonality Regularizations in Training Deep Networks?](https://arxiv.org/abs/1810.09102), NeurIPS 2018.
- [Ridge Regression: Biased Estimation for Nonorthogonal Problems](https://doi.org/10.1080/00401706.1970.10488634), 1970.

## Citation

The citation record will be added after publication.
