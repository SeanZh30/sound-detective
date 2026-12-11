# Regularized transfer gMLP optimization

This follow-up responds to the first HW4 gMLP's overfitting and 58.51% mean fold accuracy. The original run files, configuration and weights remain unchanged.

## Design fixed before this follow-up's evaluations

1. Use the **original AudioSet-pretrained PANNs Cnn6**, not the HW2 six-class fine-tuned model. Keep all encoder weights and BatchNorm statistics frozen.
2. Decode each recording independently to mono 32 kHz, crop/pad to five seconds, and run the CNN. Pool its 512-channel temporal activations globally and in four ordered regions (max plus mean); apply the pretrained fc1 projection to obtain five 512-dimensional tokens.
3. Fit StandardScaler only on each outer fold's training partition. Add a global linear classifier and a small residual gMLP correction: width 32, one block, residual-logit multiplier 0.25, zero-initialized correction head. The head is much smaller than the original gMLP and preserves a direct global path.
4. Train two predefined gMLP regularization settings (dropout 0.5/0.7, AdamW weight decay 0.05/0.1, label smoothing 0.05/0.1, learning rate 0.0005/0.0003). Each runs for 60 epochs. Choose the checkpoint and setting using only that outer fold's validation cross-entropy.
5. Separately train a global linear head with the same pretrained representation as a control. It is not included in gMLP configuration selection.

No configuration is selected using an average validation score across outer folds: a record that is validation in one fold is test in another. Selection stays local to each outer fold. Choices are persisted in `validation-fold*.json` before accessing that fold's test tensors. The full candidate histories, selected checkpoints and all test predictions are retained.

The same HW3 source-purge function and official test/validation/train assignments are reused. Feature extraction requires no labels or fitting, so frozen representations can be cached for the entire dataset without supervised leakage. Encoder BatchNorm runs in evaluation mode. Pretraining is external, however: **AudioSet content overlap with UrbanSound8K has not been audited**. The source-purge guarantee applies to supervised UrbanSound8K splits only.

## Reproduce

From the repository root, with the standard dependencies and original UrbanSound8K audio installed:

```bash
python -m training.hw4.optimized.prepare
python -m training.hw4.optimized.train
python -m training.hw4.analyze
```

Preparation caches features under Git-ignored `data/cache/hw4-transfer-features.npz`; the exported frozen encoder is `encoder.pt`. The new encoder and selected heads are included for inference, so downloading the original training audio is unnecessary for uploaded WAVs. The cache and configuration are hashed. To retrain completed folds, back up the corresponding `results/transfer*-fold*.json` and checkpoints before rerunning; completed matching runs resume without training again.

Serving uses **fold 1** throughout. It does not ensemble the cross-validation checkpoints, since other checkpoints saw the fold-1 demo recordings. CPU inference is checked against the GPU-extracted evaluation features with a small numerical tolerance.

## Interpretation

This is an exploratory follow-up on a benchmark whose earlier results were already seen. It changes representation, pretraining, regularization, head architecture and training budget. Improvements over HW3 are not evidence that gMLP alone caused the gain. The transfer-linear control helps separate representation quality from the added head. One seed per fold remains a limitation; fold SD is not a confidence interval or a significance test. A genuinely external evaluation is still needed.

See the combined `training/hw4/results/dashboard.json` and final report for measured results. Encoder attribution and licensing are in [ATTRIBUTION.md](ATTRIBUTION.md).
