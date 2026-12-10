# COMP-263 Project Proposal: 
# Metastatic Cancer Detection in Histopathology Patches
Nov 19, 2026  

We will build a deep learning system that flags metastatic breast cancer in 96x96 lymph node tissue patches, using the Kaggle Histopathologic Cancer Detection dataset. We will compare a custom CNN, an autoencoder-pretrained CNN, and EfficientNetB0 trained both from scratch and with ImageNet transfer learning.
## Group members


| # | Name | Student ID | Primary role |
| --- | --- | --- | --- |
| 1 | Aytekin Akbulut | 301121426 | Data pipeline and preprocessing |
| 2 | Kekelani Dayo | 301451023 | Experiment 1: custom CNN |
| 3 | Syeda Farwah Fatema | 301387455 | Experiment 2: autoencoder |
| 4 | Abba Hammond | 301319892 | Experiment 3: Efficient Net |
| 5 | Misha Mansoor  | 301327772 | Evaluation, report and presentation lead |
## Problem and motivation
The task is binary image classification: does a tissue patch contain metastatic tumor tissue or not? When breast cancer spreads, the lymph nodes under the arm are usually the first place it reaches. Pathologists find these metastases by scanning whole-slide images by hand, which is slow, tiring, and easy to get wrong.

An accurate patch classifier could pre-screen slides and point pathologists to suspicious regions. In this setting, a missed tumor costs far more than a false alarm, so we will track recall and AUC, not only accuracy.

**Scope.** We classify individual patches only. Whole-slide diagnosis, tumor segmentation, and clinical deployment are out of scope.
## Dataset
We will use the [Kaggle Histopathologic Cancer Detection](https://www.kaggle.com/c/histopathologic-cancer-detection/data) competition data. It is a de-duplicated version of the PatchCamelyon (PCam) benchmark, which was cut from the Camelyon16 lymph node slides. It is large and labelled, which meets the COMP 263 non-trivial requirement.

| Property | Value |
| --- | --- |
| Task | Binary classification (tumour = 1, normal = 0) |
| Training images | 220,025 labelled RGB patches, 96x96 px, .tif |
| Kaggle test images | 57,458 (unlabelled, for leaderboard submission only) |
| Labels | train_labels.csv (image id, label) |
| Label rule | Positive if at least one tumour pixel lies in the centre 32x32 region |
| Size | About 6 to 7 GB |
**Preprocessing and splits**

- Hold out a labelled test set from train_labels.csv (70 / 15 / 15 train / validation / test, stratified by label), because Kaggle's test labels are hidden.

- Scale pixels to [0, 1] and normalize per channel.

- Augment training data with random flips, 90-degree rotations, and light color jitter. Tissues have no fixed orientation, so these are safe.

- Load data with a tf.data pipeline from disk, with caching and prefetching, so the full set never has to fit in memory.

- For fast hyperparameter sweeps, use a stratified 50,000-image subset. Retrain the best configuration of each experiment on the full training split.
## Experiment 1: Supervised learning with a custom CNN
We will design our own CNN and measure how depth, width, kernel size, regularization and normalization change validation AUC.

**Baseline architecture.** The model has N convolution blocks. Each block is Conv2D, then BatchNorm, then ReLU, then a second Conv2D, then MaxPool, then Dropout. 

After the blocks come global, average pooling, a dense layer and a sigmoid output. We train with binary cross-entropy, Adam, early stopping on validation of AUC, and reduce-on-plateau learning-rate scheduling.

**What we vary.** We change one factor at a time from the baseline, so each effect can be read on its own.

| Factor | Values tested |
| --- | --- |
| Conv blocks (depth) | 2, 3, 4 |
| Filters in first block (doubling each block) | 16, 32, 64 |
| Kernel size | 3x3, 5x5 |
| Dense units | 64, 256 |
| Normalisation | None, BatchNorm, LayerNorm |
| Regularisation | None, Dropout 0.3 / 0.5, L2 weight decay 1e-4, data augmentation on / off |
| Optimiser | SGD with momentum, Adam, AdamW; learning rate 1e-3, 1e-4 |
## Experiment 2: Unsupervised feature extraction with a convolutional autoencoder
We will pretrain a convolutional autoencoder on images without labels, then reuse its encoder for classification. This tests whether unsupervised pretraining helps, especially when labels are scarce.

1. **Pretraining.** Train a convolutional autoencoder to reconstruct 96x96 patches, using mean squared error. Labels are not used. Its encoder copies the conv blocks of the best Experiment 1 model, so the comparison is fair. We will also try a denoising variant that adds Gaussian noise to the inputs.

2. **Transfer.** Put a classification head on the pretrained encoder. Train it two ways: with the encoder frozen (linear probe), then with the whole network fine-tuned.

3. **Compare against the label budget.** Train both the pretrained model and a randomly initialized model on 1%, 10%, and 100% of the training labels.

4. **Inspect.** Show reconstructions and a t-SNE plot of encoder features colored by label.

We expect pretraining to help most at the 1% and 10% label budgets.
## Experiment 3: A state-of-the-art model (EfficientNetB0)
We will use EfficientNetB0 from tf.keras.applications. It is accurate for its size, and it is small enough to train several times on a single GPU.

| Setting | Weights | Training |
| --- | --- | --- |
| 3a. From scratch | Random initialization | Train all layers |
| 3b. Feature extraction | ImageNet, base frozen | Train only the new head |
| 3c. Fine-tuning | ImageNet | Unfreeze the top blocks, low learning rate (1e-5) |
Inputs are resized from 96 to 128 or 224 px, and we report the cost of each size. If time allows, we will repeat 3b and 3c with ResNet50 as a second reference model. We will also report the parameter count and training time of each model, to show the trade-off against the custom CNN.
## Evaluation and comparison
Every model is scored on the same held-out test split. Our main metric is ROC AUC; the same one the Kaggle competition uses.

- **Metrics:** ROC AUC (main), accuracy, precision, recall (sensitivity), F1 score, and a confusion matrix at the threshold picked on the validation set.

- **Curves:** training and validation loss and AUC for every run; ROC curves of the best model from each experiment on one plot.

- **Cost:** parameter count, training time per epoch, and inference time per 1,000 images.

- **Reliability:** run the best configuration of each experiment with 3 random seeds and report the mean and standard deviation.

- **Error analysis:** a grid of false negatives and false positives, plus Grad-CAM heatmaps for the best model, to check it looks at the centre region.

- **Final comparison:** one table and one bar chart comparing Experiments 1, 2a/2b and 3a/3b/3c on all metrics. An optional Kaggle submission gives an outside check.
## Code design and deliverables
The rubric rewards classes, modular design, comments and testing, so the code is a small Python package rather than one notebook. Each class has its own methods that the experiment scripts call.

| Module | Class | Responsibility |
| --- | --- | --- |
| data.py | PCamDataLoader | Read labels, split, build tf.data pipelines, augment |
| models/custom_cnn.py | CustomCNN | Build the configurable CNN from a config dictionary |
| models/autoencoder.py | ConvAutoencoder | Encoder and decoder, pretraining, get_encoder() |
| models/sota.py | EfficientNetClassifier | Scratch, frozen and fine-tune modes |
| trainer.py | Trainer | Fit, callbacks, checkpoints, logs |
| evaluator.py | Evaluator | Metrics, ROC and confusion plots, Grad-CAM |
| experiments/ | run_exp1.py, run_exp2.py, run_exp3.py | Run each experiment from YAML configs |
| tests/ | pytest | Check data shapes, model output shapes, and a one-batch training step |
## Risks and mitigations


| Risk | Mitigation |
| --- | --- |
| 220k images are too slow to train on repeatedly | Sweep on a 50k subset, use mixed precision and cached tf.data, retrain only the winners on full data |
| GPU time is limited | Use Kaggle notebooks or Collab GPUs, and split runs across members |
| Models overfit to stain color | Color jitter augmentation, and checking the gap between validation and test |
| Results vary from run to run | Fixed seeds, 3 repeats of each final model |
| Pretrained ImageNet features suit tissue images poorly | Fine-tuning (3c) as well as frozen features (3b), and the scratch run (3a) as a control |
## References
1. [Kaggle Histopathologic Cancer Detection competition](https://www.kaggle.com/c/histopathologic-cancer-detection/data)

2. B. S. Veeling et al., "Rotation Equivariant CNNs for Digital Pathology," MICCAI 2018 ([PCam repository](https://github.com/basveeling/pcam))

3. [TensorFlow Datasets: PatchCamelyon](https://www.tensorflow.org/datasets/catalog/patch_camelyon)

4. M. Tan and Q. V. Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks," ICML 2019

5. COMP 263 Term Project instructions, Fall 2026
