# Evaluation report

## Experiment protocol

Both PyTorch models were selected using the stratified validation split from the original training source. The checkpoint with minimum validation loss was frozen before evaluating the same 2,997 deduplicated test images. The historic Keras model was separately evaluated on all 3,000 original test images, which were its validation and early stopping data. Its score is historical context and cannot establish independent performance.

Hardware: Intel Core Ultra 7 155H, 22 logical CPU threads available, with six PyTorch intra-op threads used. CUDA was unavailable. Python 3.12.4, PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu and TensorFlow 2.20.0 on Windows 11. The historical Keras evaluation ran while training jobs were active; its timing is indicative only.

## Verified model comparison

| Model | Evaluation images | Accuracy | Macro precision | Macro recall | Macro F1 | Parameters | Checkpoint MiB | Median latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Compact CNN | 2,997 | 83.48% | 0.8387 | 0.8386 | 0.8357 | 79,766 | 0.31 | 0.78 |
| Frozen ResNet18 | 2,997 | 90.72% | 0.9106 | 0.9096 | 0.9099 | 11,179,590 | 42.72 | 15.91 |
| Historical Keras CNN | 3,000 | 84.50% | 0.8480 | 0.8473 | 0.8462 | 3,601,478 | 41.27 | 29.95 |

The PyTorch latency measurement uses batch size one, 20 warmup forwards and 100 timed forward passes, with device synchronization if applicable. Decoding, preprocessing and file loading are excluded. The Keras latency includes eager tensor-to-NumPy conversion and uses six intra-op and two inter-op threads. Checkpoint sizes are on-disk serialized bytes; the original H5 also includes optimizer state. These latencies are environment-specific and the different input resolutions are part of each tested configuration.

## Detailed results

### Compact CNN

Median/p95 forward latency: 0.78 / 2.00 ms.

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| buildings | 0.7773 | 0.8647 | 0.8187 | 436 |
| forest | 0.9203 | 0.9747 | 0.9467 | 474 |
| glacier | 0.8378 | 0.7301 | 0.7803 | 552 |
| mountain | 0.8216 | 0.7981 | 0.8097 | 525 |
| sea | 0.7651 | 0.8941 | 0.8246 | 510 |
| street | 0.9102 | 0.7700 | 0.8342 | 500 |

Trainable parameters: 79,766. Selected epoch: 7 of 8 with validation loss 0.4920 and validation accuracy 83.08%. Training loss at the selected epoch was 0.4719. Final recorded training and validation losses were 0.4604 and 0.7165.

![Compact CNN learning curves](results/cnn_curves.png)

![Compact CNN confusion matrix](results/cnn_confusion.png)


Local evaluation generates a seeded random sample of misclassified test records. The image grids are retained locally. Calibration was not evaluated.

### Frozen ResNet18

Median/p95 forward latency: 15.91 / 45.62 ms.

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| buildings | 0.9335 | 0.9014 | 0.9172 | 436 |
| forest | 0.9936 | 0.9852 | 0.9894 | 474 |
| glacier | 0.8528 | 0.8188 | 0.8355 | 552 |
| mountain | 0.8203 | 0.8610 | 0.8401 | 525 |
| sea | 0.9455 | 0.9529 | 0.9492 | 510 |
| street | 0.9178 | 0.9380 | 0.9278 | 500 |

Trainable parameters: 3,078. Selected epoch: 8 of 8 with validation loss 0.2623 and validation accuracy 90.76%. Training loss at the selected epoch was 0.1928. Final recorded training and validation losses were 0.1928 and 0.2623.

![Frozen ResNet18 learning curves](results/resnet18_curves.png)

![Frozen ResNet18 confusion matrix](results/resnet18_confusion.png)


Local evaluation generates a seeded random sample of misclassified test records. The image grids are retained locally. Calibration was not evaluated.

### Historical Keras CNN

Median/p95 forward latency: 29.95 / 40.63 ms.

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| buildings | 0.8092 | 0.8444 | 0.8264 | 437 |
| forest | 0.9586 | 0.9283 | 0.9432 | 474 |
| glacier | 0.8352 | 0.7884 | 0.8112 | 553 |
| mountain | 0.8543 | 0.7486 | 0.7980 | 525 |
| sea | 0.7816 | 0.8980 | 0.8358 | 510 |
| street | 0.8491 | 0.8762 | 0.8625 | 501 |

![Historical confusion matrix](results/historical_keras_confusion.png)

The original notebook's manually entered accuracy series is excluded from this report.

## Glacier, mountain and sea confusion

**Compact CNN** — glacier → mountain 69, glacier → sea 65, mountain → glacier 51, mountain → sea 44, sea → glacier 16, sea → mountain 13.

**Frozen ResNet18** — glacier → mountain 81, glacier → sea 13, mountain → glacier 64, mountain → sea 8, sea → glacier 10, sea → mountain 11.

**Historical Keras CNN** — glacier → mountain 49, glacier → sea 52, mountain → glacier 63, mountain → sea 52, sea → glacier 19, sea → mountain 8.

Snow, ice, exposed rock, water and sky can co-occur in these categories. Similar textures and color distributions may explain some of these errors, especially after resizing. The confusion counts establish the direction and frequency of mistakes, while the image samples allow qualitative inspection. They do not establish causal attribution.

The seeded ResNet18 error grid includes a snow-covered peak labeled mountain but predicted glacier, a green valley labeled glacier but predicted mountain, and an unusual sea-labeled image with a snake-like object against a white background. These are examples of apparent label ambiguity and possible annotation noise. All recorded labels were retained for final scoring.

## Overfitting and accuracy–efficiency

Glacier–mountain mutual errors were 120 for CNN and 145 for ResNet18. Sea-related mutual errors across the three classes were 138 and 42, respectively. Transfer learning substantially improved separation of sea from glacier and mountain in this experiment, while glacier versus mountain remained a difficult boundary.

ResNet18 minus CNN accuracy is +7.24 percentage points; the full ResNet18 has 140.2 times as many parameters. Its frozen backbone reduces the number of optimized parameters but still contributes to inference compute and storage. The compact CNN uses global average pooling to limit parameter count.

The CNN's median forward pass was 20.5 times faster and its checkpoint was 136.5 times smaller than ResNet18's. For this benchmark the CNN offers a compact, low-latency option, while ResNet18 achieves higher classification accuracy.

CNN training loss declined through epoch 8, while validation loss worsened sharply at that epoch. The divergence is consistent with overfitting or unstable batch-normalization statistics; selecting the epoch-7 checkpoint by validation loss prevents the final epoch from dictating test performance.

ResNet18 validation loss moved from 0.3093 to 0.2623; training loss moved from 0.4477 to 0.1928. Its fixed features constrain adaptation to this dataset. Training metrics include a second augmented view, so they are not directly equivalent to the clean validation metrics.

## Limitations

- The supplied test split was historically exposed. A newly collected external test set is needed for a genuinely independent assessment.

- SHA-256 byte matching detects exact-file duplicates only. Near-duplicates, scene similarity and source-level correlation remain possible.

- One seed and one split were run. No uncertainty intervals, significance tests or extensive hyperparameter sweep were performed.

- Image resizing can discard fine detail. Class labels may be ambiguous; 13 exact-image groups had conflicting labels.

- Accuracy reflects this dataset's distribution, and neither robustness to out-of-distribution images nor calibration was measured.

- CPU timing is sensitive to workload, power mode, threading and framework runtime. The historical timing has different conditions.

## Reproducible artifacts

Published aggregate metrics, confusion matrices and training histories are under [results/](results/). Running the pipeline locally generates checkpoints, per-image predictions and error grids.
