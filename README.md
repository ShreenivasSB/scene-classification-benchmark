# Scene Classification — Deep Learning Benchmark & Evaluation

A reproducible six-class image-classification benchmark using a compact PyTorch CNN and ImageNet-pretrained ResNet18. The goal is to compare predictive quality, efficiency and failure modes under a documented CPU budget.

## Dataset and protocol

The local dataset uses the Intel Image Classification layout (buildings, forest, glacier, mountain, sea and street). The likely public distribution is [Intel Image Classification on Kaggle](https://www.kaggle.com/datasets/puneet6060/intel-image-classification). The original download receipt and redistribution terms were not included with this project. Obtain the dataset from its published source, and put the six class directories directly inside each of `seg_train/` and `seg_test/`.

All 17,034 original images were checked for decoding failures and SHA-256 exact-file duplicates. The audit identified 18 duplicate groups, three crossing the provided splits and 13 with conflicting labels. There were zero corrupt images. Conflicting-label groups were excluded entirely. For same-label duplicates, retain a single copy, preferring the provided test split when present. Stratify the remaining training-source records into an 80/20 train/validation split with seed 42.

| Class | Train | Validation | Final test |
|---|---:|---:|---:|
| Buildings | 1,750 | 437 | 436 |
| Forest | 1,815 | 454 | 474 |
| Glacier | 1,918 | 480 | 552 |
| Mountain | 2,003 | 501 | 525 |
| Sea | 1,817 | 455 | 510 |
| Street | 1,901 | 475 | 500 |
| **Total** | **11,204** | **2,802** | **2,997** |

The raw training-source class counts range from 2,191 buildings to 2,512 mountain images, a largest-to-smallest ratio of 1.15. The final training subset has a similarly mild imbalance (1,750 to 2,003), so the experiments use ordinary cross-entropy and report macro-averaged metrics alongside accuracy.

The published [audit summary](results/audit_summary.json) contains aggregate counts. Running dataset preparation generates the private file-level audit and split manifest locally. Exact duplicates are removed across all splits. Near-duplicates and correlated scenes have not been exhaustively checked.

The original Keras notebook used the supplied `seg_test` as validation data and selected weights using its validation loss. Its 84.50%/0.8462 historical accuracy/macro F1, supplied with the original project, are affected by this use. The preserved `accuracy_graph.png` originated from a manually entered series in the notebook and is excluded from the benchmark. The new models select checkpoints using only the validation subset of `seg_train`. Because the test set was previously exposed during development of this project, it is a historically exposed benchmark, even though new-model fitting and checkpoint selection exclude it.

## Models and methodology

- **Compact CNN.** Four convolution, batch normalization, ReLU and pooling stages (16, 32, 64 and 96 channels), global average pooling, dropout and a six-class linear head. Inputs are 64 × 64.
- **ResNet18 transfer learning.** ImageNet-pretrained backbone with frozen weights and batch normalization, and a new six-class linear head. Inputs are 128 × 128. To limit CPU cost, the backbone computes cached features for one clean and one augmented training view, and one clean validation view. Training optimizes the head; full model inference uses the checkpoint.
- **Historical Keras CNN.** Four 32/64/128/256-channel convolution and pooling blocks, flattening, a 256-unit dense layer, 50% dropout and a six-class softmax. The saved 150 × 150 model holds 3,601,478 parameters. Its training used Adam, sparse categorical cross-entropy and up to 50 epochs with early-stopping patience five.
- RGB preprocessing, bilinear resizing, ImageNet normalization, training-only random horizontal flipping and brightness jitter. CNN augmentation is refreshed each epoch.
- Cross-entropy, AdamW, ReduceLROnPlateau, validation-loss checkpoint selection and early stopping with patience three. Seed 42 and deterministic PyTorch algorithms. Experiment configuration is in `config.json`.
- CPU runs use six PyTorch threads. Input sizes deliberately differ for practical CPU performance, so the comparison measures deployable configurations rather than an architecture-only ablation.

## Reproduce

Install Python 3.12 and use an isolated environment. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m benchmark.data
python -m benchmark.train --model cnn
python -m benchmark.train --model resnet18
python -m benchmark.evaluate --model cnn
python -m benchmark.evaluate --model resnet18
python -m pytest -q
python -m benchmark.predict path/to/image.jpg --checkpoint checkpoints/cnn.pt
```

ResNet18 training requires a one-time download of the standard ImageNet weights unless already cached. For the historical evaluation only, install TensorFlow 2.20.0 and run `python -m benchmark.historical`. Keep final-test evaluation after both training runs. Re-running training overwrites its model checkpoint and history.

The verified experiment results are included below. Model checkpoints, source dataset images, per-image predictions, error-image grids, the legacy model and notebook, and file-level split metadata are retained locally. Download the dataset from its published source, run the commands above, and generate your own checkpoints, predictions and grids. For the optional historical evaluation, place your original Keras model at `intel_scene_classifier.h5`. After evaluation, `python -m benchmark.report` generates the report from local outputs.

## Results and error analysis

| Model | Evaluation images | Accuracy | Macro precision | Macro recall | Macro F1 | Parameters | Checkpoint MiB | Median latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Compact CNN | 2,997 | 83.48% | 0.8387 | 0.8386 | 0.8357 | 79,766 | 0.31 | 0.78 |
| Frozen ResNet18 | 2,997 | 90.72% | 0.9106 | 0.9096 | 0.9099 | 11,179,590 | 42.72 | 15.91 |
| Historical Keras CNN | 3,000 | 84.50% | 0.8480 | 0.8473 | 0.8462 | 3,601,478 | 41.27 | 29.95 |

Historical Keras results use the previously exposed 3,000-image validation set. The PyTorch results use the audited 2,997-image final benchmark.

See [EVALUATION_REPORT.md](EVALUATION_REPORT.md) for the measured comparison, class metrics, curves, confusion matrices, latency protocol and limitations. See [TEST_REPORT.md](TEST_REPORT.md) for executed automated tests.

## Project organization

| Path | Purpose |
|---|---|
| benchmark/data.py | Decode checks, duplicate audit and split generation |
| benchmark/models.py | Architecture, input pipeline and checkpoint loading |
| benchmark/train.py | Model fitting with validation-based selection |
| benchmark/evaluate.py | Final evaluation, latency and actual plots |
| benchmark/predict.py | Single-input prediction |
| benchmark/historical.py | Preserved Keras baseline evaluation |
| benchmark/report.py | Generate benchmark tables and report from recorded results |
| config.json | Experiment settings |
| results/ | Published aggregate metrics, training logs and plots; local runs also generate manifests and predictions |
| checkpoints/ | Model state dictionaries generated by training |
| tests/ | Preprocessing, output, inference and split checks |

The original notebook, H5 model, graph, sample image and dataset directories are preserved in the local project. The public repository contains runnable source and aggregate experiment results.

## Lessons learned

A stratified validation split and explicit duplicate handling are necessary before model selection. Historical validation scores are context-dependent. Separating test evaluation from training, keeping raw predictions and tracking model efficiency make accuracy comparisons much easier to audit. Frozen transfer learning can reuse learned visual features at a practical CPU cost, while an aggressively compact CNN can reduce deployment size substantially.
