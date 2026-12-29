# Resume-ready project bullets

- Engineered a reproducible six-class PyTorch image-classification benchmark, auditing 17,034 images and removing conflicting-label and cross-split duplicates before seeded stratified training and validation.
- Trained a compact 79.8K-parameter CNN and an ImageNet-pretrained ResNet18 on CPU, achieving 83.48% and 90.72% accuracy respectively on a deduplicated 2,997-image benchmark (macro F1 0.8357 and 0.9099).
- Developed modular training, checkpointing, inference and evaluation pipelines that quantified accuracy–efficiency trade-offs, including a 0.31 MiB CNN checkpoint and 0.78 ms median batch-one CPU model-forward latency.

## Interview context

The original test split had been used for Keras early stopping. The new models selected weights exclusively using the stratified validation subset of the training source. The test benchmark is historically exposed. Timing is model-only, from 100 CPU forwards after 20 warmups, and excludes preprocessing and file I/O. The dataset audit uses byte-level SHA-256 duplicate detection. Both PyTorch architectures and experiment outputs are saved locally.
