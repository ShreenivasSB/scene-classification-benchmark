"""Build documented benchmark tables and analysis from experiment outputs."""
import json

from benchmark.data import ROOT, CLASSES

MODELS = ("cnn", "resnet18", "historical_keras")
NAMES = {"cnn": "Compact CNN", "resnet18": "Frozen ResNet18", "historical_keras": "Historical Keras CNN"}


def read(name):
    return json.loads((ROOT / "results" / name).read_text())


def comparison(results):
    lines = [
        "| Model | Evaluation images | Accuracy | Macro precision | Macro recall | Macro F1 | Parameters | Checkpoint MiB | Median latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in MODELS:
        result = results[name]
        metrics = result["metrics"]
        macro = metrics["macro avg"]
        lines.append(f"| {NAMES[name]} | {result['sample_count']:,} | {metrics['accuracy']:.2%} | "
                     f"{macro['precision']:.4f} | {macro['recall']:.4f} | {macro['f1-score']:.4f} | "
                     f"{result['parameters']:,} | {result['checkpoint_bytes']/2**20:.2f} | "
                     f"{result['latency_ms_median']:.2f} |")
    return "\n".join(lines)


def main():
    results = {name: read(f"{name}_metrics.json") for name in MODELS}
    table = comparison(results)
    text = [
        "# Evaluation report",
        "## Experiment protocol",
        "Both PyTorch models were selected using the stratified validation split from the original training source. "
        "The checkpoint with minimum validation loss was frozen before evaluating the same 2,997 deduplicated test images. "
        "The historic Keras model was separately evaluated on all 3,000 original test images, which were its validation "
        "and early stopping data. Its score is historical context and cannot establish independent performance.",
        "Hardware: Intel Core Ultra 7 155H, 22 logical CPU threads available, with six PyTorch intra-op threads used. "
        "CUDA was unavailable. Python 3.12.4, PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu and TensorFlow 2.20.0 "
        "on Windows 11. The historical Keras evaluation ran while training jobs were active; its timing is indicative only.",
        "## Verified model comparison",
        table,
        "The PyTorch latency measurement uses batch size one, 20 warmup forwards and 100 timed forward passes, "
        "with device synchronization if applicable. Decoding, preprocessing and file loading are excluded. "
        "The Keras latency includes eager tensor-to-NumPy conversion and uses six intra-op and two inter-op threads. "
        "Checkpoint sizes are on-disk serialized bytes; the original H5 also includes optimizer state. "
        "These latencies are environment-specific and the different input resolutions are part of each tested configuration.",
        "## Detailed results"
    ]
    for name in MODELS:
        result = results[name]
        text.extend([f"### {NAMES[name]}", f"Median/p95 forward latency: {result['latency_ms_median']:.2f} / "
                     f"{result['latency_ms_p95']:.2f} ms.",
                     "| Class | Precision | Recall | F1 | Support |\n|---|---:|---:|---:|---:|"])
        for label in CLASSES:
            row = result["metrics"][label]
            text[-1] += f"\n| {label} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1-score']:.4f} | {int(row['support'])} |"
        if name != "historical_keras":
            history = read(f"{name}_history.json")
            best = history[result["checkpoint_epoch"]-1]
            last = history[-1]
            text.extend([
                f"Trainable parameters: {result['trainable_parameters']:,}. "
                f"Selected epoch: {best['epoch']} of {len(history)} with validation loss {best['validation_loss']:.4f} "
                f"and validation accuracy {best['validation_accuracy']:.2%}. "
                f"Training loss at the selected epoch was {best['train_loss']:.4f}. Final recorded training and validation "
                f"losses were {last['train_loss']:.4f} and {last['validation_loss']:.4f}.",
                f"![{NAMES[name]} learning curves](results/{name}_curves.png)",
                f"![{NAMES[name]} confusion matrix](results/{name}_confusion.png)",
                f"![{NAMES[name]} sampled test errors](results/{name}_errors.png)",
                "Error examples are a seeded random sample of misclassified test records. Displayed probabilities are "
                "softmax scores; calibration was not evaluated.",
            ])
        else:
            text.extend(["![Historical confusion matrix](results/historical_keras_confusion.png)",
                         "The original notebook's manually entered accuracy series is excluded from this report."])
    text.append("## Glacier, mountain and sea confusion")
    for name in MODELS:
        matrix = results[name]["confusion_matrix"]
        text.append(f"**{NAMES[name]}** — glacier → mountain {matrix[2][3]}, glacier → sea {matrix[2][4]}, "
                    f"mountain → glacier {matrix[3][2]}, mountain → sea {matrix[3][4]}, "
                    f"sea → glacier {matrix[4][2]}, sea → mountain {matrix[4][3]}.")
    text.extend([
        "Snow, ice, exposed rock, water and sky can co-occur in these categories. Similar textures and color distributions "
        "may explain some of these errors, especially after resizing. The confusion counts establish the direction and "
        "frequency of mistakes, while the image samples allow qualitative inspection. They do not establish causal attribution.",
        "The seeded ResNet18 error grid includes a snow-covered peak labeled mountain but predicted glacier, "
        "a green valley labeled glacier but predicted mountain, and an unusual sea-labeled image with a snake-like object "
        "against a white background. These are examples of apparent label ambiguity and possible annotation noise. "
        "All recorded labels were retained for final scoring.",
        "## Overfitting and accuracy–efficiency",
    ])
    cnn, resnet = results["cnn"], results["resnet18"]
    gap = (resnet["metrics"]["accuracy"]-cnn["metrics"]["accuracy"])*100
    ratio = resnet["parameters"]/cnn["parameters"]
    cnn_cm, resnet_cm = cnn["confusion_matrix"], resnet["confusion_matrix"]
    cnn_pair, resnet_pair = cnn_cm[2][3] + cnn_cm[3][2], resnet_cm[2][3] + resnet_cm[3][2]
    cnn_sea = cnn_cm[2][4] + cnn_cm[3][4] + cnn_cm[4][2] + cnn_cm[4][3]
    resnet_sea = resnet_cm[2][4] + resnet_cm[3][4] + resnet_cm[4][2] + resnet_cm[4][3]
    text.append(f"Glacier–mountain mutual errors were {cnn_pair} for CNN and {resnet_pair} for ResNet18. "
                f"Sea-related mutual errors across the three classes were {cnn_sea} and {resnet_sea}, respectively. "
                "Transfer learning substantially improved separation of sea from glacier and mountain in this experiment, "
                "while glacier versus mountain remained a difficult boundary.")
    text.append(f"ResNet18 minus CNN accuracy is {gap:+.2f} percentage points; the full ResNet18 has "
                f"{ratio:.1f} times as many parameters. Its frozen backbone reduces the number of optimized parameters but "
                "still contributes to inference compute and storage. The compact CNN uses global average pooling to limit parameter count.")
    text.append(f"The CNN's median forward pass was {resnet['latency_ms_median']/cnn['latency_ms_median']:.1f} times faster "
                f"and its checkpoint was {resnet['checkpoint_bytes']/cnn['checkpoint_bytes']:.1f} times smaller than ResNet18's. "
                "For this benchmark the CNN offers a compact, low-latency option, while ResNet18 achieves higher classification accuracy.")
    text.append("CNN training loss declined through epoch 8, while validation loss worsened sharply at that epoch. "
                "The divergence is consistent with overfitting or unstable batch-normalization statistics; selecting the epoch-7 "
                "checkpoint by validation loss prevents the final epoch from dictating test performance.")
    hist = read("resnet18_history.json")
    first, last = hist[0], hist[-1]
    text.append(f"ResNet18 validation loss moved from {first['validation_loss']:.4f} to {last['validation_loss']:.4f}; "
                f"training loss moved from {first['train_loss']:.4f} to {last['train_loss']:.4f}. "
                "Its fixed features constrain adaptation to this dataset. Training metrics include a second augmented view, "
                "so they are not directly equivalent to the clean validation metrics.")
    text.extend([
        "## Limitations",
        "- The supplied test split was historically exposed. A newly collected external test set is needed for a genuinely independent assessment.",
        "- SHA-256 byte matching detects exact-file duplicates only. Near-duplicates, scene similarity and source-level correlation remain possible.",
        "- One seed and one split were run. No uncertainty intervals, significance tests or extensive hyperparameter sweep were performed.",
        "- Image resizing can discard fine detail. Class labels may be ambiguous; 13 exact-image groups had conflicting labels.",
        "- Accuracy reflects this dataset's distribution, and neither robustness to out-of-distribution images nor calibration was measured.",
        "- CPU timing is sensitive to workload, power mode, threading and framework runtime. The historical timing has different conditions.",
        "## Reproducible artifacts",
        "Raw predictions, confusion matrices, class metrics and training histories are under [results/](results/). "
        "Figures were generated from those outputs. The model states are under [checkpoints/](checkpoints/).",
    ])
    (ROOT / "EVALUATION_REPORT.md").write_text("\n\n".join(text)+"\n", encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    heading = "## Results and error analysis"
    placeholder = "See [EVALUATION_REPORT.md]"
    if heading in readme and placeholder in readme:
        before, remainder = readme.split(heading, 1)
        _, after = remainder.split(placeholder, 1)
        readme = before + heading + "\n\n" + table + "\n\nHistorical Keras results use the previously exposed 3,000-image validation set. " \
                 "The PyTorch results use the audited 2,997-image final benchmark.\n\n" + placeholder + after
        (ROOT / "README.md").write_text(readme, encoding="utf-8")


if __name__ == "__main__":
    main()
