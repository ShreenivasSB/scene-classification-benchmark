import argparse
import json
import platform
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from torch.utils.data import DataLoader

from benchmark.data import CLASSES, ROOT
from benchmark.models import Scenes, config, setup, preprocess, load_checkpoint


def evaluate(name):
    cfg = config()
    device = setup(cfg["seed"], cfg["threads"])
    path = ROOT / f"checkpoints/{name}.pt"
    model, checkpoint = load_checkpoint(path, device)
    rows = json.loads((ROOT / "results/splits.json").read_text())["test"]
    dataset = Scenes(rows, checkpoint["image_size"])
    loader = DataLoader(dataset, batch_size=cfg["batch_size"])
    truth, predicted, confidence = [], [], []
    with torch.inference_mode():
        for images, labels in loader:
            probs = model(preprocess(images.to(device))).softmax(1)
            scores, indices = probs.max(1)
            predicted.extend(indices.cpu().tolist())
            confidence.extend(scores.cpu().tolist())
            truth.extend(labels.tolist())
        sample = preprocess(torch.from_numpy(dataset.images[:1]).to(device))
        def sync():
            if device.type == "cuda":
                torch.cuda.synchronize()
        for _ in range(20):
            model(sample)
        sync()
        times = []
        for _ in range(100):
            start = time.perf_counter()
            model(sample)
            sync()
            times.append((time.perf_counter() - start) * 1000)
    report = classification_report(truth, predicted, labels=list(range(len(CLASSES))),
                                   target_names=CLASSES, output_dict=True, zero_division=0)
    matrix = confusion_matrix(truth, predicted, labels=list(range(len(CLASSES))))
    result = dict(model=name, checkpoint_epoch=checkpoint["epoch"], sample_count=len(rows),
                  metrics=report, confusion_matrix=matrix.tolist(),
                  parameters=sum(p.numel() for p in model.parameters()),
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  checkpoint_bytes=path.stat().st_size, device=str(device), threads=cfg["threads"],
                  torch_version=torch.__version__, platform=platform.platform(),
                  latency_ms_median=float(np.median(times)), latency_ms_p95=float(np.percentile(times,95)),
                  latency_conditions="batch 1, 20 warmups, 100 synchronized model-only forward passes; preprocessing excluded",
                  image_size=checkpoint["image_size"])
    out = ROOT / "results"
    (out / f"{name}_metrics.json").write_text(json.dumps(result, indent=2))
    (out / f"{name}_predictions.json").write_text(json.dumps([
        dict(path=row["path"], actual=actual, predicted=guess, confidence=score)
        for row, actual, guess, score in zip(rows, truth, predicted, confidence)], indent=2))
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(matrix, display_labels=CLASSES).plot(ax=ax, cmap="Blues", xticks_rotation=30)
    ax.set_title(f"{name}: final test confusion matrix")
    fig.tight_layout()
    fig.savefig(out / f"{name}_confusion.png", dpi=150)
    plt.close(fig)
    history = json.loads((out / f"{name}_history.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ("loss", "accuracy")):
        for stage in ("train", "validation"):
            ax.plot([row["epoch"] for row in history], [row[f"{stage}_{metric}"] for row in history],
                    marker="o", label=stage)
        ax.set(xlabel="Epoch", ylabel=metric, title=metric.capitalize())
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"{name}_curves.png", dpi=150)
    plt.close(fig)
    errors = [i for i, (a, b) in enumerate(zip(truth, predicted)) if a != b]
    rng = np.random.default_rng(cfg["seed"])
    selected = rng.choice(errors, min(12, len(errors)), replace=False) if errors else []
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, selected):
        ax.imshow(dataset.images[i])
        ax.set_title(f"True: {CLASSES[truth[i]]}\nPred: {CLASSES[predicted[i]]} ({confidence[i]:.0%})")
    fig.tight_layout()
    fig.savefig(out / f"{name}_errors.png", dpi=150)
    plt.close(fig)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["cnn", "resnet18"], required=True)
    evaluate(parser.parse_args().model)
