"""Re-evaluate the preserved Keras model on its historical validation set."""
import json
import platform
import time

import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from benchmark.data import CLASSES, ROOT

def main():
    tf.config.threading.set_intra_op_parallelism_threads(6)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    model = tf.keras.models.load_model(ROOT / "intel_scene_classifier.h5", compile=False)
    dataset = tf.keras.utils.image_dataset_from_directory(
        ROOT / "seg_test", class_names=CLASSES, shuffle=False,
        image_size=(150, 150), batch_size=32)
    truth, predicted = [], []
    for images, labels in dataset:
        scores = model(images / 255.0, training=False).numpy()
        truth.extend(labels.numpy().tolist())
        predicted.extend(scores.argmax(1).tolist())
    sample = tf.zeros((1, 150, 150, 3))
    for _ in range(20):
        model(sample, training=False).numpy()
    times = []
    for _ in range(100):
        start = time.perf_counter()
        model(sample, training=False).numpy()
        times.append((time.perf_counter()-start)*1000)
    result = dict(model="historical_keras", sample_count=len(truth), parameters=model.count_params(),
                  checkpoint_bytes=(ROOT / "intel_scene_classifier.h5").stat().st_size,
                  metrics=classification_report(truth, predicted, labels=list(range(len(CLASSES))),
                                                target_names=CLASSES, output_dict=True, zero_division=0),
                  confusion_matrix=confusion_matrix(truth, predicted).tolist(),
                  latency_ms_median=float(np.median(times)), latency_ms_p95=float(np.percentile(times,95)),
                  latency_conditions="CPU, 6 intra-op / 2 inter-op threads, batch 1, 20 warmups, 100 eager forwards incl. NumPy conversion",
                  platform=platform.platform(), tensorflow_version=tf.__version__,
                  caveat="Original seg_test was used for validation and early stopping. Historical score is not an independent holdout.")
    (ROOT / "results/historical_keras_metrics.json").write_text(json.dumps(result, indent=2))
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(np.array(result["confusion_matrix"]), display_labels=CLASSES).plot(
        ax=ax, cmap="Blues", xticks_rotation=30)
    ax.set_title("Historical Keras: previously used validation data")
    fig.tight_layout()
    fig.savefig(ROOT / "results/historical_keras_confusion.png", dpi=150)
    plt.close(fig)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
