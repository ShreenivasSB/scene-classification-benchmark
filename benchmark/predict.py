import argparse
import json

import torch

from benchmark.data import CLASSES
from benchmark.models import config, load_checkpoint, pixels, preprocess, setup


def predict(image, checkpoint):
    cfg = config()
    device = setup(cfg["seed"], cfg["threads"])
    model, metadata = load_checkpoint(checkpoint, device)
    batch = torch.from_numpy(pixels(image, metadata["image_size"])).unsqueeze(0).to(device)
    with torch.inference_mode():
        scores = model(preprocess(batch)).softmax(1)[0].cpu().tolist()
    return dict(label=CLASSES[max(range(len(scores)), key=scores.__getitem__)],
                probabilities=dict(zip(CLASSES, scores)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    print(json.dumps(predict(args.image, args.checkpoint), indent=2))
