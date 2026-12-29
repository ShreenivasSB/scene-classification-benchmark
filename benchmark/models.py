import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import Dataset

from benchmark.data import ROOT, CLASSES

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def config():
    return json.loads((ROOT / "config.json").read_text())


def setup(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pixels(path, size):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        return np.array(image.resize((size, size), Image.Resampling.BILINEAR))


def preprocess(batch, augment=False):
    batch = batch.permute(0, 3, 1, 2).float().div_(255)
    if augment:
        flip = torch.rand(batch.shape[0], device=batch.device) < 0.5
        batch[flip] = batch[flip].flip(-1)
        brightness = torch.rand((batch.shape[0], 1, 1, 1), device=batch.device) * 0.2 + 0.9
        batch = (batch * brightness).clamp_(0, 1)
    mean = batch.new_tensor(MEAN)[None, :, None, None]
    std = batch.new_tensor(STD)[None, :, None, None]
    return (batch - mean) / std


class Scenes(Dataset):
    def __init__(self, rows, size):
        self.rows = rows
        self.images = np.stack([pixels(ROOT / row["path"], size) for row in rows])
        self.labels = torch.tensor([row["label"] for row in rows])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return torch.from_numpy(self.images[index]), self.labels[index]


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for inputs, outputs in [(3, 16), (16, 32), (32, 64), (64, 96)]:
            layers.extend([nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
                           nn.BatchNorm2d(outputs), nn.ReLU(), nn.MaxPool2d(2)])
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(96, len(CLASSES)))

    def forward(self, inputs):
        return self.classifier(self.features(inputs))


def model_for(name, pretrained=False):
    if name == "cnn":
        return SmallCNN()
    if name == "resnet18":
        from torchvision.models import resnet18, ResNet18_Weights
        model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        for parameter in model.parameters():
            parameter.requires_grad = False
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
        return model
    raise ValueError(f"Unknown model: {name}")


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = model_for(checkpoint["model"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), checkpoint
