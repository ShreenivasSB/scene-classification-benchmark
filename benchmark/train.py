import argparse
import json
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from benchmark.data import ROOT
from benchmark.models import Scenes, config, model_for, preprocess, setup


def epoch(model, loader, device, criterion, optimizer=None, features=False):
    training = optimizer is not None
    model.train(training)
    # Keep frozen ResNet batch normalization statistics fixed.
    if training and hasattr(model, "fc"):
        model.eval()
    loss_total = correct = count = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device) if features else preprocess(images.to(device), augment=training)
            labels = labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model.fc(images) if features else model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            count += len(labels)
            loss_total += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
    return loss_total / count, correct / count


def feature_dataset(model, loader, device, augment):
    """Cache frozen features for a clean view and an augmented training view."""
    model.eval()
    features, targets = [], []
    with torch.no_grad():
        for view in range(2 if augment else 1):
            print(f"Extracting frozen features, view {view + 1}", flush=True)
            for images, labels in loader:
                inputs = preprocess(images.to(device), augment=view == 1)
                x = model.maxpool(model.relu(model.bn1(model.conv1(inputs))))
                x = model.layer4(model.layer3(model.layer2(model.layer1(x))))
                features.append(model.avgpool(x).flatten(1).cpu())
                targets.append(labels)
    return TensorDataset(torch.cat(features), torch.cat(targets))


def train(name, epochs=None):
    cfg = config()
    device = setup(cfg["seed"], cfg["threads"])
    size = cfg["image_size"] if name == "cnn" else cfg["transfer_image_size"]
    model = model_for(name, pretrained=name == "resnet18").to(device)
    splits = json.loads((ROOT / "results/splits.json").read_text())
    train_loader = DataLoader(Scenes(splits["train"], size), batch_size=cfg["batch_size"],
                              shuffle=True, generator=torch.Generator().manual_seed(cfg["seed"]))
    val_loader = DataLoader(Scenes(splits["validation"], size), batch_size=cfg["batch_size"])
    features = name == "resnet18"
    if features:
        train_features = feature_dataset(model, train_loader, device, augment=True)
        val_features = feature_dataset(model, val_loader, device, augment=False)
        train_loader = DataLoader(train_features, batch_size=cfg["batch_size"], shuffle=True,
                                  generator=torch.Generator().manual_seed(cfg["seed"]))
        val_loader = DataLoader(val_features, batch_size=cfg["batch_size"])
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=cfg["learning_rate"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=1, factor=0.5)
    criterion = nn.CrossEntropyLoss()
    history, best, stale = [], float("inf"), 0
    (ROOT / "checkpoints").mkdir(exist_ok=True)
    for number in range(1, (epochs or cfg["epochs"]) + 1):
        start = time.perf_counter()
        train_loss, train_acc = epoch(model, train_loader, device, criterion, optimizer, features)
        val_loss, val_acc = epoch(model, val_loader, device, criterion, features=features)
        row = dict(epoch=number, train_loss=train_loss, train_accuracy=train_acc,
                   validation_loss=val_loss, validation_accuracy=val_acc,
                   learning_rate=optimizer.param_groups[0]["lr"], seconds=time.perf_counter()-start)
        history.append(row)
        print(json.dumps(row), flush=True)
        scheduler.step(val_loss)
        if val_loss < best:
            best, stale = val_loss, 0
            torch.save(dict(model=name, state_dict=model.state_dict(), image_size=size,
                            epoch=number, seed=cfg["seed"]), ROOT / f"checkpoints/{name}.pt")
        else:
            stale += 1
        (ROOT / f"results/{name}_history.json").write_text(json.dumps(history, indent=2))
        if stale >= cfg["patience"]:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["cnn", "resnet18"], required=True)
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    train(args.model, args.epochs)
