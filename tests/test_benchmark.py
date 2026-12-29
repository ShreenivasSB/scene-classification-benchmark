import json

import numpy as np
import pytest
import torch
from PIL import Image

from benchmark.data import ROOT, CLASSES
from benchmark.models import SmallCNN, load_checkpoint, model_for, pixels, preprocess
from benchmark.train import feature_dataset
from torch.utils.data import DataLoader, TensorDataset
from benchmark.predict import predict


def test_preprocessing(tmp_path):
    path = tmp_path / "gray.png"
    Image.new("L", (12, 8), 128).save(path)
    array = pixels(path, 32)
    assert array.shape == (32, 32, 3)
    batch = preprocess(torch.from_numpy(array)[None])
    assert batch.shape == (1, 3, 32, 32)
    assert torch.isfinite(batch).all()
    assert torch.equal(batch, preprocess(torch.from_numpy(array)[None]))


def test_cnn_logits():
    model = SmallCNN().eval()
    with torch.no_grad():
        assert model(torch.zeros(2, 3, 64, 64)).shape == (2, len(CLASSES))


def test_resnet_logits():
    pytest.importorskip("torchvision")
    with torch.no_grad():
        assert model_for("resnet18").eval()(torch.zeros(2, 3, 128, 128)).shape == (2, len(CLASSES))


def test_frozen_features_match_full_forward():
    pytest.importorskip("torchvision")
    torch.set_num_threads(2)
    model = model_for("resnet18").eval()
    images = torch.zeros(2, 64, 64, 3, dtype=torch.uint8)
    loader = DataLoader(TensorDataset(images, torch.tensor([0, 1])), batch_size=2)
    cached = feature_dataset(model, loader, torch.device("cpu"), augment=False)
    with torch.no_grad():
        torch.testing.assert_close(model.fc(cached.tensors[0]), model(preprocess(images)))


def test_inference(tmp_path):
    path = tmp_path / "model.pt"
    torch.save(dict(model="cnn", image_size=64, state_dict=SmallCNN().state_dict()), path)
    sample = tmp_path / "sample.png"
    Image.new("RGB", (64, 64), "blue").save(sample)
    answer = predict(sample, path)
    assert answer["label"] in CLASSES
    assert set(answer["probabilities"]) == set(CLASSES)
    assert sum(answer["probabilities"].values()) == pytest.approx(1, abs=1e-6)


def test_split_integrity():
    if not (ROOT / "results/splits.json").exists():
        pytest.skip("Run dataset preparation first")
    splits = json.loads((ROOT / "results/splits.json").read_text())
    hashes = [{row["sha256"] for row in rows} for rows in splits.values()]
    assert sum(map(len, hashes)) == len(set.union(*hashes))
    assert all(row["source"] == "seg_train" for key in ("train", "validation") for row in splits[key])
    assert all(row["source"] == "seg_test" for row in splits["test"])


@pytest.mark.parametrize("name", ["cnn", "resnet18"])
def test_saved_checkpoint_inference(name, tmp_path):
    path = ROOT / f"checkpoints/{name}.pt"
    if not path.exists():
        pytest.skip("Train this model before checking the saved checkpoint")
    model, metadata = load_checkpoint(path, torch.device("cpu"))
    assert not model.training
    assert metadata["model"] == name
    sample = tmp_path / "sample.png"
    Image.new("RGB", (64, 64), "blue").save(sample)
    answer = predict(sample, path)
    assert answer["label"] in CLASSES
    assert sum(answer["probabilities"].values()) == pytest.approx(1, abs=1e-6)
