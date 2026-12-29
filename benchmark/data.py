import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
SEED = 42


def prepare():
    records = []
    corrupt = []
    counts = {}
    for split in ("seg_train", "seg_test"):
        counts[split] = {}
        for label, name in enumerate(CLASSES):
            paths = sorted((ROOT / split / name).glob("*"))
            counts[split][name] = len(paths)
            for path in paths:
                if not path.is_file():
                    continue
                relative = path.relative_to(ROOT).as_posix()
                try:
                    with Image.open(path) as image:
                        image.convert("RGB").load()
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    records.append(dict(path=relative, label=label, source=split, sha256=digest))
                except (OSError, ValueError) as error:
                    corrupt.append(dict(path=relative, error=str(error)))

    groups = defaultdict(list)
    for row in records:
        groups[row["sha256"]].append(row)
    train, test = [], []
    cross = []
    conflicts = []
    duplicate_groups = []
    for group in groups.values():
        if len(group) > 1:
            duplicate_groups.append([row["path"] for row in group])
        if len({row["source"] for row in group}) > 1:
            cross.append([row["path"] for row in group])
        if len({row["label"] for row in group}) > 1:
            conflicts.append([row["path"] for row in group])
            continue
        eligible_test = [row for row in group if row["source"] == "seg_test"]
        if eligible_test:
            test.append(eligible_test[0])
        else:
            train.append(group[0])
    train, val = train_test_split(train, test_size=0.2, random_state=SEED,
                                 stratify=[row["label"] for row in train])
    splits = {"train": train, "validation": val, "test": test}
    audit = dict(raw_counts=counts, corrupt=corrupt, duplicate_groups=duplicate_groups,
                 cross_split_duplicates=cross, conflicting_labels=conflicts,
                 split_counts={key: {name: sum(row["label"] == i for row in rows)
                                     for i, name in enumerate(CLASSES)}
                               for key, rows in splits.items()}, seed=SEED)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "audit.json").write_text(json.dumps(audit, indent=2))
    (ROOT / "results" / "splits.json").write_text(json.dumps(splits, indent=2))
    print(json.dumps({key: value for key, value in audit.items() if key not in
                      ("duplicate_groups", "cross_split_duplicates", "conflicting_labels")}, indent=2))
    print("Duplicate groups:", len(duplicate_groups), "Cross split:", len(cross),
          "Conflicts:", len(conflicts))


if __name__ == "__main__":
    prepare()
