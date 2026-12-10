"""Construction of the split files from the downloaded datasets.

Every row describes one image: its identifier, split (train, dev or test),
source photograph, TopoMortar group, the paths of image and annotation relative
to the dataset directory, the image size, and whether its source also occurs
in another split (`shared_source`).

- CRACK500: the official train, val and test lists; val is the development
  split. The source is the time stamp of the photograph.
- DeepCrack: the official training and test images. The development split is
  drawn from the training images at the level of source photographs, whose
  identifier is the file name up to the last hyphen.
- TopoMortar: the fixed split of the dataset with the accurate annotations;
  every image is its own source.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

COLUMNS = ["dataset", "image_id", "split", "source", "group", "image", "label", "height", "width", "shared_source"]
DEEPCRACK_DEV_SEED = 20_261_120
DEEPCRACK_DEV_MIN_IMAGES = 60


def crack500(root: Path) -> list[dict]:
    lists = {"train": "train", "val": "dev", "test": "test"}
    expected = {"train": 1896, "val": 348, "test": 1124}
    rows = []
    for name, split in lists.items():
        entries = [s.split() for s in (root / f"{name}.txt").read_text().splitlines() if s.strip()]
        if len(entries) != expected[name]:
            raise ValueError(f"CRACK500 {name}.txt: {len(entries)} entries, expected {expected[name]}")
        for image, label in entries:
            folder = image.split("/")[0]
            image_id = Path(image).stem
            rows.append({"image_id": image_id, "split": split, "source": "_".join(image_id.split("_")[:2]),
                         "image": f"{folder}/{image}", "label": f"{folder}/{label}"})
    return rows


def deepcrack(root: Path) -> list[dict]:
    def source(image_id: str) -> str:
        return image_id.rsplit("-", 1)[0] if "-" in image_id else image_id

    train = sorted(p.stem for p in (root / "train_img").glob("*.jpg"))
    test = sorted(p.stem for p in (root / "test_img").glob("*.jpg"))
    if (len(train), len(test)) != (300, 237):
        raise ValueError(f"DeepCrack: {len(train)} training and {len(test)} test images, expected 300 and 237")
    sources = np.array(sorted({source(k) for k in train}))
    np.random.default_rng(DEEPCRACK_DEV_SEED).shuffle(sources)
    dev, n = set(), 0
    for s in sources:
        if n >= DEEPCRACK_DEV_MIN_IMAGES:
            break
        dev.add(s)
        n += sum(source(k) == s for k in train)
    rows = [{"image_id": k, "split": "dev" if source(k) in dev else "train", "source": source(k),
             "image": f"train_img/{k}.jpg", "label": f"train_lab/{k}.png"} for k in train]
    rows += [{"image_id": k, "split": "test", "source": source(k), "image": f"test_img/{k}.jpg",
              "label": f"test_lab/{k}.png"} for k in test]
    return rows


def topomortar(root: Path) -> list[dict]:
    splits = yaml.safe_load((root / "dataset" / "splits.yaml").read_text())[1]
    groups = dict(s.split(",") for s in (root / "dataset" / "dataset_types.txt").read_text().splitlines()[1:]
                  if s.strip())
    names = {"train": "train", "val": "dev", "test": "test"}
    expected = {"train": 50, "val": 20, "test": 350}
    rows = []
    for key, split in names.items():
        if len(splits[key]) != expected[key]:
            raise ValueError(f"TopoMortar {key}: {len(splits[key])} images, expected {expected[key]}")
        for path in splits[key]:
            p = Path(path)
            rows.append({"image_id": p.stem, "split": split, "source": p.stem, "group": groups.get(p.stem, ""),
                         "image": str(p), "label": str(p.parent.parent / "accurate" / p.name)})
    return rows


BUILDERS = {"crack500": crack500, "deepcrack": deepcrack, "topomortar": topomortar}


def write_split(dataset: str, root: Path, out_dir: Path) -> dict:
    """Build the split file of `dataset` from its directory `root`. Returns image counts per split."""
    rows = BUILDERS[dataset](root)
    keys = [(r["split"], r["image_id"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate image identifier within a split")
    splits_of = {}
    for r in rows:
        splits_of.setdefault(r["source"], set()).add(r["split"])
    with open(out_dir / f"{dataset}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for r in rows:
            with Image.open(root / r["image"]) as im:
                height, width = im.height, im.width
            writer.writerow({"dataset": dataset, "group": r.get("group", ""), "height": height, "width": width,
                             "shared_source": int(len(splits_of[r["source"]]) > 1), **r})
    return {s: sum(r["split"] == s for r in rows) for s in ("train", "dev", "test")}


def best_offset_difference(photo: np.ndarray, crop: np.ndarray, step: int = 8, stride: int = 4) -> float:
    """Smallest mean absolute difference between a crop and the windows of a photograph."""
    h, w = crop.shape[:2]
    if photo.shape[0] < h or photo.shape[1] < w:
        return float("inf")
    best = float("inf")
    for r in range(0, photo.shape[0] - h + 1, step):
        for c in range(0, photo.shape[1] - w + 1, step):
            best = min(best, float(np.abs(photo[r:r + h:stride, c:c + w:stride] - crop[::stride, ::stride]).mean()))
    return best


def crack500_overlap(root: Path, out_path: Path, threshold: float = 10.0) -> list[dict]:
    """Check whether training or development crops come from a test photograph.

    For every test photograph whose time stamp also occurs in another split, one
    crop of that split is searched in the four rotations of the full test
    photograph. A difference at the level of JPEG noise, as obtained for a test
    crop in its own photograph, indicates the same photograph.
    """
    def entries(name):
        return [s.split()[0] for s in (root / f"{name}.txt").read_text().splitlines() if s.strip()]

    def source(name):
        return "_".join(Path(name).stem.split("_")[:2])

    def read(path):
        return np.asarray(Image.open(path).convert("RGB")).astype(np.float32)

    first = entries("test")[0]
    control = best_offset_difference(read(root / "testdata" / "testdata" / f"{source(first)}.jpg"),
                                     read(root / "testcrop" / first))
    test_sources = {source(x) for x in entries("test")}
    rows = []
    for name, split in (("train", "train"), ("val", "dev")):
        for s in sorted({source(x) for x in entries(name)} & test_sources):
            photo = read(root / "testdata" / "testdata" / f"{s}.jpg")
            crop_name = next(x for x in entries(name) if source(x) == s)
            crop = read(root / crop_name.split("/")[0] / crop_name)
            diff = min(best_offset_difference(np.rot90(photo, k), crop) for k in range(4))
            rows.append({"source": s, "other_split": split, "crop": Path(crop_name).name,
                         "best_difference": round(diff, 2), "control_difference": round(control, 2),
                         "same_photograph": int(diff <= threshold)})
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows
