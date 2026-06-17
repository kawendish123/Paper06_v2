from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
DEFAULT_VALID_CATEGORIES = tuple(range(1, 11))


@dataclass(frozen=True)
class VisDroneSample:
    image_id: str
    image_path: Path
    annotation_path: Path
    width: int
    height: int
    boxes_xyxy: np.ndarray
    class_ids: np.ndarray


class VisDroneDETDataset:
    """Reader for VisDrone2019-DET image/annotation folders."""

    def __init__(
        self,
        data_root: str | Path,
        split: str = "val",
        max_images: Optional[int] = None,
        valid_categories: Sequence[int] = DEFAULT_VALID_CATEGORIES,
    ) -> None:
        self.data_root = resolve_visdrone_root(Path(data_root), split)
        self.image_dir = self.data_root / "images"
        self.annotation_dir = self.data_root / "annotations"
        self.valid_categories = set(int(c) for c in valid_categories)

        image_paths = sorted(
            p for p in self.image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if max_images is not None:
            image_paths = image_paths[: max(0, int(max_images))]
        self.image_paths = image_paths

    def __len__(self) -> int:
        return len(self.image_paths)

    def __iter__(self) -> Iterable[VisDroneSample]:
        for index in range(len(self)):
            yield self[index]

    def __getitem__(self, index: int) -> VisDroneSample:
        image_path = self.image_paths[index]
        image_id = image_path.stem
        annotation_path = self.annotation_dir / f"{image_id}.txt"

        with Image.open(image_path) as img:
            width, height = img.size

        boxes, class_ids = read_visdrone_annotation(
            annotation_path,
            width=width,
            height=height,
            valid_categories=self.valid_categories,
        )
        return VisDroneSample(
            image_id=image_id,
            image_path=image_path,
            annotation_path=annotation_path,
            width=width,
            height=height,
            boxes_xyxy=boxes,
            class_ids=class_ids,
        )

    def load_image(self, sample: VisDroneSample) -> Image.Image:
        return Image.open(sample.image_path).convert("RGB")


def resolve_visdrone_root(data_root: Path, split: str) -> Path:
    """Resolve common VisDrone2019-DET layouts to the split folder."""

    data_root = data_root.expanduser()
    split = split.strip()
    split_dir_name = split if split.startswith("VisDrone") else f"VisDrone2019-DET-{split}"

    candidates: List[Path] = []
    candidates.append(data_root)
    candidates.append(data_root / split_dir_name)
    candidates.append(data_root / f"VisDrone2019-DET-{split}")

    if data_root.name == "VisDrone2019-DET":
        candidates.append(data_root.with_name(f"{data_root.name}-{split}"))
    if data_root.name.startswith("VisDrone2019-DET") and not data_root.name.endswith(split):
        candidates.append(data_root.parent / split_dir_name)

    # Useful for this repository's bundled sample data when --data-root dataset is used.
    candidates.append(data_root / "VisDrone2019-DET-test-dev")

    seen = set()
    unique_candidates = []
    for candidate in candidates:
        key = str(candidate.resolve()) if candidate.exists() else str(candidate)
        if key not in seen:
            seen.add(key)
            unique_candidates.append(candidate)

    for candidate in unique_candidates:
        if (candidate / "images").is_dir() and (candidate / "annotations").is_dir():
            return candidate

    searched = "\n".join(str(p) for p in unique_candidates)
    raise FileNotFoundError(
        "Could not find a VisDrone2019-DET split folder with images/ and annotations/.\n"
        f"data_root={data_root}\nsplit={split}\nsearched:\n{searched}"
    )


def read_visdrone_annotation(
    annotation_path: Path,
    width: int,
    height: int,
    valid_categories: Sequence[int] | set[int] = DEFAULT_VALID_CATEGORIES,
) -> Tuple[np.ndarray, np.ndarray]:
    """Read VisDrone txt annotations and return clipped xyxy boxes plus class ids."""

    valid = set(int(c) for c in valid_categories)
    boxes: List[Tuple[float, float, float, float]] = []
    class_ids: List[int] = []

    if not annotation_path.exists():
        return empty_boxes(), empty_classes()

    with annotation_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 6:
                raise ValueError(f"Malformed VisDrone annotation at {annotation_path}:{line_number}")

            left, top, box_width, box_height = (float(parts[i]) for i in range(4))
            category = int(float(parts[5]))
            if category not in valid:
                continue
            if box_width <= 0 or box_height <= 0:
                continue

            x1 = max(0.0, left)
            y1 = max(0.0, top)
            x2 = min(float(width), left + box_width)
            y2 = min(float(height), top + box_height)
            if x2 <= x1 or y2 <= y1:
                continue

            boxes.append((x1, y1, x2, y2))
            class_ids.append(category)

    if not boxes:
        return empty_boxes(), empty_classes()
    return (
        np.asarray(boxes, dtype=np.float32),
        np.asarray(class_ids, dtype=np.int64),
    )


def empty_boxes() -> np.ndarray:
    return np.zeros((0, 4), dtype=np.float32)


def empty_classes() -> np.ndarray:
    return np.zeros((0,), dtype=np.int64)
