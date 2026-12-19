"""Download the flower photos, split them and augment only the training part.

The split is made before augmentation. Otherwise changed copies of one photo can
end up in both the training and the test set, and the scores become too high.
"""

import hashlib
import shutil
import tarfile
import urllib.request
from pathlib import Path

import hydra
import tensorflow as tf
from omegaconf import DictConfig
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def download_dataset(url: str, raw_dir: Path) -> Path:
    """Download and unpack the dataset, unless it is already there."""
    if not raw_dir.exists():
        raw_dir.parent.mkdir(parents=True, exist_ok=True)
        archive = raw_dir.parent / "flower_photos.tgz"
        urllib.request.urlretrieve(url, archive)
        with tarfile.open(archive) as tar:
            tar.extractall(raw_dir.parent, filter="data")
        archive.unlink()
    return raw_dir


def list_unique_images(raw_dir: Path) -> tuple[list[Path], list[str]]:
    """Return image paths and labels, skipping exact copies of a photo."""
    paths, labels, seen = [], [], set()
    for path in sorted(raw_dir.glob("*/*")):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        digest = hashlib.md5(path.read_bytes()).hexdigest()
        if digest not in seen:
            seen.add(digest)
            paths.append(path)
            labels.append(path.parent.name)
    return paths, labels


def split_dataset(paths, labels, validation_share: float, test_share: float, seed: int) -> dict:
    """Split into train, validation and test with the same class shares in each."""
    rest, test, rest_labels, _ = train_test_split(
        paths, labels, test_size=test_share, stratify=labels, random_state=seed
    )
    train, validation = train_test_split(
        rest,
        test_size=validation_share / (1 - test_share),
        stratify=rest_labels,
        random_state=seed,
    )
    return {"train": train, "validation": validation, "test": test}


def build_augmentation(cfg: DictConfig, image_size: int, seed: int) -> tf.keras.Sequential:
    """Random changes that keep the flower recognisable."""
    return tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=seed),
            layers.RandomRotation(cfg.rotation, seed=seed + 1),
            layers.RandomZoom(cfg.zoom, seed=seed + 2),
            layers.RandomCrop(image_size, image_size, seed=seed + 3),
            layers.RandomContrast(cfg.contrast, seed=seed + 4),
            layers.RandomBrightness(cfg.brightness, seed=seed + 5),
        ],
        name="augmentation",
    )


def load_image(path: Path, size: int) -> tf.Tensor:
    """Load an image as RGB floats between 0 and 255, resized to a square."""
    image = tf.io.decode_image(tf.io.read_file(str(path)), channels=3, expand_animations=False)
    return tf.image.resize(image, (size, size))


def save_image(image: tf.Tensor, path: Path) -> None:
    """Save an RGB image as JPEG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = tf.cast(tf.clip_by_value(image, 0, 255), tf.uint8)
    tf.io.write_file(str(path), tf.io.encode_jpeg(pixels, quality=92))


def prepare(cfg: DictConfig) -> dict[str, int]:
    """Build the processed dataset and return the number of images per split."""
    tf.keras.utils.set_random_seed(cfg.seed)
    raw_dir = download_dataset(cfg.data.url, Path(cfg.data.raw_dir))
    processed = Path(cfg.data.processed_dir)
    shutil.rmtree(processed, ignore_errors=True)

    paths, labels = list_unique_images(raw_dir)
    splits = split_dataset(paths, labels, cfg.data.validation_share, cfg.data.test_share, cfg.seed)
    size = cfg.data.image_size
    augmentation = build_augmentation(cfg.augmentation, size, cfg.seed)
    counts = {}
    for split, split_paths in splits.items():
        counts[split] = 0
        for path in split_paths:
            target = processed / split / path.parent.name / f"{path.stem}.jpg"
            save_image(load_image(path, size), target)
            counts[split] += 1
            if split != "train":
                continue
            large = load_image(path, size + cfg.data.load_margin)
            batch = tf.repeat(large[None], cfg.augmentation.copies_per_image, axis=0)
            for number, image in enumerate(augmentation(batch, training=True)):
                save_image(image, target.with_name(f"{path.stem}_aug{number}.jpg"))
                counts[split] += 1
    return counts


def load_split(cfg: DictConfig, split: str, batch_size: int, shuffle: bool = False):
    """Read one split from disk as a tf.data dataset with a class_names attribute."""
    return tf.keras.utils.image_dataset_from_directory(
        Path(cfg.data.processed_dir) / split,
        image_size=(cfg.data.image_size, cfg.data.image_size),
        batch_size=batch_size,
        shuffle=shuffle,
        seed=cfg.seed,
    )


@hydra.main(version_base="1.3", config_path="../../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    """Command-line entry point."""
    print("Images per split:", prepare(cfg))


if __name__ == "__main__":
    main()
