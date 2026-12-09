"""Cached image embeddings and group-held-out ranking experiments."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from itertools import islice

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


VISION_MODEL = "facebook/dinov2-small"


def pixel_embeddings(images):
    return np.stack([
        np.asarray(image.resize((16, 10)), dtype=np.float32).ravel() / 255
        for image in images
    ])


def vision_encoder(device_name):
    import torch
    from transformers import AutoImageProcessor, Dinov2Model

    device = torch.device(device_name)
    processor = AutoImageProcessor.from_pretrained(VISION_MODEL, use_fast=False)
    model = Dinov2Model.from_pretrained(VISION_MODEL, use_safetensors=True).to(device).eval()

    def encode(images):
        batch = processor(images=images, return_tensors="pt").to(device)
        with torch.inference_mode():
            return model(**batch).last_hidden_state[:, 0].cpu().numpy()

    return encode


def embeddings(root, paths, cache, backend, device, batch_size):
    cache.mkdir(parents=True, exist_ok=True)
    result = {}
    pending = {}
    namespace = VISION_MODEL if backend == "dinov2" else "pixels-v1"
    for path in sorted(set(paths)):
        digest = hashlib.sha256(namespace.encode() + (root / path).read_bytes()).hexdigest()
        destination = cache / f"{digest}.npy"
        if destination.is_file():
            result[path] = np.load(destination, allow_pickle=False)
        else:
            pending[path] = destination
    if not pending:
        return result
    encode = vision_encoder(device) if backend == "dinov2" else pixel_embeddings
    remaining = iter(pending)
    while batch_paths := list(islice(remaining, batch_size)):
        images = []
        for path in batch_paths:
            with Image.open(root / path) as source:
                images.append(source.convert("RGB"))
        for path, vector in zip(batch_paths, encode(images), strict=True):
            with NamedTemporaryFile(dir=cache, suffix=".npy", delete=False) as temporary:
                np.save(temporary, vector, allow_pickle=False)
            Path(temporary.name).replace(pending[path])
            result[path] = vector
    return result


def split_clips(clips, seed):
    if len({clip["group"] for clip in clips}) < 2:
        raise ValueError("Need at least two recording logs for a held-out split.")
    train, test = next(GroupShuffleSplit(
        n_splits=1, test_size=0.3, random_state=seed
    ).split(clips, groups=[clip["group"] for clip in clips]))
    return train, test


def compare(clips, vectors, train, test, k):
    labels = np.array([clip["label"] for clip in clips])
    sequences = [np.stack([vectors[path] for path in clip["frames"]]) for clip in clips]
    last = np.stack([sequence[-1] for sequence in sequences])
    temporal = np.stack([
        np.concatenate((sequence[-1], sequence.mean(axis=0), sequence[-1] - sequence[0]))
        for sequence in sequences
    ])
    metrics = {}
    scores = {}
    for name, features in (("single_frame", last), ("multi_frame", temporal)):
        estimator = make_pipeline(StandardScaler(), LogisticRegression(
            class_weight="balanced", max_iter=1_000
        ))
        estimator.fit(features[train], labels[train])
        probabilities = estimator.predict_proba(features[test])[:, 1]
        ranking = np.argsort(-probabilities, kind="stable")
        top = ranking[:k]
        hits = int(labels[test][top].sum())
        metrics[name] = {
            "average_precision": (
                float(average_precision_score(labels[test], probabilities))
                if len(set(labels[test])) == 2 else None
            ),
            "reviewed": len(top), "positive_hits": hits, "precision_at_k": hits / len(top),
        }
        scores[name] = {
            clips[int(test[position])]["clip_id"]: {
                "score": float(probabilities[position]), "rank": rank,
            }
            for rank, position in enumerate(ranking, start=1)
        }
    return metrics, scores
