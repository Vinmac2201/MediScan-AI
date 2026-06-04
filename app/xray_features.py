from __future__ import annotations

import io
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter


XRAY_IMAGE_SIZE = 32
XRAY_LABELS = {
    0: "Normal chest X-ray pattern",
    1: "Pneumonia-like opacity pattern",
}


def load_grayscale_image(image_like: Any, size: int = XRAY_IMAGE_SIZE) -> tuple[Image.Image, Image.Image]:
    if isinstance(image_like, Image.Image):
        image = image_like.convert("L")
    elif isinstance(image_like, (bytes, bytearray)):
        image = Image.open(io.BytesIO(image_like)).convert("L")
    else:
        image = Image.open(image_like).convert("L")
    resized = image.resize((size, size))
    return image, resized


def extract_xray_feature_frame(image_like: Any, size: int = XRAY_IMAGE_SIZE) -> tuple[pd.DataFrame, dict[str, Any]]:
    original, resized = load_grayscale_image(image_like, size=size)
    arr = np.asarray(resized, dtype=np.float32) / 255.0

    edges = resized.filter(ImageFilter.FIND_EDGES)
    edge_arr = np.asarray(edges, dtype=np.float32) / 255.0

    hist, _ = np.histogram(arr, bins=24, range=(0.0, 1.0), density=True)
    row_profile = arr.mean(axis=1)
    col_profile = arr.mean(axis=0)

    h = size // 2
    quadrants = [
        arr[:h, :h],
        arr[:h, h:],
        arr[h:, :h],
        arr[h:, h:],
    ]
    quadrant_features = []
    for q in quadrants:
        quadrant_features.extend([float(q.mean()), float(q.std())])

    vector = np.concatenate(
        [
            arr.ravel(),
            edge_arr.ravel(),
            hist.astype(np.float32),
            row_profile.astype(np.float32),
            col_profile.astype(np.float32),
            np.asarray(quadrant_features, dtype=np.float32),
            np.asarray(
                [
                    arr.mean(),
                    arr.std(),
                    arr.min(),
                    arr.max(),
                    edge_arr.mean(),
                    edge_arr.std(),
                    original.width,
                    original.height,
                    original.width / max(original.height, 1),
                ],
                dtype=np.float32,
            ),
        ]
    )

    columns = [f"f_{i:05d}" for i in range(len(vector))]
    frame = pd.DataFrame([vector], columns=columns)
    info = {
        "width": original.width,
        "height": original.height,
        "model_input_size": size,
        "mean_intensity": float(arr.mean()),
        "std_intensity": float(arr.std()),
        "edge_mean": float(edge_arr.mean()),
        "feature_count": int(len(vector)),
    }
    return frame, info


def extract_xray_feature_matrix(images: np.ndarray, size: int = XRAY_IMAGE_SIZE) -> np.ndarray:
    rows = []
    for image in images:
        pil_image = Image.fromarray(np.squeeze(image).astype(np.uint8), mode="L")
        frame, _ = extract_xray_feature_frame(pil_image, size=size)
        rows.append(frame.iloc[0].to_numpy(dtype=np.float32))
    return np.vstack(rows)
