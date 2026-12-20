"""
Utils.

================================
"""
import os
from pathlib import Path
from PIL import Image

import numpy as np
import matplotlib.pyplot as plt


# ----------------- Dataset utils ----------------------

def find_project_root(anchor_name="dataset") -> Path:
    """Climbs up directories until it finds the folder containing the anchor."""
    current_path = Path.cwd().resolve()
    for parent in [current_path] + list(current_path.parents):
        if (parent / anchor_name).exists():
            return parent
    # Fallback to current working directory if not found
    return current_path

PROJECT_ROOT = find_project_root()

def get_item_directory(namespace: str):
    """Return path to /items/ directory of the namespace."""
    return PROJECT_ROOT / "dataset" / namespace


def get_image(namespace: str, fname: str):
    """
    Return image from path.
    """
    folder = get_item_directory(namespace)
    file_path = os.path.join(folder, fname)
    img = load_texture(file_path)

    if not img:
        print("Image not found.")
        exit(1)

    return img


def get_all_images(namespace: str):
    """
    Return all images from a namespace.
    """
    imgs = []
    fnames = []

    folder = get_item_directory(namespace)
    for fname in sorted(f for f in os.listdir(folder) if f.endswith(".png")):
        file_path = os.path.join(folder, fname)
        imgs.append(load_texture(file_path))
        fnames.append(fname)

    return imgs, fnames


def load_texture(path: str):
    """Loads a natively sRGBA texture from the path."""
    return Image.open(path).convert("RGBA")


# ----------------- Color utils ----------------------

def srgb_to_oklab(rgb: np.ndarray):
    """rgb: float array with final dimension 3, values in [0, 1]."""
    linear = np.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055) ** 2.4,
    )

    m1 = np.array([
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ])
    m2 = np.array([
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ])

    return np.cbrt(linear @ m1.T) @ m2.T

# ------------- Visualization utils -----------------

def print_image(img):
    """
    Print a small srgb image array in the terminal.
    """
    img_arr = np.asarray(img)

    plt.figure(figsize=(3, 3))
    plt.imshow(img_arr, cmap="gray")
    plt.axis("off")
    plt.show()
