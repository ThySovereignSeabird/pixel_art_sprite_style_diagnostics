"""
(0) Input

================================
"""
from dataclasses import dataclass
from collections.abc import Sequence
import numpy as np
from helmlab import Helmlab
hl = Helmlab()


@dataclass(slots=True)
class SpriteBatch:
    """Batch of sprite(s)."""
    srgb: np.ndarray  # (batch, 16, 16, 3), int [0, 255]
    opaque_mask: np.ndarray  # (batch, 16, 16), bool

    def __init__(self, images: np.ndarray | Sequence[np.ndarray], alpha_threshold: int = 128):
        """Construct a SpriteBatch from a single image, a 4D batch array, or a list of images."""
        if isinstance(images, np.ndarray):
            if images.ndim == 3:
                batch = images[None, ...]  # (1, H, W, C)
            elif images.ndim == 4:
                batch = images             # (N, H, W, C)
            else:
                raise ValueError(f"Expected 3D or 4D array, got {images.ndim}D")
        else:
            if not images:
                raise ValueError("Cannot create SpriteBatch from empty sequence")
            batch = np.stack([np.asarray(img) for img in images], axis=0)

        channels = batch.shape[-1]
        if channels == 4:
            self.srgb = batch[..., :3]
            self.opaque_mask = batch[..., 3] >= alpha_threshold
        elif channels == 3:
            self.srgb = batch
            self.opaque_mask = np.ones(batch.shape[:3], dtype=bool)
        else:
            raise ValueError(f"Expected 3 (RGB) or 4 (RGBA) channels, got {channels}")

        # double check
        if self.srgb.ndim != 4:
            raise ValueError(f"Expected 4D array, got {self.srgb.ndim}D")
        if self.opaque_mask.ndim != 3:
            raise ValueError(f"Expected 3D array, got {self.opaque_mask.ndim}D")
        if self.srgb.shape[-1] != 3:
            raise ValueError(f"Expected 3 channels, got {self.srgb.shape[-1]}")
        if self.srgb.shape[:3] != self.opaque_mask.shape[:3]:
            raise ValueError(
                f"""Expected matching first 3 dims,
                got {self.srgb.shape} and {self.opaque_mask.shape}"""
            )

    @property
    def batch_size(self) -> int:
        """Number of sprites."""
        return self.srgb.shape[0]

    @property
    def labgen(self) -> np.ndarray:
        """Image array in lchgen form."""
        return hl.gen.from_srgb(self.srgb / 255.0)

    @property
    def labmetric(self) -> np.ndarray:
        """Image array in lchmetric form."""
        return hl.metric.from_srgb(self.srgb / 255.0)
