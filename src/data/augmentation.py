"""D4 dihedral group data augmentation for astronomical strong lens finding.

Physical & Astronomical Motivation:
In astronomical imaging surveys like Subaru HSC, the apparent orientation of a strong
gravitational lens system on the sky is fundamentally isotropic:
- The roll angle of the telescope and instrument rotator orientation are arbitrary with
  respect to cosmological structures.
- The major axis position angle of the deflector galaxy and the external tidal shear
  vector possess no preferred celestial orientation.
- Gravitational lensing physics is rotation- and reflection-invariant in the image plane
  (up to coordinate system parity).

The Dihedral Group D4:
The D4 symmetry group represents the 8 symmetries of a square:
    T0 (Identity):                    (y, x) -> (y, x)
    T1 (Rotation 90° CCW):           (y, x) -> (-x, y)
    T2 (Rotation 180°):              (y, x) -> (-y, -x)
    T3 (Rotation 270° CCW):          (y, x) -> (x, -y)
    T4 (Horizontal Reflection):      (y, x) -> (y, -x)
    T5 (Diagonal Reflection):        (y, x) -> (x, y)
    T6 (Vertical Reflection):        (y, x) -> (-y, x)
    T7 (Anti-Diagonal Reflection):   (y, x) -> (-x, -y)

Key Implementation Guarantees:
1. Exact Coordinate Permutations:
   Transformations are executed strictly via axis flips and 90-degree rotations
   (torch.flip and torch.rot90). No bilinear/bicubic interpolation, sub-pixel shifting,
   or resizing is performed. Pixel flux values are strictly preserved (only permuted).
2. Multi-Channel Coherence:
   Identical spatial transformations are simultaneously applied to all 5 astronomical
   filters (HSC-G, HSC-R, HSC-I, HSC-Z, HSC-Y). Color ratios, band alignment, and
   chromatic gradients remain perfectly physically coherent.
3. Strict Split Isolation & Leakage Prevention:
   Augmentation is restricted exclusively to the training split. Validation and test
   splits must NEVER undergo augmentation, ensuring pristine benchmark integrity.
4. On-the-Fly Dynamic Execution:
   Transformations occur in-memory during batch fetching; no synthetic files or duplicate
   images are written to disk.
5. Deterministic Reproducibility:
   Supports fixed random seeds and private generators to ensure 100% reproducible execution.

Critical Limitation Notice:
Data augmentation increases the effective number of training views (8x views per object),
NOT the number of independent astronomical physical systems. With only 7 real positive lens
candidates in the training split (and 175 negatives), D4 augmentation provides 56 effective
orientations of these 7 systems, but cannot expand the underlying parameter space of
Einstein radii, lens redshifts, source galaxy morphology, or deflector velocity dispersion.
"""

from __future__ import annotations

import logging
import random
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

logger = logging.getLogger(__name__)

D4_TRANSFORM_NAMES: Dict[int, str] = {
    0: "Identity (no rotation, no reflection)",
    1: "Rotation 90° CCW",
    2: "Rotation 180°",
    3: "Rotation 270° CCW",
    4: "Horizontal Reflection (flip along x-axis)",
    5: "Diagonal Reflection (transpose across main diagonal)",
    6: "Vertical Reflection (flip along y-axis)",
    7: "Anti-Diagonal Reflection (transpose across anti-diagonal)",
}


def apply_d4_transform(
    tensor: Union[torch.Tensor, np.ndarray],
    transform_idx: int,
) -> Union[torch.Tensor, np.ndarray]:
    """Apply one of the eight D4 dihedral group transformations to a 2D, 3D, or 4D tensor.

    Transformations are applied strictly to the last two spatial dimensions (H, W).
    Leading dimensions (such as channel C=5, or batch B) are preserved with identical
    spatial mapping.

    Args:
        tensor: torch.Tensor or numpy.ndarray of shape (H, W), (C, H, W), or (B, C, H, W).
        transform_idx: Integer in [0, 7] specifying the D4 transformation:
            0: Identity
            1: Rotation 90° counter-clockwise
            2: Rotation 180°
            3: Rotation 270° counter-clockwise
            4: Horizontal reflection (flip x)
            5: Diagonal reflection (horizontal flip then rotate 90° CCW)
            6: Vertical reflection (flip y)
            7: Anti-diagonal reflection (horizontal flip then rotate 270° CCW)

    Returns:
        Transformed tensor or ndarray of identical shape, dtype, and preserved pixel values.

    Raises:
        ValueError: If transform_idx is not in [0, 7] or tensor has fewer than 2 dimensions.
    """
    if not (0 <= transform_idx <= 7):
        raise ValueError(
            f"Invalid transform_idx {transform_idx}; must be an integer in range [0, 7]."
        )

    if tensor.ndim < 2:
        raise ValueError(f"Tensor must have at least 2 dimensions (H, W), got {tensor.ndim}D.")

    is_torch = isinstance(tensor, torch.Tensor)

    # Fast path for Identity (T0)
    if transform_idx == 0:
        return tensor.clone() if is_torch else tensor.copy()

    if is_torch:
        # Spatial dimensions are the last two: [-2, -1]
        if transform_idx == 1:
            # 90° CCW
            return torch.rot90(tensor, k=1, dims=[-2, -1]).contiguous()
        elif transform_idx == 2:
            # 180°
            return torch.rot90(tensor, k=2, dims=[-2, -1]).contiguous()
        elif transform_idx == 3:
            # 270° CCW
            return torch.rot90(tensor, k=3, dims=[-2, -1]).contiguous()
        elif transform_idx == 4:
            # Horizontal flip (flip last dim, x)
            return torch.flip(tensor, dims=[-1]).contiguous()
        elif transform_idx == 5:
            # Diagonal reflection: horizontal flip + 90° CCW
            flipped = torch.flip(tensor, dims=[-1])
            return torch.rot90(flipped, k=1, dims=[-2, -1]).contiguous()
        elif transform_idx == 6:
            # Vertical flip (flip second to last dim, y)
            return torch.flip(tensor, dims=[-2]).contiguous()
        elif transform_idx == 7:
            # Anti-diagonal reflection: horizontal flip + 270° CCW
            flipped = torch.flip(tensor, dims=[-1])
            return torch.rot90(flipped, k=3, dims=[-2, -1]).contiguous()
    else:
        # NumPy array operations across axes (-2, -1)
        if transform_idx == 1:
            return np.ascontiguousarray(np.rot90(tensor, k=1, axes=(-2, -1)))
        elif transform_idx == 2:
            return np.ascontiguousarray(np.rot90(tensor, k=2, axes=(-2, -1)))
        elif transform_idx == 3:
            return np.ascontiguousarray(np.rot90(tensor, k=3, axes=(-2, -1)))
        elif transform_idx == 4:
            return np.ascontiguousarray(np.flip(tensor, axis=-1))
        elif transform_idx == 5:
            flipped = np.flip(tensor, axis=-1)
            return np.ascontiguousarray(np.rot90(flipped, k=1, axes=(-2, -1)))
        elif transform_idx == 6:
            return np.ascontiguousarray(np.flip(tensor, axis=-2))
        elif transform_idx == 7:
            flipped = np.flip(tensor, axis=-1)
            return np.ascontiguousarray(np.rot90(flipped, k=3, axes=(-2, -1)))

    raise RuntimeError(f"Unhandled transformation index {transform_idx}")


def get_all_d4_transforms(
    tensor: Union[torch.Tensor, np.ndarray],
) -> List[Union[torch.Tensor, np.ndarray]]:
    """Generate all eight D4 dihedral group transformations for a tensor.

    Args:
        tensor: Multi-band tensor of shape (C, H, W) or (H, W).

    Returns:
        List of 8 transformed tensors corresponding to indices 0 through 7.
    """
    return [apply_d4_transform(tensor, idx) for idx in range(8)]


class D4Transform:
    """Configurable PyTorch data augmentation transform implementing the D4 dihedral group.

    Designed for astronomical cutouts where image orientation is isotropic.
    Randomly samples one of the 8 symmetries of the square on each call, applying
    identical coordinate permutations across all channels without interpolation.
    """

    def __init__(
        self,
        p: float = 1.0,
        seed: Optional[int] = None,
        include_identity: bool = True,
    ):
        """Initialize D4Transform.

        Args:
            p: Probability of applying augmentation (default 1.0). If random > p,
               returns the identity transformation (unmodified tensor).
            seed: Optional integer seed for deterministic, reproducible pseudo-random selection.
            include_identity: Whether index 0 (Identity) is included in the uniform sampling pool.
                              If True, samples uniformly from [0, 7].
                              If False, samples uniformly from [1, 7] when augmented.
        """
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"Augmentation probability p must be in [0.0, 1.0], got {p}")

        self.p = float(p)
        self.include_identity = bool(include_identity)
        self.seed = seed
        self._rng: Optional[random.Random] = random.Random(seed) if seed is not None else None

    def set_seed(self, seed: Optional[int]) -> None:
        """Reset or initialize the pseudo-random generator seed for reproducible runs."""
        self.seed = seed
        if seed is not None:
            self._rng = random.Random(seed)
        else:
            self._rng = None

    def __call__(
        self,
        tensor: torch.Tensor,
        transform_idx: Optional[int] = None,
    ) -> torch.Tensor:
        """Apply random or explicitly specified D4 transformation to tensor.

        Args:
            tensor: torch.Tensor of shape (C, H, W) or (H, W).
            transform_idx: Optional explicit transform index in [0, 7].
                           If provided, bypasses random sampling.

        Returns:
            Transformed torch.Tensor with identical shape and dtype.
        """
        if transform_idx is not None:
            return apply_d4_transform(tensor, transform_idx)

        # Check probability gate
        rand_val = self._rng.random() if self._rng is not None else random.random()
        if rand_val > self.p:
            return tensor.clone()

        # Sample transformation index
        if self.include_identity:
            low = 0
        else:
            low = 1

        chosen_idx = self._rng.randint(low, 7) if self._rng is not None else random.randint(low, 7)
        return apply_d4_transform(tensor, chosen_idx)

    def __repr__(self) -> str:
        return (
            f"D4Transform(p={self.p}, seed={self.seed}, "
            f"include_identity={self.include_identity})"
        )
