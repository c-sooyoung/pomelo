from pathlib import Path
from os import PathLike
from typing import Literal, Sequence

import h5py
from scipy.io import loadmat, savemat
from scipy.ndimage import binary_fill_holes, label
import numpy as np
from numpy.typing import DTypeLike
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class CBEDDataset(Dataset[torch.Tensor]):
    """A 4D float32 CBED tensor indexed as individual diffraction patterns.

    Data has shape ``(scan_y, scan_x, detector_y, detector_x)``. Experiment
    parameters are deliberately excluded from the dataset's attributes.
    Input is assumed to be 4D with no empty or singleton dimensions.

    Input are intensities. Set ``amplitude=True`` to store their square
    roots instead, clamping negative intensities to zero without modifying
    the input. ``cbed`` and indexed patterns expose the stored values;
    measurements, plots, and saved files use intensities in either mode.
    """

    # torch.Dataset essentials
    def __init__(
        self,
        cbed: np.ndarray | torch.Tensor,
        amplitude: bool = False,
    ) -> None:
        # Normalize NumPy byte order/dtype before crossing into PyTorch.
        if isinstance(cbed, np.ndarray):
            cbed = np.asarray(cbed, dtype=np.float32)
        cbed = torch.as_tensor(cbed, dtype=torch.float32)
        if amplitude:
            cbed = cbed.clamp_min(0).sqrt_()
        self.cbed = cbed
        self.is_amplitude = amplitude

    def __len__(self) -> int:
        """Return the number of scan positions."""
        return self.cbed.shape[0] * self.cbed.shape[1]

    def __getitem__(self, index: int) -> torch.Tensor:
        """Return a 2D float32 pattern at a flattened scan index."""
        if index < -len(self) or index >= len(self):
            raise IndexError("CBEDDataset index out of range")
        scan_y, scan_x = divmod(index, self.cbed.shape[1])
        return self.cbed[scan_y, scan_x]


    # I/O
    @classmethod
    def from_file(cls, path: str, format: str | None = None,
        # .hdf5, .mat parameters
        key: str | None = None,
        # .raw parameters
        shape: Sequence[int] | None = None,
        dtype: DTypeLike = np.float32,
        offset: int = 0,
        # class parameters
        amplitude: bool = False,
    ) -> "CBEDDataset":
        """Load a raw binary, HDF5, MATLAB, or PyTorch tensor file into memory.

        For ``format='raw'``, ``shape`` is required and describes the stored
        C-order array before permutation. ``dtype`` specifies its on-disk
        type and byte order; ``offset`` skips header bytes. The remaining
        file must contain exactly the requested array.

        For ``format='hdf5'`` or ``'mat'``, ``key`` is required: an HDF5
        dataset path or a top-level numeric MATLAB variable, respectively.
        MAT files are decoded using ``scipy.io.loadmat``; singleton dimensions
        are preserved. Files are closed before returning.

        For ``format='pt'``, load a saved tensor onto the CPU using
        ``torch.load(weights_only=True)``. No key is needed.

        ``axes`` follows ``numpy.transpose`` and maps source axes to
        (scan_y, scan_x, detector_y, detector_x).

        Set ``amplitude=True`` to store the square root of the loaded
        intensities, clamping negative values to zero. Files written by
        ``save_as`` contain intensities regardless of the storage mode.
        """
        def _from_raw() -> np.ndarray:
            if shape is None:
                raise ValueError("shape is required for raw files")
            return np.fromfile(path, dtype=dtype, offset=offset).reshape(shape)

        def _from_hdf5() -> np.ndarray:
            if not key:
                raise ValueError("key is required for HDF5 files")
            with h5py.File(path, "r") as handle:
                return handle[key][()] # type: ignore

        def _from_mat() -> np.ndarray:
            if not key:
                raise ValueError("key is required for MAT files")
            return loadmat(str(path), variable_names=[key])[key]

        def _from_pt() -> torch.Tensor:
            return torch.load(path, map_location="cpu", weights_only=True)

        loaders = {"raw": _from_raw, "hdf5": _from_hdf5, "mat": _from_mat, "pt": _from_pt}
        try:
            if format is None:
                format = Path(path).suffix[1:]
            loader = loaders[format]
        except KeyError:
            raise ValueError(f"unsupported file type: {format!r}") from None

        return cls(loader(), amplitude=amplitude)

    def save_as(self, path: str, format: Literal["torch", "mat", "hdf5"], key: str = "cbed") -> None:
        """Save intensities, preserving the current axis order and float32 dtype.

        TORCH files contain a detached CPU tensor. MAT/HDF5 files contain a
        numeric array at ``key`` (default 'cbed'); HDF5 keys may include group
        paths. Existing files are overwritten. The dataset is unchanged.
        Amplitude storage is squared before saving, so files can be reloaded
        in either storage mode without requiring representation metadata.
        """
        def _to_pt() -> None:
            torch.save(data.clone(memory_format=torch.contiguous_format), path)

        def _to_mat() -> None:
            savemat(str(path), {key: data.numpy()}, appendmat=False)

        def _to_hdf5() -> None:
            with h5py.File(path, "w") as handle:
                handle.create_dataset(key, data=data.numpy())

        savers = {"torch": _to_pt, "mat": _to_mat, "hdf5": _to_hdf5}
        try:
            saver = savers[format]
        except KeyError:
            raise ValueError(f"unsupported file type: {format!r}") from None
        data = self.cbed.detach().cpu()
        if self.is_amplitude:
            data = data.square()
        saver()
        print(f"Saved CBED dataset to {path}, format .{key}")

    # Basic tensor operations
    def permute(self, *axes: int) -> None:
        self.cbed = self.cbed.permute(*axes)

    def clamp(self) -> None:
        self.cbed.clamp_(min=0)

    # Microscopy-specific operations
    def to_amplitude(self):
        if self.is_amplitude:
            print("Already stored as amplitude")
        else:
            self.cbed = self.cbed.clamp_min_(0).sqrt_()
            self.is_amplitude = True

    def to_intensity(self):
        if self.is_amplitude:
            self.cbed = self.cbed.square_()
            self.is_amplitude = False
        else:
            print("Already stored as intensity")

    def _sum_intensity(
        self, values: torch.Tensor, dim: tuple[int, ...], power: int = 1
    ) -> torch.Tensor:
        exponent = 2 * power if self.is_amplitude else power
        if exponent == 1:
            total = values.sum(dim=dim)
        else:
            # Reduce powers without allocating another full diffraction tensor.
            total = torch.linalg.vector_norm(values, ord=exponent, dim=dim).pow_(exponent)
        if not torch.isfinite(total).all():
            # Retry in float64 in case a finite input overflowed the reduction.
            promoted = values.to(device="cpu", dtype=torch.float64, copy=True)
            return promoted.pow_(exponent).sum(dim=dim)
        return total

    def _mean_pattern(self) -> np.ndarray:
        total = self._sum_intensity(self.cbed.detach(), dim=(0, 1))
        return total.cpu().numpy().astype(np.float64, copy=False) / len(self)

    @staticmethod
    def _centroid_pixel(pattern: np.ndarray, background: float = 0.0) -> tuple[int, int]:
        if not np.isfinite(pattern).all():
            raise ValueError("centroid requires finite mean intensities")
        weights = np.maximum(pattern - background, 0)
        total = weights.sum()
        if total <= 0:
            raise ValueError("centroid requires positive total intensity")
        height, width = pattern.shape
        kx = weights.sum(axis=0) @ np.arange(width) / total
        ky = weights.sum(axis=1) @ np.arange(height) / total
        return int(kx + 0.5), int(ky + 0.5)

    def find_center(self) -> tuple[int, int]:
        """Return the mean pattern's intensity centroid as a zero-based (kx, ky).

        Negative mean intensities contribute zero weight. Coordinates are
        rounded to the nearest detector pixel, with halves rounded up.
        """
        return self._centroid_pixel(self._mean_pattern())

    def _bright_field_disk(self, pattern: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        perimeter = np.concatenate(
            (pattern[0], pattern[-1], pattern[1:-1, 0], pattern[1:-1, -1])
        )
        background = float(np.median(perimeter))
        kx, ky = self._centroid_pixel(pattern, background)
        neighborhood = pattern[max(0, ky - 1):ky + 2, max(0, kx - 1):kx + 2]
        core = neighborhood[neighborhood > background]
        if core.size == 0:
            raise ValueError("bright-field disk requires a signal near the centroid")

        threshold = (np.median(core) + background) / 2
        regions, _ = label(binary_fill_holes(pattern > threshold)) # type: ignore
        disk = regions[ky, kx]
        if disk == 0:
            raise ValueError("bright-field disk requires a region surrounding the centroid")
        return regions == disk, (kx, ky)

    @staticmethod
    def _disk_radius(mask: np.ndarray) -> float:
        return float(np.sqrt(np.count_nonzero(mask) / np.pi))

    def bright_field_radius(self) -> float:
        """Estimate the radius in detector pixels from the mean intensity pattern.

        Estimate the background from the detector perimeter and locate the
        centroid of the signal above it. Threshold halfway between the
        background and the typical intensity near that centroid. Fill holes
        in the resulting disk and return the radius of a circle with its area.
        """
        mask, _ = self._bright_field_disk(self._mean_pattern())
        return self._disk_radius(mask)

    # Destructive modification
    def shift_center(self, kx: float | None = None, ky: float | None = None) -> None:
        """Translate (kx, ky) to (width // 2, height // 2) on the detector grid.

        Fill omitted coordinates from ``find_center()`` and round fractional
        coordinates to the nearest pixel, with halves rounded up. Discard
        pixels shifted past the detector boundary and fill vacated pixels
        with zeros.
        """
        height, width = self.cbed.shape[-2:]
        if kx is None or ky is None:
            found_kx, found_ky = self.find_center()
            kx = found_kx if kx is None else kx
            ky = found_ky if ky is None else ky
        if not (0 <= kx <= width - 1 and 0 <= ky <= height - 1):
            raise ValueError("center coordinates must lie inside the detector")

        dx = width // 2 - int(kx + 0.5)
        dy = height // 2 - int(ky + 0.5)
        if dx or dy:
            self.cbed = F.pad(self.cbed, (dx, -dx, dy, -dy))

    def crop_real(self, ystart: int, yend: int, xstart: int, xend: int) -> None:
        """Destructively crop scan axes using Python slice bounds (end exclusive).

        Keep every detector pixel at the retained scan positions. Replace the
        dataset tensor with an independent, contiguous crop.
        """
        self.cbed = self.cbed[ystart:yend, xstart:xend].clone(
            memory_format=torch.contiguous_format
        )

    def crop_cbed(self, shape: Sequence[int]) -> None:
        """Center-crop detector axes to (height, width), in place.

        Target dimensions must not exceed the current dimensions. When an
        odd number of pixels is removed, remove the extra from bottom/right.
        """
        height, width = shape
        old_height, old_width = self.cbed.shape[-2:]
        if height > old_height or width > old_width:
            raise ValueError("crop shape must not exceed the detector shape")
        top, left = (old_height - height) // 2, (old_width - width) // 2
        self.cbed = self.cbed[..., top:top + height, left:left + width].clone()

    def pad_cbed(self, shape: Sequence[int]) -> None:
        """Zero-pad detector axes to (height, width), in place.

        Target dimensions must be at least the current dimensions. When an
        odd number of pixels is added, put the extra on bottom/right.
        """
        height, width = shape
        old_height, old_width = self.cbed.shape[-2:]
        if height < old_height or width < old_width:
            raise ValueError("pad shape must not be smaller than the detector shape")
        dy, dx = height - old_height, width - old_width
        self.cbed = F.pad(self.cbed, (dx // 2, dx - dx // 2, dy // 2, dy - dy // 2))


    # Visualization
    @staticmethod
    def _show_image(
        image: np.ndarray, norm: LogNorm | None = None, *, ring: Circle | None = None
    ) -> Axes:
        _, ax = plt.subplots()
        ax.imshow(image, cmap="gray", norm=norm)
        if ring is not None:
            ax.add_patch(ring)
        plt.show()
        return ax

    def preview_cbed(
        self,
        idx: int | None = None,
        scale: Literal["linear", "log"] = "linear",
        *,
        show_rbf: bool = False,
    ) -> Axes:
        """Display the diffraction pattern at flattened scan index ``idx``.

        Use ``idx=None`` for the scan average. The optional bright-field
        radius ring is estimated from the displayed pattern.
        """
        if scale not in ("linear", "log"):
            raise ValueError(f"unsupported CBED scale: {scale!r}")
        if idx is None:
            pattern = self._mean_pattern()
        else:
            pattern = self[idx].detach().cpu().numpy().astype(np.float64)
            if self.is_amplitude:
                np.square(pattern, out=pattern)
        norm = None
        if scale == "log":
            if not np.any(np.isfinite(pattern) & (pattern > 0)):
                raise ValueError("log scale requires at least one finite positive intensity")
            norm = LogNorm()
        ring = None
        if show_rbf:
            mask, center = self._bright_field_disk(pattern)
            ring = Circle(
                center, self._disk_radius(mask), fill=False, edgecolor="tab:red", linewidth=1.5
            )
        return self._show_image(pattern, norm=norm, ring=ring)

    def preview_real(self, method: Literal["ADF", "BF", "sum", "square_sum"] = "ADF") -> Axes:
        """Display a virtual scan image and return its Matplotlib axes.

        ``BF`` sums intensity within the estimated bright-field disk and
        ``ADF`` sums intensity outside it. ``sum`` uses every detector pixel
        and ``square_sum`` sums squared intensities over the entire detector.
        """
        values = self.cbed.detach()
        if method in ("BF", "ADF"):
            disk, _ = self._bright_field_disk(self._mean_pattern())
            mask = torch.as_tensor(disk, device=values.device)
            if method == "ADF":
                mask = ~mask
            image = self._sum_intensity(values[..., mask], dim=(-1,))
        elif method in ("sum", "square_sum"):
            power = 2 if method == "square_sum" else 1
            image = self._sum_intensity(values, dim=(-2, -1), power=power)
        else:
            raise ValueError(f"unsupported real-space preview method: {method!r}")
        return self._show_image(image.cpu().numpy())
