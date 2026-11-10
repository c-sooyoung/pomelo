from pathlib import Path
from os import PathLike
from typing import Literal, Sequence

import h5py
from scipy.io import loadmat, savemat
import numpy as np
from numpy.typing import DTypeLike
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class CBEDDataset(Dataset[torch.Tensor]):
    """A 4D float32 CBED tensor indexed as individual diffraction patterns.

    Data has shape ``(scan_y, scan_x, detector_y, detector_x)``. Experiment
    parameters are deliberately excluded from the dataset's attributes.
    Input is assumed to be 4D with no empty or singleton dimensions.
    """

    def __init__(
        self, cbed: np.ndarray | torch.Tensor, *, axes: Sequence[int] | None = None
    ) -> None:
        # Normalize NumPy byte order/dtype before crossing into PyTorch.
        if isinstance(cbed, np.ndarray):
            cbed = np.asarray(cbed, dtype=np.float32)
        cbed = torch.as_tensor(cbed, dtype=torch.float32)
        if axes is not None:
            cbed = cbed.permute(*axes)
        self.cbed = cbed

    def __len__(self) -> int:
        """Return the number of scan positions."""
        return self.cbed.shape[0] * self.cbed.shape[1]

    def __getitem__(self, index: int) -> torch.Tensor:
        """Return a 2D float32 pattern at a flattened scan index."""
        if index < -len(self) or index >= len(self):
            raise IndexError("CBEDDataset index out of range")
        scan_y, scan_x = divmod(index, self.cbed.shape[1])
        return self.cbed[scan_y, scan_x]

    @classmethod
    def from_file(
        cls,
        path: str | PathLike[str],
        format: str | None = None,
        key: str | None = None,
        shape: Sequence[int] | None = None,
        dtype: DTypeLike = np.float32,
        offset: int = 0,
        axes: Sequence[int] | None = None,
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

        return cls(loader(), axes=axes)

    def save_as(
        self,
        path: str | PathLike[str],
        *,
        format: Literal["pt", "mat", "hdf5"],
        key: str = "cbed",
    ) -> None:
        """Save the current tensor, preserving its axis order and float32 dtype.

        PT files contain a detached CPU tensor. MAT/HDF5 files contain a
        numeric array at ``key`` (default 'cbed'); HDF5 keys may include group
        paths. Existing files are overwritten. The dataset is unchanged.
        """
        def _to_pt() -> None:
            # Avoid serializing unused source storage when cbed is a view.
            torch.save(data.clone(memory_format=torch.contiguous_format), path)

        def _to_mat() -> None:
            savemat(str(path), {key: data.numpy()}, appendmat=False)

        def _to_hdf5() -> None:
            with h5py.File(path, "w") as handle:
                handle.create_dataset(key, data=data.numpy())

        savers = {"pt": _to_pt, "mat": _to_mat, "hdf5": _to_hdf5}
        try:
            saver = savers[format]
        except KeyError:
            raise ValueError(f"unsupported file type: {format!r}") from None
        data = self.cbed.detach().cpu()
        saver()

    def clamp(self) -> None:
        """Replace negative intensities with zero in place, without copying."""
        self.cbed.clamp_(min=0)

    def show(
        self,
        index: int | None = None,
        log: bool = False,
        ax=None,
        **imshow_kwargs
    ):
        """Display a scan pattern, or its scan average when ``index=None``.

        Return the Matplotlib axes for customization. Pass ``ax`` to draw on
        existing axes; otherwise create a figure and call ``pyplot.show``.
        Set ``log=True`` for logarithmic color normalization; zero and
        negative intensities are masked. At least one finite positive value
        is required. ``vmin`` and ``vmax`` set the log intensity limits.
        Additional keyword arguments are passed to ``imshow``.
        """
        import matplotlib.pyplot as plt

        pattern = self.cbed.mean(dim=(0, 1)) if index is None else self[index]
        if log:
            from matplotlib.colors import LogNorm

            if "norm" in imshow_kwargs:
                raise ValueError("log cannot be combined with norm")
            if not torch.any(torch.isfinite(pattern) & (pattern > 0)):
                raise ValueError("log scale requires at least one finite positive intensity")
            imshow_kwargs["norm"] = LogNorm(
                vmin=imshow_kwargs.pop("vmin", None),
                vmax=imshow_kwargs.pop("vmax", None),
            )
        created_axes = ax is None
        if created_axes:
            _, ax = plt.subplots()
        imshow_kwargs.setdefault("cmap", "gray")
        ax.imshow(pattern.detach().cpu().numpy(), **imshow_kwargs)
        if created_axes:
            plt.show()
        return ax

    def find_center(self) -> tuple[float, float]:
        """Return the intensity-weighted (kx, ky) centroid without mutation.

        Use the scan-averaged pattern as weights, accumulating in float64.
        Weights must be finite and non-negative with positive total intensity.
        Coordinates are fractional zero-based detector pixel positions.
        """
        height, width = self.cbed.shape[-2:]
        weights = self.cbed.mean(dim=(0, 1), dtype=torch.float64)
        if not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("centroid requires finite non-negative intensities")
        total = weights.sum()
        if total <= 0:
            raise ValueError("centroid requires positive total intensity")
        x = torch.arange(width, dtype=weights.dtype, device=weights.device)
        y = torch.arange(height, dtype=weights.dtype, device=weights.device)
        kx = torch.dot(weights.sum(dim=0), x) / total
        ky = torch.dot(weights.sum(dim=1), y) / total
        return kx.item(), ky.item()

    def center(self, kx: float | None = None, ky: float | None = None) -> None:
        """Center every pattern on detector pixel (kx, ky), in place.

        Fill any omitted coordinate from ``find_center()``. Keep the largest
        odd-sized square symmetric about the nearest pixel, discarding edges
        without wrapping. Fractional coordinates are rounded to the nearest
        integer, with half pixels rounded up. The selected pixel becomes the
        exact middle pixel.
        Replace this dataset's tensor with an independent, contiguous crop.
        Return None.
        """
        height, width = self.cbed.shape[-2:]
        if kx is None or ky is None:
            found_kx, found_ky = self.find_center()
            kx = found_kx if kx is None else kx
            ky = found_ky if ky is None else ky
        if not (0 <= kx <= width - 1 and 0 <= ky <= height - 1):
            raise ValueError("center coordinates must lie inside the detector")
        kx, ky = int(kx + 0.5), int(ky + 0.5)
        radius = min(kx, width - 1 - kx, ky, height - 1 - ky)
        self.cbed = self.cbed[
            ..., ky - radius:ky + radius + 1, kx - radius:kx + radius + 1
        ].clone(memory_format=torch.contiguous_format)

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
