from __future__ import annotations

import math
from collections.abc import Callable
from operator import index

import torch
from torch import nn

from ..CBEDDataset import CBEDDataset
from ..propagators import FarField
from ..utilities.electron_wavelength import electron_wavelength_angstrom
from ..utilities.fourier import centered_fft2, centered_ifft2
from ..utilities.model_electron_probe import model_electron_probe


_OBJECT_PADDING_PIXELS = 4 # safety boundary pixels around the calculated object size


class ElectronPtychoModel(nn.Module):
    patch_origins: torch.Tensor
    fractional_shifts: torch.Tensor
    _rows: torch.Tensor
    _columns: torch.Tensor
    _frequency_y: torch.Tensor
    _frequency_x: torch.Tensor

    def __init__(
        self,
        data: CBEDDataset,
        voltage_kV: float,
        alpha_mrad: float,
        defocus_angstrom: float,
        scan_step_angstrom: float,
        rotation_deg: float,
        detector_propagator: nn.Module | None = None,
    ) -> None:
        super().__init__()

        Ny, Nx, height, width = data.cbed.shape
        self.scan_shape = (Ny, Nx)
        self.detector_shape = (height, width)
        self.rbf_px = data.bright_field_radius()
        self.wavelength_angstrom = electron_wavelength_angstrom(voltage_kV)
        reciprocal_pixel = (alpha_mrad * 1e-3) / (self.wavelength_angstrom * self.rbf_px)
        pixel_y = 1 / (height * reciprocal_pixel)
        pixel_x = 1 / (width * reciprocal_pixel)
        self.pixel_size_angstrom = (pixel_y, pixel_x)

        ## Generate raster scan grid and initial object
        scan_y, scan_x = torch.meshgrid(
            torch.arange(Ny, dtype=torch.float64) * scan_step_angstrom,
            torch.arange(Nx, dtype=torch.float64) * scan_step_angstrom,
            indexing="ij",
        )
        theta = math.radians(rotation_deg)
        cos_theta, sin_theta = math.cos(theta), math.sin(theta)
        positions = torch.stack(
            (
                (scan_x * sin_theta + scan_y * cos_theta) / pixel_y,
                (scan_x * cos_theta - scan_y * sin_theta) / pixel_x,
            ),
            dim=-1,
        ).reshape(-1, 2)
        positions = positions - positions.amin(dim=0) + _OBJECT_PADDING_PIXELS
        origins = positions.floor().long()
        self.register_buffer("patch_origins", origins)
        self.register_buffer("fractional_shifts", (positions - origins).float())
        last_y, last_x = positions.ceil().long().amax(dim=0).tolist()
        object_shape = (
            last_y + height + _OBJECT_PADDING_PIXELS,
            last_x + width + _OBJECT_PADDING_PIXELS,
        )
        self.object = nn.Parameter(torch.rand(object_shape, dtype=torch.complex64))

        # Patch offsets and frequencies used by fractional probe shifts
        rows = torch.arange(height)[:, None]
        columns = torch.arange(width)
        self.register_buffer("_rows", rows, persistent=False)
        self.register_buffer("_columns", columns, persistent=False)
        self.register_buffer("_frequency_y", (rows - height // 2).float() / height, persistent=False)
        self.register_buffer("_frequency_x", (columns - width // 2).float() / width, persistent=False)

        ## Generate initial probe
        probe = model_electron_probe(
            self.detector_shape,
            dx_angstrom=pixel_x,
            dy_angstrom=pixel_y,
            voltage_kV=voltage_kV,
            alpha_mrad=alpha_mrad,
            defocus_angstrom=defocus_angstrom,
        ).to(dtype=torch.complex64)
        self.probe = nn.Parameter(probe / torch.linalg.vector_norm(probe)) # Initialize probe with unit total intensity.

        self.detector_propagator = (FarField() if detector_propagator is None else detector_propagator)

    def forward(self, idx: int | torch.Tensor) -> torch.Tensor:
        if isinstance(idx, torch.Tensor):
            idx = idx.to(device=self.patch_origins.device)
        object_patches, probes = self.view(idx)
        return self.detector_propagator(probes * object_patches)

    def view(self, idx: int | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the object patches and shifted probes for the scan indices."""
        rows, columns = self._patch_indices(idx)
        return self.object[rows, columns], self._shift_probe(self.probe, idx)

    def _patch_indices(self, idx: int | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        origins = self.patch_origins[idx]
        rows = origins[..., 0, None, None] + self._rows
        columns = origins[..., 1, None, None] + self._columns
        return rows, columns

    def _shift_probe(self, probe: torch.Tensor, idx: int | torch.Tensor, *, adjoint: bool = False) -> torch.Tensor:
        shifts = self.fractional_shifts[idx]
        # Translate the probe within each object patch using a Fourier phase ramp.
        phase = (math.tau if adjoint else -math.tau) * (
            shifts[..., 0, None, None] * self._frequency_y
            + shifts[..., 1, None, None] * self._frequency_x
        )
        return centered_ifft2(centered_fft2(probe) * torch.exp(1j * phase))

    def predict_intensity(self, idx: int | torch.Tensor) -> torch.Tensor:
        """Return the squared magnitude of the detector waves."""
        return self(idx).abs().square()


    # EPIE functions. To be reimplemented later

    # # Solver setup helper. EPIESolver.run() reads this to get the model's
    # # projection methods when the detector is unitary and has an inverse.
    # @property
    # def projections(self) -> ElectronPtychoModel | None:
    #     """Return this model as the projection provider for a unitary detector."""
    #     operator = self.detector_propagator
    #     if getattr(operator, "is_unitary", False) and callable(getattr(operator, "inverse", None)):
    #         return self
    #     return None

    # # Analysis helper for centering an object crop. Averages the continuous
    # # patch origins and adds the offset to the probe center.
    # @property
    # def scan_center_px(self) -> torch.Tensor:
    #     """Return the mean probe center in object pixels in ``(y, x)`` order."""
    #     center = (self.patch_origins + self.fractional_shifts.real).mean(0)
    #     return center + center.new_tensor([size // 2 for size in self.probe.shape])

    # # ePIE calls this projection helper for each batch. It gives the masked
    # # amplitude residual the predicted detector phase and propagates it back.
    # def project_detector(
    #     self, exit_wave: torch.Tensor, amplitude: torch.Tensor, mask: torch.Tensor | None
    # ) -> tuple[torch.Tensor, torch.Tensor]:
    #     """Return the exit-wave correction and the detector amplitude residual."""
    #     operator = self.detector_propagator
    #     inverse: Callable[[torch.Tensor], torch.Tensor] | None = getattr(operator, "inverse", None)
    #     if not callable(inverse):
    #         raise ValueError("detector projection requires a propagator with inverse(waves)")
    #     wave = operator(exit_wave)
    #     residual = amplitude - wave.abs()
    #     if mask is not None:
    #         residual = torch.where(mask, residual, 0)
    #     correction = residual * torch.exp(1j * torch.angle(wave))
    #     return inverse(correction), residual

    # # ePIE calls this update helper after computing deltas. It adds object deltas
    # # to their patches and shifts probe deltas back before averaging a batch.
    # @torch.no_grad()
    # def apply_updates(
    #     self, idx: int | torch.Tensor, object_update: torch.Tensor | None, probe_update: torch.Tensor | None
    # ) -> None:
    #     """Accumulate object deltas and average probe deltas on their shared grid."""
    #     batched = isinstance(idx, torch.Tensor) and idx.ndim == 1
    #     if probe_update is not None and self.probe.requires_grad:
    #         probe_update = self._shift_probe(probe_update, idx, adjoint=True)
    #         if batched:
    #             probe_update = probe_update.mean(dim=0)
    #     else:
    #         probe_update = None
    #     if object_update is not None and self.object.requires_grad:
    #         rows, columns = self._patch_indices(idx)
    #         if batched:
    #             self.object.index_put_((rows, columns), object_update, accumulate=True)
    #         else:
    #             self.object[rows, columns] += object_update
    #     if probe_update is not None:
    #         self.probe.add_(probe_update)
