from __future__ import annotations

import math
from operator import index

import torch
from torch import nn

from ..propagators.far_field import FarField, _centered_fft2, _centered_ifft2


_OBJECT_GUARD_PIXELS = 4


class ElectronPtychoModel(nn.Module):
    """A single-slice model for a regular electron scan.

    ``detector_shape`` is ``(height, width)``. ``Nx`` and ``Ny`` are the
    numbers of scan positions along x and y. A positive ``rotation_deg``
    rotates the scan x axis toward positive detector y. ``alpha_mrad`` is
    the convergence semiangle and ``rbf_px`` sets its radius on the detector.
    Positive ``defocus_angstrom`` places the probe focus downstream of the
    object plane.

    The complex object starts at unit transmission. The complex probe starts
    from a circular aperture with quadratic defocus and unit total intensity.
    Both tensors are trainable. The calibrated object pixel sizes are stored
    as ``pixel_size_angstrom`` in ``(y, x)`` order.
    The detector propagator defaults to the centered far-field FFT.
    """

    def __init__(
        self,
        detector_shape: tuple[int, int],
        *,
        voltage_kV: float,
        alpha_mrad: float,
        defocus_angstrom: float,
        rbf_px: float,
        Nx: int,
        Ny: int,
        scan_step_angstrom: float,
        rotation_deg: float,
        detector_propagator: nn.Module | None = None,
    ) -> None:
        super().__init__()
        height, width = map(index, detector_shape)
        Nx, Ny = index(Nx), index(Ny)
        if min(height, width, Nx, Ny) < 1:
            raise ValueError("detector_shape, Nx, and Ny must have positive dimensions")
        for name, value in (("voltage_kV", voltage_kV), ("alpha_mrad", alpha_mrad), ("rbf_px", rbf_px)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(scan_step_angstrom) or scan_step_angstrom < 0:
            raise ValueError("scan_step_angstrom must be finite and non-negative")
        if not math.isfinite(defocus_angstrom) or not math.isfinite(rotation_deg):
            raise ValueError("defocus_angstrom and rotation_deg must be finite")

        # Relativistic de Broglie wavelength from hc in keV Å and mc² in keV.
        self.wavelength_angstrom = 12.39841984 / math.sqrt(voltage_kV * (voltage_kV + 2 * 510.99895))
        reciprocal_pixel = (alpha_mrad * 1e-3) / (self.wavelength_angstrom * rbf_px)
        pixel_y = 1 / (height * reciprocal_pixel)
        pixel_x = 1 / (width * reciprocal_pixel)
        self.pixel_size_angstrom = (pixel_y, pixel_x)
        self.scan_shape = (Ny, Nx)
        self.detector_shape = (height, width)

        # Rotate in real-space units before converting each axis to pixels.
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
        positions = positions - positions.amin(dim=0) + _OBJECT_GUARD_PIXELS
        origins = positions.floor().long()
        self.register_buffer("patch_origins", origins)
        self.register_buffer("fractional_shifts", (positions - origins).float())
        last_y, last_x = positions.ceil().long().amax(dim=0).tolist()
        object_shape = (
            last_y + height + _OBJECT_GUARD_PIXELS,
            last_x + width + _OBJECT_GUARD_PIXELS,
        )
        self.object = nn.Parameter(torch.ones(object_shape, dtype=torch.complex64))

        rows = torch.arange(height)[:, None]
        columns = torch.arange(width)
        qy_px, qx_px = rows - height // 2, columns - width // 2
        self.register_buffer("_rows", rows, persistent=False)
        self.register_buffer("_columns", columns, persistent=False)
        self.register_buffer("_frequency_y", qy_px.float() / height, persistent=False)
        self.register_buffer("_frequency_x", qx_px.float() / width, persistent=False)

        radius_sq = (qy_px.square() + qx_px.square()).double()
        aperture = (radius_sq <= rbf_px**2).double()
        aperture /= torch.linalg.vector_norm(aperture)
        # Positive defocus adds phase that forward free-space propagation cancels.
        phase = radius_sq * (math.pi * self.wavelength_angstrom * defocus_angstrom * reciprocal_pixel**2)
        pupil = torch.polar(aperture, phase).to(torch.complex64)
        self.probe = nn.Parameter(_centered_ifft2(pupil))
        self.set_detector_propagator(FarField() if detector_propagator is None else detector_propagator)

    def set_detector_propagator(self, operator: nn.Module) -> None:
        """Install a wave operator calibrated for this model's detector grid.

        Supply ``is_unitary=True`` and ``inverse(waves)`` on the operator to
        enable the model's detector projection.
        """
        if not isinstance(operator, nn.Module):
            raise TypeError("the detector propagator must be a torch.nn.Module")
        with torch.no_grad():
            wave = operator(torch.zeros_like(self.probe))
        if (
            not isinstance(wave, torch.Tensor)
            or wave.shape != self.detector_shape
            or wave.dtype != self.probe.dtype
            or wave.device != self.probe.device
        ):
            raise ValueError("the detector propagator must match the model's detector shape, dtype, and device")
        self.detector_propagator = operator

    @property
    def projections(self) -> ElectronPtychoModel | None:
        """Provide single-slice projection operations for unitary propagation."""
        operator = self.detector_propagator
        if getattr(operator, "is_unitary", False) and callable(getattr(operator, "inverse", None)):
            return self
        return None

    def forward(self, idx: int | torch.Tensor) -> torch.Tensor:
        """Return centered complex CBED waves in flattened, x-fastest scan order.

        An integer or scalar integer tensor returns ``(height, width)``.
        A 1D integer tensor returns ``(batch, height, width)``.
        """
        if isinstance(idx, torch.Tensor):
            if idx.ndim > 1 or idx.dtype not in (torch.int32, torch.int64):
                raise TypeError("idx must be an integer or a scalar or 1D integer tensor")
            if idx.numel() == 0:
                return self.probe.expand(0, -1, -1)
            idx = idx.to(device=self.patch_origins.device)
        else:
            idx = index(idx)

        object_patches, probes = self.view(idx)
        return self.detector_propagator(probes * object_patches)

    def predict_intensity(self, idx: int | torch.Tensor) -> torch.Tensor:
        """Return the squared magnitude of the detector waves."""
        return self(idx).abs().square()

    @property
    def scan_center_px(self) -> torch.Tensor:
        """Return the mean probe center in object pixels in ``(y, x)`` order."""
        center = (self.patch_origins + self.fractional_shifts.real).mean(0)
        return center + center.new_tensor([size // 2 for size in self.probe.shape])

    @torch.no_grad()
    def illumination_map(self, *, batch_size: int = 64) -> torch.Tensor:
        """Sum the shifted probe intensities on the object grid."""
        batch_size = index(batch_size)
        if batch_size < 1:
            raise ValueError("batch_size must be positive")

        height, width = self.object.shape
        illumination = self.probe.real.new_zeros(height * width)
        indices = torch.arange(len(self.patch_origins), device=self.probe.device)
        for batch in indices.split(batch_size):
            rows, columns = self._patch_indices(batch)
            probe = self._shift_probe(self.probe, batch)
            pixels = (rows * width + columns).flatten()
            illumination.scatter_add_(0, pixels, probe.abs().square().flatten())
        return illumination.view(height, width)

    def _patch_indices(self, idx: int | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        origins = self.patch_origins[idx]
        rows = origins[..., 0, None, None] + self._rows
        columns = origins[..., 1, None, None] + self._columns
        return rows, columns

    def _shift_probe(
        self, probe: torch.Tensor, idx: int | torch.Tensor, *, adjoint: bool = False
    ) -> torch.Tensor:
        shifts = self.fractional_shifts[idx]
        # Translate the probe within each object patch using a Fourier phase ramp.
        phase = (math.tau if adjoint else -math.tau) * (
            shifts[..., 0, None, None] * self._frequency_y
            + shifts[..., 1, None, None] * self._frequency_x
        )
        return _centered_ifft2(_centered_fft2(probe) * torch.exp(1j * phase))

    def view(self, idx: int | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the object patches and shifted probes for the scan indices."""
        rows, columns = self._patch_indices(idx)
        return self.object[rows, columns], self._shift_probe(self.probe, idx)

    def project_detector(
        self, exit_wave: torch.Tensor, amplitude: torch.Tensor, mask: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the exit-wave correction and the detector amplitude residual."""
        operator = self.detector_propagator
        wave = operator(exit_wave)
        residual = amplitude - wave.abs()
        if mask is not None:
            residual = torch.where(mask, residual, 0)
        correction = residual * torch.exp(1j * torch.angle(wave))
        return operator.inverse(correction), residual

    @torch.no_grad()
    def apply_updates(
        self, idx: int | torch.Tensor, object_update: torch.Tensor | None, probe_update: torch.Tensor | None
    ) -> None:
        """Accumulate object deltas and average probe deltas on their shared grid."""
        batched = isinstance(idx, torch.Tensor) and idx.ndim == 1
        if probe_update is not None and self.probe.requires_grad:
            probe_update = self._shift_probe(probe_update, idx, adjoint=True)
            if batched:
                probe_update = probe_update.mean(dim=0)
        else:
            probe_update = None
        if object_update is not None and self.object.requires_grad:
            rows, columns = self._patch_indices(idx)
            if batched:
                self.object.index_put_((rows, columns), object_update, accumulate=True)
            else:
                self.object[rows, columns] += object_update
        if probe_update is not None:
            self.probe.add_(probe_update)
