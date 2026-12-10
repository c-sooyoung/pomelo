"""STEM probe: based on Eq.(2.10) in Kirkland (2010), Advanced Computing in Electron Microscopy.
Implementation based on fold_slice/ptycho/+core/ptycho_model_probe.m
"""

from collections.abc import Sequence

import torch

from .electron_wavelength import electron_wavelength_angstrom
from .fourier import centered_ifft2


@torch.no_grad()
def model_electron_probe(
    probe_shape: Sequence[int],
    voltage_kV: float,
    alpha_mrad: float,
    defocus_angstrom: float,
    dx_angstrom: float,
    dy_angstrom: float | None = None,
    Cs: float = 0.0,
    C3: float = 0.0,
    C5: float = 0.0,
    C7: float = 0.0,
    f_A2: float = 0.0,
    theta_A2: float = 0.0,
    f_A3: float = 0.0,
    theta_A3: float = 0.0,
    f_C3: float = 0.0,
    theta_C3: float = 0.0,
) -> torch.Tensor:
    """Return the real-space probe with aberration coefficients in millimetres.

    Cs and C3 name the same third-order spherical aberration coefficient.
    The theta parameters are in radians, measured from +ky toward +kx.
    """
    height, width = probe_shape
    if dy_angstrom is None:
        dy_angstrom = dx_angstrom

    if Cs and C3 and Cs != C3:
        raise ValueError("Cs and C3 are aliases for the same spherical aberration")
    angstroms_per_mm = 1e7
    spherical_angstrom = (C3 or Cs) * angstroms_per_mm
    c5_angstrom = C5 * angstroms_per_mm
    c7_angstrom = C7 * angstroms_per_mm
    a2_angstrom = f_A2 * angstroms_per_mm
    a3_angstrom = f_A3 * angstroms_per_mm
    coma_angstrom = f_C3 * angstroms_per_mm

    wavelength = electron_wavelength_angstrom(voltage_kV)
    max_frequency = alpha_mrad * 1e-3 / wavelength
    ky = (torch.arange(height)[:, None] - height // 2) * (1 / (dy_angstrom * height))
    kx = (torch.arange(width) - width // 2) * (1 / (dx_angstrom * width))
    radius = torch.sqrt(kx.square() + ky.square())
    angle = torch.atan2(kx, ky)
    aperture = radius <= max_frequency

    chi = -torch.pi * wavelength * radius * radius * defocus_angstrom
    if spherical_angstrom:
        chi += torch.pi / 2 * spherical_angstrom * wavelength**3 * radius**4
    if c5_angstrom:
        chi += torch.pi / 3 * c5_angstrom * wavelength**5 * radius**6
    if c7_angstrom:
        chi += torch.pi / 4 * c7_angstrom * wavelength**7 * radius**8
    if a2_angstrom:
        chi += torch.pi * a2_angstrom * wavelength * radius**2 * torch.sin(2 * (angle - theta_A2))
    if a3_angstrom:
        chi += 2 * torch.pi / 3 * a3_angstrom * wavelength**2 * radius**3 * torch.sin(3 * (angle - theta_A3))
    if coma_angstrom:
        chi += 2 * torch.pi / 3 * coma_angstrom * wavelength**2 * radius**3 * torch.sin(angle - theta_C3)

    probe = centered_ifft2(aperture * torch.exp(-1j * chi))
    return probe / probe.abs().sum()


def initial_electron_probe(
    probe_shape: Sequence[int],
    voltage_kV: float,
    alpha_mrad: float,
    defocus_angstrom: float,
    pixel_size_angstrom: tuple[float, float],
) -> torch.Tensor:
    pixel_y, pixel_x = pixel_size_angstrom
    probe = model_electron_probe(
        probe_shape,
        voltage_kV=voltage_kV,
        alpha_mrad=alpha_mrad,
        defocus_angstrom=defocus_angstrom,
        dx_angstrom=pixel_x,
        dy_angstrom=pixel_y,
    ).to(dtype=torch.complex64)
    return probe / torch.linalg.vector_norm(probe)
