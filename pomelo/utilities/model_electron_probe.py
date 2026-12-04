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
    Cs = 0,        # mm
    C3 = 0,        # mm
    C5 = 0,        # mm
    C7 = 0,        # mm
    f_A2 = 0,      # mm
    theta_A2 = 0,  # rad
    f_A3 = 0,      # mm
    theta_A3 = 0,  # rad
    f_C3 = 0,      # mm
    theta_C3 = 0,  # rad
) -> torch.Tensor:

    height, width = probe_shape
    if dy_angstrom is None:
        dy_angstrom = dx_angstrom

    wavelength = electron_wavelength_angstrom(voltage_kV)
    max_frequency = alpha_mrad * 1e-3 / wavelength
    ky = (torch.arange(height)[:, None] - height // 2) * (1 / (dy_angstrom * height))
    kx = (torch.arange(width) - width // 2) * (1 / (dx_angstrom * width))
    radius = torch.sqrt(kx.square() + ky.square())
    angle = torch.atan2(kx, ky)
    aperture = radius <= max_frequency

    chi = -torch.pi * wavelength * radius * radius * defocus_angstrom
    if Cs != 0:
        chi += torch.pi * Cs * wavelength**3 * radius**4
    if C3 != 0:
        chi += torch.pi / 2 * C3 * wavelength**3 * radius**4
    if C5 != 0:
        chi += torch.pi / 3 * C5 * wavelength**5 * radius**6
    if C7 != 0:
        chi += torch.pi / 4 * C7 * wavelength**7 * radius**8
    if f_A2 != 0:
        chi += torch.pi * f_A2 * wavelength * radius * radius * torch.sin(2 * (angle - theta_A2))
    if f_A3 != 0:
        chi += 2 * torch.pi / 3 * f_A3 * wavelength**2 * radius * radius * radius * torch.sin(3 * (angle - theta_A3))
    if f_C3 != 0:
        chi += 2 * torch.pi / 3 * f_C3 * wavelength**2 * radius * radius * radius * torch.sin(angle - theta_C3)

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
