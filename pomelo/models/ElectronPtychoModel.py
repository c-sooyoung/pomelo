from collections.abc import Callable

import torch
from torch import nn

from ..CBEDDataset import CBEDDataset
from ..detector import FarFieldDetector
from ..geometries import RasterGeometry
from ..utilities import (
    electron_pixel_size_angstrom,
    electron_wavelength_angstrom,
    initial_electron_probe,
    random_transmission,
)
from .PtychoModel import PtychoModel


class ElectronPtychoModel(PtychoModel):
    def __init__(
        self,
        data: CBEDDataset,
        voltage_kV: float,
        alpha_mrad: float,
        defocus_angstrom: float,
        scan_step_angstrom: float,
        rotation_deg: float,
        *,
        interaction: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = torch.mul,
        detector: nn.Module | None = None,
        **kwargs,
    ) -> None:
        ny, nx, height, width = data.cbed.shape
        detector_shape = (height, width)
        rbf_px = data.bright_field_radius()
        wavelength_angstrom = electron_wavelength_angstrom(voltage_kV)
        pixel_size_angstrom = electron_pixel_size_angstrom(detector_shape, wavelength_angstrom, alpha_mrad, rbf_px)

        geometry = RasterGeometry(
            (ny, nx), detector_shape, pixel_size_angstrom, scan_step_angstrom, rotation_deg, padding_px=4,
        )
        object = random_transmission(geometry.object_shape)
        probe = initial_electron_probe(detector_shape, voltage_kV, alpha_mrad, defocus_angstrom, pixel_size_angstrom)
        if detector is None:
            detector = FarFieldDetector()
        super().__init__(object, probe, geometry, interaction, detector, **kwargs)

        self.scan_shape = geometry.scan_shape
        self.detector_shape = detector_shape
        self.rbf_px = rbf_px
        self.wavelength_angstrom = wavelength_angstrom
        self.pixel_size_angstrom = pixel_size_angstrom
