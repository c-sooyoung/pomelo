from collections.abc import Callable

from ..CBEDDataset import CBEDDataset
from ..geometries import RasterGeometry
from ..propagators import FarField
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
    ) -> None:
        
        ny, nx, height, width = data.cbed.shape
        detector_shape = (height, width)
        rbf_px = data.bright_field_radius()
        wavelength_angstrom = electron_wavelength_angstrom(voltage_kV)
        pixel_size_angstrom = electron_pixel_size_angstrom(detector_shape, wavelength_angstrom, alpha_mrad, rbf_px)

        geometry = RasterGeometry((ny, nx), detector_shape, pixel_size_angstrom, scan_step_angstrom, rotation_deg, padding_px=4)        
        object = random_transmission(geometry.object_shape)
        probe = initial_electron_probe(detector_shape, voltage_kV, alpha_mrad, defocus_angstrom, pixel_size_angstrom)
        propagator = FarField()
        super().__init__(object, probe, geometry, propagator)

        self.scan_shape = geometry.scan_shape
        self.detector_shape = detector_shape
        self.rbf_px = rbf_px
        self.wavelength_angstrom = wavelength_angstrom
        self.pixel_size_angstrom = pixel_size_angstrom
