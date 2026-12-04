from torch import nn

from ..CBEDDataset import CBEDDataset
from ..interactions import Multislice, apply_object_to_probe_modes
from ..propagators import Fresnel
from .MixedStateElectronPtychoModel import MixedStateElectronPtychoModel


class MultisliceElectronPtychoModel(MixedStateElectronPtychoModel):
    def __init__(
        self,
        data: CBEDDataset,
        voltage_kV: float,
        alpha_mrad: float,
        defocus_angstrom: float,
        scan_step_angstrom: float,
        rotation_deg: float,
        num_slices: int,
        slice_thickness_angstrom: float,
        num_modes: int = 1,
    ) -> None:
        if num_slices < 1:
            raise ValueError("num_slices must be positive")

        super().__init__(
            data, voltage_kV, alpha_mrad, defocus_angstrom, scan_step_angstrom, rotation_deg,
            num_modes=num_modes,
        )
        initial_slices = self.object.new_ones((num_slices, *self.geometry.object_shape))
        self.object = nn.Parameter(initial_slices)
        interslice_propagator = Fresnel(
            self.detector_shape,
            self.pixel_size_angstrom,
            self.wavelength_angstrom,
            distance_angstrom=slice_thickness_angstrom,
        )
        self.interaction = Multislice(interslice_propagator, apply_object_to_probe_modes)
