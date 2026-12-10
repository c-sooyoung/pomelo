from torch import nn

from ..CBEDDataset import CBEDDataset
from ..interactions import Fresnel, Multislice, apply_object_to_probe_modes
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
        *,
        tilt_mrad: tuple[float, float] = (0.0, 0.0),
        **kwargs,
    ) -> None:
        if num_slices < 1:
            raise ValueError("num_slices must be positive")
        if "interaction" in kwargs and any(tilt_mrad):
            raise ValueError("Set the tilt on the custom interaction's interslice propagator")

        super().__init__(
            data, voltage_kV, alpha_mrad, defocus_angstrom, scan_step_angstrom, rotation_deg,
            num_modes=num_modes,
            **kwargs,
        )
        initial_slices = self.object.new_ones((num_slices, *self.geometry.object_shape))
        self.object = nn.Parameter(initial_slices)
        if "interaction" not in kwargs:
            interslice_propagator = Fresnel(
                self.detector_shape,
                self.pixel_size_angstrom,
                self.wavelength_angstrom,
                distance_angstrom=slice_thickness_angstrom,
                tilt_mrad=tilt_mrad,
            )
            self.interaction = Multislice(interslice_propagator, apply_object_to_probe_modes)
