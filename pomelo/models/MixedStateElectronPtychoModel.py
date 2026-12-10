from typing import cast

import torch
from torch import nn

from ..CBEDDataset import CBEDDataset
from ..detector import FarFieldDetector
from ..interactions import apply_object_to_probe_modes
from ..utilities.mixed_state import initial_probe_modes
from .ElectronPtychoModel import ElectronPtychoModel


class MixedStateElectronPtychoModel(ElectronPtychoModel):
    def __init__(
        self,
        data: CBEDDataset,
        voltage_kV: float,
        alpha_mrad: float,
        defocus_angstrom: float,
        scan_step_angstrom: float,
        rotation_deg: float,
        num_modes: int = 3,
        **kwargs,
    ) -> None:
        kwargs.setdefault("interaction", apply_object_to_probe_modes)
        if kwargs.get("detector") is None:
            kwargs["detector"] = FarFieldDetector(mode_axis=-3)
        super().__init__(
            data,
            voltage_kV,
            alpha_mrad,
            defocus_angstrom,
            scan_step_angstrom,
            rotation_deg,
            **kwargs,
        )

        probe = cast(torch.Tensor, self.probe)
        self.probe = nn.Parameter(initial_probe_modes(probe, num_modes))
