import torch


_SPATIAL_AXES = (-2, -1)


def centered_fft2(wave: torch.Tensor) -> torch.Tensor:
    spectrum = torch.fft.fft2(torch.fft.ifftshift(wave, dim=_SPATIAL_AXES), norm="ortho")
    return torch.fft.fftshift(spectrum, dim=_SPATIAL_AXES)


def centered_ifft2(spectrum: torch.Tensor) -> torch.Tensor:
    wave = torch.fft.ifft2(torch.fft.ifftshift(spectrum, dim=_SPATIAL_AXES), norm="ortho")
    return torch.fft.fftshift(wave, dim=_SPATIAL_AXES)
