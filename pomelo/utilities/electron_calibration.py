from collections.abc import Sequence


def electron_pixel_size_angstrom(
    detector_shape: Sequence[int],
    wavelength_angstrom: float,
    alpha_mrad: float,
    rbf_px: float,
) -> tuple[float, float]:
    height, width = detector_shape
    reciprocal_pixel = (alpha_mrad * 1e-3) / (wavelength_angstrom * rbf_px)
    return 1 / (height * reciprocal_pixel), 1 / (width * reciprocal_pixel)
