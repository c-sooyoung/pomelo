import math


def electron_wavelength_angstrom(voltage_kV: float) -> float:
    return 12.39841984 / math.sqrt(voltage_kV * (voltage_kV + 2 * 510.99895))
