from __future__ import annotations


ELEMENTARY_CHARGE_C = 1.602176634e-19
BOLTZMANN_J_PER_K = 1.380649e-23


def compute_sigma_ne(
    *,
    number_density_cm3: float,
    diffusion_cm2_s: float,
    temperature_K: float,
    charge_number: int = 1,
) -> float:
    """Compute Nernst-Einstein conductivity in S/cm."""
    density_m3 = number_density_cm3 * 1e6
    diffusion_m2_s = diffusion_cm2_s * 1e-4
    sigma_s_per_m = (
        density_m3
        * (charge_number * ELEMENTARY_CHARGE_C) ** 2
        * diffusion_m2_s
        / (BOLTZMANN_J_PER_K * temperature_K)
    )
    return sigma_s_per_m / 100.0


def compute_haven_ratio(sigma_ne_s_cm: float, sigma_eh_s_cm: float) -> float:
    """Return the manuscript-defined Haven ratio, sigma_NE / sigma_EH."""
    if sigma_eh_s_cm == 0:
        return float("nan")
    return sigma_ne_s_cm / sigma_eh_s_cm
