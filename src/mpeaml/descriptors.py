"""Physical descriptors from composition and the element dictionary only.

A descriptor is missing (never 0) when any element of the record lacks the attribute it needs.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from .config import DESCRIPTORS

# Descriptor -> element-dictionary attribute it needs (None: fractions only).
DESCRIPTOR_ATTRIBUTES = {
    "d_smix": None,
    "d_delta": "atomic_radius",
    "d_vec": "vec",
    "d_dchi": "electronegativity",
    "d_tm": "melting_point",
    "d_e_rom": "youngs_modulus",
}
KELVIN_OFFSET = 273.15


def compute_descriptors(
    record_elements: pd.DataFrame,
    element_dict: pd.DataFrame,
    names: Sequence[str] = DESCRIPTORS,
) -> pd.DataFrame:
    """One row per record_id (sorted) with the requested descriptor columns.

    d_smix   = -sum x ln x                         (units of R)
    d_delta  = 100 sqrt(sum x (1 - r / r_bar)^2),  r_bar = sum x r
    d_vec    = sum x VEC
    d_dchi   = sqrt(sum x (chi - chi_bar)^2),      chi_bar = sum x chi
    d_tm     = sum x Tm                            (K)
    d_e_rom  = sum x E                             (GPa, Voigt-type rule of mixtures)
    """
    unknown = [n for n in names if n not in DESCRIPTOR_ATTRIBUTES]
    if unknown:
        raise ValueError(f"unknown descriptor(s): {', '.join(unknown)}")
    attrs = element_dict.set_index("element")
    absent = sorted(set(record_elements["element"]) - set(attrs.index))
    if absent:
        raise ValueError(f"element(s) missing from the element dictionary: {', '.join(absent)}")

    record_id = record_elements["record_id"].to_numpy()
    x = record_elements["fraction"].to_numpy(dtype=float)

    def attribute(column: str) -> np.ndarray:
        return attrs[column].reindex(record_elements["element"]).to_numpy(dtype=float, na_value=np.nan)

    def total(terms: np.ndarray, needed: np.ndarray | None = None) -> pd.Series:
        """Per-record sum of `terms`; NaN where any element lacks `needed`."""
        sums = pd.Series(terms).groupby(record_id, sort=True).sum()
        if needed is not None:
            sums[pd.Series(np.isnan(needed)).groupby(record_id, sort=True).any()] = np.nan
        return sums

    def spread(values: np.ndarray, relative: bool) -> pd.Series:
        mean = total(x * values, values)
        mean_row = mean.reindex(record_id).to_numpy()
        deviation = 1.0 - values / mean_row if relative else values - mean_row
        return np.sqrt(total(x * deviation**2, values))

    builders = {
        "d_smix": lambda: total(-x * np.log(x)),
        "d_delta": lambda: 100.0 * spread(attribute("atomic_radius"), relative=True),
        "d_vec": lambda: total(x * attribute("vec"), attribute("vec")),
        "d_dchi": lambda: spread(attribute("electronegativity"), relative=False),
        "d_tm": lambda: total(x * attribute("melting_point"), attribute("melting_point")),
        "d_e_rom": lambda: total(x * attribute("youngs_modulus"), attribute("youngs_modulus")),
    }
    ids = pd.Index(sorted(set(record_id)), name="record_id")
    out = pd.DataFrame(index=ids)
    for name in names:
        out[name] = builders[name]().reindex(ids).astype("float64")
    return out.reset_index()


def homologous_temperature(test_temperature: Iterable[float], d_tm: Iterable[float]) -> pd.Series:
    """d_homologous_t = (test_temperature [°C] + 273.15) / d_tm [K]; missing stays missing."""
    t = pd.Series(test_temperature, dtype="float64").reset_index(drop=True)
    tm = pd.Series(d_tm, dtype="float64").reset_index(drop=True)
    if len(t) != len(tm):
        raise ValueError("test_temperature and d_tm differ in length")
    return (t + KELVIN_OFFSET) / tm


def e_rom_check(d_e_rom: Iterable[float], e_calc_src: Iterable[float]) -> dict:
    """Agreement of d_e_rom with the curated e_calc_src, for the quality report.

    Only records with both values count. e_calc_src is never substituted for d_e_rom.
    """
    ours = np.asarray(list(d_e_rom), dtype=float)
    theirs = np.asarray(list(e_calc_src), dtype=float)
    if ours.shape != theirs.shape:
        raise ValueError("d_e_rom and e_calc_src differ in length")
    both = np.isfinite(ours) & np.isfinite(theirs)
    a, b = ours[both], theirs[both]
    n = int(both.sum())
    pearson = float(np.corrcoef(a, b)[0, 1]) if n >= 2 and a.std() > 0 and b.std() > 0 else None
    median = float(np.median(np.abs(a - b))) if n else None
    return {"n_pairs": n, "pearson_r": pearson, "median_abs_diff_gpa": median}
