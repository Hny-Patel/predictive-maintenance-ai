import numpy as np
import pytest

from pdm.features.spectral import (
    bearing_band_energy,
    bearing_fault_frequencies,
    spectral_band_energies,
)


@pytest.mark.unit
def test_bearing_fault_frequencies_shape() -> None:
    f = bearing_fault_frequencies(2000.0)
    assert set(f) == {"BPFO", "BPFI", "BSF", "FTF"}
    assert all(v > 0 for v in f.values())
    assert f["BPFI"] > f["BPFO"] > f["FTF"]


@pytest.mark.unit
def test_spectral_band_energy_higher_for_faulty(healthy_signal, faulty_signal) -> None:
    eh = spectral_band_energies(healthy_signal)
    ef = spectral_band_energies(faulty_signal)
    assert ef["band_100_500"] > eh["band_100_500"]


@pytest.mark.unit
def test_bearing_band_energy_returns_all_keys(faulty_signal) -> None:
    out = bearing_band_energy(faulty_signal, 2000.0)
    assert set(out) == {"bearing_BPFO", "bearing_BPFI", "bearing_BSF", "bearing_FTF"}
    assert all(np.isfinite(v) for v in out.values())
