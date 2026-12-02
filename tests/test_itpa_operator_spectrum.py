from types import SimpleNamespace

import numpy as np
import unyt

from no_sync.itpa_operator_spectrum import (
    compare_solver_operator_spectra,
    operator_spectrum_ratio,
)
from no_sync.itpa_solver5_sensitivity import _blend_solver_profile_harmonics
from supernova.core._mhd_equivalence import create_nova_registry
from supernova.radial.profile import Profile


class _FakeEquilibrium:
    def __init__(self):
        self.my_norm, self.registry = create_nova_registry(
            f"test_operator_spectrum_{id(self)}",
            1.0 * unyt.m,
            3.0 * unyt.T,
            2.0e19 * unyt.m**-3,
        )
        self._psi = np.linspace(0.0, 1.0, 5)
        self._s = self._psi.copy()
        self._q = Profile(
            x=self._psi,
            F_nm=1.71 + 0.16 * self._psi,
        )

    def __call__(self, name):
        if name != "q":
            raise KeyError(name)
        return self._q.copy()


def _fake_solver(scale):
    x = np.linspace(0.0, 1.0, 5)
    coefficients = np.zeros((x.size, 2, 1), dtype=np.complex128)
    coefficients[:, 0, 0] = scale * (1.0 + x)
    coefficients[:, 1, 0] = scale * (0.25 - 0.5j) * (1.0 + x)
    return SimpleNamespace(
        equ=_FakeEquilibrium(),
        F12_1=Profile(
            x=x,
            F_nm=coefficients,
            attrs={"units": "1/aminor"},
        ),
        F12_2=Profile(
            x=x,
            F_nm=-0.5 * coefficients,
            attrs={"units": "1/aminor"},
        ),
    )


def test_operator_spectrum_uses_complex_interpolation_and_case_ratio():
    spectrum = compare_solver_operator_spectra(
        {"reference": _fake_solver(1.0), "candidate": _fake_solver(2.0)},
        operator_names=("F12_1", "F12_2"),
        mpol_max=1,
        rho=np.linspace(0.1, 0.9, 9),
    )
    ratio = operator_spectrum_ratio(
        spectrum,
        reference_case="reference",
        candidate_case="candidate",
    )

    np.testing.assert_allclose(
        ratio.candidate_to_reference_magnitude,
        2.0,
    )
    np.testing.assert_allclose(
        ratio.candidate_minus_reference_phase_rad,
        0.0,
        atol=1.0e-14,
    )
    assert np.iscomplexobj(spectrum.coefficient)
    np.testing.assert_allclose(
        spectrum.crossing_rho_tor,
        np.sqrt(0.25),
        rtol=2.0e-2,
    )


def test_spectral_blend_changes_only_the_requested_complex_harmonic():
    candidate = _fake_solver(1.0)
    reference = _fake_solver(2.0)
    original_m0 = candidate.F12_1.data.sel(mpol=0, ntor=0).copy(deep=True)
    original_m1 = candidate.F12_1.data.sel(mpol=1, ntor=0).copy(deep=True)

    _blend_solver_profile_harmonics(
        candidate,
        reference,
        ("F12_1",),
        (1,),
        0.5,
    )

    np.testing.assert_allclose(
        candidate.F12_1.data.sel(mpol=0, ntor=0),
        original_m0,
    )
    np.testing.assert_allclose(
        candidate.F12_1.data.sel(mpol=1, ntor=0),
        1.5 * original_m1,
    )
