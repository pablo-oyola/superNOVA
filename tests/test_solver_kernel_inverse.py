import numpy as np
from scipy.constants import mu_0
from scipy.linalg import eig

from supernova.core._solver_kernel import _build_inverse_E
from supernova.core.continuum import _biorthogonal_normalizations


def test_biorthogonal_normalizations_are_per_mode():
    B = np.diag(np.array([2.0, 5.0, 7.0], dtype=np.complex128))
    vl = np.eye(3, dtype=np.complex128)
    vr = np.eye(3, dtype=np.complex128)

    normalizations = _biorthogonal_normalizations(vl, B, vr)

    np.testing.assert_allclose(normalizations, np.diag(B))


def test_build_inverse_E_matches_generalized_resolvent():
    A = np.array(
        [[4.0 + 0.0j, 0.6 - 0.2j], [-0.3 + 0.1j, 2.0 + 0.0j]],
        dtype=np.complex128,
    )
    B = np.array(
        [[1.5 + 0.0j, 0.1 + 0.0j], [0.0 + 0.0j, 0.9 + 0.0j]],
        dtype=np.complex128,
    )
    lambda_cont, vl, vr = eig(A, B, left=True, right=True)
    norm = _biorthogonal_normalizations(vl, B, vr)

    mass_density = np.array([3.2], dtype=np.complex128)
    omega = 0.4
    lambda_target = mu_0 * mass_density[0] * omega**2

    E_inv = _build_inverse_E(
        vr=vr[None, :, :],
        vl=vl[None, :, :],
        norm=norm[None, :],
        omega_cont=lambda_cont[None, :],
        omega=omega,
        density=mass_density,
    )

    expected = np.linalg.inv(A - lambda_target * B)
    np.testing.assert_allclose(E_inv[0], expected, rtol=1e-11, atol=1e-11)


def test_regularizer_sign_is_damping_for_exp_minus_iomega_t():
    mass_density = np.array([2.0], dtype=np.complex128)
    omega = 7.0
    eta = 0.25
    lambda_resonance = mu_0 * mass_density[0] * omega**2

    E_inv = _build_inverse_E(
        vr=np.ones((1, 1, 1), dtype=np.complex128),
        vl=np.ones((1, 1, 1), dtype=np.complex128),
        norm=np.ones((1, 1), dtype=np.complex128),
        omega_cont=np.array([[lambda_resonance]], dtype=np.complex128),
        omega=omega,
        density=mass_density,
        regularizer=eta,
    )

    np.testing.assert_allclose(E_inv[0, 0, 0], 1j / eta)
    assert E_inv[0, 0, 0].imag > 0.0
