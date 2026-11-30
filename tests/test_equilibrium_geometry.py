import numpy as np

from supernova.core.equilibrium import _axisymmetric_cylindrical_local_shear


def test_axisymmetric_cylindrical_local_shear_uses_full_curl():
    R = np.linspace(1.0, 2.0, 41)
    z = np.linspace(-1.0, 1.0, 51)
    RR, ZZ = np.meshgrid(R, z, indexing="ij")
    A = np.array(
        [
            RR * ZZ,
            RR * ZZ,
            RR * ZZ**2,
        ]
    )

    d_dr = lambda values: np.gradient(values, R, axis=0, edge_order=2)
    d_dz = lambda values: np.gradient(values, z, axis=1, edge_order=2)

    curl_A = np.array(
        [
            -RR,
            RR - ZZ**2,
            2.0 * ZZ,
        ]
    )
    # Cheng and Chance define NOVA's negative local magnetic shear as
    # S = A . curl(A), with A = B x grad(Psi) / |grad(Psi)|**2.
    expected = np.sum(A * curl_A, axis=0)

    shear = _axisymmetric_cylindrical_local_shear(A, R, d_dr, d_dz)

    np.testing.assert_allclose(shear, expected, rtol=1.0e-12, atol=1.0e-12)
