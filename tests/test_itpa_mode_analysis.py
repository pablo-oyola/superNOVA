import numpy as np
import xarray as xr

from no_sync.itpa_mode_analysis import (
    radial_shape_metrics,
    select_itpa_fundamental,
)
from no_sync.itpa_solver5_sensitivity import (
    _scale_solver_profiles,
    _scaled_shear_components,
    _select_tracked_candidate,
)


def test_radial_shape_metrics_identifies_one_gaussian_and_ratio():
    rho = np.linspace(0.0, 1.0, 2001)
    sigma = 0.04
    gaussian = np.exp(-0.5 * ((rho - 0.5) / sigma) ** 2)
    pair = np.column_stack((1.2 * gaussian, gaussian)).astype(complex)

    metrics = radial_shape_metrics(rho, pair)

    assert metrics["prominent_peak_count"] == 1
    np.testing.assert_allclose(metrics["peak_rhotor"], 0.5, atol=5.0e-4)
    np.testing.assert_allclose(
        metrics["amplitude_ratio_m10_m11"], 1.2, rtol=1.0e-12
    )
    np.testing.assert_allclose(
        metrics["rms_width_rhotor"], sigma / np.sqrt(2.0), rtol=2.0e-3
    )
    np.testing.assert_allclose(
        metrics["fwhm_rhotor"],
        2.0 * np.sqrt(2.0 * np.log(2.0)) * sigma,
        rtol=2.0e-2,
    )
    np.testing.assert_allclose(
        metrics["fwhm_m10_rhotor"],
        metrics["fwhm_rhotor"],
        rtol=1.0e-12,
    )
    np.testing.assert_allclose(
        metrics["fwhm_m11_rhotor"],
        metrics["fwhm_rhotor"],
        rtol=1.0e-12,
    )


def test_radial_shape_metrics_rejects_two_lobe_overtone():
    rho = np.linspace(0.0, 1.0, 2001)
    left = np.exp(-0.5 * ((rho - 0.43) / 0.025) ** 2)
    right = np.exp(-0.5 * ((rho - 0.57) / 0.025) ** 2)
    pair = np.column_stack((left + right, 0.9 * (left + right))).astype(complex)

    metrics = radial_shape_metrics(rho, pair)

    assert metrics["prominent_peak_count"] == 2
    assert metrics["secondary_peak_prominence"] > 0.5


def test_fundamental_selector_enforces_morphology_phase_and_crossing():
    diagnostics = xr.Dataset(
        {
            "frequency_khz": ("eigenpair", [70.0, 70.2, 70.1, 70.15]),
            "residual_norm": (
                "eigenpair",
                [1.0e-12, 1.0e-12, 1.0e-12, 1.0e-12],
            ),
            "imaginary_frequency_fraction": (
                "eigenpair",
                [1.0e-8, 1.0e-8, 1.0e-8, 1.0e-8],
            ),
            "prominent_peak_count": ("eigenpair", [2, 1, 1, 1]),
            "pair_fraction": ("eigenpair", [0.99, 0.99, 0.99, 0.99]),
            "resonance_distance_rhotor": (
                "eigenpair",
                [0.01, 0.01, 0.02, 0.001],
            ),
            "phase_coherence_m10_m11": (
                "eigenpair",
                [0.95, 0.95, 0.90, 0.99],
            ),
            "phase_m10_minus_m11_rad": (
                "eigenpair",
                [0.0, np.pi, 0.02, 0.0],
            ),
            "continuum_overlap_fraction": (
                "eigenpair",
                [0.0, 0.0, 0.0, 0.5],
            ),
        },
        coords={"eigenpair": [0, 1, 2, 3]},
    )

    selected = select_itpa_fundamental(
        diagnostics,
        frequency_window_khz=(60.0, 76.0),
    )

    assert selected == 2


def test_shear_component_scaling_separates_m0_and_nonzero_m_content():
    theta = np.linspace(0.0, 2.0 * np.pi, 65)
    shear = xr.DataArray(
        2.0 + 0.25 * np.cos(theta)[None, :],
        dims=("psi", "theta"),
        coords={"psi": [0.5], "theta": theta},
        attrs={"units": "1/m**3"},
    )

    mean_scaled = _scaled_shear_components(shear, mean_scale=1.5)
    angular_scaled = _scaled_shear_components(shear, nonzero_m_scale=2.0)

    periodic_mean = lambda data: data.integrate("theta") / (2.0 * np.pi)

    np.testing.assert_allclose(periodic_mean(mean_scaled), 3.0)
    np.testing.assert_allclose(
        mean_scaled - periodic_mean(mean_scaled),
        shear - periodic_mean(shear),
    )
    np.testing.assert_allclose(periodic_mean(angular_scaled), 2.0)
    np.testing.assert_allclose(
        angular_scaled - periodic_mean(angular_scaled),
        2.0 * (shear - periodic_mean(shear)),
        atol=1.0e-14,
    )
    assert angular_scaled.attrs == shear.attrs


def test_local_operator_profile_scaling_is_explicit_and_preserves_metadata():
    class ProfileHolder:
        pass

    class SolverHolder:
        pass

    solver = SolverHolder()
    solver.F12_1 = ProfileHolder()
    solver.F12_2 = ProfileHolder()
    solver.F12_1.data = xr.DataArray(
        np.array([1.0 + 2.0j]),
        dims="x",
        attrs={"units": "1", "description": "shear piece"},
    )
    solver.F12_2.data = xr.DataArray(
        np.array([-3.0j]),
        dims="x",
        attrs={"units": "1", "description": "current piece"},
    )

    _scale_solver_profiles(solver, ("F12_1", "F12_2"), 0.5)

    np.testing.assert_allclose(solver.F12_1.data, [0.5 + 1.0j])
    np.testing.assert_allclose(solver.F12_2.data, [-1.5j])
    assert solver.F12_1.data.attrs["description"] == "shear piece"
    assert solver.F12_2.data.attrs["description"] == "current piece"


def test_continuation_ignores_ordinal_and_rejects_higher_overlap_overtone():
    diagnostics = xr.Dataset(
        {
            "frequency_khz": ("eigenpair", [70.0, 70.1, 70.2]),
            "residual_norm": ("eigenpair", [1e-12, 1e-12, 1e-12]),
            "imaginary_frequency_fraction": ("eigenpair", [0.0, 0.0, 0.0]),
            "prominent_peak_count": ("eigenpair", [2, 1, 1]),
            "pair_fraction": ("eigenpair", [0.99, 0.99, 0.99]),
            "resonance_distance_rhotor": ("eigenpair", [0.0, 0.02, 0.01]),
            "phase_coherence_m10_m11": ("eigenpair", [0.99, 0.99, 0.99]),
            "phase_m10_minus_m11_rad": ("eigenpair", [0.0, 0.0, 0.0]),
            "continuum_overlap_fraction": ("eigenpair", [0.0, 0.0, 0.5]),
        },
        coords={"eigenpair": [17, 4, 29]},
    )

    selected, valid, count = _select_tracked_candidate(
        diagnostics,
        overlaps=np.array([0.999, 0.91, 0.98]),
        frequency_window_khz=(60.0, 76.0),
    )

    assert selected == 1
    assert int(diagnostics.eigenpair[selected]) == 4
    assert valid
    assert count == 1
