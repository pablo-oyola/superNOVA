"""
Tokamaker auxiliary function for refining equilibria.

@TODO: add a description.
"""

from ._tokamaker_loader import *
import numpy as np
import matplotlib.pyplot as plt
import xarray as xr
from pathlib import Path
from typing import Union
from scipy.interpolate import InterpolatedUnivariateSpline, LinearNDInterpolator

# This will take care of the unies.
import unyt
from unyt.dimensions import length as u_length, \
                            time as u_time, \
                            magnetic_field_mks as u_magfield, \
                            pressure as u_prs, \
                            magnetic_flux_mks as u_flux, \
                            angle as u_angle, \
                            current_mks as u_current
from unyt import accepts

from ..equilibrium import superEquilibrium


class TokamakerEquilibrium:
    """
    This class is a wrapper to re-solve an equilibrium into a given
    resolution using Tokamaker
    """
    @accepts(Rlcfs=u_length, zlcfs=u_length, psi_1d=u_flux/u_angle, gfun=u_magfield*u_length, 
             pres=u_prs, psi_r=u_length, psi_z=u_length, psi=u_flux/u_angle,
             Ip=u_current)
    def __init__(self, Rlcfs: unyt.unyt_array, 
                 zlcfs: unyt.unyt_array, 
                 psi_1d: unyt.unyt_array,
                 gfun: unyt.unyt_array, 
                 pres: unyt.unyt_array,
                 Ip: unyt.unyt_array = None,
                 psi_r: unyt.unyt_array = None,
                 psi_z: unyt.unyt_array = None,
                 psi: unyt.unyt_array = None,
                 qfun: float = None):
        """
        Solves the GS equilibrium from a given input using the fixed-boundary 
        method.

        @TODO: improve to include the free-boundary and the Green function calculation.

        Parameters
        -----
        Rlcfs : float
            The radius of the last closed flux surface.
        zlcfs : float
            The height of the last closed flux surface.
        gfun : float
            The Green function.
        pres : float
            The pressure.
        psi_r: unyt.unyt_array, optional
            Radial position where the flux is evaluated. If provided,
            will be used to quick-start the flux solution.
        psi_z: unyt.unyt_array, optional
            Vertical position where the flux is evaluated.If provided,
            will be used to quick-start the flux solution.
        psi: unyt.unyt_array, optional
            Magnetic flux evaluated on the points (psi_r, psi_z). If provided,
            will be used to quick-start the flux solution.
        qfun: float
            Q-profile used as comparative for the reconstruction verification.
        """

        # Input verification.
        if Rlcfs.size != zlcfs.size:
            raise ValueError("The sizes of Rlcfs and zlcfs do not match.")

        if psi_1d.size != gfun.size or psi_1d.size != pres.size:
            raise ValueError("The sizes of psi_1d, gfun and pres do not match.")

        if (psi_r is not None and psi_z is not None and psi is not None):
            if (psi_r.size != psi_z.size or psi_r.size != psi.size):
                raise ValueError("The sizes of psi_r, psi_z and psi do not match.")

            psi_pts = ('point', psi.to('Wb/rad').v.ravel())
            self.Rpsi_warm = xr.DataArray(psi_r.to('m').v.ravel(), dims=['point'],
                                          coords={'psi': psi_pts},
                                          attrs={'units': 'm', 
                                                 'long_name': 'R position of the flux'})
            self.zpsi_warm = xr.DataArray(psi_z.to('m').v.ravel(), dims=['point'],
                                          coords={'psi': psi_pts},
                                          attrs={'units': 'm',
                                                 'long_name': 'Z position of the flux'})

        # Storing the data into the class.
        self.Rlcfs = Rlcfs
        self.Zlcfs = zlcfs
        self.Ip = Ip
        self.qfun = qfun
        self.psi_edge = float(psi_1d[-1].to('Wb/rad').v)
        self.psi = xr.DataArray((psi_1d / psi_1d[-1]).v, dims=['psi'],
                                attrs={'units': '', 'long_name': 'normalised poloidal flux'})
        self.gfun = xr.DataArray(gfun.to('T*m').v, coords=[psi_1d.to('Wb/rad').v], dims=['psi'],
                                 attrs={'units': 'T*m', 'long_name': 'g = R*Bphi'})
        self.pres = xr.DataArray(pres.to('Pa').v, coords=[psi_1d.to('Wb/rad').v], dims=['psi'],
                                 attrs={'units': 'Pa', 'long_name': 'Pressure'})


        # We need to build the inputs.
        self.gsmesh = gs_Domain()
        self.mygs   = TokaMaker(oft_env)

    @accepts(dx=u_length)
    def solve(self, dx: unyt.unyt_quantity, order: int=3, npsi_intrp: int=100,
              n_max_iter: int=40, tol: float=1e-6):
        """
        Using the Tokamaker to refine the equilibrium into a given resolution.
        """

        # Checking the dx input.
        if dx.v <= 0.0:
            raise ValueError(f"dx must be positive, got {dx}")

        # Let's create the refinement mesh.
        self.gsmesh.define_region('plasma', dx.to('m').value, 'plasma')
        lcfs = np.array([self.Rlcfs.to('m').value, self.Zlcfs.to('m').value]).T
        self.gsmesh.add_polygon(lcfs, 'plasma')
        mesh_pts, mesh_lc, mesh_reg = self.gsmesh.build_mesh()

        # We add the mesh to the Tokamaker.
        self.mygs.setup_mesh(mesh_pts, mesh_lc)
        self.mygs.settings.free_boundary = False
        self.mygs.setup(order=order, F0=self.gfun[-1].values)
        self.mygs.settings.pm = False
        self.mygs.settings.maxits = n_max_iter
        self.mygs.settings.mode = 1
        self.mygs.settings.nl_tol = tol
        self.mygs.update_settings()

        if self.Ip is not None:
            self.mygs.set_targets(Ip=self.Ip.to('A').v, pax=(self.pres[0]-self.pres[-1]).values)
        else:
            self.mygs.set_targets(pax=(self.pres[0]-self.pres[-1]).values)

        _ = self.mygs.init_psi()
        if not (hasattr(self, 'Rpsi_warm') and hasattr(self, 'zpsi_warm')):
            # Cold start: converge once on TokaMaker's default profiles (set by setup()).
            self.mygs.solve()

        # We will use the profile shapes to kick-start the solution.
        # 1. We interpolate the pressure profile and the g-function into a common grid.
        psi_common = np.linspace(0, 1, npsi_intrp)
        intrp_pres = InterpolatedUnivariateSpline(self.psi.values, self.pres.values)(psi_common)
        intrp_gfun = InterpolatedUnivariateSpline(self.psi.values, self.gfun.values)(psi_common)

        ggprime = np.gradient(intrp_gfun, psi_common) * intrp_gfun # gg'
        p_prime = np.gradient(intrp_pres, psi_common) # p'

        ffp_prof = {'type': 'linterp', 'x': psi_common, 'y': ggprime}
        ffp_prof['y'] /= ffp_prof['y'][0] # Normalize profile (not required but convienient)
        ffp_prof['y'][-1] = 0.0 # Set edge to zero

        # Create new P' profile
        pp_prof = {'type': 'linterp',  'x': psi_common, 'y': p_prime}
        pp_prof['y'] /= pp_prof['y'][0] # Normalize profile (not required but convienient)
        pp_prof['y'][-1] = 0.0 # Set edge to zero

        # Initiating with the profiles
        self.mygs.set_profiles(ffp_prof=ffp_prof, pp_prof=pp_prof)

        # Let's check if we have a warm start for the flux.
        if hasattr(self, 'Rpsi_warm') and hasattr(self, 'zpsi_warm'):
            pts = np.c_[self.Rpsi_warm.values, 
                        self.zpsi_warm.values]
            vals = self.psi_edge - self.Rpsi_warm.psi.values
            psi_guess = LinearNDInterpolator(pts, vals, 
                                             fill_value=0.0)(self.mygs.r[:, :2])
            self.mygs.set_psi(psi_guess)

        self.mygs.settings.pm = False # Do not print the iteration count.
        self.mygs.settings.free_boundary = False # We are doing a fixed-boundary solution.
        self.mygs.settings.maxits = n_max_iter
        self.mygs.settings.mode = 1 # We are providing gg'.
        self.mygs.settings.nl_tol = tol # Nonlinear tolerance for the solution.
        self.mygs.update_settings()
        sol = self.mygs.solve()

        # We solve once again for good luck.
        self.mygs.set_profiles(ffp_prof=ffp_prof, pp_prof=pp_prof)
        self.mygs.settings.pm = False # Do not print the iteration count.
        self.mygs.settings.free_boundary = False # We are doing a fixed-boundary solution.
        self.mygs.settings.maxits = n_max_iter
        self.mygs.settings.mode = 1 # We are providing gg'.
        self.mygs.settings.nl_tol = tol # Nonlinear tolerance for the solution.
        self.mygs.update_settings()
        sol = self.mygs.solve()
        return sol

    def plot_solution(self):
        """
        Plots the solution of the Tokamaker equilibrium.
        """
        fig = plt.figure()
        gs = fig.add_gridspec(nrows=3, ncols=3)

        ax_mesh = fig.add_subplot(gs[:, 0])
        ax_psi  = fig.add_subplot(gs[:, 1])
        ax_q    = fig.add_subplot(gs[0, 2])
        ax_pres = fig.add_subplot(gs[1, 2])
        ax_gfun = fig.add_subplot(gs[2, 2])

        # Plotting the mesh and the solution.
        self.gsmesh.plot_mesh(fig, ax_mesh)
        self.mygs.plot_psi(fig, ax_psi, plasma_levels=np.linspace(0, 1, 11))
        ax_psi.plot(self.Rlcfs.to('m').v, self.Zlcfs.to('m').v, '-', color='black', ls='--', lw=2)

        # Plotting the resulting profiles. Tokamaker usually takes F as the g function.
        psi, f, _, p, _ = self.mygs.get_profiles(psi = np.linspace(0, 1, 100))
        psi_q,qvals, _,_,_,_ = self.mygs.get_q(psi = np.linspace(0.02, 0.999, 100))

        ax_q.plot(psi_q, qvals, color='blue', ls='-', label='Tokamaker')
        if self.qfun is not None:
            ax_q.plot(self.psi.values, self.qfun, color='red', ls='--', label='Input')

        ax_pres.plot(psi, p + self.pres[-1].values, color='blue', ls='-', label='Tokamaker')
        ax_pres.plot(self.psi, self.pres.values, color='red', ls='--', label='Input')

        ax_gfun.plot(psi, f, color='blue', ls='-', label='Tokamaker')
        ax_gfun.plot(self.psi, self.gfun.values, color='red', ls='--', label='Input')

        for iax in (ax_q, ax_pres, ax_gfun):
            iax.set_xlabel(r'$\Psi_\mathrm{pol}$')
            iax.set_xlim([0, 1])
            iax.grid('both')

        ax_q.set_ylabel('q')
        ax_pres.set_ylabel('Pressure (Pa)')
        ax_gfun.set_ylabel(r'$g=R*B_\mathrm{tor}$ (T*m)')

        return fig, (ax_mesh, ax_psi, ax_q, ax_pres, ax_gfun)