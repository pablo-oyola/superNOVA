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
from scipy.spatial import cKDTree
from matplotlib.path import Path as MPath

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

from pycocos import Equilibrium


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
    def solve(self, dx: unyt.unyt_quantity, 
              order: int=3, npsi_intrp: int=100,
              n_max_iter: int=40, tol: float=1e-6,
              return_as_equilibrium: bool=True) -> Union[TokaMaker_equilibrium, Equilibrium]:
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

        # After solving we return the Equilibrium object.
        if return_as_equilibrium:
            return self.get_Equilibrium()
        else:
            return sol

    def get_Equilibrium(self, nr: int=256, nz: int=257, pad: float=0.05,
                        npsi: int=101) -> Equilibrium:
        """
        Build the Equilibrium object so things like the coordinates
        and the superNOVA code workflow fit right in.

        The R-z grid covers the LCFS plus `pad` metres on every side. TokaMaker's
        mesh ends at the LCFS and its field evaluators return stale values
        outside it, so there psi and B are continued by a first-order Taylor
        step from the nearest point of the mesh boundary.

        The 1-D profiles F, p and q are passed on `npsi` points uniform in
        normalized poloidal flux, from the axis to the LCFS.
        """

        # Let's check if there is already a solution.
        if self.mygs.o_point[0] <= 0.0:
            raise ValueError("The Tokamaker solution has not been solved yet. Please call the `solve` method first.")
        # Getting the internal interpolators for the flux and magnetic field.
        psi_intrp = self.mygs.get_field_eval('psi')
        dpsi_intrp = self.mygs.get_field_eval('dPSI')
        B_intrp = self.mygs.get_field_eval('B')

        # Grid padded beyond the LCFS, so the boundary is strictly inside it.
        Rl = self.Rlcfs.to('m').v
        Zl = self.Zlcfs.to('m').v
        R = np.linspace(Rl.min() - pad, Rl.max() + pad, nr)
        Z = np.linspace(Zl.min() - pad, Zl.max() + pad, nz)
        RR, ZZ = np.meshgrid(R, Z, indexing='ij')
        pts = np.c_[RR.ravel(), ZZ.ravel()]

        # TokaMaker's own mesh boundary, resampled every 1 mm.
        wall = self.mygs.lim_contour
        s_wall = np.r_[0.0, np.cumsum(np.hypot(*np.diff(wall, axis=0).T))]
        s = np.linspace(0.0, s_wall[-1], int(s_wall[-1] / 1e-3))
        bnd = np.c_[np.interp(s, s_wall, wall[:, 0]), np.interp(s, s_wall, wall[:, 1])]

        inside = MPath(wall).contains_points(pts)
        psi_tm = np.empty(len(pts))
        B = np.empty((len(pts), 3)) # [BR, Bphi, Bz]
        for k in np.flatnonzero(inside):
            psi_tm[k] = psi_intrp.eval(pts[k])[0]
            B[k] = B_intrp.eval(pts[k])

        # Outside the mesh, eval() returns stale values: continue psi linearly
        # from the nearest boundary point, nudged 1 micron towards the axis.
        out = np.flatnonzero(~inside)
        _, nb = cKDTree(bnd).query(pts[out])
        xb = bnd[nb]
        to_ax = np.asarray(self.mygs.o_point) - xb
        xb = xb + 1e-6 * to_ax / np.linalg.norm(to_ax, axis=1)[:, None]
        for n, k in enumerate(out):
            g = dpsi_intrp.eval(xb[n])
            r, z = pts[k]
            psi_tm[k] = psi_intrp.eval(xb[n])[0] + g[0] * (r - xb[n, 0]) + g[1] * (z - xb[n, 1])
            B[k] = [-g[1] / r, B_intrp.eval(xb[n])[1] * xb[n, 0] / r, g[0] / r]

        # We need to transform the psi into the COCOS 1 convention
        # to ensure the internals of Equilibrium work consistently:
        # psi_edge on the LCFS, increasing outwards.
        psi = self.psi_edge - psi_tm.reshape(RR.shape)
        B = B.reshape(RR.shape + (3,))

        # Getting the magnetic axis (copied: o_point is a view on Fortran memory).
        Raxis, zaxis = (float(v) for v in self.mygs.o_point)

        # We evaluate the flux at the axis to ensure consistency.
        psi_ax = self.psi_edge - float(psi_intrp.eval((Raxis, zaxis))[0])

        # 1-D profiles on a uniform normalized-flux grid, axis to LCFS.
        # TokaMaker's pressure is zero on the LCFS, so the input edge
        # pressure is added back; q cannot be traced on the LCFS itself,
        # so its last point is taken just inside it.
        psi_n = np.linspace(0.0, 1.0, npsi)
        _, fpol, _, pres_tm, _ = self.mygs.get_profiles(psi=psi_n)
        _, qprof, *_ = self.mygs.get_q(psi=np.minimum(psi_n, 1.0 - 1.0e-4))
        profiles = {'fpol': fpol,
                    'pres': pres_tm + float(self.pres[-1]),
                    'q': qprof}

        out = Equilibrium(rgrid=R, zgrid=Z,
                           br=B[:, :, 0], bphi=B[:, :, 1], bz=B[:, :, 2],
                           psi=psi,
                           psi_edge=self.psi_edge,
                           psi_ax=psi_ax,
                           flux_normalization='Wb/rad',
                           phiclockwise=False,
                           Raxis=Raxis, zaxis=zaxis,
                           R_boundary=Rl,
                           z_boundary=Zl,
                           profiles=profiles)

        return out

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