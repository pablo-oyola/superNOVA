
import numpy as np
import matplotlib.pyplot as plt
import xarray as xr
import unyt
from pathlib import Path
from typing import Union
from scipy.interpolate import InterpolatedUnivariateSpline, LinearNDInterpolator

from numba import njit, prange

from .tokamaker import TokamakerEquilibrium

from typing import Union, List

from pycocos import Equilibrium
from ..equilibrium import superEquilibrium
from ..radial import Profile

EquilibriumType = Union[List[Equilibrium], List[superEquilibrium]]

@njit(cache=True, nogil=True, parallel=True)
def _reconstruct_surface(Rcos: float, Rsin: float, 
                         zsin: float, zcos: float, 
                         mpol: int,
                         Rflux: float, zflux: float, ntheta: int):
    """
    Accelerator for the rebuilding the surfaces.
    """
    nt   = Rcos.shape[0]
    nrad = Rcos.shape[1]
    nmpol = Rcos.shape[2]

    assert np.all(Rcos.shape == Rsin.shape), "Rcos and Rsin shape must match."
    assert np.all(Rcos.shape == zsin.shape), "Rcos and zsin shape must match."
    assert np.all(Rcos.shape == zcos.shape), "Rcos and zcos shape must match."
    assert np.all(Rflux.shape == zflux.shape), "Rflux and zflux shape must match."
    assert np.all(Rflux.shape == (nt, nrad, ntheta)), "Rflux and zflux shape must match the expected dimensions."

    theta = np.linspace(0, 2*np.pi, ntheta)

    for it in prange(nt):
        for ir in prange(nrad):
            for im in range(nmpol):
                m = mpol[im]
                Rflux[it, ir, :] += Rcos[it, ir, im] * np.cos(m * theta) + \
                                    Rsin[it, ir, im] * np.sin(m * theta)
                zflux[it, ir, :] += zcos[it, ir, im] * np.cos(m * theta) + \
                                    zsin[it, ir, im] * np.sin(m * theta)


class TranspWrapper:
    """
    From a given input equilibrium, this will apply a simple refinement.
    """
    def __init__(self, transpid: Union[Path, str]):
        self.path = Path(transpid)

        if not self.path.exists():
            raise FileNotFoundError(f"File {self.path} does not exist.")

        # Opening the TRANSP file and reading the data.
        try:
            self.data = xr.open_datatree(self.path)
        except Exception as e:
            raise RuntimeError(f"Failed to open TRANSP file {self.path}: {e}") from e

        # We read now the number of radial points from the RMC00 array.
        self.nrad = len(self.data['RMC00'].isel(TIME3=0).values)

        if self.nrad <= 0:
            raise RuntimeError(f"The current TRANSP file has an invalid number of radial zones: {self.nrad}")

        # We load also the wall position.
        self.Rwall = self.data.RLIM.isel(TIME3=0).values * unyt.cm
        self.zwall = self.data.YLIM.isel(TIME3=0).values * unyt.cm

    def refine(self, 
               times: list[float],
               dx: unyt.unyt_quantity = 1.0 * unyt.cm, 
               n_max_iter: int = 40, 
               tol: float = 1e-6, 
               warm_start: bool = True,
               build_supernova_equilibrium: bool = True,
               m_max: int = 128,
               rhodomain_boozer: tuple[float, float] = None,
               res_boozer: tuple[int, int] = None) -> EquilibriumType:
        """
        Will run the refinement of the equilibrium for all the times specified.

        Parameters
        ----------
        dx : unyt.unyt_quantity
            The radial resolution to use for the refinement.
        times : list[float], optional
            Time points to refine. 
        n_max_iter : int
            The maximum number of iterations to run for the refinement.
        tol : float
            The tolerance for the refinement convergence.
        warm_start : bool
            Using the TRANSP equilibrium surfaces as the initial guess. If false,
            a simple current profile is used.
        build_supernova_equilibrium : bool
            Whether to build the superNOVA superEquilibrium object.
        m_max : int
            The maximum number of poloidal modes to use for the superEquilibrium.
        rhodomain_boozer : (float, float), optional
            rho_pol range of the Boozer domain, passed to superEquilibrium.
            Default (0.005, 0.995), superEquilibrium's own.
        res_boozer : (int, int), optional
            Radial and poloidal points of the Boozer grid, passed to
            superEquilibrium. Default: superEquilibrium's own.
        """
        # Checking the inputs.
        if dx.v <= 0.0:
            raise ValueError(f"dx must be positive, got {dx}")

        # We need to check that the time inputs are within the range of the TRANSP data.
        times_transp = self.data.TIME3.values
        time_min = float(times_transp.min())
        time_max = float(times_transp.max())

        for t in times:
            if t < time_min or t > time_max:
                raise ValueError(f"Time {t} is out of bounds for the TRANSP data. Valid range is [{time_min}, {time_max}]")

        # We will now get the nearest time for all the reconstructions and drop duplicates.
        unique_times = np.unique([float(self.data.TIME3.sel(TIME3=t, method='nearest').values) for t in times])
        ntimes = len(unique_times)

        if n_max_iter <= 0:
            raise ValueError(f"n_max_iter must be positive, got {n_max_iter}")

        if tol <= 0.0:
            raise ValueError(f"tol must be positive, got {tol}")

        if build_supernova_equilibrium and m_max <= 0:
            raise ValueError(f"m_max must be positive when building superEquilibrium, got {m_max}")

        # Let's load the profiles and the equilibrium for each time specified.
        # Scalars (RAXIS, YAXIS, PCUR, BZXR) live on TIME, profiles on TIME3.
        zaxis = self.data.YAXIS.sel(TIME=unique_times, method='nearest').values * unyt.cm
        Raxis = self.data.RAXIS.sel(TIME=unique_times, method='nearest').values * unyt.cm
        Ip = self.data.PCUR.sel(TIME=unique_times, method='nearest').values * unyt.A
        qprofs    = self.data.Q.sel(TIME3=unique_times, method='nearest').values
        densities = self.data.NE.sel(TIME3=unique_times, method='nearest').values * unyt.cm**-3
        plflx = self.data.PLFLX.sel(TIME3=unique_times, method='nearest').values * unyt.Wb / unyt.rad
        psi_edge = plflx[:, -1]

        # Pressure is evaluated on the edge of the cells instead.
        pressures = self.data.PMHD_IN.sel(TIME3=unique_times, method='nearest').values * unyt.Pa
        xpres     = self.data.X.sel(TIME3=unique_times, method='nearest').values
        xb = self.data.XB.sel(TIME3=unique_times, method='nearest').values

        # Reading the gfun
        Baxis_R = self.data.BZXR.sel(TIME=unique_times, method='nearest').values * unyt.T * unyt.cm
        gfun = self.data.GFUNC.sel(TIME3=unique_times, method='nearest').values * Baxis_R[:, None]

        pres = np.zeros((ntimes, xb.shape[1]))
        for i in range(ntimes):
            intrp = InterpolatedUnivariateSpline(xpres[i], pressures[i].to('Pa').v)
            pres[i] = intrp(xb[i])
        pres = pres * unyt.Pa

        # The density is also on the cell centres (X): moved to XB as well,
        # where PLFLX, and so rhopol below, are defined.
        dens = np.zeros((ntimes, xb.shape[1]))
        for i in range(ntimes):
            intrp = InterpolatedUnivariateSpline(xpres[i], densities[i].to('m**-3').v)
            dens[i] = intrp(xb[i])
        densities = dens * unyt.m**-3

        # Let's read the flux surfaces from TRANSP (moments in cm).
        rcos = {m: self.data[f'RMC{m:02d}'].sel(TIME3=unique_times, method='nearest') for m in range(99)
                if f'RMC{m:02d}' in self.data}
        rsin = {m: self.data[f'RMS{m:02d}'].sel(TIME3=unique_times, method='nearest') for m in range(99)
                if f'RMS{m:02d}' in self.data}
        zcos = {m: self.data[f'YMC{m:02d}'].sel(TIME3=unique_times, method='nearest') for m in range(99)
                if f'YMC{m:02d}' in self.data}
        zsin = {m: self.data[f'YMS{m:02d}'].sel(TIME3=unique_times, method='nearest') for m in range(99)
                if f'YMS{m:02d}' in self.data}

        # Adding the 0-component:
        rsin[0] = xr.zeros_like(rcos[0])
        zsin[0] = xr.zeros_like(rcos[0])

        # We now need to sort them.
        mpol_list1 = np.sort(np.array(list(rcos.keys())))
        mpol_list2 = np.sort(np.array(list(rsin.keys())))
        mpol_list3 = np.sort(np.array(list(zcos.keys())))
        mpol_list4 = np.sort(np.array(list(zsin.keys())))

        # We take the maximal (union) of all the poloidal mode numbers available
        # from TRANSP and we pad them.
        mpol_list = np.unique(np.concatenate((mpol_list1, mpol_list2,
                                              mpol_list3, mpol_list4)))
        rcos_array = np.empty((ntimes, self.nrad, len(mpol_list)), dtype=np.float64)
        rsin_array = np.empty((ntimes, self.nrad, len(mpol_list)), dtype=np.float64)
        zcos_array = np.empty((ntimes, self.nrad, len(mpol_list)), dtype=np.float64)
        zsin_array = np.empty((ntimes, self.nrad, len(mpol_list)), dtype=np.float64)

        for ii, m in enumerate(mpol_list):
            if m in rcos:
                rcos_array[..., ii] = rcos[m].values
            else:
                rcos_array[..., ii] = 0.0

            if m in rsin:
                rsin_array[..., ii] = rsin[m].values
            else:
                rsin_array[..., ii] = 0.0

            if m in zcos:
                zcos_array[..., ii] = zcos[m].values
            else:
                zcos_array[..., ii] = 0.0

            if m in zsin:
                zsin_array[..., ii] = zsin[m].values
            else:
                zsin_array[..., ii] = 0.0

        ntheta = 1024
        # The kernel accumulates into these, so they must start at zero.
        Rflux = np.zeros((ntimes, self.nrad, ntheta), dtype=np.float64)
        zflux = np.zeros((ntimes, self.nrad, ntheta), dtype=np.float64)

        # Reconstructing the flux surfaces.
        _reconstruct_surface(rcos_array, rsin_array, 
                             zsin_array, zcos_array, 
                             mpol_list,
                             Rflux, zflux, ntheta)

        # And we decorate them with an xarray.
        Rflux = xr.DataArray(Rflux, 
                             dims=('time', 'radial', 'theta'),
                             coords = {
                                 'time': unique_times,
                                 'theta': np.linspace(0, 2*np.pi, ntheta)
                             })
        zflux = xr.DataArray(zflux, 
                             dims=('time', 'radial', 'theta'),
                             coords = {
                                 'time': unique_times,
                                 'theta': np.linspace(0, 2*np.pi, ntheta)
                             })
        xb = xr.DataArray(xb,
                          dims=('time', 'radial'),
                          coords = {
                              'time': unique_times,
                          })

        # Re-solving every time slice with TokaMaker.
        self.equilibria = list()
        for i, t in enumerate(unique_times):
            warm = {}
            if warm_start:
                warm = dict(psi_r=Rflux[i].values * unyt.cm,
                            psi_z=zflux[i].values * unyt.cm,
                            psi=plflx[i][:, None] * np.ones((1, ntheta)))

            tokmak = TokamakerEquilibrium(Rlcfs=Rflux[i, -1].values * unyt.cm,
                                       zlcfs=zflux[i, -1].values * unyt.cm,
                                       psi_1d=plflx[i],
                                       gfun=gfun[i],
                                       pres=pres[i],
                                       Ip=Ip[i],
                                       qfun=qprofs[i],
                                       **warm)
            equ = tokmak.solve(dx=dx, n_max_iter=n_max_iter, tol=tol,
                             return_as_equilibrium=build_supernova_equilibrium)

            if build_supernova_equilibrium:
                # We have now that equ is actually an "Equilibrium" object,
                # that we can now use to build the superEquilibrium object.
                idens = densities[i].to('m**-3').v
                ipres = pres[i].to('Pa').v

                # We build the radial profiles on rhopol.
                psipol = plflx[i] / psi_edge[i]
                rhopol = np.sqrt(psipol)

                # superEquilibrium reads a profile's x as its active flux
                # coordinate, which spans the Boozer domain [a, b] in rhopol:
                # psi_N = a**2 + x * (b**2 - a**2). So the profiles are sampled
                # at the rhopol each x stands for.
                a, b = rhodomain_boozer if rhodomain_boozer is not None else (0.005, 0.995)
                x_active = np.linspace(0.0, 1.0, 1024)
                rho_active = np.sqrt(a**2 + x_active * (b**2 - a**2))
                idens = InterpolatedUnivariateSpline(rhopol, idens)(rho_active)
                ipres = InterpolatedUnivariateSpline(rhopol, ipres)(rho_active)

                # WE now fill the Profile objects.
                idens = Profile(x=x_active, F_nm=idens[:, None, None],
                                attrs={'units': 'm**-3',
                                       'quantity': 'density',
                                       'source': f'TRANSP file {self.path}'})
                ipres = Profile(x=x_active, F_nm=ipres[:, None, None],
                                attrs={'units': 'Pa',
                                       'quantity': 'pressure',
                                       'source': f'TRANSP file {self.path}'})
                iequ = superEquilibrium(equ=equ, density=idens, pressure=ipres,
                                        m_max=m_max,
                                        rhodomain_boozer=rhodomain_boozer,
                                        res_boozer=res_boozer)

                equ = iequ  # We replace the equ with the superEquilibrium object.
                
            self.equilibria.append(equ)

        return self.equilibria