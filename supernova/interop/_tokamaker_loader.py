"""
Tokamaker auxiliary functions to load the module.

@TODO
"""

try:
    from OpenFUSIONToolkit import OFT_env
    from OpenFUSIONToolkit.TokaMaker import TokaMaker
    from OpenFUSIONToolkit.TokaMaker.meshing import gs_Domain
    from OpenFUSIONToolkit.TokaMaker.util import create_isoflux, read_eqdsk
    from OpenFUSIONToolkit.util import mu0
    from OpenFUSIONToolkit.TokaMaker._core import TokaMaker_equilibrium
except ImportError as error:
    raise ImportError("TokaMaker support needs OpenFUSIONToolkit: "
                      "pip install 'supernova [tokamaker]'") from error

import os

if 'OFT_NTHREADS' in os.environ:
    nthreads = int(os.environ['OFT_NTHREADS'])
else:
    nthreads = 2

oft_env = OFT_env(nthreads=nthreads)