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
except ImportError:
    raise ImportError("OpenFUSIONToolkit not found -- Please install it")

import os

if hasattr(os.environ, 'OFT_NTHREADS'):
    nthreads = int(os.environ['OFT_NTHREADS'])
else:
    nthreads = 2
oft_env = OFT_env(nthreads=nthreads)