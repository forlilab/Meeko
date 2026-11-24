"""The PDB and mmCIF parsers and atomic data structures of ProDy, trimmed down
to what meeko uses.

This is a copy of parts of `ProDy <http://www.bahargroup.org/prody>`_ v2.6.1
(MIT License, Copyright (C) 2010-2014 University of Pittsburgh); see
``LICENSE`` and ``README.md`` in this directory."""

__prody_version__ = '2.6.1'  # the ProDy release this code is derived from

__all__ = []

from .utilities import LOGGER

from . import atomic
from .atomic import *
__all__.extend(atomic.__all__)

from . import proteins
from .proteins import *
__all__.extend(proteins.__all__)
