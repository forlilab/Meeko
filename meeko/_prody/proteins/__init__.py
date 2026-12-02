# -*- coding: utf-8 -*-
"""This module defines functions for parsing PDB and mmCIF files.

  * :func:`.parsePDB` - parse atomic data from files in :file:`.pdb` format
  * :func:`.parsePDBStream` - parse atomic data from a stream
  * :func:`.parseMMCIF` - parse atomic data from files in :file:`.cif` format
  * :func:`.parseMMCIFStream` - parse atomic data from a stream"""

__all__ = []

from . import ciffile
from .ciffile import *
__all__.extend(ciffile.__all__)

from . import pdbfile
from .pdbfile import *
__all__.extend(pdbfile.__all__)

from .pdbfile import PDBParseError
from .ciffile import MMCIFParseError
