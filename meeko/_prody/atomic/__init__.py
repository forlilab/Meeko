# -*- coding: utf-8 -*-
"""This module defines classes for handling atomic data.

ProDy stores atomic data in instances of :class:`.AtomGroup` class, which
supports multiple coordinate sets, e.g. models from an NMR structure or
alternate locations.  The following classes act as pointers that provide
convenient access to subsets of data:

* :class:`.Selection` - Points to an arbitrary subset of atoms.
* :class:`.Segment` - Points to atoms that have the same segment name.
* :class:`.Chain` - Points to atoms in a segment that have the same chain
  identifier.
* :class:`.Residue` - Points to atoms in a chain that have the same
  residue number and insertion code.
* :class:`.Atom` - Points to a single atom"""

__all__ = ['Atomic', 'AtomGroup',
           'HierView', 'Segment', 'Chain', 'Residue', 'Atom',
           'AtomPointer', 'AtomSubset', 'Selection']

from .fields import ATOMIC_FIELDS

from .atom import *
from .chain import *
from .subset import *
from .atomic import *
from .residue import *
from .pointer import *
from .segment import *
from .hierview import *
from .atomgroup import *
from .selection import *

from . import atomgroup
from . import pointer
from . import selection
from . import chain
from . import segment

atomgroup.HierView = HierView
pointer.AtomGroup = AtomGroup
selection.HierView = HierView
chain.HierView = HierView
segment.HierView = HierView
