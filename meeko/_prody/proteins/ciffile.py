# -*- coding: utf-8 -*-
"""This module defines functions for parsing `mmCIF files`_.

.. _mmCIF files: http://mmcif.wwpdb.org/docs/tutorials/mechanics/pdbx-mmcif-syntax.html"""


from collections import OrderedDict
import os.path
import numpy as np

from ..atomic import AtomGroup
from ..atomic import ATOMIC_FIELDS
from ..utilities import openFile, LOGGER

__all__ = ['parseMMCIFStream', 'parseMMCIF', 'parseCIF']


class MMCIFParseError(Exception):
    pass


def _checkUnsupported(kwargs):
    """Raise :exc:`NotImplementedError` for ProDy parser options that are not
    included in meeko's copy of the ProDy parsers."""

    for key in ('header', 'biomol', 'secondary', 'subset', 'bonds', 'packmol'):
        if kwargs.get(key, False):
            raise NotImplementedError('{0}={1!r} is not supported by '
                                      'meeko, use ProDy instead'
                                      .format(key, kwargs[key]))


_parseMMCIFdoc = """
    :arg title: title of the :class:`.AtomGroup` instance, default is the
        PDB filename or PDB identifier
    :type title: str

    :arg chain: chain identifiers for parsing specific chains, e.g.
        ``chain='A'``, ``chain='B'``, ``chain='DE'``, by default all
        chains are parsed
    :type chain: str

    :arg segment: segment identifiers for parsing specific chains, e.g.
        ``segment='A'``, ``segment='B'``, ``segment='DE'``, by default all
        segment are parsed
    :type segment: str

    :arg model: model index or None (read all models), e.g. ``model=10``
    :type model: int, list

    :arg altloc: if a location indicator is passed, such as ``'A'`` or ``'B'``,
         only indicated alternate locations will be parsed as the single
         coordinate set of the AtomGroup, if *altloc* is set ``'all'`` then all
         alternate locations will be parsed and each will be appended as a
         distinct coordinate set, default is ``"A"``
    :type altloc: str

    :arg unite_chains: unite chains with the same segment name (auth_asym_id), making chain ids be 
        auth_asym_id instead of label_asym_id.
        Default is *False*
    :type unite_chains: bool

    The ProDy options *header*, *biomol*, *secondary*, *subset*, *bonds* and
    *packmol* are not supported and raise :exc:`NotImplementedError`.
    Anisotropic temperature factors are not read.
    """


def parseMMCIF(pdb, **kwargs):
    """Returns an :class:`.AtomGroup` parsed from an mmCIF file.

    This function extends :func:`.parseMMCIFStream`.

    :arg pdb: a filename
    :type pdb: str
    """
    chain = kwargs.pop('chain', None)
    segment = kwargs.pop('segment', None)
    title = kwargs.get('title', None)
    unite_chains = kwargs.get('unite_chains', False)
    if not os.path.isfile(pdb):
        raise IOError('{0} is not a valid filename (fetching from the PDB is '
                      'not supported).'.format(pdb))
    if title is None:
        title, ext = os.path.splitext(os.path.split(pdb)[1])
        if ext == '.gz':
            title, ext = os.path.splitext(title)
        if len(title) == 7 and title.startswith('pdb'):
            title = title[3:]
        kwargs['title'] = title
    cif = openFile(pdb, 'rt')
    result = parseMMCIFStream(cif, chain=chain, segment=segment, **kwargs)
    cif.close()
    if unite_chains:
        if isinstance(result, AtomGroup):
            result.setChids(result.getSegnames())

        elif isinstance(result, list):
            # e.g. multiple biomol assemblies
            [r.setChids(r.getSegnames()) for r in result if isinstance(r, AtomGroup)]

        elif isinstance(result, tuple):
            # atoms, header
            if isinstance(result[0], AtomGroup):
                result[0].setChids(result[0].getSegnames())

            elif isinstance(result[0], list):
                # e.g. multiple biomol assemblies
                [r.setChids(r.getSegnames()) for r in result[0] if isinstance(r, AtomGroup)]

        elif result is not None:
            raise TypeError('result from parseMMCIFStream should be a tuple, AtomGroup or list')
    return result

parseCIF = parseMMCIF

def parseMMCIFStream(stream, **kwargs):
    """Returns an :class:`.AtomGroup` parsed from a stream of CIF lines.

    :arg stream: Anything that implements the method ``readlines``
        (e.g. :class:`file`, buffer, stdin)
        
    """

    model = kwargs.get('model')
    chain = kwargs.get('chain')
    segment = kwargs.get('segment')
    unite_chains = kwargs.get('unite_chains', False)
    altloc = kwargs.get('altloc', 'A')
    _checkUnsupported(kwargs)

    if model is not None:
        if isinstance(model, int):
            if model < 0:
                raise ValueError('model must be greater than 0')
        else:
            raise TypeError('model must be an integer, {0} is invalid'
                            .format(str(model)))
    title_suffix = ''


    if chain is not None:
        if not isinstance(chain, str):
            raise TypeError('chain must be a string')
        elif len(chain) == 0:
            raise ValueError('chain must not be an empty string')
        title_suffix = chain + title_suffix

    if segment is not None:
        if not isinstance(segment, str):
            raise TypeError('segment must be a string')
        elif len(segment) == 0:
            raise ValueError('segment must not be an empty string')
        title_suffix = '_' + segment + title_suffix

    ag = None
    if 'ag' in kwargs:
        ag = kwargs['ag']
        if not isinstance(ag, AtomGroup):
            raise TypeError('ag must be an AtomGroup instance')
        n_csets = ag.numCoordsets()
    elif model != 0:
        ag = AtomGroup(str(kwargs.get('title', 'Unknown')) + title_suffix)
        n_csets = 0

    if model != 0:
        try:
            lines = stream.readlines()
        except AttributeError as err:
            try:
                lines = stream.read().split('\n')
            except AttributeError:
                raise err
        if not len(lines):
            raise ValueError('empty PDB file or stream')

        _parseMMCIFLines(ag, lines, model, chain, altloc,
                         segment, unite_chains)

        if ag.numAtoms() > 0:
            LOGGER.debug('{0} atoms and {1} coordinate set(s) were '
                         'parsed.'.format(ag.numAtoms(),
                                          ag.numCoordsets() - n_csets))
        else:
            ag = None
            LOGGER.warning('Atomic data could not be parsed, please '
                        'check the input file.')

    if model != 0:
        return ag


parseMMCIFStream.__doc__ += _parseMMCIFdoc
parseMMCIF.__doc__ += _parseMMCIFdoc


def _parseMMCIFLines(atomgroup, lines, model, chain,
                     altloc_torf, segment, unite_chains):
    """Returns an AtomGroup. See also :func:`.parsePDBStream()`.

    :arg lines: mmCIF lines
    """

    asize = 0
    i = 0
    models = []
    nModels = 0
    fields = OrderedDict()
    fieldCounter = -1
    foundAtomBlock = False
    foundAtomFields = False
    doneAtomBlock = False
    start = 0
    stop = 0
    # meeko: atom records may be wrapped over several lines, and the
    # atom block ends at a blank line, a comment, a tag, a new loop or data
    # block, or the end of the file (gemmi, for example, writes no "#" lines);
    # ProDy 2.6.1 ended the block at any line not starting with ATOM/HETATM
    # and dropped the last atom at the end of the file
    terminators = ('#', '_', 'loop_', 'data_', 'save_')
    while not doneAtomBlock:
        line = lines[i]
        if line.strip()[:11] == '_atom_site.':
            fieldCounter += 1
            fields[line.split('.')[1].strip()] = fieldCounter
            foundAtomFields = True

        elif foundAtomFields and (line.startswith("HETATM") or line.startswith("ATOM")):
            if not foundAtomBlock:
                foundAtomBlock = True
                start = i
            linefields = line.split()
            j = i + 1
            while len(linefields) <= fieldCounter and j < len(lines): #line is wrapped
                linefields += lines[j].split()
                j += 1
            models.append(linefields[fields['pdbx_PDB_model_num']])
            if len(models) == 1 or (models[asize] != models[asize-1]):
                nModels += 1
            asize += 1

        elif foundAtomBlock and (not line.strip() or line.strip().startswith(terminators)):
            doneAtomBlock = True
            stop = i

        if not doneAtomBlock and i == len(lines) - 1:
            if foundAtomBlock:
                doneAtomBlock = True
                stop = i + 1
            else:
                raise MMCIFParseError('mmCIF file contained no atoms.')

        i += 1

    new_start = start
    new_stop = stop
    if model is not None:
        startp1 = start + 1
        for i in range(start, stop):
            if int(models[i-startp1]) != model and int(models[i+1-startp1]) == model:
                new_start = i
            if model != nModels and (int(models[i-startp1]) == model and int(models[i+1-startp1]) != model):
                new_stop = i
                break
        if not str(model) in models:
            raise MMCIFParseError('model {0} is not found'.format(model))

    start = new_start
    stop = new_stop

    addcoords = False
    if atomgroup.numCoordsets() > 0:
        addcoords = True

    if isinstance(altloc_torf, str):
        if altloc_torf == 'all':
            which_altlocs = 'all'
        elif altloc_torf.strip() != 'A':
            LOGGER.info('Parsing alternate locations {0}.'
                        .format(altloc_torf))
            which_altlocs = ' ' + ''.join(altloc_torf.split())
        else:
            which_altlocs = ' A'
        altloc_torf = False
    else:
        which_altlocs = ' A'
        altloc_torf = True

    coordinates = np.zeros((asize, 3), dtype=float)
    atomnames = np.zeros(asize, dtype=ATOMIC_FIELDS['name'].dtype)
    resnames = np.zeros(asize, dtype=ATOMIC_FIELDS['resname'].dtype)
    resnums = np.zeros(asize, dtype=ATOMIC_FIELDS['resnum'].dtype)
    chainids = np.zeros(asize, dtype=ATOMIC_FIELDS['chain'].dtype)
    segnames = np.zeros(asize, dtype=ATOMIC_FIELDS['segment'].dtype)
    hetero = np.zeros(asize, dtype=bool)
    termini = np.zeros(asize, dtype=bool)
    altlocs = np.zeros(asize, dtype=ATOMIC_FIELDS['altloc'].dtype)
    icodes = np.zeros(asize, dtype=ATOMIC_FIELDS['icode'].dtype)
    serials = np.zeros(asize, dtype=ATOMIC_FIELDS['serial'].dtype)
    elements = np.zeros(asize, dtype=ATOMIC_FIELDS['element'].dtype)
    bfactors = np.zeros(asize, dtype=ATOMIC_FIELDS['beta'].dtype)
    occupancies = np.zeros(asize, dtype=ATOMIC_FIELDS['occupancy'].dtype)

    n_atoms = atomgroup.numAtoms()
    if n_atoms > 0:
        asize = n_atoms

    acount = 0
    lineidx = start
    while lineidx < stop: # not a for loop since need to be able to skip lines
        line = lines[lineidx]
        lineidx += 1
        linefields = line.split()
        while len(linefields) <= fieldCounter: #line is wrapped
            linefields += lines[lineidx].split()
            lineidx += 1
        
        startswith = linefields[fields['group_PDB']]

        try:
            atomname = linefields[fields['auth_atom_id']]
        except KeyError:
            try:
                atomname = linefields[fields['label_atom_id']]
            except KeyError:
                raise MMCIFParseError('mmCIF file is missing required atom IDs.')
 

        if atomname.startswith('"') and atomname.endswith('"'):
            atomname = atomname[1:-1]
        
        try:
            resname = linefields[fields['auth_comp_id']]
        except KeyError:
            try:
                resname = linefields[fields['label_comp_id']]
            except KeyError:
                raise MMCIFParseError('mmCIF file is missing required component IDs.')
                

        chID = linefields[fields['label_asym_id']]
        segID = linefields[fields['auth_asym_id']]

        if chain is not None:
            if isinstance(chain, str):
                chain = chain.split(',')
            if not chID in chain:
                if not unite_chains:
                    continue
                if not segID in chain:
                    continue

        if segment is not None:
            if isinstance(segment, str):
                segment = segment.split(',')
            if not segID in segment:
                continue

        alt = linefields[fields['label_alt_id']]

        if alt == '.':
            alt = ' '

        coordinates[acount] = [linefields[fields['Cartn_x']],
                               linefields[fields['Cartn_y']],
                               linefields[fields['Cartn_z']]]
        atomnames[acount] = atomname
        resnames[acount] = resname
        chainids[acount] = chID
        segnames[acount] = segID
        hetero[acount] = startswith == 'HETATM' # True or False

        try:
            resnums[acount] = linefields[fields['auth_seq_id']]
        except KeyError:
            try:
                resnums[acount] = linefields[fields['label_seq_id']]
            except KeyError:
                raise MMCIFParseError('mmCIF file is missing required sequence IDs.')


        if chainids[acount] != chainids[acount-1]: 
            termini[acount-1] = True

        altlocs[acount] = alt
        
        try:
            icodes[acount] = linefields[fields['pdbx_PDB_ins_code']]
        except KeyError:
            icodes[acount] = ''

        if icodes[acount] == '?' or icodes[acount] == '.':
            icodes[acount] = ''

        serials[acount] = linefields[fields['id']]
        elements[acount] = linefields[fields['type_symbol']]
        if 'B_iso_or_equiv' in fields.keys():
            bfactors[acount] = linefields[fields['B_iso_or_equiv']]
        if 'occupancy' in fields.keys():
            occupancies[acount] = linefields[fields['occupancy']]

        acount += 1

    if model is None:
        modelSize = acount//nModels
    else:
        modelSize = acount

    mask = np.full(acount, True, dtype=bool)
    if which_altlocs != 'all':
        #mask out any unwanted alternative locations
        mask = (altlocs == ' ') | np.logical_or(*[(altlocs == altloc)
                                                  for altloc in which_altlocs])

    if np.all(mask == False):
        mask = (altlocs == altlocs[0])

    if addcoords:
        atomgroup.addCoordset(coordinates[mask][:modelSize])
    else:
        atomgroup._setCoords(coordinates[mask][:modelSize])

    atomgroup.setNames(atomnames[mask][:modelSize])
    atomgroup.setResnames(resnames[mask][:modelSize])
    atomgroup.setResnums(resnums[mask][:modelSize])
    atomgroup.setSegnames(segnames[mask][:modelSize])
    atomgroup.setChids(chainids[mask][:modelSize])
    atomgroup.setFlags('hetatm', hetero[mask][:modelSize])
    atomgroup.setFlags('pdbter', termini[mask][:modelSize])
    atomgroup.setFlags('selpdbter', termini[mask][:modelSize])
    atomgroup.setAltlocs(altlocs[mask][:modelSize])
    atomgroup.setIcodes(icodes[mask][:modelSize])
    atomgroup.setSerials(serials[mask][:modelSize])

    atomgroup.setElements(elements[mask][:modelSize])
    atomgroup.setBetas(bfactors[mask][:modelSize])
    atomgroup.setOccupancies(occupancies[mask][:modelSize])

    if model is None:
        for n in range(1, nModels):
            atomgroup.addCoordset(coordinates[mask][n*modelSize:(n+1)*modelSize])

    return atomgroup

