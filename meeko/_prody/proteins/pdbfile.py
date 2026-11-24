# -*- coding: utf-8 -*-
"""This module defines functions for parsing `PDB files`_.

.. _PDB files: http://www.wwpdb.org/documentation/format32/v3.2.html"""

from collections import defaultdict
import os.path
from numbers import Integral

import numpy as np

from ..atomic import AtomGroup
from ..atomic import ATOMIC_FIELDS
from ..utilities import openFile, hybrid36ToDec, LOGGER

from .ciffile import parseMMCIF, _checkUnsupported

__all__ = ['parsePDBStream', 'parsePDB']

MAX_N_RES = 9999

class PDBParseError(Exception):
    pass

_parsePQRdoc = """
    :arg title: title of the :class:`.AtomGroup` instance, default is the
        PDB filename or PDB identifier
    :type title: str

    :arg ag: :class:`.AtomGroup` instance for storing data parsed from PDB
        file, number of atoms in *ag* and number of atoms parsed from the PDB
        file must be the same and atoms in *ag* and those in PDB file must
        be in the same order.  Non-coordinate data stored in *ag* will be
        overwritten with those parsed from the file.
    :type ag: :class:`.AtomGroup`

    :arg chain: chain identifiers for parsing specific chains, e.g.
        ``chain='A'``, ``chain='B'``, ``chain='DE'``, by default all
        chains are parsed
    :type chain: str
"""

_parsePDBdoc = _parsePQRdoc + """
    :arg model: model index or None (read all models), e.g. ``model=10``
    :type model: int, list

    :arg altloc: if a location indicator is passed, such as ``'A'`` or ``'B'``,
         only indicated alternate locations will be parsed as the single
         coordinate set of the AtomGroup,  if *altloc* is set ``'all'`` then all
         alternate locations will be parsed and each will be appended as a
         distinct coordinate set, default is ``"A"``
    :type altloc: str

    The ProDy options *header*, *biomol*, *secondary*, *subset*, *bonds* and
    *packmol* are not supported and raise :exc:`NotImplementedError`.

    """

def parsePDB(pdb, **kwargs):
    """Returns an :class:`.AtomGroup` parsed from a PDB file.

    This function extends :func:`.parsePDBStream`.

    :arg pdb: a filename

    Please note that resnames are only taken as 3 characters and chids can be 2
    by default. Hence, TIP3S is split into resname TIP and chid 3S.

    This behaviour can be changed with the following two arguments:

    :arg long_resname: whether to parse longer resnames instead of cutting at 3 chars
    :type long_resname: bool

    :arg long_chid: whether to parse longer chain ids instead of cutting at 2 chars
    :type long_chid: bool
    """
    return _parsePDB(pdb, **kwargs)

def _parsePDB(pdb, **kwargs):
    title = kwargs.get('title', None)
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

    if pdb.endswith('.pdb') or pdb.endswith('.pdb.gz'):
        stream = openFile(pdb, 'rt')
        result = parsePDBStream(stream, **kwargs)
        stream.close()
        return result
    else:
        LOGGER.warning("Trying to parse as mmCIF file instead")
        return parseMMCIF(pdb, **kwargs)

parsePDB.__doc__ += _parsePDBdoc

def parsePDBStream(stream, **kwargs):
    """Returns an :class:`.AtomGroup` parsed from a stream of PDB lines.

    :arg stream: Anything that implements the method ``readlines``
        (e.g. :class:`file`, buffer, stdin)""" 

    model = kwargs.get('model')
    _checkUnsupported(kwargs)
    chain = kwargs.get('chain')
    altloc = kwargs.get('altloc', 'A')

    long_resname = kwargs.get('long_resname')
    long_chid = kwargs.get('long_chid')
    strip_icodes = kwargs.get('strip_icodes', True)

    if model is not None:
        if isinstance(model, Integral):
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
        title_suffix = chain
    ag = kwargs.pop('ag', None)
    if ag is not None:
        if not isinstance(ag, AtomGroup):
            raise TypeError('ag must be an AtomGroup instance')
        n_csets = ag.numCoordsets()
    elif model != 0:
        ag = AtomGroup(str(kwargs.get('title', 'Unknown')) + title_suffix)
        n_csets = 0

    split = 0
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
        _parsePDBLines(ag, lines, split, model, chain, altloc,
                       long_resname=long_resname, long_chid=long_chid, strip_icodes=strip_icodes)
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

parsePDBStream.__doc__ += _parsePDBdoc


def _parsePDBLines(atomgroup, lines, split, model, chain, altloc_torf,
                   long_resname=False, long_chid=False, strip_icodes=True):
    """Returns an AtomGroup. See also :func:`.parsePDBStream()`.

    :arg lines: PDB lines
    :arg split: starting index for coordinate data lines"""

    if chain is None:
        only_chains = False
    else:
        only_chains = True
    onlycoords = False
    n_atoms = atomgroup.numAtoms()
    if n_atoms > 0:
        asize = n_atoms
    else:
        asize = len(lines) - split
    addcoords = False
    if atomgroup.numCoordsets() > 0:
        addcoords = True
    alength = asize
    coordinates = np.zeros((asize, 3), dtype=float)
    atomnames = np.zeros(asize, dtype=ATOMIC_FIELDS['name'].dtype)
    resnames = np.zeros(asize, dtype=ATOMIC_FIELDS['resname'].dtype)
    resnums = np.zeros(asize, dtype=ATOMIC_FIELDS['resnum'].dtype)
    chainids = np.zeros(asize, dtype=ATOMIC_FIELDS['chain'].dtype)
    hetero = np.zeros(asize, dtype=bool)
    termini = np.zeros(asize, dtype=bool)
    altlocs = np.zeros(asize, dtype=ATOMIC_FIELDS['altloc'].dtype)
    icodes = np.zeros(asize, dtype=ATOMIC_FIELDS['icode'].dtype)
    serials = np.zeros(asize, dtype=ATOMIC_FIELDS['serial'].dtype)
    charges = np.zeros(asize, dtype=ATOMIC_FIELDS['charge'].dtype)
    segnames = np.zeros(asize, dtype=ATOMIC_FIELDS['segment'].dtype)
    elements = np.zeros(asize, dtype=ATOMIC_FIELDS['element'].dtype)
    bfactors = np.zeros(asize, dtype=ATOMIC_FIELDS['beta'].dtype)
    occupancies = np.zeros(asize, dtype=ATOMIC_FIELDS['occupancy'].dtype)
    asize = 2000 # increase array length by this much when needed

    start = split
    stop = len(lines)
    nmodel = 0
    # if a specific model is requested, skip lines until that one
    if model is not None and model != 1:
        for i in range(split, len(lines)):
            if lines[i][:5] == 'MODEL':
                nmodel += 1
                if model == nmodel:
                    start = i+1
                    stop = len(lines)
                    break
        if nmodel != model:
            raise PDBParseError('model {0} is not found'.format(model))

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

    acount = 0
    coordsets = None
    altloc = defaultdict(list)
    i = start
    END = False
    warned_5_digit = False
    warned_long_chid = False
    dec = True
    while i < stop:
        line = lines[i]
        startswith = line[0:6].strip()

        if startswith == 'ATOM' or startswith == 'HETATM':
            atomname = line[12:16].strip()

            if long_resname:
                resname = line[17:21].strip()
            else:
                resname = line[17:20].strip()

            if long_chid:
                chid = line[20:22].strip()
                if len(chid) > 1 and not warned_long_chid:
                    LOGGER.warning('Parsed 2-character chid {0} continuous with resnum {1} from {2}. Please check if this was intended.'.format(
                        chid, line[17:20], line[17:22]
                    ))
                    warned_long_chid = True
            else:
                chid = line[21].strip()

            if only_chains:
                if not chid in chain:
                    i += 1
                    continue

            alt = line[16]
            if alt not in which_altlocs and which_altlocs != 'all':
                altloc[alt].append((line, i))
                i += 1
                continue
            try:
                coordinates[acount, 0] = line[30:38]
                coordinates[acount, 1] = line[38:46]
                coordinates[acount, 2] = line[46:54]
            except:
                if acount >= n_atoms > 0:
                    if nmodel == 0:
                        raise ValueError('PDB file and AtomGroup ag must '
                                         'have same number of atoms')
                    LOGGER.warning('Discarding model {0}, which contains {1} more '
                                'atoms than first model does.'
                                .format(nmodel+1,acount-n_atoms+1))
                    acount = 0
                    nmodel += 1
                    coordinates = np.zeros((n_atoms, 3), dtype=float)
                    while lines[i][:6] != 'ENDMDL':
                        i += 1
                else:
                    raise PDBParseError('invalid or missing coordinate(s) at '
                                         'line {0}'.format(i+1))
            if onlycoords:
                acount += 1
                i += 1
                continue

            serial_str = line[6:11]
            try:
                serials[acount] = int(serial_str)
            except ValueError:
                try:
                    isnumeric = np.all([x.isdigit() for x in serial_str])
                    if not isnumeric and serial_str == serial_str.upper():
                        serials[acount] = hybrid36ToDec(serial_str)
                    else:
                        # lower case is found in hexadecimal PDB files
                        serials[acount] = int(serial_str, 16)
                except ValueError:
                    if acount > 0:
                        LOGGER.warning('failed to parse serial number in line {0}. Assigning it by incrementing.'
                                    .format(i))
                        serials[acount] = serials[acount-1]+1
                    else:
                        LOGGER.warning('failed to parse serial number in line {0}. Assigning it as 1.'
                                    .format(i))
                        serials[acount] = 1

            altlocs[acount] = alt
            atomnames[acount] = atomname
            resnames[acount] = resname
            chainids[acount] = chid
            resnum_str = line[22:26]
            icode = line[26]
            if dec:
                try:
                    resnum = int(resnum_str)
                except ValueError:
                    dec = False

                if icode.isdigit():
                    if not warned_5_digit:
                        LOGGER.warning('parsed 5 digit residue number including numeric insertion code')
                        warned_5_digit = True
                    resnum = int(str(resnum) + icode)
                else:
                    icodes[acount] = icode

            if dec and acount > 2 and resnums[acount-2] > resnum and resnums[acount-2] >= MAX_N_RES:
                dec = False

            if not dec:
                resnum = resnum_str
                try:
                    isnumeric = np.all([x.isdigit() or x==' ' for x in resnum_str])
                    if not isnumeric and resnum_str == resnum_str.upper():
                        resnum = hybrid36ToDec(resnum_str, resnum=True)
                    else:
                        # lower case is found in hexadecimal PDB files
                        resnum = int(resnum_str, 16)

                except ValueError:
                    if acount > 0:
                        LOGGER.warning('failed to parse residue number in line {0}. Assigning it by incrementing.'
                                    .format(i))
                        resnum = resnums[acount-1]+1
                    else:
                        LOGGER.warning('failed to parse residue number in line {0}. Assigning it as 1.'
                                    .format(i))
                        resnum = 1

            resnums[acount] = resnum
            try:
                occupancies[acount] = line[54:60]
            except:
                LOGGER.warning('failed to parse occupancy at line {0}'
                               .format(i))
            try:
                bfactors[acount] = line[60:66]
            except:
                LOGGER.warning('failed to parse beta-factor at line {0}'
                               .format(i))
            hetero[acount] = startswith[0] == 'H'
            segnames[acount] = line[72:76]
            elements[acount] = line[76:78]
            try:
                charges[acount] = int(line[79] + line[78])
            except:
                charges[acount] = 0
            acount += 1
            if n_atoms == 0 and acount >= alength:
                # if arrays are short extend them with zeros
                alength += asize
                coordinates = np.concatenate(
                    (coordinates, np.zeros((asize, 3), float)))
                atomnames = np.concatenate((atomnames,
                    np.zeros(asize, ATOMIC_FIELDS['name'].dtype)))
                resnames = np.concatenate((resnames,
                    np.zeros(asize, ATOMIC_FIELDS['resname'].dtype)))
                resnums = np.concatenate((resnums,
                    np.zeros(asize, ATOMIC_FIELDS['resnum'].dtype)))
                chainids = np.concatenate((chainids,
                    np.zeros(asize, ATOMIC_FIELDS['chain'].dtype)))
                hetero = np.concatenate((hetero, np.zeros(asize, bool)))
                termini = np.concatenate((termini, np.zeros(asize, bool)))
                altlocs = np.concatenate((altlocs,
                    np.zeros(asize, ATOMIC_FIELDS['altloc'].dtype)))
                icodes = np.concatenate((icodes,
                    np.zeros(asize, ATOMIC_FIELDS['icode'].dtype)))
                serials = np.concatenate((serials,
                    np.zeros(asize, ATOMIC_FIELDS['serial'].dtype)))
                bfactors = np.concatenate((bfactors,
                    np.zeros(asize, ATOMIC_FIELDS['beta'].dtype)))
                occupancies = np.concatenate((occupancies,
                    np.zeros(asize, ATOMIC_FIELDS['occupancy'].dtype)))
                segnames = np.concatenate((segnames,
                    np.zeros(asize, ATOMIC_FIELDS['segment'].dtype)))
                elements = np.concatenate((elements,
                    np.zeros(asize, ATOMIC_FIELDS['element'].dtype)))
        elif not onlycoords and (startswith == 'TER   ' or
            startswith.strip() == 'TER'):
            termini[acount - 1] = True
        elif startswith == 'ENDMDL' or startswith[:3] == 'END':
            if acount == 0:
                # If there is no atom record between ENDMDL & END skip to next
                i += 1
                continue
            if model is not None:
                i += 1
                break
            diff = stop - i - 1
            END = diff < acount
            if coordsets is not None:
                END = END or nmodel >= coordsets.shape[0]
            if onlycoords:
                if acount < n_atoms:
                    LOGGER.warning('Discarding model {0}, which contains '
                                '{1} fewer atoms than the first model '
                                'does.'.format(nmodel+1, n_atoms-acount))
                else:
                    coordsets[nmodel] = coordinates
                    nmodel += 1
                acount = 0
                if not END:
                    coordinates = coordsets[nmodel]
            else:
                if acount != n_atoms > 0:
                    raise ValueError('PDB file and AtomGroup ag must have '
                                    'same number of atoms')
                # this is where to decide if more coordsets should be expected
                if END:
                    coordinates.resize((acount, 3), refcheck=False)
                    if addcoords:
                        atomgroup.addCoordset(coordinates)
                    else:
                        atomgroup._setCoords(coordinates)
                else:
                    coordsets = np.zeros((int(diff//acount+1), acount, 3))
                    coordsets[0] = coordinates[:acount]
                    onlycoords = True
                atomnames.resize(acount, refcheck=False)
                resnames.resize(acount, refcheck=False)
                resnums.resize(acount, refcheck=False)
                chainids.resize(acount, refcheck=False)
                hetero.resize(acount, refcheck=False)
                termini.resize(acount, refcheck=False)
                altlocs.resize(acount, refcheck=False)
                icodes.resize(acount, refcheck=False)
                serials.resize(acount, refcheck=False)
                atomnames = np.char.strip(atomnames)
                resnames = np.char.strip(resnames)
                atomgroup.setNames(atomnames)
                atomgroup.setResnames(resnames)
                atomgroup.setResnums(resnums)
                atomgroup.setChids(chainids)
                atomgroup.setFlags('hetatm', hetero)
                atomgroup.setFlags('pdbter', termini)
                atomgroup.setFlags('selpdbter', termini)
                atomgroup.setAltlocs(altlocs)
                if strip_icodes:
                    icodes = np.char.strip(icodes)
                atomgroup.setIcodes(icodes)
                atomgroup.setSerials(serials)
                bfactors.resize(acount, refcheck=False)
                occupancies.resize(acount, refcheck=False)
                segnames.resize(acount, refcheck=False)
                elements.resize(acount, refcheck=False)
                atomgroup.setBetas(bfactors)
                atomgroup.setOccupancies(occupancies)
                atomgroup.setSegnames(np.char.strip(segnames))
                atomgroup.setElements(np.char.strip(elements))
                charges.resize(acount, refcheck=False)
                atomgroup.setCharges(charges)

                nmodel += 1
                n_atoms = acount
                acount = 0
                coordinates = np.zeros((n_atoms, 3), dtype=float)
                if altloc and altloc_torf:
                    _evalAltlocs(atomgroup, altloc, chainids, resnums,
                                 resnames, atomnames)
                    altloc = defaultdict(list)
                if END:
                    break
        elif startswith =='SIGATM':
            pass
        i += 1
    if onlycoords:
        if acount == atomgroup.numAtoms():
            coordsets[nmodel] = coordinates
            nmodel += 1
        del coordinates
        coordsets.resize((nmodel, atomgroup.numAtoms(), 3), refcheck=False)
        if addcoords:
            atomgroup.addCoordset(coordsets)
        else:
            atomgroup._setCoords(coordsets)
    elif not END:
        # this means last line was an ATOM line, so atomgroup is not decorated
        coordinates.resize((acount, 3), refcheck=False)
        if addcoords:
            atomgroup.addCoordset(coordinates)
        else:
            atomgroup._setCoords(coordinates)
        atomnames.resize(acount, refcheck=False)
        resnames.resize(acount, refcheck=False)
        resnums.resize(acount, refcheck=False)
        chainids.resize(acount, refcheck=False)
        hetero.resize(acount, refcheck=False)
        termini.resize(acount, refcheck=False)
        altlocs.resize(acount, refcheck=False)
        icodes.resize(acount, refcheck=False)
        serials.resize(acount, refcheck=False)
        atomnames = np.char.strip(atomnames)
        resnames = np.char.strip(resnames)
        atomgroup.setNames(atomnames)
        atomgroup.setResnames(resnames)
        atomgroup.setResnums(resnums)
        atomgroup.setChids(chainids)
        atomgroup.setFlags('hetatm', hetero)
        atomgroup.setFlags('pdbter', termini)
        atomgroup.setFlags('selpdbter', termini)
        atomgroup.setAltlocs(altlocs)
        if strip_icodes:
            icodes = np.char.strip(icodes)
        atomgroup.setIcodes(icodes)
        atomgroup.setSerials(serials)
        bfactors.resize(acount, refcheck=False)
        occupancies.resize(acount, refcheck=False)
        segnames.resize(acount, refcheck=False)
        elements.resize(acount, refcheck=False)
        atomgroup.setSegnames(np.char.strip(segnames))
        atomgroup.setElements(np.char.strip(elements))
        atomgroup.setBetas(bfactors)
        atomgroup.setOccupancies(occupancies)
        charges.resize(acount, refcheck=False)
        atomgroup.setCharges(charges)

    if altloc and altloc_torf:
        _evalAltlocs(atomgroup, altloc, chainids, resnums, resnames, atomnames)

    return atomgroup

def _evalAltlocs(atomgroup, altloc, chainids, resnums, resnames, atomnames):
    altloc_keys = list(altloc)
    altloc_keys.sort()
    indices = {}
    for key in altloc_keys:
        xyz = atomgroup.getCoords()
        success = 0
        lines = altloc[key]
        for line, i in lines:
            aan = line[12:16].strip()
            arn = line[17:21].strip()
            ach = line[21]
            ari = int(line[22:26].split()[0])
            rn, ids, ans = indices.get((ach, ari), (None, None, None))
            if ids is None:
                ids = indices.get(ach, None)
                if ids is None:
                    ids = (chainids == ach).nonzero()[0]
                    indices[ach] = ids
                ids = ids[resnums[ids] == ari]
                if len(ids) == 0:
                    LOGGER.warning("failed to parse altloc {0} at line {1}, "
                                "residue not present for altloc 'A'".format(
                                repr(key), i+1))
                    continue
                rn = resnames[ids[0]]
                ans = atomnames[ids]
                indices[(ach, ari)] = (rn, ids, ans)
            if rn != arn:
                LOGGER.warning("failed to parse altloc {0} at line {1}, "
                            "residue name mismatch (expected {2}, "
                            "parsed {3})".format(repr(key), i+1, repr(rn),
                                                 repr(arn)))
                continue
            index = ids[(ans == aan).nonzero()[0]]
            if len(index) != 1:
                LOGGER.warning("failed to parse altloc {0} at line {1}, atom"
                            " {2} not found in the residue"
                            .format(repr(key), i+1, repr(aan)))
                continue

            if line.startswith('ATOM  '):
                try:
                    xyz[index[0], 0] = float(line[30:38])
                    xyz[index[0], 1] = float(line[38:46])
                    xyz[index[0], 2] = float(line[46:54])
                except:
                    LOGGER.warning('failed to parse altloc {0} at line {1}, could'
                                ' not read coordinates'.format(repr(key), i+1))
                    continue
                success += 1
        LOGGER.info('{0} out of {1} altloc {2} lines were parsed.'
                    .format(success, len(lines), repr(key)))
        if success > 0:
            LOGGER.info('Altloc {0} is appended as a coordinate set to '
                        'atomgroup {1}.'.format(repr(key), atomgroup.getTitle()))
            atomgroup.addCoordset(xyz, label='altloc ' + key)
