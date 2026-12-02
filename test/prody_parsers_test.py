"""Tests for meeko/_prody, the PDB/mmCIF parsers copied from ProDy 2.6.1.

prody_data/reference.json holds fingerprints of the parsed structures:
- "prody_reference" was generated with ProDy 2.6.1 itself, so these tests check
  that meeko parses these files exactly as ProDy does.
- "gemmi_reference" has the serial numbers and coordinates read by gemmi, for
  mmCIF files that ProDy 2.6.1 reads incorrectly (see meeko/_prody/README.md).
"""

import hashlib
import json
import pathlib

import numpy as np
import pytest

from meeko import CovalentBuilder
from meeko._prody import parsePDB, parseMMCIF

datadir = pathlib.Path(__file__).parents[0] / "prody_data"
with open(datadir / "reference.json") as f:
    reference = json.load(f)
prody_cases = reference["prody_reference"]["cases"]
gemmi_cases = reference["gemmi_reference"]["cases"]


def _hash(value):
    if value is None:
        return None
    value = np.asarray(value)
    if value.dtype.kind in "US":
        value = np.char.encode(value.astype(str), "utf-8")
    data = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(value.shape).encode())
    digest.update(data.dtype.str.encode())
    digest.update(data.tobytes())
    return digest.hexdigest()[:16]


def _hierarchy(ag):
    out = []
    hv = ag.getHierView()
    for chain in hv.iterChains():
        residues = []
        for res in chain.iterResidues():
            residues.append([str(res.getChid()), str(res.getResname()),
                             int(res.getResnum()), str(res.getIcode()),
                             _hash(res.getIndices())])
        out.append([str(chain.getChid()), str(chain.getSegname()),
                    _hash(chain.getIndices()), residues])
    out.append(["segments", [str(s.getSegname()) for s in hv.iterSegments()]])
    return _hash(np.array(repr(out)))


def _parse(filename, **kwargs):
    path = str(datadir / filename)
    if ".cif" in filename:
        return parseMMCIF(path, **kwargs)
    return parsePDB(path, **kwargs)


@pytest.mark.parametrize("case_id", sorted(prody_cases))
def test_same_as_prody(case_id):
    case = prody_cases[case_id]
    ag = _parse(case["file"], **case["kwargs"])
    got = {
        "title": ag.getTitle(),
        "n_atoms": int(ag.numAtoms()),
        "n_csets": int(ag.numCoordsets()),
        "coords": _hash(ag.getCoordsets()),
        "hierview": _hierarchy(ag),
    }
    for key in case["expected"]:
        if key.startswith("getFlags:"):
            got[key] = _hash(ag.getFlags(key.split(":")[1]))
        elif key.startswith("get"):
            got[key] = _hash(getattr(ag, key)())
    assert got == case["expected"]


@pytest.mark.parametrize("filename", sorted(gemmi_cases))
def test_same_as_gemmi(filename):
    ag = parseMMCIF(str(datadir / filename), altloc="all")
    coords = np.round(np.asarray(ag.getCoordsets(), dtype=float), 4)
    got = {
        "n_atoms": len(ag.getSerials()),
        "serials": _hash(np.asarray(ag.getSerials(), dtype=np.int64)),
        "coords": _hash(coords),
    }
    assert got == gemmi_cases[filename]


def test_unsupported_options():
    for kwargs in ({"header": True}, {"subset": "ca"}, {"bonds": True}):
        with pytest.raises(NotImplementedError):
            _parse("pdb1ubi.pdb.gz", **kwargs)


def test_hierarchy_access():
    ag = _parse("icode_altloc.pdb.gz")
    residue = next(ag.getHierView().iterResidues())
    # meeko's prody_to_rdkit tells atom groups from subsets this way
    assert not hasattr(ag, "getAtomGroup")
    assert hasattr(residue, "getAtomGroup")
    assert not hasattr(ag, "no_such_attribute")
    assert ag.getBonds() is None
    # hierarchical view of a subset of atoms
    sel = ag[0:20]
    residues = list(sel.getHierView().iterResidues())
    assert sum(r.numAtoms() for r in residues) == 20
    assert residues[0].getResname() == residue.getResname()


def test_covalent_builder_residues():
    ag = _parse("icode_altloc.pdb.gz")
    names = ag.getNames()
    # PHE is residue 2B; resnum 2 matches any insertion code, as ProDy's
    # "resnum 2" selection does
    builder = CovalentBuilder(ag, "A:PHE:2")
    assert list(builder.residues) == [("A", "PHE", 2)]
    ca, cb = builder.residues[("A", "PHE", 2)]
    mask = (ag.getResnames() == "PHE") & (ag.getResnums() == 2)
    assert np.allclose(ca["coords"], ag.getCoords()[mask & (names == "CA")][0])
    assert np.allclose(cb["coords"], ag.getCoords()[mask & (names == "CB")][0])
    with pytest.raises(ValueError):
        CovalentBuilder(ag, "A:TRP:999")
