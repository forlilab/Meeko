from meeko import MoleculeSetup

import importlib.util
import pathlib
import sys

import pytest

import meeko


# region Fixtures
# We may want to find a different place for these as tests get more complex structure and revisions.
@pytest.fixture
def empty_molecule_setup():
    molsetup = MoleculeSetup()
    yield molsetup


# endregion


class TestMoleculeSetupInit:
    def test_add_one_atom(self):
        pass

    def test_add_one_pseudo_atom(self):
        pass

    def test_add_multiple_atoms(self):
        pass

    def test_add_bonds(self):
        pass


class TestMoleculeSetupRotamers:
    def test_add_rotamers_repeated_bond(self):
        molsetup = MoleculeSetup()
        for i in range(4):
            molsetup.add_atom(i)
        for i in range(3):
            molsetup.add_bond(i, i + 1, rotatable=True)

        with pytest.raises(RuntimeError, match="repeated bond 1-2"):
            molsetup.add_rotamers([(0, 1, 2, 3), (3, 2, 1, 0)], [0.5, 1.0])
        assert molsetup.rotamers == []


def test_restrain_to_without_misctools(monkeypatch):
    # misctools is optional, make sure it can't be imported
    monkeypatch.setitem(sys.modules, "misctools", None)
    spec = importlib.util.spec_from_file_location(
        "meeko._molsetup_without_misctools", meeko.molsetup.__file__
    )
    molsetup_module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, molsetup_module)
    spec.loader.exec_module(molsetup_module)
    molsetup = molsetup_module.RDKitMoleculeSetup()
    with pytest.raises(ImportError, match="misctools"):
        molsetup.restrain_to(None)
