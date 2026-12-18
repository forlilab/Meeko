
import pytest

from meeko.espaloma_onnx import charges_from_onnx
try:
    from espaloma_charge import charge
    _got_espaloma_charge = True
except ImportError as err:
    _got_espaloma_charge = False
try:
    import espaloma
    _got_espaloma = True
except ImportError:
    _got_espaloma = False

from rdkit import Chem
from rdkit.Chem import AllChem
from meeko import MoleculePreparation
from meeko.utils.rdkitutils import compute_charges_without_metals
import numpy as np

SMILES =  ["CCO", "CC(=O)[O-]", "CC(=O)Oc1ccccc1C(=O)O", "C[NH3+]", "c1ccsc1"]


@pytest.mark.skipif(not _got_espaloma_charge, reason="requires espaloma_charge")
def test_espaloma_onnx():

    for smi in SMILES:

        m = Chem.AddHs(Chem.MolFromSmiles(smi))
        onnx_charges = charges_from_onnx(m)
        esp_charges = charge(m)

        # pprint(onnx_charges)
        # pprint(esp_charges)
        d = np.abs(onnx_charges - esp_charges).max()
        assert d == pytest.approx(0, abs=1e-5)
        


def _metal_thiolate(metal="Zn"):
    mol = Chem.AddHs(Chem.MolFromSmiles(f"CS[{metal}]SC"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    return mol


def test_charges_without_metals():
    """ metal is removed, its neighbors capped with H, and the cap charges go to the metal """
    mol = _metal_thiolate("Zn")

    def fake_model(copy):
        assert all(a.GetAtomicNum() != 30 for a in copy.GetAtoms())
        return [0.25 if a.GetAtomicNum() == 1 and a.GetNeighbors()[0].GetAtomicNum() == 16 else 0.0
                for a in copy.GetAtoms()]

    charges = compute_charges_without_metals(mol, fake_model)
    assert len(charges) == mol.GetNumAtoms()
    assert charges[2] == pytest.approx(0.5)  # Zn: formal charge 0 + two S-H caps
    assert sum(charges) == pytest.approx(0.5)


def test_charges_without_metals_lone_ion():
    def must_not_run(mol):
        raise AssertionError("charge model called on empty molecule")
    for smiles in ("[Zn+2]", "[Cu+2]"):
        assert compute_charges_without_metals(Chem.MolFromSmiles(smiles), must_not_run) == [2.0]


@pytest.mark.parametrize("metal", ["Zn", "Cu"])
@pytest.mark.parametrize("charge_model", [
    "gasteiger",
    "espaloma_onnx",
    pytest.param("espaloma", marks=pytest.mark.skipif(not _got_espaloma, reason="requires espaloma")),
])
def test_bonded_metal_charges(charge_model, metal):
    """ espaloma_onnx used to raise on metals bonded to other atoms, e.g. Fe in HEM """
    mk_prep = MoleculePreparation(charge_model=charge_model, compute_charges=True)
    setup = mk_prep.prepare(_metal_thiolate(metal))[0]
    charges = [atom.charge for atom in setup.atoms]
    assert sum(charges) == pytest.approx(0.0, abs=1e-4)
    assert charges[2] > 0.0  # metal
