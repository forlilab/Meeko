
import pytest

from meeko.espaloma_onnx import charges_from_onnx
try:
    from espaloma_charge import charge
    _got_espaloma_charge = True
except ImportError as err:
    _got_espaloma_charge = False

from rdkit import Chem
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
        
