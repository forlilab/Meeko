import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from meeko import MoleculePreparation
from meeko.atomtyper import AtomicGeometry

# parent at origin, z axis along +z, x axis along +x
coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]])


def test_x90_rotates_x_axis_by_90_degrees():
    plain = AtomicGeometry(0, neigh=[1], xneigh=[2])
    rotated = AtomicGeometry(0, neigh=[1], xneigh=[2], x90=True)
    phi = np.radians(60.0)
    for theta in np.radians([0.0, 30.0, 135.0]):
        np.testing.assert_allclose(
            rotated.calc_point(1.2, theta, phi, coords),
            plain.calc_point(1.2, theta + np.pi / 2, phi, coords),
            atol=1e-12,
        )
    np.testing.assert_allclose(
        rotated.calc_point(1.0, 0.0, np.pi / 2, coords), [0.0, 1.0, 0.0], atol=1e-12
    )


def test_offatom_params_with_x90():
    mol = Chem.AddHs(Chem.MolFromSmiles("C=O"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    params = {
        "carbonyl": [
            {
                "smarts": "[#8]=[#6]-[#1]",
                "OFFATOMS": [
                    {"z": [1], "x": [2], "x90": True, "phi": 90.0, "atype": "G"}
                ],
            }
        ]
    }
    setups = MoleculePreparation(input_offatom_params=params).prepare(mol)
    pseudo = [a for a in setups[0].atoms if a.is_pseudo_atom and a.atom_type == "G"]
    assert len(pseudo) == 2  # one per C-H
    # x90 turns the in-plane x axis out of the plane of the molecule
    pos = mol.GetConformer().GetPositions()
    normal = np.cross(pos[1] - pos[0], pos[2] - pos[1])
    normal /= np.linalg.norm(normal)
    for atom in pseudo:
        assert abs(np.dot(atom.coord - pos[0], normal)) == pytest.approx(1.0)
