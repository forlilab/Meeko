import sys

from meeko.cli import mk_prepare_ligand
from rdkit import Chem
from rdkit.Chem import rdDistGeom


def _write_3d_sdf(sdf_path, entries):
    writer = Chem.SDWriter(str(sdf_path))
    for smiles, name in entries:
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        mol.SetProp("_Name", name)
        rdDistGeom.EmbedMolecule(mol, rdDistGeom.ETKDGv3())
        writer.write(mol)
    writer.close()


def _run_reactive_cli(monkeypatch, capsys, sdf_path, out_dir):
    argv = [
        "mk_prepare_ligand.py",
        "-i",
        str(sdf_path),
        "--multimol_outdir",
        str(out_dir),
        "--reactive_smarts",
        "[C]=O",
        "--reactive_smarts_idx",
        "1",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    mk_prepare_ligand.main()
    return capsys.readouterr().out


def test_reactive_variants_not_reported_as_duplicates(tmp_path, monkeypatch, capsys):
    sdf_path = tmp_path / "diketone.sdf"
    out_dir = tmp_path / "out"
    _write_3d_sdf(sdf_path, [("CC(=O)C(=O)C", "diketone"), ("CCC=O", "propanal")])
    out = _run_reactive_cli(monkeypatch, capsys, sdf_path, out_dir)
    assert (out_dir / "diketone_mk1.pdbqt").is_file()
    assert (out_dir / "diketone_mk2.pdbqt").is_file()
    assert (out_dir / "propanal.pdbqt").is_file()
    assert "No duplicate molecule names were found" in out
    assert "Warning:" not in out
    assert "1 molecules with multiple setups" in out
    assert "_mk<n>" in out


def test_reactive_variants_with_true_duplicate_names(tmp_path, monkeypatch, capsys):
    sdf_path = tmp_path / "dup_diketone.sdf"
    out_dir = tmp_path / "out_dup"
    _write_3d_sdf(sdf_path, [("CC(=O)C(=O)C", "same_name"), ("O=CC=O", "same_name")])
    out = _run_reactive_cli(monkeypatch, capsys, sdf_path, out_dir)
    assert (out_dir / "same_name_mk1.pdbqt").is_file()
    assert (out_dir / "same_name_mk2.pdbqt").is_file()
    assert (out_dir / "same_name_mk1-again1.pdbqt").is_file()
    assert (out_dir / "same_name_mk2-again1.pdbqt").is_file()
    assert "Warning: 1 molecules with repeated names were suffixed with -again<n>" in out
    assert "2 molecules with multiple setups" in out


def test_output_direct_mk_suffix_calls(tmp_path):
    out = mk_prepare_ligand.Output(str(tmp_path), False, 100, "pref", False, None, None)
    out("REMARK 1\n", "ligA", ("mk1",))
    out("REMARK 2\n", "ligA", ("mk2",))
    assert out.duplicate_names == set()
    assert out.multi_setup_mol_count == 1
    info = out.get_duplicates_info_string()
    assert "No duplicate molecule names were found" in info
    assert "_mk<n>" in info
