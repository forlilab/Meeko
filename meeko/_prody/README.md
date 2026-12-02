# meeko/_prody: ProDy's PDB and mmCIF parsers

This directory contains the parts of [ProDy](https://github.com/prody/ProDy)
that meeko uses to read PDB and mmCIF files: `parsePDB`, `parseMMCIF`, and the
atomic data structures they return (`AtomGroup`, `HierView`, `Chain`,
`Residue`, `Segment`, `Atom`, `Selection`). It is used by
`mk_prepare_receptor.py -i`, by `mk_prepare_ligand.py --receptor` (tethered
docking) and by `Polymer.from_prody()`, so that ProDy does not need to be
installed. `Polymer.from_prody()` and `prody_to_rdkit()` still accept objects
created with ProDy itself.

The code is distributed under ProDy's MIT License (see `LICENSE` in this
directory). If you use it in published work, please cite ProDy:

* Zhang S, Krieger JM, Zhang Y, Kaya C, Kaynak B, Mikulska-Ruminska K, Doruker
  P, Li H, Bahar I. ProDy 2.0: Increased Scale and Scope after 10 Years of
  Protein Dynamics Modelling with Python. *Bioinformatics* **2021**
  37(20):3657-3659.
* Bakan A, Meireles LM, Bahar I. ProDy: Protein Dynamics Inferred from Theory
  and Experiments. *Bioinformatics* **2011** 27(11):1575-1577.

## Provenance

The code was copied from the **ProDy v2.6.1** release (tag `v2.6.1`, commit
`f83690d5e1b93bce04c04c6561cb55fe1ba26a6c`, 2025-08-14), which is identical
to the `prody==2.6.1` package on PyPI and conda-forge.

| here                    | ProDy v2.6.1                         |
|-------------------------|--------------------------------------|
| `atomic/*.py`           | `prody/atomic/*.py` (a subset)       |
| `proteins/pdbfile.py`   | `prody/proteins/pdbfile.py`          |
| `proteins/ciffile.py`   | `prody/proteins/ciffile.py`          |
| `utilities.py`          | helpers from `prody/utilities/`      |

Only the code that meeko needs was kept. Inside the parsers, only the
branches for the removed options were taken out, so the parsing itself is
ProDy's code.

## What was removed

* Atom selections (`AtomGroup.select()`, the selection language, and with it
  the `pyparsing` dependency), atom flags other than those set by the parsers
  (`hetatm`, `pdbter`, `selpdbter`), and attribute-style selections such as
  `ag.calpha`. meeko's tethered docking finds the receptor residue with numpy
  instead (`CovalentBuilder`).
* Bonds, angles, dihedrals and the other topology classes, `AtomMap`, KDTree
  and distance functions, masses, sequences, user data labels and coordinate
  set labels, and the `confProDy` settings.
* Parser options: `subset`, `bonds` (CONECT records), `packmol`, header
  parsing (`header`, `biomol`, `secondary`), parsing several files at once,
  fetching files from the PDB, PQR files, and anisotropic temperature factors
  (PDB `ANISOU`/`SIGUIJ` records and the mmCIF `_atom_site_anisotrop` loop).
  Unsupported options raise `NotImplementedError`.
* Everything else in ProDy (dynamics, ensembles, trajectories, sequence
  analysis, writers, C extensions).

## What was changed

* Imports, and log messages go to the standard `logging` logger
  `meeko._prody` instead of ProDy's logger (warnings no longer start with
  `@> WARNING`, and the "atoms were parsed" message is at debug level).
* **mmCIF atom block.** ProDy 2.6.1 ends the `_atom_site` block at the first
  line that does not start with `ATOM`/`HETATM`. It drops the last atom when
  the file ends with an atom record (which makes `altloc='all'` fail with an
  `IndexError`), and loses every atom after the first record wrapped over two
  lines. ProDy's development branch changed this in
  [PR #1922](https://github.com/prody/ProDy/pull/1922) (merge `0b7cfc3`). That
  change is included here with two corrections: the block also ends at a
  blank line, a tag, `loop_`, `data_`, `save_` or the end of the file (gemmi
  writes no `#` lines), and wrapped records are joined with the right line.
* **mmCIF files with anisotropic temperature factors written by gemmi** no
  longer fail with `KeyError: 0`: ProDy 2.6.1 reads the
  `_atom_site_anisotrop` loop with a STAR reader that also expects `#` lines,
  and that loop is no longer read.

## Tests

`test/prody_parsers_test.py` checks the parsers against fingerprints in
`test/prody_data/reference.json`: per-atom data, coordinates and the
hierarchical view of 16 parser calls, generated with ProDy 2.6.1 itself, and
serial numbers and coordinates read by gemmi for 5 mmCIF files that ProDy
2.6.1 reads incorrectly.
