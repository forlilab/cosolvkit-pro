"""``save_pdb`` falls back to mmCIF when the system overflows the PDB record fields.

A PDB ATOM record has five columns for the atom serial number and four for the residue
sequence number.  Membrane systems and large cosolvent boxes pass both limits, and the
PDB writer wraps the numbers silently, so the file it produces cannot be mapped back to
the topology.  ``save_pdb`` writes mmCIF in that case and returns the path it used.

The limits are read off the class, so these tests lower them instead of building a
100k-atom topology.
"""

import logging
import os
import types

import pytest

openmm_app = pytest.importorskip("openmm.app")
from openmm import unit as openmmunit  # noqa: E402
from openmm import Vec3  # noqa: E402

from cosolvkit.cosolvent_system import CosolventSystem


def _tiny_topology(n_residues=2, atoms_per_residue=2):
    """An N-residue topology of carbon atoms in one chain, with matching positions."""
    topology = openmm_app.Topology()
    chain = topology.addChain()
    element = openmm_app.Element.getBySymbol("C")
    for _ in range(n_residues):
        residue = topology.addResidue("ALA", chain)
        # Distinct names: the PDB reader discards atoms that duplicate a name in a residue.
        for j in range(atoms_per_residue):
            topology.addAtom(f"C{j + 1}", element, residue)
    topology.setUnitCellDimensions(Vec3(5.0, 5.0, 5.0) * openmmunit.nanometer)

    n_atoms = n_residues * atoms_per_residue
    positions = [Vec3(0.1 * i, 0.1 * i, 0.1 * i) for i in range(n_atoms)] * openmmunit.nanometer
    return topology, positions


def _stub(max_atoms, max_residues):
    """``save_pdb`` only touches the logger and the two limits, so bind it to a stub."""
    return types.SimpleNamespace(
        logger=logging.getLogger("test_large_system_cif"),
        _PDB_MAX_ATOMS=max_atoms,
        _PDB_MAX_RESIDUES=max_residues,
    )


def test_small_system_still_written_as_pdb(tmp_path):
    topology, positions = _tiny_topology()
    out = os.path.join(str(tmp_path), "system.pdb")

    written = CosolventSystem.save_pdb(_stub(99999, 9999), topology, positions, out)

    assert written == out
    assert os.path.exists(out)
    assert openmm_app.PDBFile(out).topology.getNumAtoms() == topology.getNumAtoms()


def test_atom_overflow_falls_back_to_cif(tmp_path, caplog):
    topology, positions = _tiny_topology(n_residues=2, atoms_per_residue=2)
    out = os.path.join(str(tmp_path), "system.pdb")

    with caplog.at_level(logging.WARNING):
        written = CosolventSystem.save_pdb(_stub(3, 9999), topology, positions, out)

    assert written == os.path.join(str(tmp_path), "system.cif")
    assert os.path.exists(written)
    assert not os.path.exists(out), "the .pdb path must not also be written"
    assert "mmCIF" in caplog.text
    assert openmm_app.PDBxFile(written).topology.getNumAtoms() == topology.getNumAtoms()


def test_residue_overflow_falls_back_to_cif(tmp_path):
    topology, positions = _tiny_topology(n_residues=4, atoms_per_residue=1)
    out = os.path.join(str(tmp_path), "system.pdb")

    written = CosolventSystem.save_pdb(_stub(99999, 3), topology, positions, out)

    assert written.endswith(".cif")
    assert openmm_app.PDBxFile(written).topology.getNumResidues() == 4
