"""RMSF B-factors and the structure written as ``averaged_trajectory.pdb``.

Two defects this guards against.  ``RMSF.results.rmsf`` is one value per *atom*;
zipping it with ``AtomGroup.residues`` silently truncates to the residue count, so
every residue took the RMSF of an atom belonging to one of the first residues.  And
each ``AnalysisBase.run()`` leaves the reader on the last frame, so the file written
afterwards was a last-frame snapshot rather than anything related to the average.

Both expectations are derived from the CSVs the function itself writes rather than
recomputed on a second universe: ``align.AverageStructure`` superimposes in place on
an in-memory trajectory, so a freshly built universe is not comparable.
"""

import os

import numpy as np
import pandas as pd
import pytest

from cosolvkit.analysis.structural.qc import rmsf_analysis

mda = pytest.importorskip("MDAnalysis")


N_RES = 4
ATOMS_PER_RES = 3
N_ATOMS = N_RES * ATOMS_PER_RES


def _build_universe():
    """A 4-residue, 12-atom universe over 5 frames.

    Frame 2 is the mean conformation exactly; the others are displaced symmetrically
    about it, so the frame closest to the average structure is neither the first nor
    the last.  Atoms of the same residue move by different amounts, so a per-atom and
    a per-residue RMSF are numerically distinguishable.
    """
    universe = mda.Universe.empty(
        n_atoms=N_ATOMS,
        n_residues=N_RES,
        atom_resindex=np.repeat(np.arange(N_RES), ATOMS_PER_RES),
        trajectory=True,
    )
    universe.add_TopologyAttr("names", ["CA", "CB", "CG"] * N_RES)
    universe.add_TopologyAttr("types", ["C"] * N_ATOMS)
    universe.add_TopologyAttr("elements", ["C"] * N_ATOMS)
    universe.add_TopologyAttr("masses", [12.0] * N_ATOMS)
    universe.add_TopologyAttr("resids", list(range(1, N_RES + 1)))
    universe.add_TopologyAttr("resnames", ["ALA"] * N_RES)
    universe.add_TopologyAttr("segids", ["A"])

    base = np.zeros((N_ATOMS, 3), dtype=np.float32)
    base[:, 0] = np.arange(N_ATOMS) * 3.0

    amplitude = np.tile([0.0, 1.0, 2.0], N_RES).astype(np.float32)
    coords = np.empty((5, N_ATOMS, 3), dtype=np.float32)
    for i, off in enumerate([-2.0, -1.0, 0.0, 1.0, 2.0]):
        frame = base.copy()
        frame[:, 1] += amplitude * off
        coords[i] = frame

    universe.load_new(coords, format=mda.coordinates.memory.MemoryReader)
    return universe


@pytest.mark.slow
def test_bfactors_are_per_residue_mean_rmsf(tmp_path):
    universe = _build_universe()
    rmsf_analysis(universe, str(tmp_path), avg_selection="all",
                  align_selection="name CA")

    per_atom = pd.read_csv(os.path.join(str(tmp_path), "rmsf_by_atom.csv"))["RMSF"].to_numpy()
    assert len(per_atom) == N_ATOMS
    expected = per_atom.reshape(N_RES, ATOMS_PER_RES).mean(axis=1)

    written = mda.Universe(os.path.join(str(tmp_path), "averaged_trajectory.pdb"))
    assert len(written.atoms) == N_ATOMS

    for residue, want in zip(written.residues, expected):
        # Every atom of a residue carries that residue's mean, not its own value.
        assert np.allclose(residue.atoms.tempfactors, want, atol=1e-2)

    # The RMSF must actually vary within a residue, or this test proves nothing.
    assert np.ptp(per_atom.reshape(N_RES, ATOMS_PER_RES), axis=1).min() > 0.1
    # zip() truncation would have given residue k the RMSF of atom k.
    assert not np.allclose(expected, per_atom[:N_RES], atol=1e-2)


@pytest.mark.slow
def test_writes_frame_closest_to_average_not_last_frame(tmp_path):
    universe = _build_universe()
    rmsf_analysis(universe, str(tmp_path), avg_selection="all",
                  align_selection="name CA")

    # Last column of rmsd_by_frame.csv is the groupselections RMSD to the average.
    rmsd = pd.read_csv(os.path.join(str(tmp_path), "rmsd_by_frame.csv"))
    closest = int(np.argmin(rmsd.iloc[:, -1].to_numpy()))
    assert closest != len(universe.trajectory) - 1, "fixture must not make the last frame the closest"

    written = mda.Universe(os.path.join(str(tmp_path), "averaged_trajectory.pdb"))

    universe.trajectory[closest]
    assert np.allclose(written.atoms.positions, universe.atoms.positions, atol=1e-2)

    universe.trajectory[-1]
    assert not np.allclose(written.atoms.positions, universe.atoms.positions, atol=1e-2)
