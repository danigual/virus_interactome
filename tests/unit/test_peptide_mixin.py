"""Tests for _PeptidePipelineMixin using a real two-chain ColabFold PDB fixture."""
import gc
import logging
import re
import shutil
import subprocess
import weakref
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from moleculekit.molecule import Molecule

from virus_interactome.interactome_analyzer import InteractomeAnalyzer

DATA = Path(__file__).parent.parent / "data"
COMPLEX_PDB = (
    DATA / "colabfold_dummy_example"
    / "pVI__protease_unrelaxed_rank_001_alphafold2_multimer_v3_model_3_seed_000.pdb"
)


@pytest.fixture
def complex_pdb(tmp_path):
    """Copy of the real pVI(chain A, 250 res)/protease(chain B, 204 res) complex."""
    dest = tmp_path / "complex.pdb"
    shutil.copy(COMPLEX_PDB, dest)
    return dest


# ---------------------------------------------------------------------------
# _get_candidate_clusters — axis convention (y = Chain A, x = Chain B), 1-based,
# legacy Cluster_ratio guard, and malformed PPI fallback
# ---------------------------------------------------------------------------

class TestGetCandidateClustersConvention:
    def test_v_pol_regression_x_is_chain_b_y_is_chain_a(self):
        """Real-data-shaped HAdV-5 V__pol (len A=368, len B=1198):
        x=[1007..1168] (Chain B = pol) > y=[2..13] (Chain A = V) ->
        Binder=B=pol 1008..1169, Peptide=A=V 3..14 (fails under old inverted code).
        """
        analyzer = InteractomeAnalyzer()
        analyzer._cluster_data = pd.DataFrame({
            "PPI": ["V__pol"],
            "path": ["/fake/V__pol.cif"],
            "cluster_id": [0],
            "cluster_ratio": [14.64],
            "x_len": [161], "y_len": [11],
            "x_min": [1007], "x_max": [1168],
            "y_min": [2], "y_max": [13],
        })
        result = analyzer._get_candidate_clusters(cluster_ratio_threshold=5.0, min_peptide_len=5)
        assert len(result) == 1
        row = result.iloc[0]
        assert row["Binder_chain"] == "B"
        assert row["Binder_name"] == "pol"
        assert row["Binder_start"] == 1008
        assert row["Binder_end"] == 1169
        assert row["Peptide_chain"] == "A"
        assert row["Peptide_name"] == "V"
        assert row["Peptide_start"] == 3
        assert row["Peptide_end"] == 14

    def test_e4_orf3_pvi_regression_y_longer_than_x(self):
        """Real-data-shaped HAdV-5 E4_ORF3__pVI (len A=116, len B=250):
        y=[48..109] (Chain A = E4_ORF3) > x=[231..237] (Chain B = pVI) ->
        Binder=A=E4_ORF3 49..110, Peptide=B=pVI 232..238 (fails under old inverted code).
        """
        analyzer = InteractomeAnalyzer()
        analyzer._cluster_data = pd.DataFrame({
            "PPI": ["E4_ORF3__pVI"],
            "path": ["/fake/E4_ORF3__pVI.cif"],
            "cluster_id": [0],
            "cluster_ratio": [10.17],
            "x_len": [6], "y_len": [61],
            "x_min": [231], "x_max": [237],
            "y_min": [48], "y_max": [109],
        })
        result = analyzer._get_candidate_clusters(cluster_ratio_threshold=5.0, min_peptide_len=5)
        assert len(result) == 1
        row = result.iloc[0]
        assert row["Binder_chain"] == "A"
        assert row["Binder_name"] == "E4_ORF3"
        assert row["Binder_start"] == 49
        assert row["Binder_end"] == 110
        assert row["Peptide_chain"] == "B"
        assert row["Peptide_name"] == "pVI"
        assert row["Peptide_start"] == 232
        assert row["Peptide_end"] == 238

    def test_equal_lengths_assigns_chain_b_as_binder(self):
        """x_len == y_len follows x_len >= y_len -> Binder=B, Peptide=A, 1-based."""
        analyzer = InteractomeAnalyzer()
        analyzer._cluster_data = pd.DataFrame({
            "PPI": ["ProtA__ProtB"],
            "path": ["/fake/eq.cif"],
            "cluster_id": [0],
            "cluster_ratio": [8.0],
            "x_len": [10], "y_len": [10],
            "x_min": [0], "x_max": [9],
            "y_min": [20], "y_max": [29],
        })
        result = analyzer._get_candidate_clusters(cluster_ratio_threshold=5.0, min_peptide_len=5)
        assert len(result) == 1
        row = result.iloc[0]
        assert row["Binder_chain"] == "B"
        assert row["Binder_name"] == "ProtB"
        assert row["Binder_start"] == 1
        assert row["Binder_end"] == 10
        assert row["Peptide_chain"] == "A"
        assert row["Peptide_name"] == "ProtA"
        assert row["Peptide_start"] == 21
        assert row["Peptide_end"] == 30

    def test_legacy_uppercase_cluster_ratio_raises_value_error(self):
        """Pre-59fc72c CSVs with uppercase 'Cluster_ratio' (no 'cluster_ratio') must raise ValueError."""
        analyzer = InteractomeAnalyzer()
        analyzer._cluster_data = pd.DataFrame({
            "PPI": ["ProtA__ProtB"],
            "path": ["/fake/legacy.cif"],
            "cluster_id": [0],
            "Cluster_ratio": [10.0],
            "x_len": [50], "y_len": [5],
            "x_min": [0], "x_max": [49],
            "y_min": [10], "y_max": [14],
        })
        with pytest.raises(ValueError, match="Cluster_ratio"):
            analyzer._get_candidate_clusters(cluster_ratio_threshold=5.0, min_peptide_len=5)


class TestGetCandidateClustersMalformedPPI:
    def test_ppi_without_separator_fallback(self):
        analyzer = InteractomeAnalyzer()
        # y_len > x_len -> Binder = Chain A = "SingleProtein", Peptide = Chain B = ""
        analyzer._cluster_data = pd.DataFrame({
            "PPI": ["SingleProtein"],
            "path": ["/fake/m.cif"],
            "cluster_id": [0],
            "cluster_ratio": [10.0],
            "x_len": [5], "y_len": [50],
            "x_min": [0], "x_max": [4],
            "y_min": [0], "y_max": [49],
        })
        result = analyzer._get_candidate_clusters(cluster_ratio_threshold=7.0, min_peptide_len=5)
        assert len(result) == 1
        assert result.iloc[0]["Binder_chain"] == "A"
        assert result.iloc[0]["Binder_name"] == "SingleProtein"
        assert result.iloc[0]["Peptide_chain"] == "B"
        assert result.iloc[0]["Peptide_name"] == ""
        assert result.iloc[0]["Binder_start"] == 1
        assert result.iloc[0]["Binder_end"] == 50
        assert result.iloc[0]["Peptide_start"] == 1
        assert result.iloc[0]["Peptide_end"] == 5


# ---------------------------------------------------------------------------
# _curate_protein_peptide_models
# ---------------------------------------------------------------------------

class TestCurateProteinPeptideModels:
    def test_no_swap_keeps_chain_assignment(self, complex_pdb):
        analyzer = InteractomeAnalyzer()
        row = pd.Series({"path": str(complex_pdb), "Peptide_chain": "B",
                          "Peptide_start": 10, "Peptide_end": 50})
        mol = analyzer._curate_protein_peptide_models(row)
        assert set(np.unique(mol.chain)) == {"A", "B"}
        assert mol.resid[mol.chain == "A"].max() == 250
        assert mol.resid[mol.chain == "B"].min() >= 10
        assert mol.resid[mol.chain == "B"].max() <= 50

    def test_swap_when_peptide_is_chain_a(self, complex_pdb):
        analyzer = InteractomeAnalyzer()
        row = pd.Series({"path": str(complex_pdb), "Peptide_chain": "A",
                          "Peptide_start": 10, "Peptide_end": 50})
        mol = analyzer._curate_protein_peptide_models(row)
        # Original chain B (204 res) becomes the binder (new chain A), kept whole
        assert mol.resid[mol.chain == "A"].max() == 204
        # Original chain A (peptide) becomes chain B, filtered to the interface range
        assert mol.resid[mol.chain == "B"].min() >= 10
        assert mol.resid[mol.chain == "B"].max() <= 50

    def test_zero_based_to_one_based_slicing_from_candidate_clusters(self, complex_pdb):
        """y_min=0 (0-based) becomes Peptide_start=1 (1-based) so residue 1 is included."""
        analyzer = InteractomeAnalyzer()
        analyzer._cluster_data = pd.DataFrame({
            "PPI": ["pVI__protease"],
            "path": [str(complex_pdb)],
            "cluster_id": [0],
            "cluster_ratio": [10.0],
            "x_len": [50], "y_len": [10],
            "x_min": [0], "x_max": [49],
            "y_min": [0], "y_max": [9],
        })
        candidates = analyzer._get_candidate_clusters(cluster_ratio_threshold=5.0, min_peptide_len=5)
        row = candidates.iloc[0]
        assert row["Peptide_chain"] == "A"
        assert row["Peptide_start"] == 1
        assert row["Peptide_end"] == 10

        mol = analyzer._curate_protein_peptide_models(row)
        pep_resids = np.unique(mol.resid[mol.chain == "B"])
        assert pep_resids.tolist() == list(range(1, 11))

    def test_swap_with_existing_chain_c_does_not_corrupt_chains(self, complex_pdb, tmp_path):
        """When Chain C already exists in the PDB, A<->B swap must not merge C into B."""
        orig = Molecule(str(complex_pdb))
        expected_binder_atoms = int(np.sum(orig.chain == "B"))
        expected_peptide_atoms = int(
            np.sum((orig.chain == "A") & (orig.resid >= 10) & (orig.resid <= 50))
        )

        # Append a Chain C with overlapping resids 10..50
        chain_c = orig.copy()
        chain_c.filter("chain A and resid 10 to 50")
        chain_c.set("chain", "C")
        three_chain = orig.copy()
        three_chain.append(chain_c)
        three_chain_pdb = tmp_path / "three_chain.pdb"
        three_chain.write(str(three_chain_pdb))

        analyzer = InteractomeAnalyzer()
        row = pd.Series({
            "path": str(three_chain_pdb),
            "Peptide_chain": "A",
            "Peptide_start": 10,
            "Peptide_end": 50,
        })
        mol = analyzer._curate_protein_peptide_models(row)

        assert set(np.unique(mol.chain)) == {"A", "B"}
        assert int(np.sum(mol.chain == "A")) == expected_binder_atoms
        # Chain C atoms must NOT have been merged into Chain B during the swap
        assert int(np.sum(mol.chain == "B")) == expected_peptide_atoms
        assert np.unique(mol.resid[mol.chain == "B"]).tolist() == list(range(10, 51))

    def test_swap_raises_when_all_34_temp_chain_ids_occupied(self, complex_pdb, tmp_path):
        """Raises ValueError if all 34 candidate single-char temp chain IDs are occupied."""
        base = Molecule(str(complex_pdb))
        one_res = base.copy()
        one_res.filter("chain A and resid 1")
        crowded = one_res.copy()
        for ch in "BCDEFGHIJKLMNOPQRSTUVWXYZ0123456789":
            part = one_res.copy()
            part.set("chain", ch)
            crowded.append(part)
        crowded_pdb = tmp_path / "crowded_36_chains.pdb"
        crowded.write(str(crowded_pdb))

        analyzer = InteractomeAnalyzer()
        row = pd.Series({
            "path": str(crowded_pdb),
            "Peptide_chain": "A",
            "Peptide_start": 1,
            "Peptide_end": 1,
        })
        with pytest.raises(ValueError):
            analyzer._curate_protein_peptide_models(row)


# ---------------------------------------------------------------------------
# _get_reference_structure_for_binder
# ---------------------------------------------------------------------------

class TestGetReferenceStructureForBinder:
    def test_empty_structs_raises_value_error(self):
        analyzer = InteractomeAnalyzer()
        with pytest.raises(ValueError):
            analyzer._get_reference_structure_for_binder([])

    def test_selects_highest_plddt_and_filters_high_confidence(self, complex_pdb, tmp_path):
        analyzer = InteractomeAnalyzer()
        # struct2 has chain A pLDDT boosted to 90 -> highest median, all residues > 70
        mol2 = Molecule(str(complex_pdb))
        mol2.set("beta", 90.0, "chain A")
        struct2 = tmp_path / "struct2.pdb"
        mol2.write(str(struct2))

        ref = analyzer._get_reference_structure_for_binder([str(complex_pdb), str(struct2)])
        assert set(np.unique(ref.chain)) == {"A"}
        assert len(np.unique(ref.resid)) == 250

    def test_no_high_confidence_residues_returns_full_chain(self, complex_pdb, tmp_path, caplog):
        analyzer = InteractomeAnalyzer()
        mol = Molecule(str(complex_pdb))
        mol.set("beta", 50.0, "chain A")
        struct = tmp_path / "lowconf.pdb"
        mol.write(str(struct))

        caplog.set_level(logging.WARNING)
        ref = analyzer._get_reference_structure_for_binder([str(struct)])
        assert "No high-confidence residues" in caplog.text
        assert set(np.unique(ref.chain)) == {"A"}
        assert len(np.unique(ref.resid)) == 250

    def test_streams_pdbs_without_holding_all_molecules_in_memory(
        self, complex_pdb, tmp_path, monkeypatch
    ):
        """Streams PDBs one by one (O(1) RAM) instead of holding all Molecule instances at once."""
        structs = []
        for idx, beta in enumerate([60.0, 75.0, 95.0, 80.0, 65.0, 70.0]):
            mol = Molecule(str(complex_pdb))
            mol.set("beta", beta, "chain A")
            p = tmp_path / f"struct_{idx}.pdb"
            mol.write(str(p))
            structs.append(str(p))

        live_refs = []
        max_live = [0]

        class _TrackedMolecule(Molecule):
            def __init__(self, *args, **kwargs):
                gc.collect()
                super().__init__(*args, **kwargs)
                live_refs.append(weakref.ref(self))
                live_now = sum(1 for r in live_refs if r() is not None)
                if live_now > max_live[0]:
                    max_live[0] = live_now

        monkeypatch.setattr("virus_interactome._peptide_mixin.Molecule", _TrackedMolecule)
        analyzer = InteractomeAnalyzer()
        ref = analyzer._get_reference_structure_for_binder(structs)

        assert set(np.unique(ref.chain)) == {"A"}
        assert np.median(ref.beta) == pytest.approx(95.0)
        # Streaming keeps O(1) Molecule instances alive (list comprehension holds all 6)
        assert max_live[0] <= 3


# ---------------------------------------------------------------------------
# _create_binder_alignments
# ---------------------------------------------------------------------------

class TestCreateBinderAlignments:
    def test_aligns_to_reference_chain_a(self, complex_pdb):
        analyzer = InteractomeAnalyzer()
        ref_mol = Molecule(str(complex_pdb))
        ref_mol.filter("chain A")

        aligned = analyzer._create_binder_alignments(str(complex_pdb), ref_mol)
        assert set(np.unique(aligned.chain)) == {"A", "B"}
        assert len(np.unique(aligned.resid[aligned.chain == "A"])) == 250

    def test_reference_as_path_string(self, complex_pdb):
        analyzer = InteractomeAnalyzer()
        ref_path = str(complex_pdb)
        aligned = analyzer._create_binder_alignments(str(complex_pdb), ref_path)
        assert set(np.unique(aligned.chain)) == {"A", "B"}

    def test_aligns_on_ca_when_sidechain_atom_missing_in_target(self, complex_pdb, tmp_path):
        """Deleting a non-CA sidechain atom from target Chain A must not crash CA alignment."""
        mol = Molecule(str(complex_pdb))
        # Find a real non-CA atom in Chain A (prefer CB on resid 5 if present, else first CB/non-CA)
        cb_mask = (mol.chain == "A") & (mol.name == "CB")
        if np.any(cb_mask):
            drop_resid = int(mol.resid[cb_mask][0])
            drop_name = "CB"
        else:
            non_ca = (mol.chain == "A") & (mol.name != "CA")
            drop_resid = int(mol.resid[non_ca][0])
            drop_name = str(mol.name[non_ca][0])

        mol.filter(f"not (chain A and resid {drop_resid} and name {drop_name})")
        target_pdb = tmp_path / "missing_sidechain.pdb"
        mol.write(str(target_pdb))

        ref_mol = Molecule(str(complex_pdb))
        ref_mol.filter("chain A")

        analyzer = InteractomeAnalyzer()
        aligned = analyzer._create_binder_alignments(str(target_pdb), ref_mol)
        assert set(np.unique(aligned.chain)) == {"A", "B"}
        assert len(np.unique(aligned.resid[aligned.chain == "A"])) == 250

    def test_two_chain_reference_uses_only_chain_a_resids(self, complex_pdb, tmp_path):
        """When reference_model has both Chain A (1..20) and Chain B (1..204),
        only Chain A resids are used for alignment."""
        ref_mol = Molecule(str(complex_pdb))
        ref_mol.filter("(chain A and resid 1 to 20) or chain B")
        ref_2chain_pdb = tmp_path / "ref_2chain.pdb"
        ref_mol.write(str(ref_2chain_pdb))

        analyzer = InteractomeAnalyzer()
        aligned = analyzer._create_binder_alignments(str(complex_pdb), str(ref_2chain_pdb))
        assert set(np.unique(aligned.chain)) == {"A", "B"}
        assert np.unique(aligned.resid[aligned.chain == "A"]).tolist() == list(range(1, 21))

    def test_partial_chain_a_overlap_intersects_both_structures(self, complex_pdb, tmp_path):
        """When reference (1..30) and target (11..40) only partially overlap on Chain A,
        alignment intersects both and keeps common Chain A resids 11..30 plus Chain B."""
        ref_mol = Molecule(str(complex_pdb))
        ref_mol.filter("chain A and resid 1 to 30")

        target_mol = Molecule(str(complex_pdb))
        target_mol.filter("(chain A and resid 11 to 40) or chain B")
        target_pdb = tmp_path / "partial_overlap.pdb"
        target_mol.write(str(target_pdb))

        analyzer = InteractomeAnalyzer()
        aligned = analyzer._create_binder_alignments(str(target_pdb), ref_mol)
        assert set(np.unique(aligned.chain)) == {"A", "B"}
        assert np.unique(aligned.resid[aligned.chain == "A"]).tolist() == list(range(11, 31))

    def test_no_common_chain_a_ca_residues_raises_value_error(self, complex_pdb, tmp_path):
        """Disjoint Chain A residue numbers between reference and target raise ValueError."""
        ref_mol = Molecule(str(complex_pdb))
        ref_mol.filter("chain A and resid 1 to 10")

        target_mol = Molecule(str(complex_pdb))
        target_mol.filter("(chain A and resid 20 to 30) or chain B")
        target_pdb = tmp_path / "disjoint.pdb"
        target_mol.write(str(target_pdb))

        analyzer = InteractomeAnalyzer()
        with pytest.raises(ValueError):
            analyzer._create_binder_alignments(str(target_pdb), ref_mol)

    def test_overlapping_resids_without_ca_atoms_raises_value_error(self, complex_pdb, tmp_path):
        """Overlapping Chain A resids that lack CA atoms raise ValueError."""
        ref_mol = Molecule(str(complex_pdb))
        ref_mol.filter("chain A and resid 1 to 10")

        target_mol = Molecule(str(complex_pdb))
        target_mol.filter("(chain A and resid 1 to 10 and not name CA) or chain B")
        target_pdb = tmp_path / "no_ca.pdb"
        target_mol.write(str(target_pdb))

        analyzer = InteractomeAnalyzer()
        with pytest.raises(ValueError):
            analyzer._create_binder_alignments(str(target_pdb), ref_mol)

    def test_invalid_reference_type_raises(self, complex_pdb):
        analyzer = InteractomeAnalyzer()
        with pytest.raises(ValueError, match="reference_model"):
            analyzer._create_binder_alignments(str(complex_pdb), 12345)


# ---------------------------------------------------------------------------
# cluster_protein_peptides
# ---------------------------------------------------------------------------

class TestClusterProteinPeptides:
    def test_no_chain_b_atoms_returns_empty(self, complex_pdb, tmp_path, caplog):
        analyzer = InteractomeAnalyzer()
        mol = Molecule(str(complex_pdb))
        mol.filter("chain A")
        chain_a_only = tmp_path / "chainA.pdb"
        mol.write(str(chain_a_only))

        caplog.set_level(logging.WARNING)
        df, info = analyzer.cluster_protein_peptides([str(chain_a_only)], str(chain_a_only))
        assert df.empty
        assert info["cluster_labels"].size == 0
        assert info["peptide_centers"].size == 0
        assert "no Chain B CA atoms" in caplog.text

    def test_clusters_two_identical_models(self, complex_pdb):
        analyzer = InteractomeAnalyzer()
        ref_mol = Molecule(str(complex_pdb))
        ref_mol.filter("chain A")

        df, info = analyzer.cluster_protein_peptides(
            [str(complex_pdb), str(complex_pdb)], ref_mol, eps=50, min_samples=1
        )
        assert len(df) == 1
        assert df.iloc[0]["Cluster_label"] == 0
        assert info["cluster_labels"].tolist() == [0, 0]
        assert info["peptide_centers"].shape == (2, 3)

    def test_all_noise_returns_empty_df_with_expected_columns(self, complex_pdb):
        """When DBSCAN assigns -1 to every model, results_df is empty with expected columns
        while extra_info['cluster_labels'] still records -1."""
        analyzer = InteractomeAnalyzer()
        ref_mol = Molecule(str(complex_pdb))
        ref_mol.filter("chain A")

        df, info = analyzer.cluster_protein_peptides(
            [str(complex_pdb), str(complex_pdb)], ref_mol, eps=1.0, min_samples=5
        )
        assert df.empty
        assert list(df.columns) == ["Cluster_label", "Center_X", "Center_Y", "Center_Z", "Residues"]
        assert info["cluster_labels"].tolist() == [-1, -1]

    def test_noise_label_excluded_from_results_df_when_mixed(self, complex_pdb, tmp_path):
        """DBSCAN noise (-1) is omitted from results_df while real clusters (>= 0) are kept."""
        far_mol = Molecule(str(complex_pdb))
        far_mol.coords[far_mol.chain == "B"] += 150.0
        far_pdb = tmp_path / "far_peptide.pdb"
        far_mol.write(str(far_pdb))

        ref_mol = Molecule(str(complex_pdb))
        ref_mol.filter("chain A")

        analyzer = InteractomeAnalyzer()
        df, info = analyzer.cluster_protein_peptides(
            [str(complex_pdb), str(complex_pdb), str(far_pdb)],
            ref_mol, eps=5.0, min_samples=2,
        )
        assert info["cluster_labels"].tolist() == [0, 0, -1]
        assert df["Cluster_label"].tolist() == [0]
        assert -1 not in df["Cluster_label"].values

    def test_missing_chain_b_model_gets_nan_center(self, complex_pdb, tmp_path):
        """A model lacking Chain B CA atoms gets [nan, nan, nan] (not [0, 0, 0]) in peptide_centers."""
        mol = Molecule(str(complex_pdb))
        mol.filter("chain A")
        chain_a_only = tmp_path / "chainA_only.pdb"
        mol.write(str(chain_a_only))

        ref_mol = Molecule(str(complex_pdb))
        ref_mol.filter("chain A")

        analyzer = InteractomeAnalyzer()
        df, info = analyzer.cluster_protein_peptides(
            [str(complex_pdb), str(chain_a_only)], ref_mol, eps=50.0, min_samples=1
        )
        assert info["peptide_centers"].shape == (2, 3)
        assert np.all(np.isfinite(info["peptide_centers"][0]))
        assert np.all(np.isnan(info["peptide_centers"][1]))
        assert info["cluster_labels"][0] == 0
        assert info["cluster_labels"][1] == -1

    def test_invalid_reference_type_raises(self, complex_pdb):
        analyzer = InteractomeAnalyzer()
        with pytest.raises(ValueError, match="reference_model"):
            analyzer.cluster_protein_peptides([str(complex_pdb)], 12345)


# ---------------------------------------------------------------------------
# _create_chimera_session
# ---------------------------------------------------------------------------

class TestCreateChimeraSession:
    @pytest.fixture
    def ppi_and_cluster_info(self, tmp_path):
        binder_dir = tmp_path / "prot_peptide" / "pVI"
        (binder_dir / "filtered").mkdir(parents=True)
        ppi_data = pd.DataFrame({
            "Binder_name": ["pVI", "pVI"],
            "filtered_path": [
                str(binder_dir / "filtered" / "m0.pdb"),
                str(binder_dir / "filtered" / "m1.pdb"),
            ],
            "PPI": ["pVI__protease_0_0", "pVI__protease_1_0"],
            "Cluster_info": [0, -1],
            "Center_X": [1.0, 2.0],
            "Center_Y": [1.0, 2.0],
            "Center_Z": [1.0, 2.0],
        })
        cluster_info = pd.DataFrame({
            "Cluster_label": [0, -1],
            "Center_X": [1.0, 0.0],
            "Center_Y": [1.0, 0.0],
            "Center_Z": [1.0, 0.0],
            "Residues": [np.array([1, 2, 3]), np.array([])],
        })
        return binder_dir, ppi_data, cluster_info

    def test_writes_script_and_handles_missing_chimerax(self, tmp_path, complex_pdb, caplog,
                                                          ppi_and_cluster_info):
        binder_dir, ppi_data, cluster_info = ppi_and_cluster_info
        analyzer = InteractomeAnalyzer(output_path=tmp_path)

        caplog.set_level(logging.ERROR)
        with patch("virus_interactome._peptide_mixin.subprocess.run", side_effect=FileNotFoundError):
            analyzer._create_chimera_session(ppi_data, str(complex_pdb), cluster_info)

        script = binder_dir / "pVI_peptide_binding.cxc"
        content = script.read_text()
        assert "open \"" in content
        assert "Cluster_1" in content
        assert "Unclassified" in content
        assert "ChimeraX executable not found" in caplog.text

    def test_called_process_error_logged(self, tmp_path, complex_pdb, caplog,
                                           ppi_and_cluster_info):
        binder_dir, ppi_data, cluster_info = ppi_and_cluster_info
        analyzer = InteractomeAnalyzer(output_path=tmp_path)

        caplog.set_level(logging.ERROR)
        with patch("virus_interactome._peptide_mixin.subprocess.run",
                    side_effect=subprocess.CalledProcessError(1, "chimerax")):
            analyzer._create_chimera_session(ppi_data, str(complex_pdb), cluster_info)

        assert "ChimeraX execution failed" in caplog.text

    def test_empty_residues_does_not_emit_invalid_color_command(self, tmp_path, complex_pdb):
        binder_dir = tmp_path / "prot_peptide" / "pVI"
        (binder_dir / "filtered").mkdir(parents=True)
        ppi_data = pd.DataFrame({
            "Binder_name": ["pVI"],
            "filtered_path": [str(binder_dir / "filtered" / "m0.pdb")],
            "aligned_path": [str(binder_dir / "aligned" / "m0.pdb")],
            "PPI": ["pVI__protease_0_0"],
            "Cluster_info": [0],
            "Center_X": [1.0], "Center_Y": [2.0], "Center_Z": [3.0],
        })
        cluster_info = pd.DataFrame({
            "Cluster_label": [0],
            "Center_X": [1.0], "Center_Y": [2.0], "Center_Z": [3.0],
            "Residues": [np.array([])],
        })
        analyzer = InteractomeAnalyzer(output_path=tmp_path)
        with patch("virus_interactome._peptide_mixin.subprocess.run"):
            analyzer._create_chimera_session(ppi_data, str(complex_pdb), cluster_info)

        content = (binder_dir / "pVI_peptide_binding.cxc").read_text()
        assert "color #1:" not in content
        assert "color #1: " not in content

    def test_colors_are_quoted_on_all_commands(self, tmp_path, complex_pdb):
        """All residue color, peptide color, and shape sphere color commands quote color names."""
        binder_dir = tmp_path / "prot_peptide" / "pVI"
        (binder_dir / "filtered").mkdir(parents=True)
        # Create several clusters to exercise multi-word color names in the palette
        n_clusters = 6
        ppi_data = pd.DataFrame({
            "Binder_name": ["pVI"] * (n_clusters + 1),
            "filtered_path": [
                str(binder_dir / "filtered" / f"m{i}.pdb") for i in range(n_clusters + 1)
            ],
            "aligned_path": [
                str(binder_dir / "aligned" / f"m{i}.pdb") for i in range(n_clusters + 1)
            ],
            "PPI": [f"pVI__protease_{i}_0" for i in range(n_clusters + 1)],
            "Cluster_info": list(range(n_clusters)) + [-1],
            "Center_X": [float(i) for i in range(n_clusters + 1)],
            "Center_Y": [float(i) for i in range(n_clusters + 1)],
            "Center_Z": [float(i) for i in range(n_clusters + 1)],
        })
        cluster_info = pd.DataFrame({
            "Cluster_label": list(range(n_clusters)),
            "Center_X": [float(i) for i in range(n_clusters)],
            "Center_Y": [float(i) for i in range(n_clusters)],
            "Center_Z": [float(i) for i in range(n_clusters)],
            "Residues": [np.array([i + 1, i + 2]) for i in range(n_clusters)],
        })
        analyzer = InteractomeAnalyzer(output_path=tmp_path)
        with patch("virus_interactome._peptide_mixin.subprocess.run"):
            analyzer._create_chimera_session(ppi_data, str(complex_pdb), cluster_info)

        lines = (binder_dir / "pVI_peptide_binding.cxc").read_text().splitlines()
        res_color_lines = [l for l in lines if l.startswith("color #1:")]
        pep_color_lines = [
            l for l in lines if re.match(r"^color #(?!1(?:\s|:|$))\d+", l)
        ]
        sphere_lines = [l for l in lines if l.startswith("shape sphere ")]

        assert len(res_color_lines) == n_clusters
        assert len(pep_color_lines) == n_clusters + 1
        assert len(sphere_lines) == 2 * n_clusters + 1

        for line in res_color_lines:
            assert re.match(r'^color #1:\S+ "[^"]+"$', line), f"Unquoted color in: {line}"
        for line in pep_color_lines:
            assert re.match(r'^color #\S+ "[^"]+"$', line), f"Unquoted color in: {line}"
        for line in sphere_lines:
            assert re.search(r'\bcolor "[^"]+"', line), f"Unquoted sphere color in: {line}"

    def test_save_path_with_spaces_is_quoted(self, tmp_path, complex_pdb):
        spaced_out = tmp_path / "my output dir"
        binder_dir = spaced_out / "prot_peptide" / "pVI"
        (binder_dir / "filtered").mkdir(parents=True)
        ppi_data = pd.DataFrame({
            "Binder_name": ["pVI"],
            "filtered_path": [str(binder_dir / "filtered" / "m0.pdb")],
            "aligned_path": [str(binder_dir / "aligned" / "m0.pdb")],
            "PPI": ["pVI__protease_0_0"],
            "Cluster_info": [0],
            "Center_X": [1.0], "Center_Y": [2.0], "Center_Z": [3.0],
        })
        cluster_info = pd.DataFrame({
            "Cluster_label": [0],
            "Center_X": [1.0], "Center_Y": [2.0], "Center_Z": [3.0],
            "Residues": [np.array([1, 2])],
        })
        analyzer = InteractomeAnalyzer(output_path=spaced_out)
        with patch("virus_interactome._peptide_mixin.subprocess.run"):
            analyzer._create_chimera_session(ppi_data, str(complex_pdb), cluster_info)

        content = (binder_dir / "pVI_peptide_binding.cxc").read_text()
        expected_save = f'save "{binder_dir / "pVI_peptide_binding.cxs"}"'
        assert expected_save in content

    def test_nan_centers_do_not_emit_shape_sphere(self, tmp_path, complex_pdb):
        binder_dir = tmp_path / "prot_peptide" / "pVI"
        (binder_dir / "filtered").mkdir(parents=True)
        ppi_data = pd.DataFrame({
            "Binder_name": ["pVI", "pVI", "pVI"],
            "filtered_path": [
                str(binder_dir / "filtered" / "m0.pdb"),
                str(binder_dir / "filtered" / "m1.pdb"),
                str(binder_dir / "filtered" / "m2.pdb"),
            ],
            "aligned_path": [
                str(binder_dir / "aligned" / "m0.pdb"),
                str(binder_dir / "aligned" / "m1.pdb"),
                str(binder_dir / "aligned" / "m2.pdb"),
            ],
            "PPI": ["pVI__protease_0_0", "pVI__protease_1_0", "pVI__protease_2_0"],
            "Cluster_info": [0, -1, -1],
            # m0 finite, m1 all-NaN, m2 partial-NaN
            "Center_X": [1.0, np.nan, 4.0],
            "Center_Y": [2.0, np.nan, np.nan],
            "Center_Z": [3.0, np.nan, 6.0],
        })
        cluster_info = pd.DataFrame({
            "Cluster_label": [0, 1],
            "Center_X": [np.nan, 10.0],
            "Center_Y": [np.nan, np.nan],
            "Center_Z": [np.nan, 30.0],
            "Residues": [np.array([1, 2]), np.array([3, 4])],
        })
        analyzer = InteractomeAnalyzer(output_path=tmp_path)
        with patch("virus_interactome._peptide_mixin.subprocess.run"):
            analyzer._create_chimera_session(ppi_data, str(complex_pdb), cluster_info)

        lines = (binder_dir / "pVI_peptide_binding.cxc").read_text().splitlines()
        sphere_lines = [l for l in lines if l.startswith("shape sphere")]
        # Unclassified group (-1, sub-id 1) emitted zero spheres -> must not rename #4.1
        assert "rename #4.1 Unclassified_Center_of_mass" not in lines
        assert "rename #4.2 Cluster_1_Center_of_mass" in lines
        assert "rename #4 Peptide_centers" in lines
        # Only the single finite peptide row (m0) emits a sphere; all-NaN and partial-NaN rows are skipped
        assert len(sphere_lines) == 1
        assert "1.0,2.0,3.0" in sphere_lines[0]
        assert "nan" not in sphere_lines[0].lower()

    def test_uses_explicit_aligned_path_without_overwriting(self, tmp_path, complex_pdb):
        """When ppi_data already has an 'aligned_path' column, it is used verbatim."""
        binder_dir = tmp_path / "prot_peptide" / "pVI"
        (binder_dir / "filtered").mkdir(parents=True)
        custom_aligned = str(tmp_path / "custom_aligned_dir" / "custom_m0.pdb")
        ppi_data = pd.DataFrame({
            "Binder_name": ["pVI"],
            "filtered_path": [str(binder_dir / "filtered" / "m0.pdb")],
            "aligned_path": [custom_aligned],
            "PPI": ["pVI__protease_0_0"],
            "Cluster_info": [0],
            "Center_X": [1.0], "Center_Y": [2.0], "Center_Z": [3.0],
        })
        cluster_info = pd.DataFrame({
            "Cluster_label": [0],
            "Center_X": [1.0], "Center_Y": [2.0], "Center_Z": [3.0],
            "Residues": [np.array([1, 2])],
        })
        analyzer = InteractomeAnalyzer(output_path=tmp_path)
        with patch("virus_interactome._peptide_mixin.subprocess.run"):
            analyzer._create_chimera_session(ppi_data, str(complex_pdb), cluster_info)

        content = (binder_dir / "pVI_peptide_binding.cxc").read_text()
        assert f'open "{custom_aligned}"' in content
        assert ppi_data["aligned_path"].iloc[0] == custom_aligned

    def test_fallback_aligned_path_safe_when_output_path_contains_filtered(
        self, tmp_path, complex_pdb
    ):
        """Without aligned_path column, fallback uses Path construction, not .replace('filtered', 'aligned')."""
        filtered_out = tmp_path / "filtered_run"
        binder_dir = filtered_out / "prot_peptide" / "pVI"
        (binder_dir / "filtered").mkdir(parents=True)
        ppi_data = pd.DataFrame({
            "Binder_name": ["pVI"],
            "filtered_path": [str(binder_dir / "filtered" / "m0.pdb")],
            "PPI": ["pVI__protease_0_0"],
            "Cluster_info": [0],
            "Center_X": [1.0], "Center_Y": [2.0], "Center_Z": [3.0],
        })
        cluster_info = pd.DataFrame({
            "Cluster_label": [0],
            "Center_X": [1.0], "Center_Y": [2.0], "Center_Z": [3.0],
            "Residues": [np.array([1, 2])],
        })
        analyzer = InteractomeAnalyzer(output_path=filtered_out)
        with patch("virus_interactome._peptide_mixin.subprocess.run"):
            analyzer._create_chimera_session(ppi_data, str(complex_pdb), cluster_info)

        content = (binder_dir / "pVI_peptide_binding.cxc").read_text()
        assert str(binder_dir / "aligned" / "m0.pdb") in content
        assert "aligned_run" not in content


# ---------------------------------------------------------------------------
# analyze_peptide_proteins_pairs (full pipeline, end-to-end with real structures)
# ---------------------------------------------------------------------------

class TestAnalyzePeptideProteinsPairs:
    @pytest.fixture
    def two_model_cluster_data(self, complex_pdb):
        """y_len > x_len (y = Chain A = pVI, x = Chain B = protease) ->
        Binder=pVI(chain A, 1..250), Peptide=protease(chain B, 10..50)."""
        return pd.DataFrame({
            "PPI": ["pVI__protease", "pVI__protease"],
            "path": [str(complex_pdb), str(complex_pdb)],
            "model_num": [0, 1],
            "cluster_id": [0, 0],
            "cluster_ratio": [10.0, 10.0],
            "x_len": [5, 5], "y_len": [50, 50],
            "x_min": [9, 9], "x_max": [49, 49],
            "y_min": [0, 0], "y_max": [249, 249],
        })

    def test_full_pipeline_creates_outputs_and_populates_binder_data(
        self, tmp_path, two_model_cluster_data
    ):
        analyzer = InteractomeAnalyzer(output_path=tmp_path)
        analyzer._cluster_data = two_model_cluster_data

        with patch("virus_interactome._peptide_mixin.subprocess.run") as mock_run:
            analyzer.analyze_peptide_proteins_pairs(
                eps=50, min_samples=1, cluster_ratio_threshold=7.0, min_peptide_len=5
            )
        mock_run.assert_called_once()

        out = tmp_path / "prot_peptide" / "pVI"
        assert (out / "reference_pVI.pdb").exists()
        assert (out / "filtered" / "pVI__protease_0_0.pdb").exists()
        assert (out / "aligned" / "pVI__protease_0_0.pdb").exists()
        assert (out / "pVI_peptide_binding.cxc").exists()

        binder_csv = tmp_path / "peptide_binder_info.csv"
        assert binder_csv.exists()
        binder_df = pd.read_csv(binder_csv)
        assert (binder_df["Binder"] == "pVI").all()
        assert analyzer.binder_data is not None
        assert len(analyzer.binder_data) == len(binder_df)
        assert (analyzer.binder_data["Binder"] == "pVI").all()

    def test_output_path_containing_filtered_not_corrupted(
        self, tmp_path, two_model_cluster_data
    ):
        out_dir = tmp_path / "filtered_run"
        analyzer = InteractomeAnalyzer(output_path=out_dir)
        analyzer._cluster_data = two_model_cluster_data

        with patch("virus_interactome._peptide_mixin.subprocess.run") as mock_run:
            analyzer.analyze_peptide_proteins_pairs(
                eps=50, min_samples=1, cluster_ratio_threshold=7.0, min_peptide_len=5
            )
        mock_run.assert_called_once()

        binder_dir = out_dir / "prot_peptide" / "pVI"
        assert (binder_dir / "aligned" / "pVI__protease_0_0.pdb").exists()
        assert not (tmp_path / "aligned_run").exists()
        cxc_text = (binder_dir / "pVI_peptide_binding.cxc").read_text()
        assert "filtered_run" in cxc_text
        assert "aligned_run" not in cxc_text

    def test_second_run_reuses_existing_files(self, tmp_path, two_model_cluster_data, caplog):
        """overwrite=False (default) keeps cached filtered, reference, and aligned PDBs untouched."""
        analyzer = InteractomeAnalyzer(output_path=tmp_path)
        analyzer._cluster_data = two_model_cluster_data

        with patch("virus_interactome._peptide_mixin.subprocess.run"):
            analyzer.analyze_peptide_proteins_pairs(
                eps=50, min_samples=1, cluster_ratio_threshold=7.0, min_peptide_len=5
            )

            out = tmp_path / "prot_peptide" / "pVI"
            cached_files = [
                out / "filtered" / "pVI__protease_0_0.pdb",
                out / "filtered" / "pVI__protease_1_0.pdb",
                out / "reference_pVI.pdb",
                out / "aligned" / "pVI__protease_0_0.pdb",
                out / "aligned" / "pVI__protease_1_0.pdb",
            ]
            sentinel = "REMARK STALE_SENTINEL\n"
            for f in cached_files:
                f.write_text(sentinel + f.read_text())

            caplog.set_level(logging.INFO)
            analyzer.analyze_peptide_proteins_pairs(
                eps=50, min_samples=1, cluster_ratio_threshold=7.0, min_peptide_len=5,
                overwrite=False,
            )

        assert "already filtered" in caplog.text
        assert "Skipping reference generation" in caplog.text
        for f in cached_files:
            assert sentinel in f.read_text(), f"{f.name} was unexpectedly overwritten when overwrite=False"

    def test_overwrite_true_regenerates_existing_files(self, tmp_path, two_model_cluster_data):
        """overwrite=True regenerates ALL cached files (filtered, reference, aligned)."""
        analyzer = InteractomeAnalyzer(output_path=tmp_path)
        analyzer._cluster_data = two_model_cluster_data

        with patch("virus_interactome._peptide_mixin.subprocess.run"):
            analyzer.analyze_peptide_proteins_pairs(
                eps=50, min_samples=1, cluster_ratio_threshold=7.0, min_peptide_len=5
            )

            out = tmp_path / "prot_peptide" / "pVI"
            cached_files = [
                out / "filtered" / "pVI__protease_0_0.pdb",
                out / "filtered" / "pVI__protease_1_0.pdb",
                out / "reference_pVI.pdb",
                out / "aligned" / "pVI__protease_0_0.pdb",
                out / "aligned" / "pVI__protease_1_0.pdb",
            ]
            sentinel = "REMARK STALE_SENTINEL\n"
            for f in cached_files:
                f.write_text(sentinel + f.read_text())

            analyzer.analyze_peptide_proteins_pairs(
                eps=50, min_samples=1, cluster_ratio_threshold=7.0,
                min_peptide_len=5, overwrite=True,
            )

        for f in cached_files:
            text = f.read_text()
            assert sentinel not in text, f"{f.name} was not regenerated with overwrite=True"
            assert "ATOM" in text, f"{f.name} missing PDB ATOM records after overwrite=True"

    def test_all_noise_binder_excluded_from_csv_but_chimerax_generated(
        self, tmp_path, complex_pdb
    ):
        """An all-noise binder (DBSCAN -1) is omitted from peptide_binder_info.csv
        while its ChimeraX session is still generated with Unclassified."""
        # Binder 'protease' (x_len > y_len -> Chain B) has 2 models -> clusters with min_samples=2
        # Binder 'pVI' (y_len > x_len -> Chain A) has 1 model -> all-noise (-1) with min_samples=2
        cluster_data = pd.DataFrame({
            "PPI": ["pVI__protease", "pVI__protease", "pVI__protease"],
            "path": [str(complex_pdb), str(complex_pdb), str(complex_pdb)],
            "model_num": [0, 1, 2],
            "cluster_id": [0, 0, 1],
            "cluster_ratio": [10.0, 10.0, 10.0],
            "x_len": [50, 50, 5], "y_len": [5, 5, 50],
            "x_min": [0, 0, 9], "x_max": [203, 203, 49],
            "y_min": [9, 9, 0], "y_max": [49, 49, 249],
        })
        analyzer = InteractomeAnalyzer(output_path=tmp_path)
        analyzer._cluster_data = cluster_data

        with patch("virus_interactome._peptide_mixin.subprocess.run") as mock_run:
            analyzer.analyze_peptide_proteins_pairs(
                eps=50, min_samples=2, cluster_ratio_threshold=7.0, min_peptide_len=5
            )

        # ChimeraX invoked for BOTH binders (protease with Cluster_1, pVI with Unclassified)
        assert mock_run.call_count == 2
        pvi_cxc = tmp_path / "prot_peptide" / "pVI" / "pVI_peptide_binding.cxc"
        assert pvi_cxc.exists()
        assert "Unclassified" in pvi_cxc.read_text()

        # CSV and binder_data include only 'protease' (Cluster_label >= 0), not all-noise 'pVI'
        binder_df = pd.read_csv(tmp_path / "peptide_binder_info.csv")
        assert set(binder_df["Binder"]) == {"protease"}
        assert (binder_df["Cluster_label"] >= 0).all()
        assert analyzer.binder_data is not None
        assert set(analyzer.binder_data["Binder"]) == {"protease"}

    def test_no_candidates_logs_warning_and_returns(self, tmp_path, caplog):
        analyzer = InteractomeAnalyzer(output_path=tmp_path)
        analyzer._cluster_data = pd.DataFrame({
            "PPI": ["A__B"], "path": ["/fake/m.cif"], "cluster_id": [0],
            "cluster_ratio": [1.0], "x_len": [5], "y_len": [50],
            "x_min": [0], "x_max": [4], "y_min": [0], "y_max": [49],
        })
        caplog.set_level(logging.WARNING)
        analyzer.analyze_peptide_proteins_pairs()
        assert "No candidate peptide-protein clusters found" in caplog.text

    def test_no_spatial_clusters_skips_chimera(self, tmp_path, two_model_cluster_data, caplog,
                                                monkeypatch):
        analyzer = InteractomeAnalyzer(output_path=tmp_path)
        analyzer._cluster_data = two_model_cluster_data
        monkeypatch.setattr(
            analyzer, "cluster_protein_peptides",
            lambda *a, **k: (pd.DataFrame(), {"cluster_labels": np.array([])}),
        )

        caplog.set_level(logging.WARNING)
        with patch("virus_interactome._peptide_mixin.subprocess.run") as mock_run:
            analyzer.analyze_peptide_proteins_pairs(cluster_ratio_threshold=7.0, min_peptide_len=5)

        assert "No spatial clusters found" in caplog.text
        mock_run.assert_not_called()

    def test_shape_mismatch_logs_error(self, tmp_path, two_model_cluster_data, caplog, monkeypatch):
        analyzer = InteractomeAnalyzer(output_path=tmp_path)
        analyzer._cluster_data = two_model_cluster_data

        # Fake cluster result with only 1 label for 2 models -> shape mismatch
        tmp_df = pd.DataFrame({
            "Cluster_label": [0], "Center_X": [0.0], "Center_Y": [0.0], "Center_Z": [0.0],
            "Residues": [np.array([1])],
        })
        cluster_info = {"cluster_labels": np.array([0]), "peptide_centers": np.array([[0.0, 0.0, 0.0]])}
        monkeypatch.setattr(analyzer, "cluster_protein_peptides", lambda *a, **k: (tmp_df, cluster_info))

        caplog.set_level(logging.ERROR)
        with patch("virus_interactome._peptide_mixin.subprocess.run") as mock_run:
            analyzer.analyze_peptide_proteins_pairs(cluster_ratio_threshold=7.0, min_peptide_len=5)

        assert "Shape mismatch" in caplog.text
        mock_run.assert_not_called()


# ---------------------------------------------------------------------------
# run_full_pipeline -> analyze_peptide_proteins_pairs (real structural pipeline)
# ---------------------------------------------------------------------------

class TestRunFullPipelineWithRealStructures:
    def test_run_full_pipeline_executes_structural_analysis(self, tmp_path, complex_pdb):
        cluster_data = pd.DataFrame({
            "PPI": ["pVI__protease", "pVI__protease"],
            "path": [str(complex_pdb), str(complex_pdb)],
            "model_num": [0, 1],
            "cluster_id": [0, 0],
            "cluster_ratio": [10.0, 10.0],
            "x_len": [5, 5], "y_len": [50, 50],
            "x_min": [9, 9], "x_max": [49, 49],
            "y_min": [0, 0], "y_max": [249, 249],
        })
        analyzer = InteractomeAnalyzer(output_path=tmp_path)
        analyzer._cluster_data = cluster_data

        with patch("virus_interactome._peptide_mixin.subprocess.run"):
            analyzer.run_full_pipeline(eps=50, min_samples=1)

        assert (tmp_path / "peptide_binder_info.csv").exists()
