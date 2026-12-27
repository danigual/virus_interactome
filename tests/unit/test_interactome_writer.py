import csv
import json
import logging
from pathlib import Path
import re
import warnings

import pandas as pd
import pytest
import yaml

from virus_interactome import ProteomeManager
from virus_interactome.utils import load_boltz_input, load_json, load_yaml
from virus_interactome.writer import InteractomeWriter, PoolDesigner

AF3_THRESH = 5000
BOLTZ_THRESH = 1600
COLABFOLD_THRESH = 10000

def test_af3_rejects_empty_list():
    with pytest.raises(ValueError):
        InteractomeWriter.get_af3_input([])

def test_boltz_rejects_empty_list():
    with pytest.raises(ValueError):
        InteractomeWriter.get_boltz2_input([])

def test_rejects_count_less_than_one():
    bad = [("A", "ACD", 0)]
    with pytest.raises(ValueError):
        InteractomeWriter.get_af3_input(bad)
    with pytest.raises(ValueError):
        InteractomeWriter.get_boltz2_input(bad)

def test_rejects_invalid_sequence_characters():
    bad = [("A", "ACD*E", 1)]  # '*' invalid
    with pytest.raises(ValueError):
        InteractomeWriter.get_af3_input(bad)
    with pytest.raises(ValueError):
        InteractomeWriter.get_boltz2_input(bad)

def test_af3_writes_json(tmp_path):
    seqs = [("A", "ACDE", 1), ("B", "GGGG", 2)]
    path = tmp_path / "job_af3.json"
    out = InteractomeWriter.get_af3_input(seqs, job_name="demo", save_path=str(path))
    assert path.exists()
    with open(path, "r", encoding="utf-8") as fh:
        parsed = json.load(fh)
    # basic shape checks
    assert parsed["name"] == "demo"
    assert len(parsed["sequences"]) == 2

def test_af3_threshold_warning():
    # Build a payload that exceeds 5000 residues
    long_seq = "A" * (AF3_THRESH // 2 + 10)  # > 2500
    seqs = [("A", long_seq, 2)]  # total > 5000
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = InteractomeWriter.get_af3_input(seqs)
        assert any("exceed" in str(x.message).lower() for x in w), "No warning emitted"

def test_boltz_threshold_warning():
    long_seq = "A" * (BOLTZ_THRESH // 2 + 10)
    seqs = [("A", long_seq, 2)]  # total > 1600
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = InteractomeWriter.get_boltz2_input(seqs)
        assert any("exceed" in str(x.message).lower() for x in w)

def test_af3_writes_and_loads_json(tmp_path):
    seqs = [("A", "ACDE", 1), ("B", "GGGG", 2)]
    save_file = tmp_path / "case_af3.json"

    out = InteractomeWriter.get_af3_input(seqs, job_name="demo_af3", save_path=str(save_file))
    assert save_file.exists(), "AF3 JSON file was not written."

    # Use user's load_json
    parsed = load_json(str(save_file))

    # Basic shape checks
    assert parsed["name"] == "demo_af3"
    assert isinstance(parsed["sequences"], list) and len(parsed["sequences"]) == 2

    # Content checks
    s0 = parsed["sequences"][0]["proteinChain"]
    s1 = parsed["sequences"][1]["proteinChain"]
    assert s0["sequence"] == "ACDE" and s0["count"] == 1
    assert s1["sequence"] == "GGGG" and s1["count"] == 2

    # Warnings mirrored
    assert parsed.get("_warnings", []) == out.get("_warnings", [])


@pytest.mark.skipif(yaml is None, reason="PyYAML not installed")
def test_boltz_writes_and_loads_yaml(tmp_path):
    # Second entry has count=3, so multiple_chains should exist
    seqs = [("A", "ACDE", 1), ("B", "GGGG", 3)]
    save_file = tmp_path / "case_boltz.yaml"

    out = InteractomeWriter.get_boltz2_input(seqs, save_path=str(save_file))
    assert save_file.exists(), "Boltz YAML file was not written."
    # Use user's load_yaml
    parsed_yaml = load_yaml(str(save_file))
    assert parsed_yaml["version"] == 1
    assert isinstance(parsed_yaml["sequences"], list) and len(parsed_yaml["sequences"]) == 2

    # Entry shape & content
    e0 = parsed_yaml["sequences"][0]
    e1 = parsed_yaml["sequences"][1]
    assert e0["protein"]["id"] == ["A"]
    assert e0["protein"]["sequence"] == "ACDE"
    assert "multiple_chains" not in e0

    assert e1["protein"]["id"] == ["B", "C", "D"]
    assert e1["protein"]["sequence"] == "GGGG"


    # Now use user's load_boltz_input which maps to AF3-like schema (list of one job)
    mapped = load_boltz_input(str(save_file), job_name="mapped_boltz")
    assert isinstance(mapped, list) and len(mapped) == 1
    job = mapped[0]
    assert job["name"] == "mapped_boltz"
    assert len(job["sequences"]) == 2
    assert job["sequences"][0]["proteinChain"]["sequence"] == "ACDE"
    assert job["sequences"][0]["proteinChain"]["count"] == 1
    assert job["sequences"][1]["proteinChain"]["sequence"] == "GGGG"
    assert job["sequences"][1]["proteinChain"]["count"] == 3


# ---------------------------------------------------------------------------
# Initialization tests
# ---------------------------------------------------------------------------

class TestWriterInit:
    def test_init_with_fasta(self, dummy_fasta_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        assert w.mode == "intra"
        assert w.proteome_a is not None
        assert w.proteome_b is None

    def test_init_inter_mode(self, dummy_fasta_path):
        w = InteractomeWriter(str(dummy_fasta_path), str(dummy_fasta_path))
        assert w.mode == "inter"
        assert w.proteome_b is not None

    def test_init_with_proteome_manager(self, dummy_fasta_path):
        from virus_interactome.proteome_manager import ProteomeManager
        pm = ProteomeManager(str(dummy_fasta_path))
        w = InteractomeWriter(pm)
        assert w.proteome_a is pm

    def test_init_invalid_type_raises(self):
        with pytest.raises(ValueError, match="proteome_a"):
            InteractomeWriter(12345)

    def test_init_inter_with_proteome_manager(self, dummy_fasta_path):
        from virus_interactome.proteome_manager import ProteomeManager
        pm = ProteomeManager(str(dummy_fasta_path))
        w = InteractomeWriter(str(dummy_fasta_path), pm)
        assert w.mode == "inter"
        assert w.proteome_b is pm

    def test_init_invalid_proteome_b_raises(self, dummy_fasta_path):
        with pytest.raises(ValueError, match="proteome_b"):
            InteractomeWriter(str(dummy_fasta_path), 12345)

    def test_init_with_path_objects(self, dummy_fasta_path):
        p = Path(dummy_fasta_path)
        w_intra = InteractomeWriter(p)
        assert w_intra.mode == "intra"
        assert w_intra.proteome_a is not None
        assert w_intra.proteome_b is None

        w_inter = InteractomeWriter(p, p)
        assert w_inter.mode == "inter"
        assert w_inter.proteome_a is not None
        assert w_inter.proteome_b is not None


# ---------------------------------------------------------------------------
# generate_intra_pairs
# ---------------------------------------------------------------------------

class TestGenerateIntraPairs:
    def test_basic(self, dummy_fasta_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        pairs = list(w.generate_intra_pairs())
        # 4 proteins → C(4,2) = 6 pairs
        assert len(pairs) == 6
        # Each pair is a tuple of 2 distinct IDs
        for a, b in pairs:
            assert a != b

    def test_no_duplicates(self, dummy_fasta_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        pairs = list(w.generate_intra_pairs())
        pair_set = set(pairs)
        assert len(pair_set) == len(pairs)
        # No reverse pair should exist
        for a, b in pairs:
            assert (b, a) not in pair_set


# ---------------------------------------------------------------------------
# generate_inter_pairs
# ---------------------------------------------------------------------------

class TestGenerateInterPairs:
    def test_basic(self, dummy_fasta_path):
        w = InteractomeWriter(str(dummy_fasta_path), str(dummy_fasta_path))
        pairs = list(w.generate_inter_pairs())
        # 4 × 4 = 16 (cartesian product, includes self-pairs)
        assert len(pairs) == 16

    def test_intra_mode_raises(self, dummy_fasta_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        with pytest.raises(ValueError, match="inter"):
            list(w.generate_inter_pairs())


# ---------------------------------------------------------------------------
# generate_homo_mers
# ---------------------------------------------------------------------------

class TestGenerateHomomers:
    def test_defaults(self, dummy_fasta_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        homos = list(w.generate_homo_mers())
        # 4 proteins × (6-2+1) = 4 × 5 = 20
        assert len(homos) == 20
        for pid, copies in homos:
            assert 2 <= copies <= 6

    def test_custom_range(self, dummy_fasta_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        homos = list(w.generate_homo_mers(nmin=2, nmax=3))
        # 4 proteins × 2 = 8
        assert len(homos) == 8

    def test_nmin_less_than_2_raises(self, dummy_fasta_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        with pytest.raises(ValueError, match="nmin"):
            list(w.generate_homo_mers(nmin=1))

    def test_nmax_less_than_nmin_raises(self, dummy_fasta_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        with pytest.raises(ValueError, match="nmax"):
            list(w.generate_homo_mers(nmin=4, nmax=2))

    def test_inter_mode_raises(self, dummy_fasta_path):
        w = InteractomeWriter(str(dummy_fasta_path), str(dummy_fasta_path))
        with pytest.raises(ValueError, match="intra"):
            list(w.generate_homo_mers())


# ---------------------------------------------------------------------------
# generate_single_run
# ---------------------------------------------------------------------------

class TestGenerateSingleRun:
    def test_source_a(self, dummy_fasta_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        singles = list(w.generate_single_run(source="a"))
        assert len(singles) == 4
        for pid, seq, cnt in singles:
            assert cnt == 1
            assert len(seq) > 0

    def test_source_b_intra_raises(self, dummy_fasta_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        with pytest.raises(ValueError, match="inter"):
            list(w.generate_single_run(source="b"))

    def test_source_both_inter(self, dummy_fasta_path):
        w = InteractomeWriter(str(dummy_fasta_path), str(dummy_fasta_path))
        singles = list(w.generate_single_run(source="both"))
        # 4 from A + 4 from B = 8
        assert len(singles) == 8

    def test_invalid_source_raises(self, dummy_fasta_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        with pytest.raises(ValueError, match="source"):
            list(w.generate_single_run(source="c"))

    def test_filter_ids_a(self, dummy_fasta_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        singles = list(w.generate_single_run(source="a", ids_a=["Protein1_isoformB"]))
        assert len(singles) == 1
        assert singles[0][0] == "Protein1_isoformB"

    def test_source_both_yields_a_then_b_order(self, tmp_path):
        fasta_a = tmp_path / "a.fasta"
        fasta_b = tmp_path / "b.fasta"
        fasta_a.write_text(">A1\nMKTAY\n>A2\nGVALS\n")
        fasta_b.write_text(">B1\nLLKSD\n>B2\nMKQLQ\n")
        w = InteractomeWriter(fasta_a, fasta_b)
        singles = list(w.generate_single_run(source="both"))
        ids = [pid for pid, _, _ in singles]
        assert ids == ["A1", "A2", "B1", "B2"]

    def test_empty_filter_lists_yield_zero(self, tmp_path):
        fasta_a = tmp_path / "a.fasta"
        fasta_b = tmp_path / "b.fasta"
        fasta_a.write_text(">A1\nMKTAY\n>A2\nGVALS\n")
        fasta_b.write_text(">B1\nLLKSD\n>B2\nMKQLQ\n")
        w = InteractomeWriter(fasta_a, fasta_b)

        assert list(w.generate_single_run(source="a", ids_a=[])) == []
        assert list(w.generate_single_run(source="b", ids_b=[])) == []
        assert list(w.generate_single_run(source="both", ids_a=[], ids_b=[])) == []

        only_b = [pid for pid, _, _ in w.generate_single_run(source="both", ids_a=[], ids_b=["B1"])]
        assert only_b == ["B1"]

        only_a = [pid for pid, _, _ in w.generate_single_run(source="both", ids_a=["A2"], ids_b=[])]
        assert only_a == ["A2"]


# ---------------------------------------------------------------------------
# write_interactome_jobs — additional coverage
# ---------------------------------------------------------------------------

class TestWriteInteractomeJobsExtended:
    def test_inter_pairs_mode(self, dummy_fasta_path, tmp_path):
        w = InteractomeWriter(str(dummy_fasta_path), str(dummy_fasta_path))
        metas = w.write_interactome_jobs("af3", str(tmp_path), mode="inter_pairs")
        # 4 × 4 = 16 inter pairs
        assert len(metas) == 16

    def test_intra_pairs_ids_filter(self, dummy_fasta_path, tmp_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        subset = ["Protein1_isoformB", "Protein2"]
        metas = w.write_interactome_jobs(
            "af3", str(tmp_path), mode="intra_pairs", ids_a=subset,
        )
        # C(2,2) = 1
        assert len(metas) == 1

    def test_boltz_homomers(self, dummy_fasta_path, tmp_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        metas = w.write_interactome_jobs("boltz2", str(tmp_path), mode="homomers", nmin=2, nmax=2)
        assert len(metas) == 4  # 4 proteins × 1 stoichiometry

    def test_skip_over_threshold(self, dummy_fasta_path, tmp_path):
        """Jobs exceeding residue threshold are skipped with empty file_path."""
        w = InteractomeWriter(str(dummy_fasta_path))
        metas = w.write_interactome_jobs(
            "af3", str(tmp_path), mode="intra_pairs",
            residue_threshold=10, skip_over_threshold=True,
        )
        # All pairs in dummy_fasta have total_residues > 10
        assert len(metas) == 6
        for m in metas:
            assert m["total_residues"] > 10
            assert m["warnings"].startswith(f"Skipped: total residues {m['total_residues']} exceed 10")
            assert m["file_path"] == ""
        assert list(tmp_path.glob("*.json")) == []

    def test_generate_intra_pairs_no_proteome_raises(self):
        """generate_intra_pairs raises when proteome_a is None."""
        w = InteractomeWriter.__new__(InteractomeWriter)
        w.proteome_a = None
        w.proteome_b = None
        w.mode = "intra"
        with pytest.raises(ValueError, match="proteome_a"):
            list(w.generate_intra_pairs())

    def test_intra_pairs_id_swap(self, dummy_fasta_path, tmp_path):
        """Intra pairs with reversed alphabetical order get idA/idB swapped."""
        w = InteractomeWriter(str(dummy_fasta_path))
        metas = w.write_interactome_jobs("af3", str(tmp_path), mode="intra_pairs")
        for m in metas:
            # For intra mode, idA should always be <= idB alphabetically
            assert m["idA"] <= m["idB"], f"Expected {m['idA']} <= {m['idB']}"

    def test_counts_map(self, dummy_fasta_path, tmp_path):
        """write_interactome_jobs with counts_map sets correct stoichiometry."""
        w = InteractomeWriter(str(dummy_fasta_path))
        counts = {"Protein1_isoformB": 2, "Protein2": 3}
        metas = w.write_interactome_jobs(
            "af3", str(tmp_path), mode="intra_pairs", counts_map=counts,
        )
        for m in metas:
            if m["idA"] == "Protein1_isoformB":
                assert m["countA"] == 2
            if m["idB"] == "Protein2":
                assert m["countB"] == 3

    def test_intra_pairs_swap_actually_triggers(self, tmp_path):
        """Lines 273-274: swap branch activates when FASTA is in reverse-alpha order."""
        fasta = tmp_path / "reverse.fasta"
        fasta.write_text(">ZProtein\nMKTAY\n>AProtein\nGVALS\n")
        out = tmp_path / "out"
        w = InteractomeWriter(str(fasta))
        metas = w.write_interactome_jobs("af3", str(out), mode="intra_pairs")
        assert len(metas) == 1
        # Swap must have occurred: idA="AProtein" < idB="ZProtein"
        assert metas[0]["idA"] == "AProtein"
        assert metas[0]["idB"] == "ZProtein"

    def test_colabfold_engine_intra_pairs(self, dummy_fasta_path, tmp_path):
        """ColabFold engine writes a single batch CSV, not individual FASTA files."""
        import pandas as pd
        w = InteractomeWriter(str(dummy_fasta_path))
        metas = w.write_interactome_jobs("colabfold", str(tmp_path), mode="intra_pairs")
        assert len(metas) == 6  # C(4,2)
        csv_path = tmp_path / "colabfold_input.csv"
        assert csv_path.exists()
        df = pd.read_csv(csv_path)
        assert set(df.columns) == {"id", "sequence"}
        assert len(df) == 6
        assert df["sequence"].str.contains(":").all()

    def test_boltz2_chain_id_double_letters(self):
        """Lines 625-627: chain_id_generator yields AA, AB... when copies exceed 26."""
        seqs = [("ProtA", "ACDE", 27)]
        result = InteractomeWriter.get_boltz2_input(seqs)
        ids = result["sequences"][0]["protein"]["id"]
        assert len(ids) == 27
        assert ids[25] == "Z"   # 26th chain (0-indexed)
        assert ids[26] == "AA"  # 27th chain — double-letter branch


# ---------------------------------------------------------------------------
# write_interactome_jobs
# ---------------------------------------------------------------------------

class TestWriteInteractomeJobs:
    def test_af3_intra_pairs(self, dummy_fasta_path, tmp_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        metas = w.write_interactome_jobs("af3", str(tmp_path), mode="intra_pairs")
        assert len(metas) == 6  # C(4,2)
        # Check index.csv was created
        assert (tmp_path / "index.csv").exists()
        # Check JSON files were created
        json_files = list(tmp_path.glob("*.json"))
        # index.csv is not JSON, so only job files
        assert len(json_files) == 6

    def test_boltz2_intra_pairs(self, dummy_fasta_path, tmp_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        metas = w.write_interactome_jobs("boltz2", str(tmp_path), mode="intra_pairs")
        assert len(metas) == 6
        yaml_files = list(tmp_path.glob("*.yaml"))
        assert len(yaml_files) == 6

    def test_homomers_mode(self, dummy_fasta_path, tmp_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        metas = w.write_interactome_jobs("af3", str(tmp_path), mode="homomers", nmin=2, nmax=3)
        # 4 proteins × 2 stoichiometries = 8
        assert len(metas) == 8

    def test_single_mode(self, dummy_fasta_path, tmp_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        metas = w.write_interactome_jobs("af3", str(tmp_path), mode="single")
        assert len(metas) == 4

    def test_invalid_engine_raises(self, dummy_fasta_path, tmp_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        with pytest.raises(ValueError, match="Unsupported engine"):
            w.write_interactome_jobs("rosetta", str(tmp_path))

    def test_invalid_mode_raises(self, dummy_fasta_path, tmp_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        with pytest.raises(ValueError, match="Unknown mode"):
            w.write_interactome_jobs("af3", str(tmp_path), mode="fantasy")

    def test_meta_fields(self, dummy_fasta_path, tmp_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        metas = w.write_interactome_jobs("af3", str(tmp_path), mode="single")
        required_keys = {"engine", "mode", "name", "idA", "idB", "countA", "countB", "total_residues", "warnings", "file_path"}
        for m in metas:
            assert required_keys.issubset(set(m.keys()))

    def test_single_mode_idb_empty(self, dummy_fasta_path, tmp_path):
        """mode='single' produces monomer jobs: idB must be empty, countB must be empty."""
        w = InteractomeWriter(str(dummy_fasta_path))
        metas = w.write_interactome_jobs("af3", str(tmp_path), mode="single")
        for m in metas:
            assert m["idB"] == ""
            assert m["countB"] == ""


# ---------------------------------------------------------------------------
# _build_colabfold_seq_str (static method)
# ---------------------------------------------------------------------------

class TestBuildColabfoldSeqStr:
    def test_single_chain(self):
        seq_list = [("A", "MKTAY", 1)]
        result = InteractomeWriter._build_colabfold_seq_str(seq_list)
        assert result == "MKTAY"

    def test_two_chains(self):
        seq_list = [("A", "AAAA", 1), ("B", "GGGG", 1)]
        result = InteractomeWriter._build_colabfold_seq_str(seq_list)
        assert result == "AAAA:GGGG"

    def test_stoichiometry_expansion(self):
        seq_list = [("A", "AAAA", 2), ("B", "GGGG", 1)]
        result = InteractomeWriter._build_colabfold_seq_str(seq_list)
        assert result == "AAAA:AAAA:GGGG"

    def test_homomer_stoichiometry(self):
        seq_list = [("A", "MKVL", 3)]
        result = InteractomeWriter._build_colabfold_seq_str(seq_list)
        assert result == "MKVL:MKVL:MKVL"


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# write_interactome_jobs — ColabFold CSV strategy
# ---------------------------------------------------------------------------

class TestWriteColabfoldCsv:
    """ColabFold jobs are now written via write_interactome_jobs(engine='colabfold')."""

    def test_intra_pairs_creates_csv(self, dummy_fasta_path, tmp_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        metas = w.write_interactome_jobs("colabfold", str(tmp_path), mode="intra_pairs")
        assert len(metas) == 6
        assert (tmp_path / "colabfold_input.csv").exists()

    def test_csv_content_format(self, dummy_fasta_path, tmp_path):
        import pandas as pd
        w = InteractomeWriter(str(dummy_fasta_path))
        w.write_interactome_jobs("colabfold", str(tmp_path), mode="intra_pairs")
        df = pd.read_csv(tmp_path / "colabfold_input.csv")
        assert set(df.columns) == {"id", "sequence"}
        assert len(df) == 6
        assert df["sequence"].str.contains(":").all()

    def test_index_csv_created(self, dummy_fasta_path, tmp_path):
        import pandas as pd
        w = InteractomeWriter(str(dummy_fasta_path))
        w.write_interactome_jobs("colabfold", str(tmp_path), mode="intra_pairs")
        df = pd.read_csv(tmp_path / "index.csv")
        assert len(df) == 6
        assert set(df.columns) >= {"name", "idA", "idB", "total_residues", "engine"}

    def test_custom_index_name(self, dummy_fasta_path, tmp_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        w.write_interactome_jobs(
            "colabfold", str(tmp_path), mode="intra_pairs",
            index_name="custom_index.csv",
        )
        assert (tmp_path / "colabfold_input.csv").exists()
        assert (tmp_path / "custom_index.csv").exists()

    def test_single_mode(self, dummy_fasta_path, tmp_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        metas = w.write_interactome_jobs("colabfold", str(tmp_path), mode="single")
        assert len(metas) == 4


# ── PoolDesigner ──────────────────────────────────────────────────────────────

@pytest.fixture
def small_proteome(dummy_fasta_path):
    """4 proteins, 10–26 aa each (total ~63 aa)."""
    return ProteomeManager(str(dummy_fasta_path))


class TestPoolDesigner:

    def test_covers_all_pairs(self, small_proteome):
        # token_limit >> total proteome → all 6 pairs covered in 1 pool
        designer = PoolDesigner(small_proteome, token_limit=1000, seed=42)
        pools = designer.design_pools()
        report = designer.coverage_report(pools)
        assert report["n_pairs_covered"] == report["n_pairs_coverable"]
        assert report["n_pairs_covered"] == 6

    def test_each_pool_respects_token_limit(self, small_proteome):
        sequences = small_proteome.sequences
        designer = PoolDesigner(small_proteome, token_limit=30, seed=42)
        pools = designer.design_pools()
        for pool in pools:
            total = sum(len(sequences[p]) for p in pool)
            assert total <= 30

    def test_deterministic_with_same_seed(self, small_proteome):
        d1 = PoolDesigner(small_proteome, token_limit=1000, seed=7)
        d2 = PoolDesigner(small_proteome, token_limit=1000, seed=7)
        assert d1.design_pools() == d2.design_pools()

    def test_different_seeds_same_coverage(self, small_proteome):
        d1 = PoolDesigner(small_proteome, token_limit=30, seed=0)
        d2 = PoolDesigner(small_proteome, token_limit=30, seed=99)
        r1 = d1.coverage_report(d1.design_pools())
        r2 = d2.coverage_report(d2.design_pools())
        # Coverage must be identical regardless of seed
        assert r1["n_pairs_covered"] == r2["n_pairs_covered"]

    def test_uncoverable_pair_excluded_from_coverage(self, small_proteome):
        # token_limit so small that some pairs cannot fit together
        sequences = small_proteome.sequences
        min_pair = min(
            len(sequences[a]) + len(sequences[b])
            for i, a in enumerate(sequences)
            for b in list(sequences)[i + 1:]
        )
        # set limit just below the smallest pair → all pairs uncoverable
        designer = PoolDesigner(small_proteome, token_limit=min_pair - 1, seed=42)
        pools = designer.design_pools()
        report = designer.coverage_report(pools)
        assert report["n_pairs_uncoverable"] == 6
        assert report["n_pairs_covered"] == 0
        assert pools == []

    def test_uncoverable_pair_logs_warning(self, small_proteome, caplog):
        import logging
        sequences = small_proteome.sequences
        min_pair = min(
            len(sequences[a]) + len(sequences[b])
            for i, a in enumerate(sequences)
            for b in list(sequences)[i + 1:]
        )
        designer = PoolDesigner(small_proteome, token_limit=min_pair - 1, seed=42)
        with caplog.at_level(logging.WARNING, logger="virus_interactome.writer"):
            designer.design_pools()
        assert any("exceed" in r.message.lower() for r in caplog.records)

    def test_coverage_report_fields(self, small_proteome):
        designer = PoolDesigner(small_proteome, token_limit=1000, seed=42)
        report = designer.coverage_report(designer.design_pools())
        required = {
            "n_pools", "n_pairs_total", "n_pairs_coverable",
            "n_pairs_covered", "n_pairs_uncoverable",
            "avg_pool_size", "max_pool_size", "min_pool_size", "avg_pool_aa",
        }
        assert required <= set(report.keys())

    def test_pool_order_determines_chains(self, small_proteome):
        # Proteins in each pool must appear in a stable, reproducible order
        designer = PoolDesigner(small_proteome, token_limit=1000, seed=42)
        pools1 = designer.design_pools()
        pools2 = PoolDesigner(small_proteome, token_limit=1000, seed=42).design_pools()
        assert pools1 == pools2

    @pytest.mark.parametrize("bad_limit", [0, -5])
    def test_non_positive_token_limit_raises(self, small_proteome, bad_limit):
        with pytest.raises(ValueError):
            PoolDesigner(small_proteome, token_limit=bad_limit)


# ── InteractomeWriter.write_pooled_jobs ───────────────────────────────────────

class TestWritePooledJobs:

    def test_rejects_non_colabfold_engine(self, dummy_fasta_path, tmp_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        with pytest.raises(ValueError, match="colabfold"):
            w.write_pooled_jobs("af3", str(tmp_path), token_limit=1000)

    def test_creates_colabfold_csv(self, dummy_fasta_path, tmp_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        w.write_pooled_jobs("colabfold", str(tmp_path), token_limit=1000)
        assert (tmp_path / "colabfold_pooled_input.csv").exists()

    def test_creates_pool_manifest(self, dummy_fasta_path, tmp_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        w.write_pooled_jobs("colabfold", str(tmp_path), token_limit=1000)
        assert (tmp_path / "pool_manifest.csv").exists()

    def test_colabfold_csv_header(self, dummy_fasta_path, tmp_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        w.write_pooled_jobs("colabfold", str(tmp_path), token_limit=1000)
        with open(tmp_path / "colabfold_pooled_input.csv", newline="") as fh:
            reader = csv.DictReader(fh)
            assert reader.fieldnames == ["id", "sequence"]

    def test_manifest_columns(self, dummy_fasta_path, tmp_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        w.write_pooled_jobs("colabfold", str(tmp_path), token_limit=1000)
        with open(tmp_path / "pool_manifest.csv", newline="") as fh:
            reader = csv.DictReader(fh)
            required = {"pool_id", "proteins", "n_proteins", "total_aa", "n_pairs"}
            assert required <= set(reader.fieldnames)

    def test_sequence_strings_colon_separated(self, dummy_fasta_path, tmp_path):
        pm = ProteomeManager(str(dummy_fasta_path))
        w = InteractomeWriter(pm)
        w.write_pooled_jobs("colabfold", str(tmp_path), token_limit=1000, seed=42)
        with open(tmp_path / "colabfold_pooled_input.csv", newline="") as fh:
            rows = list(csv.DictReader(fh))
        for row in rows:
            parts = row["sequence"].split(":")
            # Each part must be a known sequence
            assert all(p in pm.sequences.values() for p in parts)

    def test_returns_metadata_list(self, dummy_fasta_path, tmp_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        metas = w.write_pooled_jobs("colabfold", str(tmp_path), token_limit=1000)
        assert isinstance(metas, list)
        assert len(metas) >= 1
        assert all("pool_id" in m and "n_proteins" in m and "n_pairs" in m for m in metas)

    def test_custom_filenames(self, dummy_fasta_path, tmp_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        w.write_pooled_jobs(
            "colabfold", str(tmp_path), token_limit=1000,
            pool_manifest_name="my_manifest.csv",
            csv_name="my_input.csv",
        )
        assert (tmp_path / "my_input.csv").exists()
        assert (tmp_path / "my_manifest.csv").exists()

    def test_pool_ids_sequential(self, dummy_fasta_path, tmp_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        metas = w.write_pooled_jobs("colabfold", str(tmp_path), token_limit=30, seed=42)
        ids = [m["pool_id"] for m in metas]
        expected = [f"pool_{i:04d}" for i in range(len(metas))]
        assert ids == expected

    @pytest.mark.parametrize("bad_limit", [0, -10])
    def test_non_positive_token_limit_raises(self, dummy_fasta_path, tmp_path, bad_limit):
        w = InteractomeWriter(str(dummy_fasta_path))
        with pytest.raises(ValueError):
            w.write_pooled_jobs("colabfold", str(tmp_path), token_limit=bad_limit)

    def test_comma_in_protein_id_raises(self, tmp_path):
        fasta = tmp_path / "comma.fasta"
        fasta.write_text(">Prot,1\nMKTAY\n>Prot2\nGVALS\n")
        w = InteractomeWriter(fasta)
        assert "Prot,1" in w.proteome_a.sequences
        with pytest.raises(ValueError):
            w.write_pooled_jobs("colabfold", str(tmp_path / "out"), token_limit=1000)

    def test_inter_mode_logs_warning(self, dummy_fasta_path, tmp_path, caplog):
        w = InteractomeWriter(str(dummy_fasta_path), str(dummy_fasta_path))
        with caplog.at_level(logging.WARNING, logger="virus_interactome.writer"):
            w.write_pooled_jobs("colabfold", str(tmp_path), token_limit=1000)
        assert any(
            r.levelno >= logging.WARNING
            and ("inter" in r.message.lower() or "proteome_a" in r.message.lower())
            for r in caplog.records
        )

    def test_pool_exceeding_26_proteins_logs_warning(self, tmp_path, caplog):
        fasta = tmp_path / "many.fasta"
        lines = [f">P{i:02d}\nMKTAY\n" for i in range(27)]
        fasta.write_text("".join(lines))
        w = InteractomeWriter(fasta)
        with caplog.at_level(logging.WARNING, logger="virus_interactome.writer"):
            metas = w.write_pooled_jobs("colabfold", str(tmp_path / "out"), token_limit=1000)
        assert any(m["n_proteins"] > 26 for m in metas)
        assert any(
            r.levelno >= logging.WARNING and ("26" in r.message or "chain" in r.message.lower())
            for r in caplog.records
        )


# ---------------------------------------------------------------------------
# Engine normalization, over-threshold behavior, ID filters, duplicate names,
# and ColabFold input validation (Block 4B-2 Contract)
# ---------------------------------------------------------------------------

class TestEngineNormalization:
    @pytest.mark.parametrize("raw_engine,expected_engine,ext", [
        ("boltz", "boltz2", ".yaml"),
        ("BOLTZ", "boltz2", ".yaml"),
        ("Boltz2", "boltz2", ".yaml"),
        ("AF3", "af3", ".json"),
        ("ColabFold", "colabfold", ".csv"),
    ])
    def test_case_insensitive_and_boltz_alias(
        self, dummy_fasta_path, tmp_path, raw_engine, expected_engine, ext,
    ):
        w = InteractomeWriter(str(dummy_fasta_path))
        metas = w.write_interactome_jobs(raw_engine, str(tmp_path), mode="single")
        assert len(metas) == 4
        assert all(m["engine"] == expected_engine for m in metas)
        if expected_engine == "colabfold":
            assert (tmp_path / "colabfold_input.csv").exists()
        else:
            assert len(list(tmp_path.glob(f"*{ext}"))) == 4


class TestOverThresholdBehavior:
    @pytest.fixture
    def mixed_length_fasta(self, tmp_path):
        """3 proteins: Short1(4 aa) + Short2(4 aa) = 8 <= 10; pairs with Long(10 aa) = 14 > 10."""
        fasta = tmp_path / "mixed.fasta"
        fasta.write_text(
            ">Short1\nACDE\n"
            ">Short2\nGGGG\n"
            ">Long\nMKTAYIAKQR\n"
        )
        return fasta

    @pytest.mark.parametrize("engine", ["af3", "boltz2", "colabfold"])
    def test_over_threshold_default_writes_with_warning_not_skipped(
        self, mixed_length_fasta, tmp_path, engine,
    ):
        w = InteractomeWriter(mixed_length_fasta)
        out = tmp_path / f"out_{engine}_keep"
        metas = w.write_interactome_jobs(
            engine, str(out), mode="intra_pairs",
            residue_threshold=10, skip_over_threshold=False,
        )
        assert len(metas) == 3  # 1 under threshold, 2 over threshold

        under = [m for m in metas if m["total_residues"] <= 10]
        over = [m for m in metas if m["total_residues"] > 10]
        assert len(under) == 1
        assert len(over) == 2

        for m in under:
            assert m["warnings"] == ""
            assert m["file_path"] != ""
            assert Path(m["file_path"]).exists()

        for m in over:
            assert m["file_path"] != ""
            assert Path(m["file_path"]).exists()
            assert m["warnings"] == f"Warning: total residues {m['total_residues']} exceed 10"
            assert "Skipped:" not in m["warnings"]

        if engine == "af3":
            assert len(list(out.glob("*.json"))) == 3
        elif engine == "boltz2":
            assert len(list(out.glob("*.yaml"))) == 3
        else:
            df = pd.read_csv(out / "colabfold_input.csv")
            assert len(df) == 3

        # Verify index.csv on disk mirrors warnings and non-empty file_path
        with open(out / "index.csv", newline="", encoding="utf-8") as fh:
            idx_rows = {row["name"]: row for row in csv.DictReader(fh)}
        assert len(idx_rows) == 3
        for m in metas:
            row = idx_rows[m["name"]]
            assert row["warnings"] == m["warnings"]
            assert row["file_path"] == m["file_path"]
            assert row["file_path"] != ""
            assert Path(row["file_path"]).exists()

    @pytest.mark.parametrize("engine", ["af3", "boltz2", "colabfold"])
    def test_over_threshold_skip_true_omits_output_and_clears_file_path(
        self, mixed_length_fasta, tmp_path, engine, caplog,
    ):
        w = InteractomeWriter(mixed_length_fasta)
        out = tmp_path / f"out_{engine}_skip"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            with caplog.at_level(logging.INFO, logger="virus_interactome.writer"):
                metas = w.write_interactome_jobs(
                    engine, str(out), mode="intra_pairs",
                    residue_threshold=10, skip_over_threshold=True,
                )
        # Skipped rows must not emit spurious over-threshold UserWarnings on any engine
        assert not any("exceed" in str(x.message).lower() for x in caught)
        assert len(metas) == 3

        under = [m for m in metas if m["total_residues"] <= 10]
        over = [m for m in metas if m["total_residues"] > 10]
        assert len(under) == 1
        assert len(over) == 2

        for m in under:
            assert m["warnings"] == ""
            assert m["file_path"] != ""
            assert Path(m["file_path"]).exists()

        for m in over:
            assert m["file_path"] == ""
            assert m["warnings"].startswith(f"Skipped: total residues {m['total_residues']} exceed 10")

        if engine == "af3":
            written = list(out.glob("*.json"))
            assert len(written) == 1
            assert written[0] == Path(under[0]["file_path"])
        elif engine == "boltz2":
            written = list(out.glob("*.yaml"))
            assert len(written) == 1
            assert written[0] == Path(under[0]["file_path"])
        else:
            df = pd.read_csv(out / "colabfold_input.csv")
            assert len(df) == 1
            assert set(df["id"]) == {under[0]["name"]}
            # Log message must report actual written rows (1), NOT total metas (3)
            info_msgs = [r.message for r in caplog.records if r.levelno == logging.INFO]
            assert any(
                re.search(r"(?:written|wrote)\s+1\b", msg, re.IGNORECASE)
                for msg in info_msgs
            ), f"Expected written count 1 in INFO logs, got: {info_msgs}"
            assert not any(
                re.search(r"(?:written|wrote)\s+3\b", msg, re.IGNORECASE)
                for msg in info_msgs
            ), f"Logged total metas (3) instead of written rows (1): {info_msgs}"

        # Verify index.csv written to disk has exact warnings and empty file_path for skipped rows
        with open(out / "index.csv", newline="", encoding="utf-8") as fh:
            idx_rows = {row["name"]: row for row in csv.DictReader(fh)}
        assert len(idx_rows) == 3
        for m in under:
            row = idx_rows[m["name"]]
            assert row["warnings"] == ""
            assert row["file_path"] == m["file_path"]
            assert Path(row["file_path"]).exists()
        for m in over:
            row = idx_rows[m["name"]]
            assert row["file_path"] == ""
            assert row["warnings"] == m["warnings"]
            assert row["warnings"].startswith(f"Skipped: total residues {m['total_residues']} exceed 10")


class TestIdsFilterSemantics:
    @pytest.fixture
    def two_proteomes(self, tmp_path):
        fasta_a = tmp_path / "prot_a.fasta"
        fasta_b = tmp_path / "prot_b.fasta"
        fasta_a.write_text(">A1\nMKTAY\n>A2\nGVALS\n>A3\nACDEF\n")
        fasta_b.write_text(">B1\nLLKSD\n>B2\nMKQLQ\n")
        return fasta_a, fasta_b

    def test_intra_pairs_empty_ids_a_yields_zero(self, two_proteomes, tmp_path):
        fasta_a, _ = two_proteomes
        w = InteractomeWriter(fasta_a)
        metas = w.write_interactome_jobs("af3", str(tmp_path), mode="intra_pairs", ids_a=[])
        assert metas == []
        assert list(tmp_path.glob("*.json")) == []

    def test_inter_pairs_filters_and_empty_lists(self, two_proteomes, tmp_path):
        fasta_a, fasta_b = two_proteomes
        w = InteractomeWriter(fasta_a, fasta_b)

        m_a = w.write_interactome_jobs(
            "af3", str(tmp_path / "only_a"), mode="inter_pairs", ids_a=["A1"],
        )
        assert len(m_a) == 2
        assert {m["idA"] for m in m_a} == {"A1"}
        assert {m["idB"] for m in m_a} == {"B1", "B2"}

        m_b = w.write_interactome_jobs(
            "af3", str(tmp_path / "only_b"), mode="inter_pairs", ids_b=["B2"],
        )
        assert len(m_b) == 3
        assert {m["idA"] for m in m_b} == {"A1", "A2", "A3"}
        assert {m["idB"] for m in m_b} == {"B2"}

        m_both = w.write_interactome_jobs(
            "af3", str(tmp_path / "both"), mode="inter_pairs",
            ids_a=["A1", "A3"], ids_b=["B1"],
        )
        assert len(m_both) == 2
        assert {(m["idA"], m["idB"]) for m in m_both} == {("A1", "B1"), ("A3", "B1")}

        assert w.write_interactome_jobs(
            "af3", str(tmp_path / "empty_a"), mode="inter_pairs", ids_a=[],
        ) == []
        assert w.write_interactome_jobs(
            "af3", str(tmp_path / "empty_b"), mode="inter_pairs", ids_b=[],
        ) == []

    def test_homomers_filters_and_empty_list(self, two_proteomes, tmp_path):
        fasta_a, _ = two_proteomes
        w = InteractomeWriter(fasta_a)

        m_sub = w.write_interactome_jobs(
            "af3", str(tmp_path / "sub"), mode="homomers", nmin=2, nmax=3, ids_a=["A2"],
        )
        assert len(m_sub) == 2
        assert {m["idA"] for m in m_sub} == {"A2"}

        m_empty = w.write_interactome_jobs(
            "af3", str(tmp_path / "empty"), mode="homomers", nmin=2, nmax=3, ids_a=[],
        )
        assert m_empty == []

    def test_single_mode_write_jobs_empty_lists(self, two_proteomes, tmp_path):
        fasta_a, fasta_b = two_proteomes
        w_intra = InteractomeWriter(fasta_a)
        assert w_intra.write_interactome_jobs(
            "af3", str(tmp_path / "intra_empty"), mode="single", ids_a=[],
        ) == []

        w_inter = InteractomeWriter(fasta_a, fasta_b)
        m_only_b = w_inter.write_interactome_jobs(
            "af3", str(tmp_path / "inter_empty_a"), mode="single", ids_a=[], ids_b=["B2"],
        )
        assert [m["idA"] for m in m_only_b] == ["B2"]

        m_only_a = w_inter.write_interactome_jobs(
            "af3", str(tmp_path / "inter_empty_b"), mode="single", ids_a=["A1"], ids_b=[],
        )
        assert [m["idA"] for m in m_only_a] == ["A1"]


class TestDuplicateJobNameWarning:
    @pytest.mark.parametrize("engine", ["af3", "boltz2", "colabfold"])
    def test_inter_single_shared_ids_logs_warning(self, tmp_path, caplog, engine):
        fasta_a = tmp_path / "a.fasta"
        fasta_b = tmp_path / "b.fasta"
        fasta_a.write_text(">SharedProt\nMKTAY\n>UniqueA\nGVALS\n")
        fasta_b.write_text(">SharedProt\nLLKSD\n>UniqueB\nMKQLQ\n")
        w = InteractomeWriter(fasta_a, fasta_b)
        with caplog.at_level(logging.WARNING, logger="virus_interactome.writer"):
            w.write_interactome_jobs(engine, str(tmp_path / f"out_{engine}"), mode="single")
        assert any(
            r.levelno >= logging.WARNING
            and (
                "SharedProt" in r.message
                or "duplicate" in r.message.lower()
                or "collid" in r.message.lower()
            )
            for r in caplog.records
        )


class TestColabfoldValidation:
    def test_get_colabfold_input_happy_path_no_save(self):
        seqs = [("A", "ACDE", 1), ("B", "GGGG", 2)]
        seq_str = InteractomeWriter.get_colabfold_input(seqs)
        assert seq_str == "ACDE:GGGG:GGGG"

    def test_get_colabfold_input_writes_fasta_keyword_and_positional(self, tmp_path):
        seqs = [("A", "ACDE", 1), ("B", "GGGG", 2)]
        kw_path = tmp_path / "kw.fasta"
        pos_path = tmp_path / "pos.fasta"

        res_kw = InteractomeWriter.get_colabfold_input(seqs, save_path=str(kw_path))
        res_pos = InteractomeWriter.get_colabfold_input(seqs, str(pos_path))

        assert res_kw == "ACDE:GGGG:GGGG"
        assert res_pos == "ACDE:GGGG:GGGG"
        assert kw_path.exists()
        assert pos_path.exists()
        assert "ACDE:GGGG:GGGG" in kw_path.read_text(encoding="utf-8")
        assert "ACDE:GGGG:GGGG" in pos_path.read_text(encoding="utf-8")

    def test_get_colabfold_input_threshold_warning(self):
        long_seq = "A" * (COLABFOLD_THRESH // 2 + 10)
        seqs = [("A", long_seq, 2)]
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            InteractomeWriter.get_colabfold_input(seqs)
            assert any("exceed" in str(x.message).lower() for x in w)

        with warnings.catch_warnings(record=True) as w_custom:
            warnings.simplefilter("always")
            InteractomeWriter.get_colabfold_input([("A", "ACDEFGHIKL", 1)], residue_threshold=5)
            assert any("exceed" in str(x.message).lower() for x in w_custom)

    def test_get_colabfold_input_rejects_empty_list(self):
        with pytest.raises(ValueError, match="Invalid input for ColabFold"):
            InteractomeWriter.get_colabfold_input([])

    def test_get_colabfold_input_rejects_count_less_than_one(self):
        with pytest.raises(ValueError, match="Invalid input for ColabFold"):
            InteractomeWriter.get_colabfold_input([("A", "ACDE", 0)])

    def test_get_colabfold_input_rejects_invalid_aa(self):
        with pytest.raises(ValueError, match="Invalid input for ColabFold"):
            InteractomeWriter.get_colabfold_input([("A", "ACD*E", 1)])

    def test_colabfold_csv_rejects_zero_count_in_counts_map(self, dummy_fasta_path, tmp_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        first_id = next(iter(w.proteome_a.sequences))
        with pytest.raises(ValueError, match="Invalid input for ColabFold"):
            w.write_interactome_jobs(
                "colabfold", str(tmp_path), mode="intra_pairs",
                counts_map={first_id: 0},
            )

    def test_colabfold_csv_rejects_invalid_sequence_in_proteome(self, dummy_fasta_path, tmp_path):
        w = InteractomeWriter(str(dummy_fasta_path))
        first_id = next(iter(w.proteome_a.sequences))
        w.proteome_a.sequences[first_id] = "ACD*E"
        with pytest.raises(ValueError, match="Invalid input for ColabFold"):
            w.write_interactome_jobs("colabfold", str(tmp_path), mode="single")
