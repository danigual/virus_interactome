import json
import shutil
from pathlib import Path
import pytest
import numpy as np
from virus_interactome.utils import (
    process_full_data_af3,
    process_full_data_boltz,
    process_full_data_colabfold,
    parse_msa_metrics,
    load_json,
    check_sequence_validity,
    reorganize_colabfold_outputs,
)


# ---------------------------------------------------------------------------
# Boltz — missing file tests
# ---------------------------------------------------------------------------

def test_missing_cif_file_boltz(dummy_confidences_boltz, dummy_pae_boltz, dummy_plddt_boltz, dummy_pde_boltz):
    with pytest.raises(FileNotFoundError):
        process_full_data_boltz(
            "nonexistent.cif",
            pae_file=str(dummy_pae_boltz),
            plddt_file=str(dummy_plddt_boltz),
            pde_file=str(dummy_pde_boltz),
            confidence_file=str(dummy_confidences_boltz),
        )


def test_missing_pae_file_boltz(dummy_cif_boltz, dummy_confidences_boltz, dummy_plddt_boltz, dummy_pde_boltz):
    with pytest.raises(FileNotFoundError):
        process_full_data_boltz(
            str(dummy_cif_boltz),
            pae_file="missing.npz",
            plddt_file=str(dummy_plddt_boltz),
            pde_file=str(dummy_pde_boltz),
            confidence_file=str(dummy_confidences_boltz),
        )


def test_missing_plddt_file_boltz(dummy_cif_boltz, dummy_confidences_boltz, dummy_pae_boltz, dummy_pde_boltz):
    with pytest.raises(FileNotFoundError):
        process_full_data_boltz(
            str(dummy_cif_boltz),
            pae_file=str(dummy_pae_boltz),
            plddt_file="missing.npz",
            pde_file=str(dummy_pde_boltz),
            confidence_file=str(dummy_confidences_boltz),
        )


def test_missing_pde_file_boltz(dummy_cif_boltz, dummy_confidences_boltz, dummy_plddt_boltz, dummy_pae_boltz):
    with pytest.raises(FileNotFoundError):
        process_full_data_boltz(
            str(dummy_cif_boltz),
            pae_file=str(dummy_pae_boltz),
            plddt_file=str(dummy_plddt_boltz),
            pde_file="missing.npz",
            confidence_file=str(dummy_confidences_boltz),
        )


def test_missing_confidence_file_boltz(dummy_cif_boltz, dummy_pae_boltz, dummy_plddt_boltz, dummy_pde_boltz):
    with pytest.raises(FileNotFoundError):
        process_full_data_boltz(
            str(dummy_cif_boltz),
            pae_file=str(dummy_pae_boltz),
            plddt_file=str(dummy_plddt_boltz),
            pde_file=str(dummy_pde_boltz),
            confidence_file="missing.json",
        )


# ---------------------------------------------------------------------------
# Boltz — shape mismatch tests
# ---------------------------------------------------------------------------

def test_mismatched_pae_shapes_boltz(dummy_cif_boltz, dummy_bad_pae_boltz):
    with pytest.raises(ValueError, match="PAE and PDE shapes do not match"):
        process_full_data_boltz(str(dummy_cif_boltz), pae_file=str(dummy_bad_pae_boltz))


def test_mismatched_plddt_shapes_boltz(dummy_cif_boltz, dummy_bad_plddt_boltz):
    with pytest.raises(ValueError, match="pLDDT length"):
        process_full_data_boltz(str(dummy_cif_boltz), plddt_file=str(dummy_bad_plddt_boltz))


# ---------------------------------------------------------------------------
# Boltz — full processing
# ---------------------------------------------------------------------------

def test_process_full_data_boltz_with_dummy_data(
    dummy_cif_boltz, dummy_confidences_boltz, dummy_pae_boltz, dummy_plddt_boltz, dummy_pde_boltz
):
    data = process_full_data_boltz(
        str(dummy_cif_boltz),
        confidence_file=str(dummy_confidences_boltz),
        pae_file=str(dummy_pae_boltz),
        plddt_file=str(dummy_plddt_boltz),
        pde_file=str(dummy_pde_boltz),
    )

    expected_pae = np.load(str(dummy_pae_boltz))["pae"]
    expected_res_plddt = np.load(str(dummy_plddt_boltz))["plddt"] * 100
    expected_chain_boundaries_by_res = {"A": (0, 249), "B": (250, 453)}
    expected_chain_boundaries_by_atom = {"A": (0, 1898), "B": (1899, 3517)}

    assert "pae" in data
    assert np.array_equal(data["pae"], expected_pae)
    assert "ca_plddts" in data
    assert "cb_plddts" in data
    assert np.array_equal(data["ca_plddts"], expected_res_plddt)
    assert "chain_boundaries_by_res" in data
    assert "token_chain_ids" in data
    assert data["chain_boundaries_by_res"] == expected_chain_boundaries_by_res
    assert data["chain_boundaries_by_atom"] == expected_chain_boundaries_by_atom
    assert "ptm" in data
    assert "iptm" in data


@pytest.mark.parametrize("pair_chains_mode", ["missing", "none"])
def test_process_full_data_boltz_monomer_without_pair_chains_iptm(
    tmp_path,
    pair_chains_mode,
    dummy_cif_boltz,
    dummy_confidences_boltz,
    dummy_pae_boltz,
    dummy_plddt_boltz,
    dummy_pde_boltz,
):
    conf = load_json(dummy_confidences_boltz)
    if pair_chains_mode == "missing":
        conf.pop("pair_chains_iptm", None)
    else:
        conf["pair_chains_iptm"] = None
    conf.pop("ptm", None)
    conf.pop("iptm", None)
    mono_conf = tmp_path / f"confidence_monomer_{pair_chains_mode}_model_0.json"
    mono_conf.write_text(json.dumps(conf))

    data = process_full_data_boltz(
        str(dummy_cif_boltz),
        confidence_file=str(mono_conf),
        pae_file=str(dummy_pae_boltz),
        plddt_file=str(dummy_plddt_boltz),
        pde_file=str(dummy_pde_boltz),
    )
    assert data["iptm_chain_pair"] is None
    assert data["ptm"] is None
    assert data["iptm"] is None
    assert data["pae"].shape == np.load(str(dummy_pae_boltz))["pae"].shape


def test_process_full_data_boltz_non_protein_hetatm_chain_does_not_crash(
    tmp_path,
    dummy_cif_boltz,
    dummy_confidences_boltz,
    dummy_pae_boltz,
    dummy_plddt_boltz,
    dummy_pde_boltz,
):
    cif_dst = tmp_path / "with_ligand_model_0.cif"
    cif_text = dummy_cif_boltz.read_text()
    anchor = "ATOM 3518 C CE . MET 204 204 ? B 11.08400 10.74650 7.79210 1 2 B MET 47.354 1"
    hetatm_line = "HETATM 3519 ZN ZN . ZN 1 1 ? Z 0.00000 0.00000 0.00000 1 3 Z ZN 90.000 1"
    assert anchor in cif_text
    cif_dst.write_text(cif_text.replace(anchor, f"{anchor}\n{hetatm_line}", 1))

    data = process_full_data_boltz(
        str(cif_dst),
        confidence_file=str(dummy_confidences_boltz),
        pae_file=str(dummy_pae_boltz),
        plddt_file=str(dummy_plddt_boltz),
        pde_file=str(dummy_pde_boltz),
    )
    assert data["chain_boundaries_by_res"] == {"A": (0, 249), "B": (250, 453)}
    assert "Z" not in data["chain_boundaries_by_res"]
    assert data["chain_boundaries_by_atom"] == {"A": (0, 1898), "B": (1899, 3517)}


# ---------------------------------------------------------------------------
# AF3 — missing file tests
# ---------------------------------------------------------------------------

def test_missing_cif_file_af3(dummy_full_data_af3, dummy_summary_confidences_af3):
    with pytest.raises(FileNotFoundError):
        process_full_data_af3(
            "nonexistent.cif",
            json_path=str(dummy_full_data_af3),
            summary_json_path=str(dummy_summary_confidences_af3),
        )


def test_missing_full_data_json_af3(dummy_cif_af3, dummy_summary_confidences_af3):
    with pytest.raises(FileNotFoundError):
        process_full_data_af3(
            str(dummy_cif_af3),
            json_path="non_existent.json",
            summary_json_path=str(dummy_summary_confidences_af3),
        )


def test_missing_summary_json_af3(dummy_cif_af3, dummy_full_data_af3):
    with pytest.raises(FileNotFoundError):
        process_full_data_af3(
            str(dummy_cif_af3),
            json_path=str(dummy_full_data_af3),
            summary_json_path="non_existent.json",
        )


# ---------------------------------------------------------------------------
# AF3 — full processing
# ---------------------------------------------------------------------------

def test_process_full_data_af3_with_dummy_data(dummy_full_data_af3, dummy_summary_confidences_af3, dummy_cif_af3):
    data = process_full_data_af3(
        str(dummy_cif_af3),
        json_path=str(dummy_full_data_af3),
        summary_json_path=str(dummy_summary_confidences_af3),
    )

    full_data = load_json(dummy_full_data_af3)
    expected_pae = full_data["pae"]
    expected_atom_plddt = full_data["atom_plddts"]
    expected_chain_boundaries_by_res = {"A": (0, 249), "B": (250, 453)}
    expected_chain_boundaries_by_atom = {"A": (0, 1899), "B": (1900, 3519)}

    assert "pae" in data
    assert np.array_equal(data["pae"], expected_pae)
    assert "atom_plddts" in data
    assert np.array_equal(data["atom_plddts"], expected_atom_plddt)
    assert "cb_plddts" in data
    assert "chain_boundaries_by_res" in data
    assert data["chain_boundaries_by_res"] == expected_chain_boundaries_by_res
    assert data["chain_boundaries_by_atom"] == expected_chain_boundaries_by_atom
    assert "ptm" in data
    assert data["ptm"] == pytest.approx(0.54)
    assert "iptm" in data
    assert data["iptm"] == pytest.approx(0.86)
    assert "token_chain_ids" in data


def test_process_full_data_af3_accepts_path_and_auto_infers_json(
    tmp_path, dummy_cif_af3, dummy_full_data_af3, dummy_summary_confidences_af3
):
    cif_dst = tmp_path / "fold_my_model_prot_model_0.cif"
    full_dst = tmp_path / "fold_my_model_prot_full_data_0.json"
    summary_dst = tmp_path / "fold_my_model_prot_summary_confidences_0.json"
    shutil.copy2(dummy_cif_af3, cif_dst)
    shutil.copy2(dummy_full_data_af3, full_dst)
    shutil.copy2(dummy_summary_confidences_af3, summary_dst)

    data = process_full_data_af3(cif_dst)

    assert data["ptm"] == pytest.approx(0.54)
    assert data["iptm"] == pytest.approx(0.86)
    assert data["chain_boundaries_by_res"] == {"A": (0, 249), "B": (250, 453)}
    assert data["chain_boundaries_by_atom"] == {"A": (0, 1899), "B": (1900, 3519)}
    for start, end in data["chain_boundaries_by_atom"].values():
        assert type(start) is int
        assert type(end) is int


def test_process_full_data_af3_missing_ptm_iptm_returns_none(
    tmp_path, dummy_cif_af3, dummy_full_data_af3
):
    summary_dst = tmp_path / "summary_empty.json"
    summary_dst.write_text(json.dumps({}))

    data = process_full_data_af3(
        Path(dummy_cif_af3),
        json_path=Path(dummy_full_data_af3),
        summary_json_path=summary_dst,
    )
    assert data["ptm"] is None
    assert data["iptm"] is None


def test_process_full_data_af3_non_protein_hetatm_chain_does_not_crash(
    tmp_path, dummy_cif_af3, dummy_full_data_af3, dummy_summary_confidences_af3
):
    cif_dst = tmp_path / "fold_with_ligand_model_0.cif"
    cif_text = dummy_cif_af3.read_text()
    hetatm_line = "HETATM 3521 ZN ZN . ZN Z 3 1 ? 0.000 0.000 0.000 1.00 90.00 1 Z 1 "
    assert cif_text.rstrip().endswith("#")
    cif_dst.write_text(cif_text.rstrip()[:-1] + hetatm_line + "\n#\n")

    full_data = load_json(dummy_full_data_af3)
    full_data["token_chain_ids"].append("Z")
    full_data["atom_chain_ids"].append("Z")
    full_data["atom_plddts"].append(90.0)
    full_dst = tmp_path / "fold_with_ligand_full_data_0.json"
    full_dst.write_text(json.dumps(full_data))

    data = process_full_data_af3(
        cif_dst,
        json_path=full_dst,
        summary_json_path=dummy_summary_confidences_af3,
    )
    assert data["chain_boundaries_by_res"] == {"A": (0, 249), "B": (250, 453)}
    assert "Z" not in data["chain_boundaries_by_res"]
    assert data["chain_boundaries_by_atom"] == {"A": (0, 1899), "B": (1900, 3519)}
    for start, end in data["chain_boundaries_by_atom"].values():
        assert type(start) is int
        assert type(end) is int


# ---------------------------------------------------------------------------
# check_sequence_validity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seq,expected", [
    ("ACDEFGHIKLMNPQRSTVWY", True),
    ("ACDE", True),
    ("ACDZ", False),
    ("ACD*E", False),
    ("", False),
    ("acde", False),
])
def test_check_sequence_validity(seq, expected):
    assert check_sequence_validity(seq) == expected


# ---------------------------------------------------------------------------
# parse_msa_metrics
# ---------------------------------------------------------------------------

def test_parse_msa_metrics_missing_file(tmp_path):
    assert parse_msa_metrics("nonexistent.a3m") == {"msa_depth": 0, "msa_coverage": 0.0}
    assert parse_msa_metrics(tmp_path / "does_not_exist.a3m") == {"msa_depth": 0, "msa_coverage": 0.0}


def test_parse_msa_metrics_empty_file(tmp_path):
    a3m = tmp_path / "empty.a3m"
    a3m.write_text("")
    result = parse_msa_metrics(str(a3m))
    assert result == {"msa_depth": 0, "msa_coverage": 0.0}


def test_parse_msa_metrics_query_only(tmp_path):
    a3m = tmp_path / "query_only.a3m"
    a3m.write_text(">query\nMKTAYIAKQR\n")
    result = parse_msa_metrics(str(a3m))
    assert result == {"msa_depth": 0, "msa_coverage": 0.0}

    # Wrapped ColabFold query with # header and no hits must also report depth 0
    cf_query_only = tmp_path / "cf_query_only.a3m"
    cf_query_only.write_text("#5,5\t1,1\n\n>101\t102\nMKTAY\nIAKQR\n")
    assert parse_msa_metrics(cf_query_only) == {"msa_depth": 0, "msa_coverage": 0.0}


def test_parse_msa_metrics_with_hits(tmp_path):
    # query: 10 aa; hit1 has 2 gaps -> 8 non-gap / 10 = 0.8; hit2 same
    a3m = tmp_path / "hits.a3m"
    a3m.write_text(">query\nMKTAYIAKQR\n>hit1\nMKTAY--KQR\n>hit2\n--TAYIAKQR\n")
    result = parse_msa_metrics(str(a3m))
    assert result["msa_depth"] == 2
    assert result["msa_coverage"] == pytest.approx(0.8)


def test_parse_msa_metrics_full_coverage_hit(tmp_path):
    a3m = tmp_path / "full.a3m"
    a3m.write_text(">query\nAAAA\n>hit1\nAAAA\n>hit2\nAAA-\n")
    result = parse_msa_metrics(str(a3m))
    assert result["msa_depth"] == 2
    # hit1: 4/4=1.0, hit2: 3/4=0.75 → mean = 0.875
    assert result["msa_coverage"] == pytest.approx(0.875)


def test_parse_msa_metrics_colabfold_multimer_a3m_and_path(tmp_path):
    """Real-style ColabFold multimer .a3m with # header, wrapped sequences,
    lowercase A3M insertions, gaps (dashes and dots), and blank lines."""
    a3m = tmp_path / "E1B_55K__hexon.a3m"
    # Query: 10 uppercase residues wrapped across 2 lines ("MKTAY" + "IAKQR")
    # Hit 1: wrapped, lowercase insertions stripped -> "MKTAY--KQR" -> 8/10 = 0.8
    # Hit 2: dots + dashes + lowercase -> "--AY..QR" -> 4/10 = 0.4
    # Hit 3: long lowercase insertions must NOT inflate coverage -> "MKT-------" -> 3/10 = 0.3
    # Expected depth = 3, coverage = round((0.8 + 0.4 + 0.3) / 3, 3) = 0.5 (< 1.0)
    a3m.write_text(
        "#496,952\t1,1\n"
        "\n"
        ">101\t102\n"
        "MKTAY\n"
        "IAKQR\n"
        "\n"
        ">hit1\n"
        "MKTaaAY--\n"
        "KQRbb\n"
        ">hit2\n"
        "--taAY..QR\n"
        "\n"
        ">hit3\n"
        "MKTaaaaaaaaaaaa--\n"
        "-----\n"
    )
    result = parse_msa_metrics(a3m)  # Path input
    assert result["msa_depth"] == 3
    assert result["msa_coverage"] == pytest.approx(0.5)
    assert result["msa_coverage"] < 1.0


def test_parse_msa_metrics_lowercase_stripping_and_clamping_above_one(tmp_path):
    """Verify lowercase insertions do not push coverage > 1.0 (or inflate it),
    while genuine uppercase excess > query_len is clamped to 1.0."""
    a3m = tmp_path / "coverage_clamp.a3m"
    # Query: 4 aligned uppercase residues ("ACDE")
    # Hit 1: "ACzzzzzz--" -> lowercase stripped -> "AC--" -> 2/4 = 0.5
    #   (if lowercase were NOT stripped: 8/4 -> clamped 1.0)
    # Hit 2: "ACDEFG" -> 6 uppercase residues > query_len 4 -> clamped min(1.0, 6/4) = 1.0
    #   (if clamping were missing: 6/4 = 1.5 -> mean = 1.0)
    # Expected mean = (0.5 + 1.0) / 2 = 0.75
    a3m.write_text(">query\nACDE\n>hit1\nACzzzzzz--\n>hit2\nACDEFG\n")
    result = parse_msa_metrics(a3m)
    assert result["msa_depth"] == 2
    assert result["msa_coverage"] == pytest.approx(0.75)


def test_parse_msa_metrics_comment_only_and_all_gap_query(tmp_path):
    comment_only = tmp_path / "comment_only.a3m"
    comment_only.write_text("#496,952\t1,1\n\n# another comment\n")
    assert parse_msa_metrics(comment_only) == {"msa_depth": 0, "msa_coverage": 0.0}

    all_gap_query = tmp_path / "all_gap.a3m"
    all_gap_query.write_text("#10\t1\n>101\n----....\n>hit1\nAAAA\n")
    assert parse_msa_metrics(all_gap_query) == {"msa_depth": 0, "msa_coverage": 0.0}

    lowercase_only_query = tmp_path / "lowercase_only.a3m"
    lowercase_only_query.write_text(">query\nabcdef\n>hit1\nABCDEF\n")
    assert parse_msa_metrics(lowercase_only_query) == {"msa_depth": 0, "msa_coverage": 0.0}


# ---------------------------------------------------------------------------
# process_full_data_colabfold — missing file errors
# ---------------------------------------------------------------------------

def test_process_full_data_colabfold_missing_mol_file(tmp_path):
    scores = tmp_path / "scores.json"
    scores.write_text("{}")
    with pytest.raises(FileNotFoundError):
        process_full_data_colabfold("nonexistent_unrelaxed_rank_001.pdb", str(scores))


def test_process_full_data_colabfold_missing_scores_json(dummy_cif_af3):
    with pytest.raises(FileNotFoundError):
        process_full_data_colabfold(str(dummy_cif_af3), "nonexistent_scores.json")


# ---------------------------------------------------------------------------
# process_full_data_colabfold — full processing
# ---------------------------------------------------------------------------

@pytest.fixture
def colabfold_scores_json(tmp_path):
    """Synthetic ColabFold scores JSON matching dummy_cif_af3 (454 CA residues)."""
    n_res = 454  # Chain A: 250, Chain B: 204
    rng = np.random.default_rng(0)
    scores = {
        "pae": rng.uniform(0, 15, (n_res, n_res)).tolist(),
        "plddt": (np.ones(n_res) * 75.0).tolist(),
        "ptm": 0.6,
        "iptm": 0.72,
    }
    path = tmp_path / "colabfold_scores.json"
    path.write_text(json.dumps(scores))
    return path


def test_process_full_data_colabfold_returns_expected_keys(dummy_cif_af3, colabfold_scores_json):
    data = process_full_data_colabfold(str(dummy_cif_af3), str(colabfold_scores_json))
    for key in ("pae", "atom_plddts", "ca_plddts", "cb_plddts",
                "chain_boundaries_by_res", "chain_boundaries_by_atom",
                "token_chain_ids", "ptm", "iptm", "iptm_chain_pair"):
        assert key in data, f"Missing key: {key}"


def test_process_full_data_colabfold_chain_boundaries(dummy_cif_af3, colabfold_scores_json):
    data = process_full_data_colabfold(str(dummy_cif_af3), str(colabfold_scores_json))
    assert data["chain_boundaries_by_res"] == {"A": (0, 249), "B": (250, 453)}


def test_process_full_data_colabfold_confidences(dummy_cif_af3, colabfold_scores_json):
    data = process_full_data_colabfold(str(dummy_cif_af3), str(colabfold_scores_json))
    assert data["ptm"] == pytest.approx(0.6)
    assert data["iptm"] == pytest.approx(0.72)
    assert data["ca_plddts"].shape == (454,)
    assert data["pae"].shape == (454, 454)


def test_process_full_data_colabfold_relaxed_pdb_auto_finds_scores_and_a3m(tmp_path, data_dir):
    cf_dir = data_dir / "colabfold_dummy_example"
    src_pdb = cf_dir / "pVI__protease_unrelaxed_rank_001_alphafold2_multimer_v3_model_3_seed_000.pdb"
    src_scores = cf_dir / "pVI__protease_scores_rank_001_alphafold2_multimer_v3_model_3_seed_000.json"

    pdb_dst = tmp_path / "unrelaxed_prot__relaxed_partner_relaxed_rank_001_alphafold2_multimer_v3_model_1.pdb"
    scores_dst = tmp_path / "unrelaxed_prot__relaxed_partner_scores_rank_001_alphafold2_multimer_v3_model_1.json"
    a3m_dst = tmp_path / "unrelaxed_prot__relaxed_partner.a3m"

    shutil.copy2(src_pdb, pdb_dst)
    shutil.copy2(src_scores, scores_dst)
    # Query: 4 aa; hit1: 3/4 = 0.75, hit2: 2/4 = 0.5 -> depth=2, coverage=0.625
    a3m_dst.write_text("#2,2\t1,1\n>101\t102\nACDE\n>hit1\nACD-\n>hit2\nAC--\n")

    data = process_full_data_colabfold(str(pdb_dst))
    expected_scores = load_json(src_scores)

    assert data["msa_depth"] == 2
    assert data["msa_coverage"] == pytest.approx(0.625)
    assert data["ptm"] == pytest.approx(expected_scores["ptm"])
    assert data["iptm"] == pytest.approx(expected_scores["iptm"])


def test_process_full_data_colabfold_relaxed_pdb_finds_a3m_in_parent_dir(tmp_path, data_dir):
    cf_dir = data_dir / "colabfold_dummy_example"
    src_pdb = cf_dir / "pVI__protease_unrelaxed_rank_001_alphafold2_multimer_v3_model_3_seed_000.pdb"
    src_scores = cf_dir / "pVI__protease_scores_rank_001_alphafold2_multimer_v3_model_3_seed_000.json"

    sub_dir = tmp_path / "unrelaxed_prot__relaxed_partner"
    sub_dir.mkdir()
    pdb_dst = sub_dir / "unrelaxed_prot__relaxed_partner_relaxed_rank_001_alphafold2_multimer_v3_model_1.pdb"
    scores_dst = sub_dir / "unrelaxed_prot__relaxed_partner_scores_rank_001_alphafold2_multimer_v3_model_1.json"
    # .a3m placed ONLY in parent directory (fallback path)
    a3m_parent = tmp_path / "unrelaxed_prot__relaxed_partner.a3m"

    shutil.copy2(src_pdb, pdb_dst)
    shutil.copy2(src_scores, scores_dst)
    # Query: 4 aa; hit1: 2/4 = 0.5 -> depth=1, coverage=0.5
    a3m_parent.write_text("#2,2\t1,1\n>101\t102\nACDE\n>hit1\nAC--\n")

    data = process_full_data_colabfold(str(pdb_dst))
    assert data["msa_depth"] == 1
    assert data["msa_coverage"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# reorganize_colabfold_outputs
# ---------------------------------------------------------------------------

@pytest.fixture
def flat_colabfold_dir(tmp_path):
    """Flat ColabFold batch output with two jobs, global files, and edge cases."""
    files = [
        # Job A__B: pdb, json, png, a3m
        "ORF1__ORF2_unrelaxed_rank_001_model_1_seed_000.pdb",
        "ORF1__ORF2_scores_rank_001_model_1_seed_000.json",
        "ORF1__ORF2_plddt.png",
        "ORF1__ORF2.a3m",
        # Job A__B: done marker — must stay at top level
        "ORF1__ORF2.done.txt",
        # Job C__D: pdb, json
        "ORF3__ORF4_unrelaxed_rank_001_model_1_seed_000.pdb",
        "ORF3__ORF4_scores_rank_001_model_1_seed_000.json",
        "ORF3__ORF4.done.txt",
        # Global ColabFold cache — no __ pattern, must stay
        "bfd.mgnify30.metaeuk30.smag30.a3m",
    ]
    for name in files:
        (tmp_path / name).write_text("")
    # _env directory for job A__B
    env_dir = tmp_path / "ORF1__ORF2_env"
    env_dir.mkdir()
    (env_dir / "uniref.a3m").write_text("")
    return tmp_path


def test_reorganize_creates_subdirectories(flat_colabfold_dir):
    n = reorganize_colabfold_outputs(flat_colabfold_dir)
    assert n == 2
    assert (flat_colabfold_dir / "ORF1__ORF2").is_dir()
    assert (flat_colabfold_dir / "ORF3__ORF4").is_dir()


def test_reorganize_moves_pdb_json_png_a3m(flat_colabfold_dir):
    reorganize_colabfold_outputs(flat_colabfold_dir)
    job = flat_colabfold_dir / "ORF1__ORF2"
    assert (job / "ORF1__ORF2_unrelaxed_rank_001_model_1_seed_000.pdb").exists()
    assert (job / "ORF1__ORF2_scores_rank_001_model_1_seed_000.json").exists()
    assert (job / "ORF1__ORF2_plddt.png").exists()
    assert (job / "ORF1__ORF2.a3m").exists()


def test_reorganize_moves_env_dir(flat_colabfold_dir):
    reorganize_colabfold_outputs(flat_colabfold_dir)
    assert (flat_colabfold_dir / "ORF1__ORF2" / "ORF1__ORF2_env").is_dir()
    assert (flat_colabfold_dir / "ORF1__ORF2" / "ORF1__ORF2_env" / "uniref.a3m").exists()
    assert not (flat_colabfold_dir / "ORF1__ORF2_env").exists()


def test_reorganize_leaves_done_txt_at_top_level(flat_colabfold_dir):
    reorganize_colabfold_outputs(flat_colabfold_dir)
    assert (flat_colabfold_dir / "ORF1__ORF2.done.txt").exists()
    assert (flat_colabfold_dir / "ORF3__ORF4.done.txt").exists()
    assert not (flat_colabfold_dir / "ORF1__ORF2" / "ORF1__ORF2.done.txt").exists()


def test_reorganize_leaves_global_files_at_top_level(flat_colabfold_dir):
    reorganize_colabfold_outputs(flat_colabfold_dir)
    assert (flat_colabfold_dir / "bfd.mgnify30.metaeuk30.smag30.a3m").exists()


def test_reorganize_is_idempotent(flat_colabfold_dir):
    reorganize_colabfold_outputs(flat_colabfold_dir)
    n = reorganize_colabfold_outputs(flat_colabfold_dir)
    assert n == 0


def test_reorganize_dry_run_moves_nothing(flat_colabfold_dir):
    n = reorganize_colabfold_outputs(flat_colabfold_dir, dry_run=True)
    assert n == 2
    assert not (flat_colabfold_dir / "ORF1__ORF2").is_dir()
    assert (flat_colabfold_dir / "ORF1__ORF2_plddt.png").exists()


def test_reorganize_invalid_dir_raises():
    with pytest.raises(ValueError, match="Not a directory"):
        reorganize_colabfold_outputs("/nonexistent/path/xyz")


def test_reorganize_empty_dir_returns_zero(tmp_path):
    assert reorganize_colabfold_outputs(tmp_path) == 0


def test_reorganize_mixed_state(tmp_path):
    """Already-organized job dirs coexist with flat files for a new job."""
    existing = tmp_path / "ORF1__ORF2"
    existing.mkdir()
    (existing / "ORF1__ORF2_unrelaxed_rank_001_model_1_seed_000.pdb").write_text("")
    (tmp_path / "ORF3__ORF4_unrelaxed_rank_001_model_1_seed_000.pdb").write_text("")
    (tmp_path / "ORF3__ORF4_scores_rank_001_model_1_seed_000.json").write_text("")

    n = reorganize_colabfold_outputs(tmp_path)
    assert n == 1
    assert (tmp_path / "ORF3__ORF4").is_dir()
    assert not (tmp_path / "ORF3__ORF4_unrelaxed_rank_001_model_1_seed_000.pdb").exists()


def test_reorganize_preserves_underscores_in_both_protein_ids(tmp_path):
    files = [
        "E1B_55K__hexon_1_unrelaxed_rank_001_alphafold2_multimer_v3_model_1_seed_000.pdb",
        "E1B_55K__hexon_1_scores_rank_001_alphafold2_multimer_v3_model_1_seed_000.json",
        "hexon__E1B_55K.a3m",
        "hexon__E1B_55K_coverage.png",
        "hexon__E1B_55K_pae.png",
        "hexon__E1B_55K_plddt.png",
        "hexon__E1B_55K_predicted_aligned_error_v1.json",
        "hexon__E1B_55K.done.txt",
    ]
    for name in files:
        (tmp_path / name).write_text("")
    env_dir = tmp_path / "hexon__E1B_55K_env"
    env_dir.mkdir()
    (env_dir / "uniref.a3m").write_text("")

    n = reorganize_colabfold_outputs(tmp_path)
    assert n == 2
    assert (tmp_path / "E1B_55K__hexon_1" / "E1B_55K__hexon_1_unrelaxed_rank_001_alphafold2_multimer_v3_model_1_seed_000.pdb").exists()
    assert (tmp_path / "E1B_55K__hexon_1" / "E1B_55K__hexon_1_scores_rank_001_alphafold2_multimer_v3_model_1_seed_000.json").exists()
    assert not (tmp_path / "E1B_55K__hexon").exists()

    job_b = tmp_path / "hexon__E1B_55K"
    assert (job_b / "hexon__E1B_55K.a3m").exists()
    assert (job_b / "hexon__E1B_55K_coverage.png").exists()
    assert (job_b / "hexon__E1B_55K_pae.png").exists()
    assert (job_b / "hexon__E1B_55K_plddt.png").exists()
    assert (job_b / "hexon__E1B_55K_predicted_aligned_error_v1.json").exists()
    assert (job_b / "hexon__E1B_55K_env" / "uniref.a3m").exists()
    assert not (tmp_path / "hexon__E1B").exists()
    assert (tmp_path / "hexon__E1B_55K.done.txt").exists()
    assert not (job_b / "hexon__E1B_55K.done.txt").exists()


def test_reorganize_preserves_dots_in_protein_b(tmp_path):
    for name in (
        "protA__P12345.1_unrelaxed_rank_001.pdb",
        "protA__P12345.1.a3m",
        "protA__P12345.1.done.txt",
    ):
        (tmp_path / name).write_text("")

    n = reorganize_colabfold_outputs(tmp_path)
    assert n == 1
    job = tmp_path / "protA__P12345.1"
    assert (job / "protA__P12345.1_unrelaxed_rank_001.pdb").exists()
    assert (job / "protA__P12345.1.a3m").exists()
    assert not (tmp_path / "protA__P12345").exists()
    assert (tmp_path / "protA__P12345.1.done.txt").exists()
    assert reorganize_colabfold_outputs(tmp_path) == 0


def test_reorganize_merges_existing_env_dir_and_leaves_bare_dirs_untouched(tmp_path):
    bare_dir = tmp_path / "ORF52__3"
    bare_dir.mkdir()
    (bare_dir / "keep.txt").write_text("keep")

    bare_dotted_dir = tmp_path / "protA__P12345.1"
    bare_dotted_dir.mkdir()
    (bare_dotted_dir / "keep.txt").write_text("keep")

    dest_env = tmp_path / "hexon__E1B_55K" / "hexon__E1B_55K_env"
    dest_env.mkdir(parents=True)
    (dest_env / "existing.a3m").write_text("old")

    src_env = tmp_path / "hexon__E1B_55K_env"
    src_env.mkdir()
    (src_env / "incoming.a3m").write_text("new")

    n = reorganize_colabfold_outputs(tmp_path)
    assert n == 0  # hexon__E1B_55K already existed; _env merged into it
    assert not src_env.exists()
    assert (dest_env / "existing.a3m").read_text() == "old"
    assert (dest_env / "incoming.a3m").read_text() == "new"
    assert (bare_dir / "keep.txt").exists()
    assert (bare_dotted_dir / "keep.txt").exists()


def test_reorganize_dry_run_with_underscored_and_dotted_names(tmp_path):
    files = [
        "E1B_55K__hexon_1_unrelaxed_rank_001.pdb",
        "protA__P12345.1.a3m",
        "protA__P12345.1.done.txt",
        "hexon__E1B_55K_coverage.png",
    ]
    for name in files:
        (tmp_path / name).write_text("x")
    env_dir = tmp_path / "hexon__E1B_55K_env"
    env_dir.mkdir()
    (env_dir / "uniref.a3m").write_text("y")

    n = reorganize_colabfold_outputs(tmp_path, dry_run=True)
    assert n == 3
    # Zero new directories created
    assert not (tmp_path / "E1B_55K__hexon_1").exists()
    assert not (tmp_path / "protA__P12345.1").exists()
    assert not (tmp_path / "hexon__E1B_55K").exists()
    # All files and original _env dir untouched
    for name in files:
        assert (tmp_path / name).exists()
    assert (env_dir / "uniref.a3m").exists()


def test_reorganize_protein_name_ending_in_suffix_token(tmp_path):
    """Protein B ending in '_env' or '_pae' must not be truncated prematurely."""
    files = [
        "protA__my_env_unrelaxed_rank_001.pdb",
        "protA__my_env.done.txt",
        "protA__my_pae.a3m",
        "protA__my_pae_pae.png",
        "protA__my_pae.done.txt",
    ]
    for name in files:
        (tmp_path / name).write_text("")
    env_dir = tmp_path / "protA__my_env_env"
    env_dir.mkdir()
    (env_dir / "uniref.a3m").write_text("")

    n = reorganize_colabfold_outputs(tmp_path)
    assert n == 2
    assert (tmp_path / "protA__my_env" / "protA__my_env_unrelaxed_rank_001.pdb").exists()
    assert (tmp_path / "protA__my_env" / "protA__my_env_env" / "uniref.a3m").exists()
    assert (tmp_path / "protA__my_pae" / "protA__my_pae.a3m").exists()
    assert (tmp_path / "protA__my_pae" / "protA__my_pae_pae.png").exists()
    assert not (tmp_path / "protA__my").exists()
    assert (tmp_path / "protA__my_env.done.txt").exists()
    assert (tmp_path / "protA__my_pae.done.txt").exists()
    assert not (tmp_path / "protA__my_env" / "protA__my_env.done.txt").exists()
    assert not (tmp_path / "protA__my_pae" / "protA__my_pae.done.txt").exists()


# ---------------------------------------------------------------------------
# load_boltz_input
# ---------------------------------------------------------------------------

from virus_interactome.utils import load_boltz_input
import pandas as pd


def _write_yaml(tmp_path, content, name="job.yaml"):
    p = tmp_path / name
    p.write_text(content)
    return p


class TestLoadBoltzInput:

    def test_job_name_from_filename_when_none(self, tmp_path):
        p = _write_yaml(tmp_path, "sequences:\n  - protein:\n      id: ['A']\n      sequence: MKTAY\n", "myjob.yaml")
        result = load_boltz_input(str(p), job_name=None)
        assert result[0]["name"] == "myjob"

    def test_explicit_job_name_used(self, tmp_path):
        p = _write_yaml(tmp_path, "sequences:\n  - protein:\n      id: ['A']\n      sequence: MKTAY\n")
        result = load_boltz_input(str(p), job_name="custom")
        assert result[0]["name"] == "custom"

    def test_new_format_list_id_count(self, tmp_path):
        p = _write_yaml(tmp_path, "sequences:\n  - protein:\n      id: ['A', 'B', 'C']\n      sequence: MKTAY\n")
        result = load_boltz_input(str(p))
        assert result[0]["sequences"][0]["proteinChain"]["count"] == 3

    def test_legacy_multiple_chains_count(self, tmp_path):
        p = _write_yaml(tmp_path, "sequences:\n  - protein:\n      id: A\n      sequence: MKTAY\n      multiple_chains: \"B,C\"\n")
        result = load_boltz_input(str(p))
        assert result[0]["sequences"][0]["proteinChain"]["count"] == 3

    def test_legacy_single_chain_count(self, tmp_path):
        p = _write_yaml(tmp_path, "sequences:\n  - protein:\n      id: A\n      sequence: MKTAY\n")
        result = load_boltz_input(str(p))
        assert result[0]["sequences"][0]["proteinChain"]["count"] == 1

    def test_null_id_defaults_to_count_one(self, tmp_path):
        p = _write_yaml(tmp_path, "sequences:\n  - protein:\n      sequence: MKTAY\n")
        result = load_boltz_input(str(p))
        assert result[0]["sequences"][0]["proteinChain"]["count"] == 1

    def test_sequence_preserved(self, tmp_path):
        p = _write_yaml(tmp_path, "sequences:\n  - protein:\n      id: ['A']\n      sequence: MKTAYI\n")
        result = load_boltz_input(str(p))
        assert result[0]["sequences"][0]["proteinChain"]["sequence"] == "MKTAYI"


# ---------------------------------------------------------------------------
# df_to_pdf
# ---------------------------------------------------------------------------

from virus_interactome.utils import df_to_pdf


class TestDfToPdf:

    def _sample_df(self):
        return pd.DataFrame({"score": [0.8, 0.3, 0.6], "label": ["A", "B", "C"]})

    def test_creates_pdf_file(self, tmp_path):
        out = tmp_path / "out.pdf"
        df_to_pdf(self._sample_df(), str(out))
        assert out.exists()

    def test_empty_columns_raises(self, tmp_path):
        out = tmp_path / "out.pdf"
        with pytest.raises(ValueError):
            df_to_pdf(pd.DataFrame(), str(out))

    def test_callable_rule(self, tmp_path):
        out = tmp_path / "out.pdf"
        df_to_pdf(self._sample_df(), str(out), bold_rules={"score": lambda v: v > 0.5})
        assert out.exists()

    def test_tuple_rule_gt(self, tmp_path):
        out = tmp_path / "out.pdf"
        df_to_pdf(self._sample_df(), str(out), bold_rules={"score": ("gt", 0.5)})
        assert out.exists()

    def test_dict_rule(self, tmp_path):
        out = tmp_path / "out.pdf"
        df_to_pdf(self._sample_df(), str(out), bold_rules={"score": {"op": "lt", "value": 0.5}})
        assert out.exists()

    def test_contains_rule(self, tmp_path):
        out = tmp_path / "out.pdf"
        df_to_pdf(self._sample_df(), str(out), bold_rules={"label": ("contains", "A")})
        assert out.exists()

    def test_in_rule(self, tmp_path):
        out = tmp_path / "out.pdf"
        df_to_pdf(self._sample_df(), str(out), bold_rules={"label": ("in", {"A", "C"})})
        assert out.exists()

    def test_eq_and_ne_rules(self, tmp_path):
        out = tmp_path / "out.pdf"
        df_to_pdf(self._sample_df(), str(out), bold_rules={"label": ("eq", "B")})
        assert out.exists()

    def test_invalid_rule_spec_raises(self, tmp_path):
        out = tmp_path / "out.pdf"
        with pytest.raises(ValueError, match="Invalid rule"):
            df_to_pdf(self._sample_df(), str(out), bold_rules={"score": 42})

    def test_unsupported_op_raises(self, tmp_path):
        out = tmp_path / "out.pdf"
        with pytest.raises(ValueError, match="Unsupported operator"):
            df_to_pdf(self._sample_df(), str(out), bold_rules={"score": ("badop", 1)})

    def test_missing_column_in_rule_ignored(self, tmp_path):
        out = tmp_path / "out.pdf"
        df_to_pdf(self._sample_df(), str(out), bold_rules={"nonexistent": ("gt", 0)})
        assert out.exists()
