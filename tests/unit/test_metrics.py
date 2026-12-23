import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest

from virus_interactome.metrics import (
    calc_d0,
    calc_d0_array,
    calculate_all_metrics,
    calculate_ipsae,
    calculate_LIS,
    calculate_LIS_family,
    calculate_pdockq,
    calculate_pdockq2,
    classify_chains,
    ptm_func,
)
from virus_interactome.utils import process_full_data_af3


def test_calculate_pdockq(dummy_mol_path):
    full_data = process_full_data_af3(str(dummy_mol_path))
    plddt_by_res = np.array(full_data["cb_plddts"])
    result = calculate_pdockq(str(dummy_mol_path), plddt_by_res)

    expected = pd.DataFrame({"chain1": ["A"], "chain2": ["B"], "pDockQ": [0.4685032816442164]})
    pd.testing.assert_frame_equal(result, expected, atol=1e-6)


def test_calculate_pdockq2(dummy_mol_path):
    full_data = process_full_data_af3(str(dummy_mol_path))
    plddt_by_res = np.array(full_data["cb_plddts"])
    pae = np.array(full_data["pae"])
    result = calculate_pdockq2(str(dummy_mol_path), plddt_by_res, pae)

    expected = pd.DataFrame({
        "chain1": ["A", "B"],
        "chain2": ["B", "A"],
        "pDockQ2": [0.42800951458731734, 0.38320326568380014],
    })
    pd.testing.assert_frame_equal(result, expected, atol=1e-6)


def test_calculate_LIS(dummy_mol_path, dummy_json_path):
    with open(dummy_json_path, "r") as f:
        full_data = json.load(f)
    pae = np.array(full_data["pae"])
    result = calculate_LIS(str(dummy_mol_path), pae)

    expected = pd.DataFrame({
        "chain1": ["A", "B"],
        "chain2": ["B", "A"],
        "LIS": [0.46360432330827067, 0.4772722012190417],
    })
    pd.testing.assert_frame_equal(result, expected, atol=1e-6)


def test_calculate_LIS_family_columns(dummy_mol_path, dummy_json_path):
    """calculate_LIS_family returns all expected columns."""
    with open(dummy_json_path) as f:
        full_data = json.load(f)
    pae = np.array(full_data["pae"])
    result = calculate_LIS_family(str(dummy_mol_path), pae)

    expected_cols = {"chain1", "chain2", "LIS", "LIA", "cLIS", "cLIA", "iLIS", "iLIA", "LIR", "cLIR"}
    assert expected_cols.issubset(set(result.columns))
    assert len(result) == 2  # A→B and B→A


def test_calculate_LIS_family_values(dummy_mol_path, dummy_json_path):
    """Numeric values for LIS family match expected output."""
    with open(dummy_json_path) as f:
        full_data = json.load(f)
    pae = np.array(full_data["pae"])
    result = calculate_LIS_family(str(dummy_mol_path), pae)

    ab = result.loc[(result.chain1 == "A") & (result.chain2 == "B")].iloc[0]
    ba = result.loc[(result.chain1 == "B") & (result.chain2 == "A")].iloc[0]

    # LIS matches backwards-compatible wrapper
    assert abs(ab["LIS"] - 0.463604) < 1e-4
    assert abs(ba["LIS"] - 0.477272) < 1e-4

    # LIA (count of PAE≤12 pairs) is positive
    assert ab["LIA"] == 13832
    assert ba["LIA"] == 12961

    # cLIA ≤ LIA (contact filter is stricter)
    assert ab["cLIA"] <= ab["LIA"]
    assert ba["cLIA"] <= ba["LIA"]
    assert ab["cLIA"] == 77
    assert ba["cLIA"] == 76

    # cLIS ≥ LIS (contact pairs have lower PAE on average → higher score)
    assert ab["cLIS"] >= ab["LIS"]
    assert ba["cLIS"] >= ba["LIS"]

    # iLIS = sqrt(LIS * cLIS)
    assert abs(ab["iLIS"] - np.sqrt(ab["LIS"] * ab["cLIS"])) < 1e-8
    assert abs(ba["iLIS"] - np.sqrt(ba["LIS"] * ba["cLIS"])) < 1e-8

    # iLIA = sqrt(LIA * cLIA)
    assert abs(ab["iLIA"] - np.sqrt(ab["LIA"] * ab["cLIA"])) < 1e-6


def test_calculate_LIS_family_ilis_zero_when_no_contacts(dummy_mol_path):
    """iLIS is 0 when PAE matrix has no contacts (all PAE > cutoff)."""
    with open(dummy_mol_path.parent / (dummy_mol_path.stem.replace("_model_", "_full_data_") + ".json")) as f:
        full_data = json.load(f)
    pae_no_contacts = np.full_like(np.array(full_data["pae"]), fill_value=20.0)
    result = calculate_LIS_family(str(dummy_mol_path), pae_no_contacts)
    assert (result["iLIS"] == 0.0).all()
    assert (result["LIS"] == 0.0).all()
    assert (result["LIA"] == 0).all()


def test_calculate_LIS_backwards_compat(dummy_mol_path, dummy_json_path):
    """calculate_LIS wrapper returns same LIS values as calculate_LIS_family."""
    with open(dummy_json_path) as f:
        full_data = json.load(f)
    pae = np.array(full_data["pae"])
    old = calculate_LIS(str(dummy_mol_path), pae)
    new = calculate_LIS_family(str(dummy_mol_path), pae)

    assert list(old.columns) == ["chain1", "chain2", "LIS"]
    for _, row in old.iterrows():
        new_val = new.loc[(new.chain1 == row.chain1) & (new.chain2 == row.chain2), "LIS"].values[0]
        assert abs(row["LIS"] - new_val) < 1e-10


def test_calculate_ipsae(dummy_mol_path, dummy_json_path):
    with open(dummy_json_path, "r") as f:
        full_data = json.load(f)
    pae = np.array(full_data["pae"])
    result = calculate_ipsae(str(dummy_mol_path), pae)

    expected = pd.DataFrame({
        "chain1": ["A", "B"],
        "chain2": ["B", "A"],
        "ipSAE": [0.49339637364650085, 0.4620967390211816],
        "ipSAE_d0chn": [0.641075, 0.638146],
        "ipSAE_d0dom": [0.637747, 0.630472],
    })
    pd.testing.assert_frame_equal(result, expected, atol=1e-4)


# ===========================================================================
# Independent analytic synthetic tests (Contract: 2026-12-24-metrics-audit-fixes)
# ===========================================================================


def _assert_no_metric_warnings(caught):
    bad = [w for w in caught if issubclass(w.category, (RuntimeWarning, FutureWarning))]
    assert bad == [], f"Unexpected warnings: {[f'{w.category.__name__}: {w.message}' for w in bad]}"


def _pdb_atom_line(
    serial: int,
    atom_name: str,
    resname: str,
    chain: str,
    resseq: int,
    x: float,
    y: float,
    z: float,
    element: str = "C",
) -> str:
    return (
        f"ATOM  {serial:5d} {atom_name:4s} {resname:>3s} {chain:1s}{resseq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{0.0:6.2f}          {element:>2s}\n"
    )


def _write_pdb(path, residues):
    """Write a minimal multi-atom PDB from a list of (chain, resseq, resname, rep_xyz).

    Non-GLY residues get N, CA, and CB (with CB at rep_xyz);
    GLY residues get N and CA (with CA at rep_xyz).
    Having multiple atoms per residue ensures len(mol.resname) > cb_mask.sum().
    """
    lines = []
    serial = 1
    for chain, resseq, resname, (x, y, z) in residues:
        lines.append(_pdb_atom_line(serial, " N  ", resname, chain, resseq, x, y, z + 1.5, "N"))
        serial += 1
        if resname == "GLY":
            lines.append(_pdb_atom_line(serial, " CA ", resname, chain, resseq, x, y, z, "C"))
            serial += 1
        else:
            lines.append(_pdb_atom_line(serial, " CA ", resname, chain, resseq, x, y, z + 0.7, "C"))
            serial += 1
            lines.append(_pdb_atom_line(serial, " CB ", resname, chain, resseq, x, y, z, "C"))
            serial += 1
    lines.append("END\n")
    path.write_text("".join(lines))
    return path


@pytest.fixture
def synthetic_dimer_pdb(tmp_path):
    """5-residue heterodimer with non-A/B chain IDs ('X': 3 res, 'Y': 2 res).

    Representative atom coordinates (CB for ALA/VAL, CA for GLY):
      X0 (ALA): (0, 0, 0)
      X1 (GLY): (6, 0, 0)
      X2 (ALA): (30, 0, 0)   -- far away, never in spatial contact
      Y0 (VAL): (0, 4, 0)
      Y1 (GLY): (0, 6, 0)

    Inter-chain Euclidean distances:
      d(X0, Y0) = 4.0 <= 8.0 (contact)
      d(X0, Y1) = 6.0 <= 8.0 (contact)
      d(X1, Y0) = sqrt(52) ~= 7.2111 <= 8.0 (contact)
      d(X1, Y1) = sqrt(72) ~= 8.4853 > 8.0 (no contact)
      d(X2, Y0) > 30, d(X2, Y1) > 30 (no contact)
    """
    residues = [
        ("X", 1, "ALA", (0.0, 0.0, 0.0)),
        ("X", 2, "GLY", (6.0, 0.0, 0.0)),
        ("X", 3, "ALA", (30.0, 0.0, 0.0)),
        ("Y", 1, "VAL", (0.0, 4.0, 0.0)),
        ("Y", 2, "GLY", (0.0, 6.0, 0.0)),
    ]
    return _write_pdb(tmp_path / "synthetic_dimer_xy.pdb", residues)


@pytest.fixture
def synthetic_far_dimer_pdb(tmp_path):
    """4-residue dimer ('X': 2 res, 'Y': 2 res) separated by 50 A (0 contacts at <= 8 A)."""
    residues = [
        ("X", 1, "ALA", (0.0, 0.0, 0.0)),
        ("X", 2, "GLY", (3.0, 0.0, 0.0)),
        ("Y", 1, "VAL", (0.0, 50.0, 0.0)),
        ("Y", 2, "GLY", (3.0, 50.0, 0.0)),
    ]
    return _write_pdb(tmp_path / "synthetic_far_dimer_xy.pdb", residues)


@pytest.fixture
def synthetic_monomer_pdb(tmp_path):
    """Single-chain ('A') monomer with 2 residues (ALA + GLY)."""
    residues = [
        ("A", 1, "ALA", (0.0, 0.0, 0.0)),
        ("A", 2, "GLY", (3.8, 0.0, 0.0)),
    ]
    return _write_pdb(tmp_path / "synthetic_monomer.pdb", residues)


@pytest.fixture
def synthetic_dimer_pae():
    """Asymmetric 5x5 PAE matrix matching synthetic_dimer_pdb (X: 0..2, Y: 3..4).

    X->X block: all 1.0 (mean = 1.0)
    Y->Y block: all 3.0 (mean = 3.0)
    X->Y block: [[2, 4], [6, 9], [20, 25]] (sum = 66, mean = 11.0)
    Y->X block: [[8, 12, 16], [10, 10, 10]] (sum = 66, mean = 11.0)
    """
    pae = np.zeros((5, 5), dtype=float)
    pae[:3, :3] = 1.0
    pae[3:, 3:] = 3.0
    pae[:3, 3:] = np.array([
        [2.0, 4.0],
        [6.0, 9.0],
        [20.0, 25.0],
    ])
    pae[3:, :3] = np.array([
        [8.0, 12.0, 16.0],
        [10.0, 10.0, 10.0],
    ])
    return pae


@pytest.fixture
def synthetic_dimer_plddt():
    """pLDDT vector on [0, 100] scale for synthetic_dimer_pdb.

    X: [80, 60, 20] (mean=160/3, median=60; X2=20 is non-interface)
    Y: [90, 50]     (mean=70,    median=70)
    Interface residues (X0, X1, Y0, Y1): mean = (80 + 60 + 90 + 50) / 4 = 70.0
    """
    return np.array([80.0, 60.0, 20.0, 90.0, 50.0], dtype=float)


# ---------------------------------------------------------------------------
# 1. Helper functions: ptm_func, calc_d0, calc_d0_array, classify_chains
# ---------------------------------------------------------------------------


def test_ptm_func_scalar_and_array():
    assert ptm_func(0.0, 5.0) == pytest.approx(1.0)
    assert ptm_func(5.0, 5.0) == pytest.approx(0.5)
    assert ptm_func(10.0, 5.0) == pytest.approx(1.0 / (1.0 + 4.0))

    arr = np.array([0.0, 5.0, 10.0])
    np.testing.assert_allclose(ptm_func(arr, 5.0), np.array([1.0, 0.5, 0.2]), rtol=1e-12)


def test_calc_d0_analytic_and_clamping():
    expected_27 = 1.24 * (27.0 - 15.0) ** (1.0 / 3.0) - 1.8
    expected_100 = 1.24 * (100.0 - 15.0) ** (1.0 / 3.0) - 1.8

    assert calc_d0(100, "protein") == pytest.approx(expected_100, rel=1e-12)
    assert calc_d0(27, "protein") == pytest.approx(expected_27, rel=1e-12)
    # L < 27 clamps to L = 27
    assert calc_d0(10, "protein") == pytest.approx(expected_27, rel=1e-12)
    assert calc_d0(1, "protein") == pytest.approx(expected_27, rel=1e-12)
    # nucleic_acid enforces min_value = 2.0
    assert calc_d0(10, "nucleic_acid") == pytest.approx(2.0, rel=1e-12)
    assert calc_d0(27, "nucleic_acid") == pytest.approx(2.0, rel=1e-12)
    assert calc_d0(100, "nucleic_acid") == pytest.approx(expected_100, rel=1e-12)


def test_calc_d0_array_analytic_and_clamping():
    lengths = np.array([5, 27, 100], dtype=float)
    expected_27 = 1.24 * (27.0 - 15.0) ** (1.0 / 3.0) - 1.8
    expected_100 = 1.24 * (100.0 - 15.0) ** (1.0 / 3.0) - 1.8

    np.testing.assert_allclose(
        calc_d0_array(lengths, "protein"),
        np.array([expected_27, expected_27, expected_100]),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        calc_d0_array(lengths, "nucleic_acid"),
        np.array([2.0, 2.0, expected_100]),
        rtol=1e-12,
    )


def test_classify_chains_protein_and_nucleic_acid():
    chains = np.array(["P", "P", "N", "N", "R", "R"])
    resnames = np.array(["ALA", "GLY", "DA", "DG", "A", "U"])
    result = classify_chains(chains, resnames)
    assert result == {"P": "protein", "N": "nucleic_acid", "R": "nucleic_acid"}


def test_classify_chains_length_mismatch_raises():
    with pytest.raises(ValueError):
        classify_chains(np.array(["A", "A", "B"]), np.array(["ALA", "GLY"]))
    with pytest.raises(ValueError):
        classify_chains(np.array(["A", "B"]), np.array(["ALA", "ALA", "GLY", "GLY"]))


def test_calculate_ipsae_passes_masked_resnames_to_classify_chains(
    monkeypatch, synthetic_dimer_pdb, synthetic_dimer_pae
):
    """calculate_ipsae must pass mol.resname[cb_mask] (residue-level), not atom-level mol.resname."""
    import virus_interactome.metrics as metrics_mod

    captured = []
    real_classify = metrics_mod.classify_chains

    def spy_classify(chains, residue_types):
        captured.append((np.asarray(chains).copy(), np.asarray(residue_types).copy()))
        return real_classify(chains, residue_types)

    monkeypatch.setattr(metrics_mod, "classify_chains", spy_classify)

    res = calculate_ipsae(str(synthetic_dimer_pdb), synthetic_dimer_pae, pae_cutoff=10.0)
    assert len(res) == 2
    assert len(captured) == 1
    chains_arg, resnames_arg = captured[0]
    # synthetic_dimer_pdb has 13 atoms across 5 residues (X: ALA, GLY, ALA; Y: VAL, GLY)
    assert len(chains_arg) == 5
    assert len(resnames_arg) == 5
    assert list(chains_arg) == ["X", "X", "X", "Y", "Y"]
    assert list(resnames_arg) == ["ALA", "GLY", "ALA", "VAL", "GLY"]


# ---------------------------------------------------------------------------
# 2. calculate_pdockq and calculate_pdockq2 (analytic + edge cases + scale guard)
# ---------------------------------------------------------------------------


def test_calculate_pdockq_analytic(synthetic_dimer_pdb, synthetic_dimer_plddt):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = calculate_pdockq(str(synthetic_dimer_pdb), synthetic_dimer_plddt)
    _assert_no_metric_warnings(caught)

    # npairs = 3: (X0,Y0)=4A, (X0,Y1)=6A, (X1,Y0)=sqrt(52)A
    # unique interface residues: X0(80), X1(60), Y0(90), Y1(50) -> mean_plddt = 70.0
    x = 70.0 * math.log10(3)
    expected_val = 0.724 / (1.0 + math.exp(-0.052 * (x - 152.611))) + 0.018

    assert list(result.columns) == ["chain1", "chain2", "pDockQ"]
    assert len(result) == 1
    assert result.iloc[0]["chain1"] == "X"
    assert result.iloc[0]["chain2"] == "Y"
    assert result.iloc[0]["pDockQ"] == pytest.approx(expected_val, rel=1e-12)


def test_calculate_pdockq2_analytic(synthetic_dimer_pdb, synthetic_dimer_plddt, synthetic_dimer_pae):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = calculate_pdockq2(str(synthetic_dimer_pdb), synthetic_dimer_plddt, synthetic_dimer_pae)
    _assert_no_metric_warnings(caught)

    # X->Y contact PAEs: (X0,Y0)=2.0, (X0,Y1)=4.0, (X1,Y0)=6.0
    mean_ptm_xy = sum(1.0 / (1.0 + (v / 10.0) ** 2) for v in (2.0, 4.0, 6.0)) / 3.0
    expected_xy = 1.31 / (1.0 + math.exp(-0.075 * (70.0 * mean_ptm_xy - 84.733))) + 0.005

    # Y->X contact PAEs: (Y0,X0)=8.0, (Y1,X0)=10.0, (Y0,X1)=12.0
    mean_ptm_yx = sum(1.0 / (1.0 + (v / 10.0) ** 2) for v in (8.0, 10.0, 12.0)) / 3.0
    expected_yx = 1.31 / (1.0 + math.exp(-0.075 * (70.0 * mean_ptm_yx - 84.733))) + 0.005

    assert list(result.columns) == ["chain1", "chain2", "pDockQ2"]
    assert len(result) == 2
    xy = result.loc[(result.chain1 == "X") & (result.chain2 == "Y"), "pDockQ2"].iloc[0]
    yx = result.loc[(result.chain1 == "Y") & (result.chain2 == "X"), "pDockQ2"].iloc[0]
    assert xy == pytest.approx(expected_xy, rel=1e-12)
    assert yx == pytest.approx(expected_yx, rel=1e-12)
    assert xy != pytest.approx(yx)


def test_calculate_pdockq_and_pdockq2_plain_list_and_nan_handling(
    synthetic_dimer_pdb, synthetic_far_dimer_pdb, synthetic_dimer_plddt, synthetic_dimer_pae
):
    """pDockQ/pDockQ2 accept plain Python lists and use nanmax for the [0, 100] scale guard."""
    # Plain Python list produces exact same output as NumPy array
    res1_arr = calculate_pdockq(str(synthetic_dimer_pdb), synthetic_dimer_plddt)
    res1_list = calculate_pdockq(str(synthetic_dimer_pdb), synthetic_dimer_plddt.tolist())
    pd.testing.assert_frame_equal(res1_list, res1_arr)

    res2_arr = calculate_pdockq2(str(synthetic_dimer_pdb), synthetic_dimer_plddt, synthetic_dimer_pae)
    res2_list = calculate_pdockq2(str(synthetic_dimer_pdb), synthetic_dimer_plddt.tolist(), synthetic_dimer_pae)
    pd.testing.assert_frame_equal(res2_list, res2_arr)

    # NaN on non-interface residue (X2) with valid [0, 100] values (> 1.0) succeeds identically
    plddt_with_nan_100 = [80.0, 60.0, float("nan"), 90.0, 50.0]
    res1_nan = calculate_pdockq(str(synthetic_dimer_pdb), plddt_with_nan_100)
    res2_nan = calculate_pdockq2(str(synthetic_dimer_pdb), plddt_with_nan_100, synthetic_dimer_pae)
    pd.testing.assert_frame_equal(res1_nan, res1_arr)
    pd.testing.assert_frame_equal(res2_nan, res2_arr)

    # NaN mixed with unit-scale (0, 1] values must still trigger ValueError (nanmax <= 1.0)
    plddt_with_nan_unit = [0.8, float("nan"), 0.2, 0.9, 0.5]
    with pytest.raises(ValueError, match="100"):
        calculate_pdockq(str(synthetic_dimer_pdb), plddt_with_nan_unit)
    with pytest.raises(ValueError, match="100"):
        calculate_pdockq2(str(synthetic_dimer_pdb), plddt_with_nan_unit, synthetic_dimer_pae)

    # Plain Python list on unit scale must also trigger ValueError
    with pytest.raises(ValueError, match="100"):
        calculate_pdockq(str(synthetic_dimer_pdb), [0.8, 0.6, 0.2, 0.9, 0.5])
    with pytest.raises(ValueError, match="100"):
        calculate_pdockq2(str(synthetic_dimer_pdb), [0.8, 0.6, 0.2, 0.9, 0.5], synthetic_dimer_pae)

    # Exact scale boundary: max == 1.0 with > 0.0 raises; max == 1.01 is allowed
    pae_4 = np.full((4, 4), 5.0)
    with pytest.raises(ValueError, match="100"):
        calculate_pdockq(str(synthetic_far_dimer_pdb), [0.0, 0.0, 1.0, 0.0])
    with pytest.raises(ValueError, match="100"):
        calculate_pdockq2(str(synthetic_far_dimer_pdb), [0.0, 0.0, 1.0, 0.0], pae_4)

    res_above_1 = calculate_pdockq(str(synthetic_far_dimer_pdb), [0.0, 0.0, 1.01, 0.0])
    res2_above_1 = calculate_pdockq2(str(synthetic_far_dimer_pdb), [0.0, 0.0, 1.01, 0.0], pae_4)
    assert res_above_1.iloc[0]["pDockQ"] == 0.0
    assert (res2_above_1["pDockQ2"] == 0.0).all()


def test_calculate_pdockq_and_pdockq2_zero_contacts(synthetic_far_dimer_pdb):
    plddt = np.array([80.0, 75.0, 85.0, 90.0])
    pae = np.full((4, 4), 5.0)

    res1 = calculate_pdockq(str(synthetic_far_dimer_pdb), plddt)
    assert len(res1) == 1
    assert res1.iloc[0]["pDockQ"] == 0.0

    res2 = calculate_pdockq2(str(synthetic_far_dimer_pdb), plddt, pae)
    assert len(res2) == 2
    assert (res2["pDockQ2"] == 0.0).all()


def test_calculate_pdockq_and_pdockq2_reject_unit_scale_plddt(
    synthetic_dimer_pdb, synthetic_far_dimer_pdb, synthetic_dimer_pae
):
    unit_plddt_5 = np.array([0.8, 0.6, 0.2, 0.9, 0.5])
    with pytest.raises(ValueError, match="100"):
        calculate_pdockq(str(synthetic_dimer_pdb), unit_plddt_5)
    with pytest.raises(ValueError, match="100"):
        calculate_pdockq2(str(synthetic_dimer_pdb), unit_plddt_5, synthetic_dimer_pae)

    # Scale guard must trigger BEFORE npairs == 0 short-circuit
    unit_plddt_4 = np.array([0.8, 0.7, 0.9, 0.6])
    pae_4 = np.full((4, 4), 5.0)
    with pytest.raises(ValueError, match="100"):
        calculate_pdockq(str(synthetic_far_dimer_pdb), unit_plddt_4)
    with pytest.raises(ValueError, match="100"):
        calculate_pdockq2(str(synthetic_far_dimer_pdb), unit_plddt_4, pae_4)

    # All-zero pLDDT array remains allowed
    res_zero_1 = calculate_pdockq(str(synthetic_far_dimer_pdb), np.zeros(4))
    res_zero_2 = calculate_pdockq2(str(synthetic_far_dimer_pdb), np.zeros(4), pae_4)
    assert res_zero_1.iloc[0]["pDockQ"] == 0.0
    assert (res_zero_2["pDockQ2"] == 0.0).all()


# ---------------------------------------------------------------------------
# 3. calculate_LIS_family and calculate_LIS (analytic + LIA>0 / cLIA==0)
# ---------------------------------------------------------------------------


def test_calculate_LIS_family_and_LIS_analytic(synthetic_dimer_pdb, synthetic_dimer_pae):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = calculate_LIS_family(str(synthetic_dimer_pdb), synthetic_dimer_pae)
        lis_only = calculate_LIS(str(synthetic_dimer_pdb), synthetic_dimer_pae)
    _assert_no_metric_warnings(caught)

    expected_cols = ["chain1", "chain2", "LIS", "LIA", "cLIS", "cLIA", "iLIS", "iLIA", "LIR", "cLIR"]
    assert list(res.columns) == expected_cols
    assert len(res) == 2

    # X->Y: pae_XY = [[2, 4], [6, 9], [20, 25]]
    #   pae <= 12: 2, 4, 6, 9 -> LIA=4, LIS=(10+8+6+3)/(4*12)=27/48=0.5625, LIR="0,1"
    #   pae <= 12 & dist <= 8: 2, 4, 6 -> cLIA=3, cLIS=(10+8+6)/(3*12)=24/36=2/3, cLIR="0,1"
    xy = res.loc[(res.chain1 == "X") & (res.chain2 == "Y")].iloc[0]
    assert xy["LIA"] == 4
    assert xy["LIS"] == pytest.approx(27.0 / 48.0, rel=1e-12)
    assert xy["cLIA"] == 3
    assert xy["cLIS"] == pytest.approx(2.0 / 3.0, rel=1e-12)
    assert xy["iLIS"] == pytest.approx(math.sqrt((27.0 / 48.0) * (2.0 / 3.0)), rel=1e-12)
    assert xy["iLIA"] == pytest.approx(math.sqrt(4 * 3), rel=1e-12)
    assert xy["LIR"] == "0,1"
    assert xy["cLIR"] == "0,1"

    # Y->X: pae_YX = [[8, 12, 16], [10, 10, 10]]
    #   pae <= 12 (inclusive!): 8, 12, 10, 10, 10 -> LIA=5, LIS=(4+0+2+2+2)/(5*12)=10/60=1/6, LIR="0,1"
    #   pae <= 12 & dist <= 8: (Y0,X0)=8, (Y0,X1)=12, (Y1,X0)=10 -> cLIA=3, cLIS=(4+0+2)/(3*12)=1/6, cLIR="0,1"
    yx = res.loc[(res.chain1 == "Y") & (res.chain2 == "X")].iloc[0]
    assert yx["LIA"] == 5
    assert yx["LIS"] == pytest.approx(10.0 / 60.0, rel=1e-12)
    assert yx["cLIA"] == 3
    assert yx["cLIS"] == pytest.approx(6.0 / 36.0, rel=1e-12)
    assert yx["iLIS"] == pytest.approx(1.0 / 6.0, rel=1e-12)
    assert yx["iLIA"] == pytest.approx(math.sqrt(5 * 3), rel=1e-12)
    assert yx["LIR"] == "0,1"
    assert yx["cLIR"] == "0,1"

    # calculate_LIS wrapper agrees exactly
    assert list(lis_only.columns) == ["chain1", "chain2", "LIS"]
    pd.testing.assert_frame_equal(lis_only, res[["chain1", "chain2", "LIS"]])


def test_exact_cutoff_boundaries(tmp_path):
    """Verify exact inclusive (<=) vs strict (<) boundaries across all metric functions.

    - dist == 8.0 included by <= 8.0 in pDockQ, pDockQ2, cLIS; dist == 8.01 excluded.
    - pae == 12.0 included by <= 12.0 in LIS_family; pae == 12.01 excluded.
    - pae == 10.0 excluded by strict < 10.0 in ipSAE; pae == 9.99 included.
    """
    residues = [
        ("A", 1, "ALA", (0.0, 0.0, 0.0)),
        ("A", 2, "ALA", (0.0, 0.0, 20.0)),
        ("B", 1, "ALA", (8.0, 0.0, 0.0)),    # d(A0, B0) == 8.0 exact (included)
        ("B", 2, "ALA", (8.01, 0.0, 20.0)),  # d(A1, B1) == 8.01 (excluded)
    ]
    pdb_path = _write_pdb(tmp_path / "boundary_dimer.pdb", residues)
    plddt = np.array([80.0, 90.0, 70.0, 60.0], dtype=float)
    pae = np.full((4, 4), 10.0, dtype=float)
    # A->B block:
    pae[0, 2] = 12.0   # dist=8.0  -> in pDockQ/pDockQ2/LIS/cLIS, NOT ipSAE
    pae[0, 3] = 12.01  # dist>20   -> excluded everywhere
    pae[1, 2] = 9.99   # dist>20   -> in LIS and ipSAE, NOT cLIS/pDockQ
    pae[1, 3] = 10.0   # dist=8.01 -> in LIS only (excluded from cLIS/pDockQ and strict < 10 ipSAE)
    # B->A block stays 10.0 everywhere

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        df_pq = calculate_pdockq(str(pdb_path), plddt)
        df_pq2 = calculate_pdockq2(str(pdb_path), plddt, pae)
        df_lis = calculate_LIS_family(str(pdb_path), pae)
        df_ipsae = calculate_ipsae(str(pdb_path), pae, pae_cutoff=10.0)
    _assert_no_metric_warnings(caught)

    # pDockQ: npairs = 1 (A0, B0 at dist == 8.0), mean_plddt = (80 + 70)/2 = 75.0, x = 0.0
    expected_pq = 0.724 / (1.0 + math.exp(-0.052 * (0.0 - 152.611))) + 0.018
    assert df_pq.iloc[0]["pDockQ"] == pytest.approx(expected_pq, rel=1e-12)

    # pDockQ2: only (A0, B0) at dist == 8.0 (PAE=12.0 for A->B, PAE=10.0 for B->A)
    pq2_ab = df_pq2.loc[(df_pq2.chain1 == "A") & (df_pq2.chain2 == "B"), "pDockQ2"].iloc[0]
    pq2_ba = df_pq2.loc[(df_pq2.chain1 == "B") & (df_pq2.chain2 == "A"), "pDockQ2"].iloc[0]
    assert pq2_ab == pytest.approx(
        1.31 / (1.0 + math.exp(-0.075 * (75.0 * ptm_func(12.0, 10.0) - 84.733))) + 0.005, rel=1e-12
    )
    assert pq2_ba == pytest.approx(
        1.31 / (1.0 + math.exp(-0.075 * (75.0 * ptm_func(10.0, 10.0) - 84.733))) + 0.005, rel=1e-12
    )

    # LIS family: A->B has LIA=3 (12.0, 9.99, 10.0; 12.01 excluded), cLIA=1 ((A0,B0) at dist==8.0)
    lis_ab = df_lis.loc[(df_lis.chain1 == "A") & (df_lis.chain2 == "B")].iloc[0]
    assert lis_ab["LIA"] == 3
    assert lis_ab["LIS"] == pytest.approx((0.0 + 2.01 + 2.0) / 36.0, rel=1e-12)
    assert lis_ab["LIR"] == "0,1"
    assert lis_ab["cLIA"] == 1
    assert lis_ab["cLIS"] == pytest.approx(0.0, abs=1e-12)
    assert lis_ab["cLIR"] == "0"
    assert lis_ab["iLIS"] == pytest.approx(0.0, abs=1e-12)
    assert lis_ab["iLIA"] == pytest.approx(math.sqrt(3.0), rel=1e-12)

    lis_ba = df_lis.loc[(df_lis.chain1 == "B") & (df_lis.chain2 == "A")].iloc[0]
    assert lis_ba["LIA"] == 4
    assert lis_ba["LIS"] == pytest.approx(2.0 / 12.0, rel=1e-12)
    assert lis_ba["cLIA"] == 1
    assert lis_ba["cLIS"] == pytest.approx(2.0 / 12.0, rel=1e-12)
    assert lis_ba["cLIR"] == "0"

    # ipSAE: strict < 10.0 -> A->B has only (A1, B0) = 9.99; B->A has 0 pairs (all == 10.0)
    d0 = calc_d0(27, "protein")
    ip_ab = df_ipsae.loc[(df_ipsae.chain1 == "A") & (df_ipsae.chain2 == "B")].iloc[0]
    ip_ba = df_ipsae.loc[(df_ipsae.chain1 == "B") & (df_ipsae.chain2 == "A")].iloc[0]
    for col in ("ipSAE", "ipSAE_d0chn", "ipSAE_d0dom"):
        assert ip_ab[col] == pytest.approx(ptm_func(9.99, d0), rel=1e-12)
        assert ip_ba[col] == 0.0
        assert isinstance(ip_ba[col], (float, np.floating))


def test_calculate_LIS_family_lia_positive_clia_zero(synthetic_far_dimer_pdb):
    """LIA > 0 with cLIA == 0 yields LIS > 0, cLIS == 0.0, iLIS == 0.0, cLIR == ''."""
    pae = np.full((4, 4), 6.0)  # all <= 12.0, but chains are 50 A apart (> 8.0 A)
    res = calculate_LIS_family(str(synthetic_far_dimer_pdb), pae)

    assert len(res) == 2
    for _, row in res.iterrows():
        assert row["LIA"] == 4
        assert row["LIS"] == pytest.approx(0.5, rel=1e-12)
        assert row["LIR"] == "0,1"
        assert row["cLIA"] == 0
        assert row["cLIS"] == 0.0
        assert row["iLIS"] == 0.0
        assert row["iLIA"] == 0.0
        assert row["cLIR"] == ""


# ---------------------------------------------------------------------------
# 4. calculate_ipsae (analytic + distinct d0 variants + no-interface + warning-free)
# ---------------------------------------------------------------------------


def test_calculate_ipsae_analytic_asymmetric_and_warning_free(synthetic_dimer_pdb, synthetic_dimer_pae):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = calculate_ipsae(str(synthetic_dimer_pdb), synthetic_dimer_pae, pae_cutoff=10.0)

    bad_warnings = [
        w for w in caught if issubclass(w.category, (RuntimeWarning, FutureWarning))
    ]
    assert bad_warnings == [], f"Unexpected warnings: {[str(w.message) for w in bad_warnings]}"

    assert list(res.columns) == ["chain1", "chain2", "ipSAE", "ipSAE_d0chn", "ipSAE_d0dom"]
    assert len(res) == 2

    # N=5 < 27 -> all d0 values clamp to calc_d0(27, "protein")
    d0 = 1.24 * (27.0 - 15.0) ** (1.0 / 3.0) - 1.8

    # X->Y (< 10.0): row X0 has (2, 4); row X1 has (6, 9); row X2 has none (tests empty-row safety)
    mean_x0 = 0.5 * (1.0 / (1.0 + (2.0 / d0) ** 2) + 1.0 / (1.0 + (4.0 / d0) ** 2))
    mean_x1 = 0.5 * (1.0 / (1.0 + (6.0 / d0) ** 2) + 1.0 / (1.0 + (9.0 / d0) ** 2))
    expected_xy = max(mean_x0, mean_x1)

    # Y->X (< 10.0, strict!): only Y0->X0 = 8.0 passes (10.0 is excluded!)
    expected_yx = 1.0 / (1.0 + (8.0 / d0) ** 2)

    xy = res.loc[(res.chain1 == "X") & (res.chain2 == "Y")].iloc[0]
    yx = res.loc[(res.chain1 == "Y") & (res.chain2 == "X")].iloc[0]

    for col in ("ipSAE", "ipSAE_d0chn", "ipSAE_d0dom"):
        assert xy[col] == pytest.approx(expected_xy, rel=1e-12)
        assert yx[col] == pytest.approx(expected_yx, rel=1e-12)
    assert xy["ipSAE"] > yx["ipSAE"]


def test_calculate_ipsae_distinct_d0_variants(tmp_path):
    """40-residue dimer where d0chn (L=40), d0dom (L=34), and d0res (n=28 vs 1) are all distinct."""
    residues = [("A", i + 1, "ALA", (float(i), 0.0, 0.0)) for i in range(10)] + [
        ("B", j + 1, "ALA", (float(j), 5.0, 0.0)) for j in range(30)
    ]
    pdb_path = _write_pdb(tmp_path / "dimer_40.pdb", residues)

    pae = np.full((40, 40), 20.0)
    # Chain A (0..9) -> Chain B (10..39):
    #   A0 has 28 valid pairs (PAE=4.0) to B0..B27
    #   A1..A5 each have 1 valid pair (PAE=4.0) to B0
    #   A6..A9 have 0 valid pairs
    pae[0, 10:38] = 4.0
    pae[1:6, 10] = 4.0

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = calculate_ipsae(str(pdb_path), pae, pae_cutoff=10.0)

    bad_warnings = [w for w in caught if issubclass(w.category, (RuntimeWarning, FutureWarning))]
    assert bad_warnings == []

    ab = res.loc[(res.chain1 == "A") & (res.chain2 == "B")].iloc[0]
    ba = res.loc[(res.chain1 == "B") & (res.chain2 == "A")].iloc[0]

    d0_chn = calc_d0(40, "protein")  # 10 + 30
    d0_dom = calc_d0(6 + 28, "protein")  # 6 unique A res + 28 unique B res = 34
    d0_res_a0 = calc_d0(28, "protein")  # 28 valid pairs for A0 (> 27)
    d0_res_a1 = calc_d0(1, "protein")  # clamped to 27

    expected_ipsae = max(ptm_func(4.0, d0_res_a0), ptm_func(4.0, d0_res_a1))
    expected_d0chn = ptm_func(4.0, d0_chn)
    expected_d0dom = ptm_func(4.0, d0_dom)

    # All three variants are strictly distinct
    assert expected_d0chn > expected_d0dom > expected_ipsae
    assert ab["ipSAE"] == pytest.approx(expected_ipsae, rel=1e-12)
    assert ab["ipSAE_d0dom"] == pytest.approx(expected_d0dom, rel=1e-12)
    assert ab["ipSAE_d0chn"] == pytest.approx(expected_d0chn, rel=1e-12)

    # B->A has no pairs < 10.0 -> float 0.0
    for col in ("ipSAE", "ipSAE_d0chn", "ipSAE_d0dom"):
        assert ba[col] == 0.0
        assert isinstance(ba[col], (float, np.floating))


def test_calculate_ipsae_no_interface_returns_float_zero(synthetic_dimer_pdb):
    # Exact pae == 10.0 must also be excluded (strict < 10.0)
    pae = np.full((5, 5), 10.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = calculate_ipsae(str(synthetic_dimer_pdb), pae, pae_cutoff=10.0)
    _assert_no_metric_warnings(caught)

    assert list(res.columns) == ["chain1", "chain2", "ipSAE", "ipSAE_d0chn", "ipSAE_d0dom"]
    assert len(res) == 2
    for col in ("ipSAE", "ipSAE_d0chn", "ipSAE_d0dom"):
        assert (res[col] == 0.0).all()
        assert pd.api.types.is_float_dtype(res[col])
        assert isinstance(res[col].iloc[0], (float, np.floating))


# ---------------------------------------------------------------------------
# 5. Monomer topology safety across all metric functions
# ---------------------------------------------------------------------------


def test_monomer_returns_empty_dataframes_with_expected_columns(synthetic_monomer_pdb):
    plddt = np.array([80.0, 85.0])
    pae = np.array([[1.0, 2.0], [2.0, 1.0]])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        df_pdockq = calculate_pdockq(str(synthetic_monomer_pdb), plddt)
        df_pdockq2 = calculate_pdockq2(str(synthetic_monomer_pdb), plddt, pae)
        df_lis_fam = calculate_LIS_family(str(synthetic_monomer_pdb), pae)
        df_lis = calculate_LIS(str(synthetic_monomer_pdb), pae)
        df_ipsae = calculate_ipsae(str(synthetic_monomer_pdb), pae)

    bad_warnings = [w for w in caught if issubclass(w.category, (RuntimeWarning, FutureWarning))]
    assert bad_warnings == []

    assert df_pdockq.empty
    assert list(df_pdockq.columns) == ["chain1", "chain2", "pDockQ"]

    assert df_pdockq2.empty
    assert list(df_pdockq2.columns) == ["chain1", "chain2", "pDockQ2"]

    assert df_lis_fam.empty
    assert list(df_lis_fam.columns) == [
        "chain1", "chain2", "LIS", "LIA", "cLIS", "cLIA", "iLIS", "iLIA", "LIR", "cLIR"
    ]

    assert df_lis.empty
    assert list(df_lis.columns) == ["chain1", "chain2", "LIS"]

    assert df_ipsae.empty
    assert list(df_ipsae.columns) == ["chain1", "chain2", "ipSAE", "ipSAE_d0chn", "ipSAE_d0dom"]


def test_calculate_all_metrics_monomer_raises(synthetic_monomer_pdb):
    all_metrics = {
        "pae": [[1.0, 2.0], [2.0, 1.0]],
        "cb_plddts": [80.0, 85.0],
        "token_chain_ids": ["A", "A"],
    }
    with pytest.raises(ValueError):
        calculate_all_metrics(str(synthetic_monomer_pdb), all_metrics)


# ---------------------------------------------------------------------------
# 6. calculate_all_metrics end-to-end (non-A/B chains, plain lists, validation)
# ---------------------------------------------------------------------------


EXPECTED_ALL_METRICS_KEYS = {
    "pLDDT_mean", "pLDDT_mean_A", "pLDDT_mean_B", "pLDDT_median_A", "pLDDT_median_B",
    "pae_mean", "pae_mean_A", "pae_mean_B", "pae_mean_AB",
    "pDockQ", "pDockQ2_AB", "pDockQ2_BA",
    "LIS_AB", "LIS_BA", "LIA_AB", "LIA_BA",
    "cLIS_AB", "cLIS_BA", "cLIA_AB", "cLIA_BA",
    "iLIS_AB", "iLIS_BA", "iLIA_AB", "iLIA_BA",
    "Best_LIS", "Best_LIA", "Best_iLIS", "Best_iLIA",
    "LIR_AB", "cLIR_AB",
    "ipSAE_AB", "ipSAE_BA", "max_ipSAE",
    "ipSAE_d0chn_AB", "ipSAE_d0chn_BA", "ipSAE_d0dom_AB", "ipSAE_d0dom_BA",
}


def test_calculate_all_metrics_end_to_end_non_ab_chains_and_lists(
    synthetic_dimer_pdb, synthetic_dimer_pae, synthetic_dimer_plddt
):
    # Pass plain Python lists (not NumPy arrays) and non-A/B chain IDs ("X", "Y")
    all_metrics_in = {
        "pae": synthetic_dimer_pae.tolist(),
        "cb_plddts": synthetic_dimer_plddt.tolist(),
        "token_chain_ids": ["X", "X", "X", "Y", "Y"],
    }

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = calculate_all_metrics(str(synthetic_dimer_pdb), all_metrics_in)

    bad_warnings = [w for w in caught if issubclass(w.category, (RuntimeWarning, FutureWarning))]
    assert bad_warnings == []

    assert set(out.keys()) == EXPECTED_ALL_METRICS_KEYS

    # pLDDT summary stats
    assert out["pLDDT_mean"] == pytest.approx(60.0, rel=1e-12)
    assert out["pLDDT_mean_A"] == pytest.approx((80.0 + 60.0 + 20.0) / 3.0, rel=1e-12)
    assert out["pLDDT_mean_B"] == pytest.approx((90.0 + 50.0) / 2.0, rel=1e-12)
    assert out["pLDDT_median_A"] == pytest.approx(60.0, rel=1e-12)
    assert out["pLDDT_median_B"] == pytest.approx(70.0, rel=1e-12)

    # PAE summary stats (XX=1, YY=3, XY mean=11, YX mean=11, full mean=153/25=6.12)
    assert out["pae_mean"] == pytest.approx(153.0 / 25.0, rel=1e-12)
    assert out["pae_mean_A"] == pytest.approx(1.0, rel=1e-12)
    assert out["pae_mean_B"] == pytest.approx(3.0, rel=1e-12)
    assert out["pae_mean_AB"] == pytest.approx(11.0, rel=1e-12)

    # LIS / Best_*
    lis_ab = 27.0 / 48.0
    lis_ba = 10.0 / 60.0
    clis_ab = 2.0 / 3.0
    clis_ba = 1.0 / 6.0
    ilis_ab = math.sqrt(lis_ab * clis_ab)
    ilis_ba = math.sqrt(lis_ba * clis_ba)
    ilia_ab = math.sqrt(4 * 3)
    ilia_ba = math.sqrt(5 * 3)

    assert out["LIS_AB"] == pytest.approx(lis_ab, rel=1e-12)
    assert out["LIS_BA"] == pytest.approx(lis_ba, rel=1e-12)
    assert out["LIA_AB"] == 4
    assert out["LIA_BA"] == 5
    assert out["cLIS_AB"] == pytest.approx(clis_ab, rel=1e-12)
    assert out["cLIS_BA"] == pytest.approx(clis_ba, rel=1e-12)
    assert out["cLIA_AB"] == 3
    assert out["cLIA_BA"] == 3
    assert out["iLIS_AB"] == pytest.approx(ilis_ab, rel=1e-12)
    assert out["iLIS_BA"] == pytest.approx(ilis_ba, rel=1e-12)
    assert out["iLIA_AB"] == pytest.approx(ilia_ab, rel=1e-12)
    assert out["iLIA_BA"] == pytest.approx(ilia_ba, rel=1e-12)
    assert out["Best_LIS"] == pytest.approx(max(lis_ab, lis_ba), rel=1e-12)
    assert out["Best_LIA"] == 5
    assert out["Best_iLIS"] == pytest.approx(max(ilis_ab, ilis_ba), rel=1e-12)
    assert out["Best_iLIA"] == pytest.approx(max(ilia_ab, ilia_ba), rel=1e-12)
    assert out["LIR_AB"] == "0,1"
    assert out["cLIR_AB"] == "0,1"

    # ipSAE & max_ipSAE
    d0 = 1.24 * (27.0 - 15.0) ** (1.0 / 3.0) - 1.8
    ipsae_ab = 0.5 * (1.0 / (1.0 + (2.0 / d0) ** 2) + 1.0 / (1.0 + (4.0 / d0) ** 2))
    ipsae_ba = 1.0 / (1.0 + (8.0 / d0) ** 2)
    assert out["ipSAE_AB"] == pytest.approx(ipsae_ab, rel=1e-12)
    assert out["ipSAE_BA"] == pytest.approx(ipsae_ba, rel=1e-12)
    assert out["max_ipSAE"] == pytest.approx(max(ipsae_ab, ipsae_ba), rel=1e-12)
    assert out["ipSAE_d0chn_AB"] == pytest.approx(ipsae_ab, rel=1e-12)
    assert out["ipSAE_d0chn_BA"] == pytest.approx(ipsae_ba, rel=1e-12)
    assert out["ipSAE_d0dom_AB"] == pytest.approx(ipsae_ab, rel=1e-12)
    assert out["ipSAE_d0dom_BA"] == pytest.approx(ipsae_ba, rel=1e-12)

    # pDockQ & pDockQ2
    x_pdockq = 70.0 * math.log10(3)
    assert out["pDockQ"] == pytest.approx(
        0.724 / (1.0 + math.exp(-0.052 * (x_pdockq - 152.611))) + 0.018, rel=1e-12
    )
    mean_ptm_xy = sum(1.0 / (1.0 + (v / 10.0) ** 2) for v in (2.0, 4.0, 6.0)) / 3.0
    mean_ptm_yx = sum(1.0 / (1.0 + (v / 10.0) ** 2) for v in (8.0, 10.0, 12.0)) / 3.0
    assert out["pDockQ2_AB"] == pytest.approx(
        1.31 / (1.0 + math.exp(-0.075 * (70.0 * mean_ptm_xy - 84.733))) + 0.005, rel=1e-12
    )
    assert out["pDockQ2_BA"] == pytest.approx(
        1.31 / (1.0 + math.exp(-0.075 * (70.0 * mean_ptm_yx - 84.733))) + 0.005, rel=1e-12
    )


def test_calculate_all_metrics_missing_contacts_string_defaults(synthetic_far_dimer_pdb):
    """Missing contacts must return '' (str, never 0.0) for LIR_AB and cLIR_AB."""
    all_metrics_in = {
        "pae": np.full((4, 4), 25.0).tolist(),
        "cb_plddts": [80.0, 75.0, 85.0, 90.0],
        "token_chain_ids": ["X", "X", "Y", "Y"],
    }
    out = calculate_all_metrics(str(synthetic_far_dimer_pdb), all_metrics_in)

    assert out["LIR_AB"] == ""
    assert isinstance(out["LIR_AB"], str)
    assert out["cLIR_AB"] == ""
    assert isinstance(out["cLIR_AB"], str)
    assert out["pDockQ"] == 0.0
    assert out["pDockQ2_AB"] == 0.0
    assert out["pDockQ2_BA"] == 0.0
    assert out["Best_LIS"] == 0.0
    assert out["Best_iLIS"] == 0.0
    assert out["max_ipSAE"] == 0.0


def test_calculate_all_metrics_three_chains_uses_first_two_sorted_and_asymmetric_pae(tmp_path):
    """With 3+ chains, calculate_all_metrics selects the first two sorted chains without crashing."""
    # Chains written in unsorted order ("Z", "X", "Y") -> sorted unique_chains = ["X", "Y", "Z"]
    residues = [
        ("Z", 1, "ALA", (0.0, 0.0, 50.0)),
        ("Z", 2, "GLY", (3.0, 0.0, 50.0)),
        ("X", 1, "ALA", (0.0, 0.0, 0.0)),
        ("X", 2, "GLY", (3.0, 0.0, 0.0)),
        ("Y", 1, "VAL", (0.0, 4.0, 0.0)),
        ("Y", 2, "GLY", (3.0, 4.0, 0.0)),
    ]
    pdb_path = _write_pdb(tmp_path / "synthetic_trimer_zxy.pdb", residues)

    pae = np.full((6, 6), 15.0, dtype=float)
    pae[2:4, 2:4] = 2.0  # X->X
    pae[4:6, 4:6] = 4.0  # Y->Y
    pae[2:4, 4:6] = 3.0  # X->Y (asymmetric vs Y->X!)
    pae[4:6, 2:4] = 7.0  # Y->X

    all_metrics_in = {
        "pae": pae.tolist(),
        "cb_plddts": [40.0, 50.0, 80.0, 60.0, 90.0, 70.0],
        "token_chain_ids": ["Z", "Z", "X", "X", "Y", "Y"],
    }

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = calculate_all_metrics(str(pdb_path), all_metrics_in)
    _assert_no_metric_warnings(caught)

    assert set(out.keys()) == EXPECTED_ALL_METRICS_KEYS
    assert out["pLDDT_mean"] == pytest.approx(65.0, rel=1e-12)
    assert out["pLDDT_mean_A"] == pytest.approx(70.0, rel=1e-12)  # X: [80, 60]
    assert out["pLDDT_mean_B"] == pytest.approx(80.0, rel=1e-12)  # Y: [90, 70]
    assert out["pae_mean_A"] == pytest.approx(2.0, rel=1e-12)
    assert out["pae_mean_B"] == pytest.approx(4.0, rel=1e-12)
    # Asymmetric X->Y (3.0) vs Y->X (7.0) -> mean of directional means = 5.0
    assert out["pae_mean_AB"] == pytest.approx(5.0, rel=1e-12)
    assert out["LIS_AB"] == pytest.approx(9.0 / 12.0, rel=1e-12)
    assert out["LIS_BA"] == pytest.approx(5.0 / 12.0, rel=1e-12)
    assert out["Best_LIS"] == pytest.approx(9.0 / 12.0, rel=1e-12)

    # All 4 X-Y pairs are within 5 A <= 8 A; interface pLDDT mean = (80+60+90+70)/4 = 75.0
    x_pq = 75.0 * math.log10(4)
    assert out["pDockQ"] == pytest.approx(
        0.724 / (1.0 + math.exp(-0.052 * (x_pq - 152.611))) + 0.018, rel=1e-12
    )


@pytest.mark.parametrize(
    ("bad_input", "match"),
    [
        # pae not 2D (1D)
        ({"pae": [1.0] * 5, "cb_plddts": [80.0] * 5, "token_chain_ids": ["X", "X", "X", "Y", "Y"]}, "square 2D"),
        # pae not 2D (3D)
        ({"pae": np.zeros((5, 5, 1)).tolist(), "cb_plddts": [80.0] * 5, "token_chain_ids": ["X", "X", "X", "Y", "Y"]}, "square 2D"),
        # pae not square
        ({"pae": np.zeros((4, 5)).tolist(), "cb_plddts": [80.0] * 5, "token_chain_ids": ["X", "X", "X", "Y", "Y"]}, "square 2D"),
        # pae size doesn't match structure residue count (5)
        ({"pae": np.zeros((4, 4)).tolist(), "cb_plddts": [80.0] * 4, "token_chain_ids": ["X", "X", "Y", "Y"]}, "Shape mismatch"),
        # cb_plddts length mismatch
        ({"pae": np.zeros((5, 5)).tolist(), "cb_plddts": [80.0] * 4, "token_chain_ids": ["X", "X", "X", "Y", "Y"]}, "Shape mismatch"),
        # token_chain_ids length mismatch
        ({"pae": np.zeros((5, 5)).tolist(), "cb_plddts": [80.0] * 5, "token_chain_ids": ["X", "X", "Y", "Y"]}, "Shape mismatch"),
        # token_chain_ids chain names do not match structure chains (X, Y)
        ({"pae": np.zeros((5, 5)).tolist(), "cb_plddts": [80.0] * 5, "token_chain_ids": ["A", "A", "A", "B", "B"]}, "do not match structure chains"),
        # unit-scale [0, 1] pLDDT rejected via scale guard
        ({"pae": np.zeros((5, 5)).tolist(), "cb_plddts": [0.8, 0.6, 0.2, 0.9, 0.5], "token_chain_ids": ["X", "X", "X", "Y", "Y"]}, r"\[0, 1\] scale"),
    ],
)
def test_calculate_all_metrics_shape_mismatch_raises(synthetic_dimer_pdb, bad_input, match):
    with pytest.raises(ValueError, match=match):
        calculate_all_metrics(str(synthetic_dimer_pdb), bad_input)
