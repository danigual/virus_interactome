import io
import json
import tarfile
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from unittest.mock import MagicMock, patch
from virus_interactome.interactome_analyzer import InteractomeAnalyzer
from virus_interactome.foldseek import FoldseekClient
from virus_interactome.databases import DatabaseClient

DATA = Path(__file__).parent.parent / "data"
AF3_CIF = DATA / "af3_dummy_example" / "fold_adv5_pvi_protease_model_0.cif"


# ---------------------------------------------------------------------------
# Property setter/getter tests
# ---------------------------------------------------------------------------

class TestAnalyzerProperties:
    def test_cannot_set_interactome_data_directly(self, analyzer_with_data):
        with pytest.raises(AttributeError):
            analyzer_with_data.interactome_data = pd.DataFrame()

    def test_cannot_set_cluster_data_directly(self, analyzer_with_data):
        with pytest.raises(AttributeError):
            analyzer_with_data.cluster_data = pd.DataFrame()

    def test_cannot_set_bad_interactome_path(self):
        analyzer = InteractomeAnalyzer()
        with pytest.raises(FileNotFoundError):
            analyzer.interactome_path = "/nonexistent/path.csv"

    def test_cannot_set_bad_cluster_path(self):
        analyzer = InteractomeAnalyzer()
        with pytest.raises(FileNotFoundError):
            analyzer.cluster_path = "/nonexistent/path.csv"

    def test_cannot_set_bad_interactome_format(self, tmp_path):
        bad_csv = tmp_path / "bad.csv"
        bad_csv.write_text("col1,col2\n1,2\n")
        analyzer = InteractomeAnalyzer()
        with pytest.raises(ValueError, match="Missing required columns"):
            analyzer.interactome_path = str(bad_csv)

    def test_cannot_set_bad_cluster_format(self, tmp_path):
        bad_csv = tmp_path / "bad.csv"
        bad_csv.write_text("col1,col2\n1,2\n")
        analyzer = InteractomeAnalyzer()
        with pytest.raises(ValueError, match="Missing required columns"):
            analyzer.cluster_path = str(bad_csv)

    def test_empty_interactome_raises(self, tmp_path):
        empty_csv = tmp_path / "empty.csv"
        empty_csv.write_text("PPI,Folder\n")
        analyzer = InteractomeAnalyzer()
        with pytest.raises(ValueError, match="empty"):
            analyzer.interactome_path = str(empty_csv)

    def test_cluster_with_foreign_ppi(self, dummy_interactome_csv, tmp_path, caplog):
        import logging
        caplog.set_level(logging.WARNING)
        cluster_csv = tmp_path / "foreign_clusters.csv"
        cluster_csv.write_text("PPI,path,cluster_id\nFOREIGN__PPI,/fake/path,0\n")
        analyzer = InteractomeAnalyzer()
        analyzer.interactome_path = str(dummy_interactome_csv)
        analyzer.cluster_path = str(cluster_csv)
        assert "NOT present in the interactome" in caplog.text

    def test_interactome_data_loaded(self, analyzer_with_data):
        assert analyzer_with_data.interactome_data is not None
        assert len(analyzer_with_data.interactome_data) == 10

    def test_cluster_data_loaded(self, analyzer_with_data):
        assert analyzer_with_data.cluster_data is not None
        assert len(analyzer_with_data.cluster_data) == 15

    def test_len(self, analyzer_with_data):
        assert len(analyzer_with_data) == 10

    def test_str(self, analyzer_with_data):
        s = str(analyzer_with_data)
        assert "InteractomeAnalyzer" in s

    # -- Auto-detection from output_path -------------------------------------

    def test_autodetect_loads_both_csvs(self, dummy_interactome_csv, dummy_cluster_csv):
        analyzer = InteractomeAnalyzer(output_path=dummy_interactome_csv.parent)
        assert analyzer.interactome_data is not None
        assert analyzer.cluster_data is not None

    def test_autodetect_empty_dir_leaves_none(self, tmp_path):
        analyzer = InteractomeAnalyzer(output_path=tmp_path)
        assert analyzer.interactome_data is None
        assert analyzer.cluster_data is None

    def test_explicit_path_overrides_autodetect(self, dummy_interactome_csv, tmp_path):
        other_csv = tmp_path / "other" / "interactome_data.csv"
        other_csv.parent.mkdir()
        dummy_interactome_csv.parent  # standard file also present
        # point to different explicit file in a subdirectory
        import shutil
        shutil.copy(dummy_interactome_csv, other_csv)
        analyzer = InteractomeAnalyzer(
            output_path=dummy_interactome_csv.parent,
            interactome_path=other_csv,
        )
        assert str(analyzer.interactome_path) == str(other_csv)

    def test_explicit_path_missing_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            InteractomeAnalyzer(
                output_path=tmp_path,
                interactome_path=tmp_path / "nonexistent.csv",
            )


# ---------------------------------------------------------------------------
# Tier classification
# ---------------------------------------------------------------------------

class TestConfidenceTiers:
    def test_defaults(self, analyzer_with_data):
        result = analyzer_with_data.get_confidence_tiers()
        assert "Tier" in result.columns
        assert len(result) == 10
        valid_tiers = {
            "Tier 1 (High Confidence)",
            "Tier 2 (Specific/Novel)",
            "Tier 3 (Weak/Dynamic)",
            "Low Confidence",
        }
        assert set(result["Tier"].unique()).issubset(valid_tiers)

    def test_custom_thresholds(self, analyzer_with_data):
        result = analyzer_with_data.get_confidence_tiers(
            ipsae_threshold=0.0, pdockq2_threshold=0.0, msa_threshold=0
        )
        assert all(result["Tier"].str.startswith("Tier 1"))

    def test_strict_thresholds(self, analyzer_with_data):
        result = analyzer_with_data.get_confidence_tiers(
            ipsae_threshold=0.99, pdockq2_threshold=0.99, msa_threshold=9999
        )
        assert all(result["Tier"] == "Low Confidence")

    def test_no_data_raises(self):
        analyzer = InteractomeAnalyzer()
        with pytest.raises(RuntimeError, match="not loaded"):
            analyzer.get_confidence_tiers()


# ---------------------------------------------------------------------------
# filter_by_metrics
# ---------------------------------------------------------------------------

class TestFilterByMetrics:
    def test_single_range(self, analyzer_with_data):
        result = analyzer_with_data.filter_by_metrics({"ipSAE_AB": (0.5, 1.0)})
        assert all(result["ipSAE_AB"] >= 0.5)
        assert all(result["ipSAE_AB"] <= 1.0)

    def test_multi_range(self, analyzer_with_data):
        result = analyzer_with_data.filter_by_metrics({
            "ipSAE_AB": (0.3, 1.0),
            "pDockQ2_AB": (0.2, 1.0),
        })
        assert all(result["ipSAE_AB"] >= 0.3)
        assert all(result["pDockQ2_AB"] >= 0.2)

    def test_missing_column_warns(self, analyzer_with_data, caplog):
        import logging
        caplog.set_level(logging.WARNING)
        result = analyzer_with_data.filter_by_metrics({"nonexistent_col": (0, 1)})
        assert "not found" in caplog.text
        assert len(result) == 10

    def test_no_data_raises(self):
        analyzer = InteractomeAnalyzer()
        with pytest.raises(RuntimeError, match="not loaded"):
            analyzer.filter_by_metrics({"ipSAE_AB": (0.5, 1.0)})

    def test_empty_result(self, analyzer_with_data):
        result = analyzer_with_data.filter_by_metrics({"ipSAE_AB": (99.0, 100.0)})
        assert len(result) == 0


# ---------------------------------------------------------------------------
# get_top_interactions
# ---------------------------------------------------------------------------

class TestGetTopInteractions:
    def test_default(self, analyzer_with_data):
        result = analyzer_with_data.get_top_interactions(top_n=5)
        assert len(result) == 5
        assert list(result["ipSAE_AB"]) == sorted(result["ipSAE_AB"], reverse=True)

    def test_ascending(self, analyzer_with_data):
        result = analyzer_with_data.get_top_interactions(top_n=3, ascending=True)
        assert len(result) == 3
        assert list(result["ipSAE_AB"]) == sorted(result["ipSAE_AB"])

    def test_column_fallback(self, dummy_interactome_csv):
        df = pd.read_csv(dummy_interactome_csv)
        df = df.rename(columns={"ipSAE_AB": "ipSAE"})
        new_csv = dummy_interactome_csv.parent / "fallback.csv"
        df.to_csv(new_csv, index=False)

        analyzer = InteractomeAnalyzer()
        analyzer.interactome_path = str(new_csv)
        result = analyzer.get_top_interactions(metric="ipSAE_AB", top_n=3)
        assert len(result) == 3

    def test_missing_column_raises(self, analyzer_with_data):
        with pytest.raises(ValueError, match="not found"):
            analyzer_with_data.get_top_interactions(metric="totally_fake_column")

    def test_no_data_raises(self):
        analyzer = InteractomeAnalyzer()
        with pytest.raises(RuntimeError, match="not loaded"):
            analyzer.get_top_interactions()


# ---------------------------------------------------------------------------
# summarize_by_protein
# ---------------------------------------------------------------------------

class TestSummarizeByProtein:
    def test_basic(self, analyzer_with_data):
        result = analyzer_with_data.summarize_by_protein()
        expected_cols = {"protein", "degree", "mean_ipSAE", "max_ipSAE", "mean_pDockQ2", "best_partner"}
        assert expected_cols.issubset(set(result.columns))
        assert len(result) == 6

    def test_degree_counts(self, analyzer_with_data):
        result = analyzer_with_data.summarize_by_protein()
        prot_a = result[result["protein"] == "ProtA"]
        assert prot_a["degree"].iloc[0] == 3

    def test_best_partner_not_null(self, analyzer_with_data):
        result = analyzer_with_data.summarize_by_protein()
        assert result["best_partner"].notna().all()

    def test_no_data_raises(self):
        analyzer = InteractomeAnalyzer()
        with pytest.raises(RuntimeError, match="not loaded"):
            analyzer.summarize_by_protein()

    def test_homodimer_not_double_counted(self, tmp_path):
        """Homodimer A__A must be counted once for A, not twice."""
        df = pd.DataFrame({
            "PPI": ["A__A", "A__B"],
            "Folder": ["/f/aa", "/f/ab"],
            "ipSAE_AB": [0.8, 0.2],
            "pDockQ2_AB": [0.6, 0.4],
        })
        csv = tmp_path / "interactome_data.csv"
        df.to_csv(csv, index=False)
        analyzer = InteractomeAnalyzer()
        analyzer.interactome_path = str(csv)

        result = analyzer.summarize_by_protein().set_index("protein")
        # A has 2 interactions: (0.8 + 0.2) / 2 = 0.5 (NOT (0.8 + 0.8 + 0.2) / 3 = 0.6)
        assert result.at["A", "mean_ipSAE"] == pytest.approx(0.5)
        assert result.at["A", "max_ipSAE"] == pytest.approx(0.8)
        assert result.at["A", "mean_pDockQ2"] == pytest.approx(0.5)
        assert result.at["A", "degree"] == 2
        assert result.at["A", "best_partner"] == "A"
        # B has 1 interaction: A__B
        assert result.at["B", "mean_ipSAE"] == pytest.approx(0.2)
        assert result.at["B", "mean_pDockQ2"] == pytest.approx(0.4)
        assert result.at["B", "degree"] == 1
        assert result.at["B", "best_partner"] == "A"


# ---------------------------------------------------------------------------
# export_to_network
# ---------------------------------------------------------------------------

class TestExportToNetwork:
    def test_cytoscape(self, analyzer_with_data):
        result = analyzer_with_data.export_to_network(output_format="cytoscape")
        assert "source" in result.columns
        assert "target" in result.columns
        assert len(result) == 10

    def test_gephi(self, analyzer_with_data):
        result = analyzer_with_data.export_to_network(output_format="gephi")
        assert "Source" in result.columns
        assert "Target" in result.columns

    def test_extra_cols(self, analyzer_with_data):
        result = analyzer_with_data.export_to_network(extra_cols=["ipTM", "pTM"])
        assert "ipTM" in result.columns
        assert "pTM" in result.columns

    def test_no_data_raises(self):
        analyzer = InteractomeAnalyzer()
        with pytest.raises(RuntimeError, match="not loaded"):
            analyzer.export_to_network()


# ---------------------------------------------------------------------------
# compare_engines
# ---------------------------------------------------------------------------

class TestCompareEngines:
    def test_basic_merge(self, analyzer_with_data, dummy_interactome_df):
        other_df = dummy_interactome_df.copy()
        other_df["ipSAE_AB"] = other_df["ipSAE_AB"] + 0.1
        result = analyzer_with_data.compare_engines(other_df)
        assert len(result) == 10
        delta_cols = [c for c in result.columns if c.startswith("delta_")]
        assert len(delta_cols) > 0

    def test_missing_on_column_raises(self, analyzer_with_data):
        bad_df = pd.DataFrame({"not_PPI": ["a", "b"]})
        with pytest.raises(ValueError, match="not found"):
            analyzer_with_data.compare_engines(bad_df)

    def test_no_data_raises(self):
        analyzer = InteractomeAnalyzer()
        with pytest.raises(RuntimeError, match="not loaded"):
            analyzer.compare_engines(pd.DataFrame({"PPI": ["a"]}))

    def test_multi_rank_reversed_pair_and_non_numeric_other_col(self, tmp_path):
        """Multi-rank tables aggregate to 1 row per canonical PPI, align reversed pairs, and skip non-numeric deltas."""
        self_df = pd.DataFrame({
            "PPI": ["A__B", "A__B", "A__B", "C__D", "C__D", "C__D"],
            "Folder": ["/f"] * 6,
            "ipSAE_AB": [0.6, 0.7, 0.8, 0.4, 0.5, 0.6],
            "ipSAE_BA": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "extra_metric": [1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
        })
        csv = tmp_path / "interactome_data.csv"
        self_df.to_csv(csv, index=False)
        analyzer = InteractomeAnalyzer()
        analyzer.interactome_path = str(csv)

        # other_df has B__A (reversed) with swapped directional columns + string extra_metric
        other_df = pd.DataFrame({
            "PPI": ["B__A", "B__A", "B__A", "C__D", "C__D", "C__D"],
            "Folder": ["/g"] * 6,
            "ipSAE_AB": [0.25, 0.35, 0.45, 0.1, 0.2, 0.3],  # B->A for B__A (becomes BA after canonicalization)
            "ipSAE_BA": [0.3, 0.4, 0.5, 0.1, 0.2, 0.3],     # A->B for B__A (becomes AB after canonicalization)
            "extra_metric": ["x", "y", "z", "u", "v", "w"],
        })

        result = analyzer.compare_engines(other_df)
        # 1 row per canonical PPI (no 3x3 Cartesian product)
        assert len(result) == 2
        assert set(result["PPI"]) == {"A__B", "C__D"}

        row_ab = result.set_index("PPI").loc["A__B"]
        assert row_ab["ipSAE_AB_a"] == pytest.approx(0.7)
        assert row_ab["ipSAE_AB_b"] == pytest.approx(0.4)
        assert row_ab["ipSAE_BA_a"] == pytest.approx(0.2)
        assert row_ab["ipSAE_BA_b"] == pytest.approx(0.35)
        assert row_ab["delta_ipSAE_AB"] == pytest.approx(0.7 - 0.4)
        assert row_ab["delta_ipSAE_BA"] == pytest.approx(0.2 - 0.35)

        row_cd = result.set_index("PPI").loc["C__D"]
        assert row_cd["delta_ipSAE_AB"] == pytest.approx(0.5 - 0.2)

        # String/object column in other_df is skipped without TypeError
        assert "delta_extra_metric" not in result.columns

    def test_compare_engines_model_agg_best(self, tmp_path):
        """compare_engines(model_agg='best', weight_col='ipSAE_AB') selects the best canonical rank per PPI."""
        self_df = pd.DataFrame({
            "PPI": ["A__B", "A__B", "C__D", "C__D"],
            "Folder": ["/f"] * 4,
            "ipSAE_AB": [0.3, 0.9, 0.4, 0.6],
            "ipSAE_BA": [0.8, 0.2, 0.1, 0.5],
        })
        csv = tmp_path / "interactome_data.csv"
        self_df.to_csv(csv, index=False)
        analyzer = InteractomeAnalyzer()
        analyzer.interactome_path = str(csv)

        # other_df has reversed B__A: after canonicalization, row 0 has ipSAE_AB=0.7, row 1 has ipSAE_AB=0.2
        other_df = pd.DataFrame({
            "PPI": ["B__A", "B__A", "C__D", "C__D"],
            "Folder": ["/g"] * 4,
            "ipSAE_AB": [0.15, 0.85, 0.2, 0.5],
            "ipSAE_BA": [0.7, 0.2, 0.3, 0.4],
        })

        result = analyzer.compare_engines(
            other_df, model_agg="best", weight_col="ipSAE_AB"
        ).set_index("PPI")
        assert len(result) == 2
        assert set(result.index) == {"A__B", "C__D"}

        # A__B: self best is (AB=0.9, BA=0.2); other best after swap is (AB=0.7, BA=0.15)
        assert result.at["A__B", "ipSAE_AB_a"] == pytest.approx(0.9)
        assert result.at["A__B", "ipSAE_AB_b"] == pytest.approx(0.7)
        assert result.at["A__B", "delta_ipSAE_AB"] == pytest.approx(0.9 - 0.7)
        assert result.at["A__B", "delta_ipSAE_BA"] == pytest.approx(0.2 - 0.15)

        # C__D: self best is 0.6; other best is 0.5
        assert result.at["C__D", "delta_ipSAE_AB"] == pytest.approx(0.6 - 0.5)

    def test_compare_engines_model_agg_none_skips_aggregation(self, tmp_path):
        """compare_engines(model_agg=None) still canonicalizes B__A -> A__B but does not aggregate rows."""
        self_df = pd.DataFrame({
            "PPI": ["A__B", "A__B"],
            "Folder": ["/f/0", "/f/1"],
            "ipSAE_AB": [0.4, 0.8],
            "ipSAE_BA": [0.1, 0.2],
        })
        csv = tmp_path / "interactome_data.csv"
        self_df.to_csv(csv, index=False)
        analyzer = InteractomeAnalyzer()
        analyzer.interactome_path = str(csv)

        # Single reversed row B__A in other_df -> canonical ipSAE_AB=0.5, ipSAE_BA=0.15
        other_df = pd.DataFrame({
            "PPI": ["B__A"],
            "Folder": ["/g/0"],
            "ipSAE_AB": [0.15],
            "ipSAE_BA": [0.5],
        })

        result = analyzer.compare_engines(other_df, model_agg=None)
        assert len(result) == 2
        assert list(result["PPI"]) == ["A__B", "A__B"]
        assert sorted(result["delta_ipSAE_AB"].tolist()) == pytest.approx([0.4 - 0.5, 0.8 - 0.5])
        assert sorted(result["delta_ipSAE_BA"].tolist()) == pytest.approx([0.1 - 0.15, 0.2 - 0.15])


# ---------------------------------------------------------------------------
# cluster_interactome_by_metrics
# ---------------------------------------------------------------------------

class TestClusterByMetrics:
    def test_basic(self, analyzer_with_data):
        result = analyzer_with_data.cluster_interactome_by_metrics(n_clusters=3)
        assert "km_cluster" in result.columns
        assert result["km_cluster"].nunique() == 3

    def test_deterministic(self, analyzer_with_data):
        r1 = analyzer_with_data.cluster_interactome_by_metrics(n_clusters=3, random_state=42)
        r2 = analyzer_with_data.cluster_interactome_by_metrics(n_clusters=3, random_state=42)
        assert list(r1["km_cluster"]) == list(r2["km_cluster"])

    def test_custom_cols(self, analyzer_with_data):
        result = analyzer_with_data.cluster_interactome_by_metrics(
            n_clusters=2, metric_cols=["ipSAE_AB", "pDockQ2_AB"]
        )
        assert "km_cluster" in result.columns
        assert result["km_cluster"].nunique() == 2

    def test_no_data_raises(self):
        analyzer = InteractomeAnalyzer()
        with pytest.raises(RuntimeError, match="not loaded"):
            analyzer.cluster_interactome_by_metrics()

    def test_no_valid_metric_cols_raises(self, analyzer_with_data):
        with pytest.raises(ValueError, match="No valid metric columns"):
            analyzer_with_data.cluster_interactome_by_metrics(metric_cols=["NONEXISTENT_COL"])

    def test_too_few_rows_raises(self, dummy_interactome_csv):
        analyzer = InteractomeAnalyzer()
        analyzer.interactome_path = str(dummy_interactome_csv)
        with pytest.raises(ValueError, match="Not enough valid rows"):
            analyzer.cluster_interactome_by_metrics(n_clusters=999)

    def test_all_nan_msa_depth_warns_and_succeeds(self, tmp_path, caplog):
        """AF3/Boltz-2 DataFrame with 100% NaN msa_depth drops it with a WARNING and clusters cleanly."""
        import logging
        df = pd.DataFrame({
            "PPI": [f"P{i}__P{i+1}" for i in range(6)],
            "Folder": ["/f"] * 6,
            "ipSAE_AB": [0.1, 0.15, 0.2, 0.8, 0.85, 0.9],
            "pDockQ2_AB": [0.05, 0.1, 0.12, 0.5, 0.55, 0.6],
            "pLDDT_mean": [50.0, 52.0, 55.0, 88.0, 90.0, 92.0],
            "ipTM": [0.1, 0.12, 0.15, 0.82, 0.85, 0.88],
            "msa_depth": [np.nan] * 6,
        })
        csv = tmp_path / "interactome_data.csv"
        df.to_csv(csv, index=False)
        analyzer = InteractomeAnalyzer()
        analyzer.interactome_path = str(csv)

        with caplog.at_level(logging.WARNING):
            result = analyzer.cluster_interactome_by_metrics(n_clusters=2)

        assert any(
            rec.levelno == logging.WARNING and "msa_depth" in rec.message
            for rec in caplog.records
        )
        assert "km_cluster" in result.columns
        assert len(result) == 6
        assert result["km_cluster"].notna().all()
        assert result["km_cluster"].nunique() == 2

    def test_explicit_metric_cols_drops_all_nan_and_imputes_partial_nan(self, tmp_path, caplog):
        """Explicit metric_cols containing an all-NaN column logs WARNING naming it, imputes partial NaNs, and clusters."""
        import logging
        df = pd.DataFrame({
            "PPI": [f"P{i}__P{i+1}" for i in range(6)],
            "Folder": ["/f"] * 6,
            "ipSAE_AB": [0.1, 0.15, 0.2, 0.8, 0.85, 0.9],
            "pDockQ2_AB": [0.05, np.nan, 0.12, 0.5, 0.55, 0.6],
            "msa_depth": [np.nan] * 6,
        })
        csv = tmp_path / "interactome_data.csv"
        df.to_csv(csv, index=False)
        analyzer = InteractomeAnalyzer()
        analyzer.interactome_path = str(csv)

        with caplog.at_level(logging.WARNING):
            result = analyzer.cluster_interactome_by_metrics(
                n_clusters=2, metric_cols=["ipSAE_AB", "pDockQ2_AB", "msa_depth"]
            )

        assert any(
            rec.levelno == logging.WARNING and "msa_depth" in rec.message
            for rec in caplog.records
        )
        assert "km_cluster" in result.columns
        assert len(result) == 6
        assert result["km_cluster"].notna().all()
        assert result["km_cluster"].nunique() == 2

    def test_all_nan_all_metric_cols_raises(self, tmp_path):
        """All metric columns being 100% NaN raises ValueError."""
        df = pd.DataFrame({
            "PPI": ["A__B", "A__C", "B__C"],
            "Folder": ["/f"] * 3,
            "ipSAE_AB": [np.nan, np.nan, np.nan],
            "pDockQ2_AB": [np.nan, np.nan, np.nan],
        })
        csv = tmp_path / "interactome_data.csv"
        df.to_csv(csv, index=False)
        analyzer = InteractomeAnalyzer()
        analyzer.interactome_path = str(csv)

        with pytest.raises(ValueError, match="No non-empty numeric metric columns"):
            analyzer.cluster_interactome_by_metrics(
                n_clusters=2, metric_cols=["ipSAE_AB", "pDockQ2_AB"]
            )


# ---------------------------------------------------------------------------
# _resolve_metric_col
# ---------------------------------------------------------------------------

class TestResolveMetricCol:
    def test_none_when_no_data(self):
        analyzer = InteractomeAnalyzer()
        assert analyzer._resolve_metric_col("ipSAE_AB", "ipSAE") is None

    def test_preferred_exists(self, analyzer_with_data):
        result = analyzer_with_data._resolve_metric_col("ipSAE_AB", "ipSAE")
        assert result == "ipSAE_AB"

    def test_fallback_when_preferred_missing(self, analyzer_with_data):
        result = analyzer_with_data._resolve_metric_col("NONEXISTENT", "ipSAE_AB")
        assert result == "ipSAE_AB"

    def test_none_when_both_missing(self, analyzer_with_data):
        result = analyzer_with_data._resolve_metric_col("XXX", "YYY")
        assert result is None


# ---------------------------------------------------------------------------
# Additional property / getter tests
# ---------------------------------------------------------------------------

class TestAnalyzerAdditionalProperties:
    def test_binder_data_default_none(self):
        analyzer = InteractomeAnalyzer()
        assert analyzer.binder_data is None

    def test_binder_data_setter(self):
        analyzer = InteractomeAnalyzer()
        df = pd.DataFrame({"col": [1, 2]})
        analyzer.binder_data = df
        pd.testing.assert_frame_equal(analyzer.binder_data, df)

    def test_interactome_path_default_none(self):
        analyzer = InteractomeAnalyzer()
        assert analyzer.interactome_path is None

    def test_cluster_path_default_none(self):
        analyzer = InteractomeAnalyzer()
        assert analyzer.cluster_path is None

    def test_models_path_default_none(self):
        analyzer = InteractomeAnalyzer()
        assert analyzer.models_path is None

    def test_interactome_path_getter(self, analyzer_with_data, dummy_interactome_csv):
        assert analyzer_with_data.interactome_path == dummy_interactome_csv

    def test_cluster_path_getter(self, analyzer_with_data, dummy_cluster_csv):
        assert analyzer_with_data.cluster_path == dummy_cluster_csv

    def test_len_returns_record_count(self, analyzer_with_data):
        assert len(analyzer_with_data) == 10

    def test_str_representation(self, analyzer_with_data):
        s = str(analyzer_with_data)
        assert "InteractomeAnalyzer" in s


# ---------------------------------------------------------------------------
# models_path setter — path relocation
# ---------------------------------------------------------------------------

class TestModelsPathSetter:
    def test_models_path_relocation(self, tmp_path):
        """Relocating models_path replaces only the leading prefix in both cluster_data['path'] and interactome_data['Folder']."""
        interactome_csv = tmp_path / "interactome_data.csv"
        pd.DataFrame({
            "PPI": ["A__B", "A__C"],
            "Folder": ["/old/root/A__B", "/old/root/sub/old/root/A__C"],
        }).to_csv(interactome_csv, index=False)

        cluster_csv = tmp_path / "clusters_data.csv"
        pd.DataFrame({
            "PPI": ["A__B", "A__C"],
            "path": ["/old/root/A__B/model_0.cif", "/old/root/sub/old/root/A__C/model_0.cif"],
            "cluster_id": [0, 0],
        }).to_csv(cluster_csv, index=False)

        analyzer = InteractomeAnalyzer(output_path=tmp_path)
        assert analyzer.models_path == "/old/root"

        analyzer.models_path = "/new/root"
        assert analyzer.models_path == "/new/root"
        assert list(analyzer.cluster_data["path"]) == [
            "/new/root/A__B/model_0.cif",
            "/new/root/sub/old/root/A__C/model_0.cif",
        ]
        assert list(analyzer.interactome_data["Folder"]) == [
            "/new/root/A__B",
            "/new/root/sub/old/root/A__C",
        ]

    def test_models_path_without_data_raises(self):
        analyzer = InteractomeAnalyzer()
        with pytest.raises(RuntimeError, match="Data not loaded"):
            analyzer.models_path = "/new/root"

    def test_models_path_unloaded_raises_runtime_error_before_empty_value_error(self):
        """RuntimeError (data not loaded) is raised before ValueError even when _models_path == ''."""
        analyzer = InteractomeAnalyzer()
        analyzer._models_path = ""
        with pytest.raises(RuntimeError, match="Data not loaded"):
            analyzer.models_path = "/new/root"

    def test_models_path_raises_when_current_empty(self, tmp_path):
        """Empty _models_path ('') raises ValueError instead of corrupting every path character."""
        interactome_csv = tmp_path / "interactome_data.csv"
        pd.DataFrame({"PPI": ["A__B"], "Folder": ["/abs/A__B"]}).to_csv(interactome_csv, index=False)
        cluster_csv = tmp_path / "clusters_data.csv"
        cluster_csv.write_text(
            "PPI,path,cluster_id\n"
            "A__B,/abs/path/model_0.cif,0\n"
            "A__B,relative/path/model_1.cif,1\n"
        )
        analyzer = InteractomeAnalyzer(output_path=tmp_path)
        assert analyzer.models_path == ""
        with pytest.raises(ValueError, match="empty or unset"):
            analyzer.models_path = "/new/root"

    def test_models_path_raises_when_current_none(self, tmp_path):
        """Unset _models_path (None, e.g. cluster paths all NaN) raises ValueError."""
        interactome_csv = tmp_path / "interactome_data.csv"
        pd.DataFrame({"PPI": ["A__B"], "Folder": ["/old/root/A__B"]}).to_csv(interactome_csv, index=False)
        cluster_csv = tmp_path / "clusters_data.csv"
        pd.DataFrame({"PPI": ["A__B"], "path": [np.nan], "cluster_id": [0]}).to_csv(cluster_csv, index=False)
        analyzer = InteractomeAnalyzer(output_path=tmp_path)
        assert analyzer.models_path is None
        with pytest.raises(ValueError, match="empty or unset"):
            analyzer.models_path = "/new/root"

    def test_models_path_preserves_nan_entries(self, tmp_path):
        """NaN values in cluster_data['path'] and interactome_data['Folder'] remain NaN (not 'nan')."""
        interactome_csv = tmp_path / "interactome_data.csv"
        pd.DataFrame({
            "PPI": ["A__B", "A__C"],
            "Folder": ["/old/root/A__B", np.nan],
        }).to_csv(interactome_csv, index=False)

        cluster_csv = tmp_path / "clusters_data.csv"
        pd.DataFrame({
            "PPI": ["A__B", "A__C"],
            "path": ["/old/root/A__B/model_0.cif", "/old/root/A__C/model_0.cif"],
            "cluster_id": [0, 0],
        }).to_csv(cluster_csv, index=False)

        analyzer = InteractomeAnalyzer(output_path=tmp_path)
        analyzer._cluster_data.loc[1, "path"] = np.nan

        analyzer.models_path = "/new/root"
        assert analyzer.interactome_data["Folder"].iloc[0] == "/new/root/A__B"
        assert pd.isna(analyzer.interactome_data["Folder"].iloc[1])
        assert analyzer.cluster_data["path"].iloc[0] == "/new/root/A__B/model_0.cif"
        assert pd.isna(analyzer.cluster_data["path"].iloc[1])


# ---------------------------------------------------------------------------
# _canonicalize_ppi & _aggregate_per_ppi — canonicalization & all-NaN safety
# ---------------------------------------------------------------------------

class TestCanonicalizePPI:
    def test_single_underscores_in_protein_ids(self):
        """Protein IDs containing single underscores split only on '__'."""
        assert InteractomeAnalyzer._canonicalize_ppi("E1B_55K__hexon") == ("E1B_55K__hexon", False)
        assert InteractomeAnalyzer._canonicalize_ppi("hexon__E1B_55K") == ("E1B_55K__hexon", True)

    def test_homodimer_not_swapped(self):
        assert InteractomeAnalyzer._canonicalize_ppi("A__A") == ("A__A", False)

    def test_without_separator_returned_unchanged(self):
        assert InteractomeAnalyzer._canonicalize_ppi("single_protein_id") == ("single_protein_id", False)

    def test_custom_separator(self):
        assert InteractomeAnalyzer._canonicalize_ppi("Z:A", sep=":") == ("A:Z", True)
        assert InteractomeAnalyzer._canonicalize_ppi("A:Z", sep=":") == ("A:Z", False)


class TestAggregatePerPPI:
    def test_best_handles_all_nan_group_and_canonicalizes_swapped_columns(self, tmp_path):
        """model_agg='best' canonicalizes B__A -> A__B (swapping ORF_A/B and directional metrics) and falls back on all-NaN weight."""
        df = pd.DataFrame({
            "PPI": ["B__A", "B__A", "C__D", "C__D"],
            "Folder": ["/f/ba0", "/f/ba1", "/f/cd0", "/f/cd1"],
            "ORF_A": ["orfB", "orfB", "orfC", "orfC"],
            "ORF_B": ["orfA", "orfA", "orfD", "orfD"],
            "ipSAE_AB": [0.2, 0.7, np.nan, np.nan],
            "ipSAE_BA": [0.9, 0.3, 0.5, 0.9],
            "pDockQ2_A": [0.1, 0.6, 0.3, 0.7],
            "pDockQ2_B": [0.8, 0.4, 0.4, 0.8],
        })
        csv = tmp_path / "interactome_data.csv"
        df.to_csv(csv, index=False)
        analyzer = InteractomeAnalyzer()
        analyzer.interactome_path = str(csv)

        result = analyzer._aggregate_per_ppi(model_agg="best", weight_col="ipSAE_AB").set_index("PPI")
        assert set(result.index) == {"A__B", "C__D"}

        # After swapping B__A -> A__B BEFORE selecting best by ipSAE_AB:
        # Row 0 has canonical ipSAE_AB = 0.9 (was ipSAE_BA) > Row 1's 0.3
        row_ab = result.loc["A__B"]
        assert row_ab["ORF_A"] == "orfA"
        assert row_ab["ORF_B"] == "orfB"
        assert row_ab["ipSAE_AB"] == pytest.approx(0.9)
        assert row_ab["ipSAE_BA"] == pytest.approx(0.2)
        assert row_ab["pDockQ2_A"] == pytest.approx(0.8)
        assert row_ab["pDockQ2_B"] == pytest.approx(0.1)

        # All-NaN weight group falls back to first row without crashing
        row_cd = result.loc["C__D"]
        assert pd.isna(row_cd["ipSAE_AB"])
        assert row_cd["ipSAE_BA"] == pytest.approx(0.5)

    def test_mean_merges_reversed_pairs_with_swapped_direction(self, tmp_path):
        """model_agg='mean' merges A__B and B__A after swapping B__A's directional columns."""
        df = pd.DataFrame({
            "PPI": ["A__B", "B__A"],
            "Folder": ["/f/ab", "/f/ba"],
            "ipSAE_AB": [0.8, 0.4],
            "ipSAE_BA": [0.2, 0.6],
        })
        csv = tmp_path / "interactome_data.csv"
        df.to_csv(csv, index=False)
        analyzer = InteractomeAnalyzer()
        analyzer.interactome_path = str(csv)

        result = analyzer._aggregate_per_ppi(model_agg="mean")
        assert len(result) == 1
        assert result["PPI"].iloc[0] == "A__B"
        # B__A swaps to ipSAE_AB=0.6, ipSAE_BA=0.4 -> means are (0.8+0.6)/2=0.7 and (0.2+0.4)/2=0.3
        assert result["ipSAE_AB"].iloc[0] == pytest.approx(0.7)
        assert result["ipSAE_BA"].iloc[0] == pytest.approx(0.3)


# ---------------------------------------------------------------------------
# get_confidence_tiers — edge cases
# ---------------------------------------------------------------------------

class TestConfidenceTiersEdgeCases:
    def test_unknown_tier_when_columns_missing(self, tmp_path):
        """Rows with missing metric columns get 'Unknown' tier."""
        df = pd.DataFrame({
            "PPI": ["A__B"],
            "Folder": ["/fake"],
            "other_col": [99],
        })
        csv = tmp_path / "data.csv"
        df.to_csv(csv, index=False)
        analyzer = InteractomeAnalyzer()
        analyzer.interactome_path = str(csv)
        result = analyzer.get_confidence_tiers()
        assert result["Tier"].iloc[0] == "Unknown"

    def test_lis_tier_high_confidence(self, tmp_path):
        """LIS_Tier == 'High Confidence' when Best_LIS >= 0.203 and Best_LIA >= 3432."""
        df = pd.DataFrame({
            "PPI": ["A__B"], "Folder": ["/fake"],
            "ipSAE_AB": [0.6], "pDockQ2_AB": [0.3], "msa_depth": [30],
            "Best_LIS": [0.25], "Best_LIA": [4000.0],
            "Best_iLIS": [0.30],
        })
        csv = tmp_path / "data.csv"
        df.to_csv(csv, index=False)
        analyzer = InteractomeAnalyzer()
        analyzer.interactome_path = str(csv)
        result = analyzer.get_confidence_tiers()
        assert result["LIS_Tier"].iloc[0] == "High Confidence"
        assert result["iLIS_Tier"].iloc[0] == "High Confidence"

    def test_lis_tier_low_confidence(self, tmp_path):
        """LIS_Tier == 'Low Confidence' when Best_LIS < 0.203."""
        df = pd.DataFrame({
            "PPI": ["A__B"], "Folder": ["/fake"],
            "ipSAE_AB": [0.3], "pDockQ2_AB": [0.1], "msa_depth": [5],
            "Best_LIS": [0.05], "Best_LIA": [100.0],
            "Best_iLIS": [0.01],
        })
        csv = tmp_path / "data.csv"
        df.to_csv(csv, index=False)
        analyzer = InteractomeAnalyzer()
        analyzer.interactome_path = str(csv)
        result = analyzer.get_confidence_tiers()
        assert result["LIS_Tier"].iloc[0] == "Low Confidence"
        assert result["iLIS_Tier"].iloc[0] == "Low Confidence"

    def test_lis_tier_low_lia(self, tmp_path):
        """LIS_Tier == 'Low LIA' when Best_LIS passes but Best_LIA does not."""
        df = pd.DataFrame({
            "PPI": ["A__B"], "Folder": ["/fake"],
            "ipSAE_AB": [0.6], "pDockQ2_AB": [0.3], "msa_depth": [30],
            "Best_LIS": [0.30], "Best_LIA": [100.0],
            "Best_iLIS": [0.10],
        })
        csv = tmp_path / "data.csv"
        df.to_csv(csv, index=False)
        analyzer = InteractomeAnalyzer()
        analyzer.interactome_path = str(csv)
        result = analyzer.get_confidence_tiers()
        assert result["LIS_Tier"].iloc[0] == "Low LIA"

    def test_lis_tier_na_when_columns_absent(self, tmp_path, caplog):
        """LIS_Tier and iLIS_Tier are 'N/A' when Best_LIS/Best_iLIS columns absent."""
        import logging
        df = pd.DataFrame({
            "PPI": ["A__B"], "Folder": ["/fake"],
            "ipSAE_AB": [0.6], "pDockQ2_AB": [0.3], "msa_depth": [30],
        })
        csv = tmp_path / "data.csv"
        df.to_csv(csv, index=False)
        analyzer = InteractomeAnalyzer()
        analyzer.interactome_path = str(csv)
        caplog.set_level(logging.WARNING)
        result = analyzer.get_confidence_tiers()
        assert result["LIS_Tier"].iloc[0] == "N/A"
        assert result["iLIS_Tier"].iloc[0] == "N/A"
        assert "Best_LIS" in caplog.text

    def test_tier_columns_independent(self, tmp_path):
        """Tier and LIS_Tier can disagree — they are independent classifications."""
        df = pd.DataFrame({
            "PPI": ["A__B"], "Folder": ["/fake"],
            # ipSAE says Low Confidence
            "ipSAE_AB": [0.3], "pDockQ2_AB": [0.1], "msa_depth": [5],
            # LIS says High Confidence
            "Best_LIS": [0.25], "Best_LIA": [5000.0],
            "Best_iLIS": [0.30],
        })
        csv = tmp_path / "data.csv"
        df.to_csv(csv, index=False)
        analyzer = InteractomeAnalyzer()
        analyzer.interactome_path = str(csv)
        result = analyzer.get_confidence_tiers()
        assert result["Tier"].iloc[0] == "Low Confidence"
        assert result["LIS_Tier"].iloc[0] == "High Confidence"


# ---------------------------------------------------------------------------
# run_full_pipeline — cluster_data not loaded early return
# ---------------------------------------------------------------------------

class TestRunFullPipeline:
    def test_no_cluster_data_warns(self, dummy_interactome_csv, caplog):
        import logging
        caplog.set_level(logging.WARNING)
        analyzer = InteractomeAnalyzer()
        analyzer.interactome_path = str(dummy_interactome_csv)
        analyzer.run_full_pipeline()
        assert "Cluster data is missing" in caplog.text


# ---------------------------------------------------------------------------
# Empty interactome / cluster file edge cases
# ---------------------------------------------------------------------------

class TestLenNoData:
    def test_len_returns_zero_when_no_data(self):
        """Line 2418: __len__ returns 0 when interactome_data is not loaded."""
        assert len(InteractomeAnalyzer()) == 0


class TestClusterPathMixedPaths:
    def test_mixed_abs_relative_paths_warns_and_clears_models_path(self, tmp_path, caplog):
        """Lines 2358-2360: os.path.commonpath raises ValueError for mixed paths → models_path=""."""
        import logging
        caplog.set_level(logging.WARNING)
        cluster_csv = tmp_path / "clusters.csv"
        cluster_csv.write_text(
            "PPI,path,cluster_id\n"
            "A__B,/abs/path/model_0.cif,0\n"
            "A__B,relative/path/model_1.cif,1\n"
        )
        analyzer = InteractomeAnalyzer()
        analyzer.cluster_path = str(cluster_csv)
        assert analyzer.models_path == ""
        assert "Could not automatically determine" in caplog.text


class TestRunFullPipelineIpsaeFilter:
    def test_ipsae_filter_logs_report(self, analyzer_with_data, caplog, monkeypatch):
        """Lines 2438-2457: ipsae_filter branch logs count of high-confidence PPIs."""
        import logging
        caplog.set_level(logging.INFO)
        # Bypass analyze_peptide_proteins_pairs (needs MoleculeKit + real CIF files)
        monkeypatch.setattr(analyzer_with_data, "analyze_peptide_proteins_pairs", lambda **kw: None)
        analyzer_with_data.run_full_pipeline(ipsae_filter=0.3)
        assert "PPIs are above" in caplog.text

    def test_ipsae_filter_col_not_found_skips_log(self, tmp_path, monkeypatch):
        """ipsae_col resolution skips logging when no ipSAE column present."""
        import logging
        df = pd.DataFrame({"PPI": ["A__B"], "Folder": ["/fake"], "other": [1.0]})
        csv = tmp_path / "i.csv"
        df.to_csv(csv, index=False)
        cluster_csv = tmp_path / "c.csv"
        cluster_csv.write_text("PPI,path,cluster_id\nA__B,/fake/m.cif,0\n")
        analyzer = InteractomeAnalyzer()
        analyzer.interactome_path = str(csv)
        analyzer.cluster_path = str(cluster_csv)
        monkeypatch.setattr(analyzer, "analyze_peptide_proteins_pairs", lambda **kw: None)
        # Should complete without error even though no ipSAE column exists
        analyzer.run_full_pipeline(ipsae_filter=0.5)


class TestGetCandidateClusters:
    @pytest.fixture
    def analyzer_with_geometry_clusters(self, dummy_interactome_csv, tmp_path):
        """Analyzer with cluster data that has full geometry columns (y = Chain A, x = Chain B)."""
        cluster_csv = tmp_path / "geo_clusters.csv"
        cluster_csv.write_text(
            "PPI,path,cluster_id,model_num,cluster_ratio,x_len,y_len,x_min,x_max,y_min,y_max\n"
            # High ratio, x >= y (Chain B longer) -> Binder=B=ProtB (1..51), Peptide=A=ProtA (101..106)
            "ProtA__ProtB,/fake/m1.cif,0,1,10.0,50,5,0,50,100,105\n"
            # High ratio, y > x (Chain A longer) -> Binder=A=ProtA (101..141), Peptide=B=ProtB (1..6)
            "ProtA__ProtB,/fake/m2.cif,1,2,9.0,5,40,0,5,100,140\n"
            # Low ratio -> excluded
            "ProtA__ProtC,/fake/m3.cif,0,1,2.0,10,10,0,10,0,10\n"
            # x_len < min_peptide_len (3 < 5) -> excluded even with high ratio
            "ProtA__ProtC,/fake/m4.cif,1,2,8.0,3,40,0,3,0,40\n"
        )
        analyzer = InteractomeAnalyzer()
        analyzer.interactome_path = str(dummy_interactome_csv)
        analyzer.cluster_path = str(cluster_csv)
        return analyzer

    def test_high_ratio_rows_included(self, analyzer_with_geometry_clusters):
        result = analyzer_with_geometry_clusters._get_candidate_clusters(cluster_ratio_threshold=7.0)
        # Only rows 1 and 2 have ratio > 7 AND x_len/y_len >= 5
        assert len(result) == 2

    def test_binder_assignment_x_longer(self, analyzer_with_geometry_clusters):
        """x_len >= y_len (x = Chain B) -> Binder=chain B, Peptide=chain A, 1-based ranges."""
        result = analyzer_with_geometry_clusters._get_candidate_clusters(cluster_ratio_threshold=7.0)
        row = result[result["cluster_id"] == 0].iloc[0]
        assert row["Binder_chain"] == "B"
        assert row["Peptide_chain"] == "A"
        assert row["Binder_name"] == "ProtB"
        assert row["Peptide_name"] == "ProtA"
        assert row["Binder_start"] == 1
        assert row["Binder_end"] == 51
        assert row["Peptide_start"] == 101
        assert row["Peptide_end"] == 106

    def test_binder_assignment_y_longer(self, analyzer_with_geometry_clusters):
        """y_len > x_len (y = Chain A) -> Binder=chain A, Peptide=chain B, 1-based ranges."""
        result = analyzer_with_geometry_clusters._get_candidate_clusters(cluster_ratio_threshold=7.0)
        row = result[result["cluster_id"] == 1].iloc[0]
        assert row["Binder_chain"] == "A"
        assert row["Peptide_chain"] == "B"
        assert row["Binder_name"] == "ProtA"
        assert row["Peptide_name"] == "ProtB"
        assert row["Binder_start"] == 101
        assert row["Binder_end"] == 141
        assert row["Peptide_start"] == 1
        assert row["Peptide_end"] == 6

    def test_low_ratio_excluded(self, analyzer_with_geometry_clusters):
        result = analyzer_with_geometry_clusters._get_candidate_clusters(cluster_ratio_threshold=7.0)
        assert "ProtA__ProtC" not in result["PPI"].values

    def test_min_peptide_len_filter(self, analyzer_with_geometry_clusters):
        """x_len < min_peptide_len excluded regardless of cluster_ratio."""
        result = analyzer_with_geometry_clusters._get_candidate_clusters(
            cluster_ratio_threshold=7.0, min_peptide_len=5
        )
        # Row 4 has x_len=3 < 5 -> excluded
        assert len(result) == 2

    def test_empty_cluster_data_returns_empty(self):
        """No cluster data loaded -> returns empty DataFrame."""
        result = InteractomeAnalyzer()._get_candidate_clusters()
        assert result.empty

    def test_legacy_cluster_ratio_column_raises(self, dummy_interactome_csv, tmp_path):
        """Legacy pre-59fc72c 'Cluster_ratio' column raises ValueError instead of silently running."""
        cluster_csv = tmp_path / "legacy.csv"
        cluster_csv.write_text(
            "PPI,path,cluster_id,Cluster_ratio,x_len,y_len,x_min,x_max,y_min,y_max\n"
            "ProtA__ProtB,/fake/m.cif,0,10.0,50,5,0,50,100,105\n"
        )
        analyzer = InteractomeAnalyzer()
        analyzer.interactome_path = str(dummy_interactome_csv)
        analyzer.cluster_path = str(cluster_csv)
        with pytest.raises(ValueError, match="Cluster_ratio"):
            analyzer._get_candidate_clusters(cluster_ratio_threshold=7.0)


class TestCompareEnginesMissingColSilenced:
    def test_delta_col_keyerror_silenced(self, analyzer_with_data):
        """Lines 3335-3337: KeyError caught silently when other_df has no metric columns."""
        other_df = pd.DataFrame({"PPI": ["ProtA__ProtB", "ProtA__ProtC"]})
        result = analyzer_with_data.compare_engines(other_df)
        delta_cols = [c for c in result.columns if c.startswith("delta_")]
        assert len(delta_cols) == 0


class TestEmptyFileEdgeCases:
    def test_empty_interactome_csv_raises(self, tmp_path):
        csv = tmp_path / "empty.csv"
        csv.write_text("PPI,Folder\n")  # header only, no data
        analyzer = InteractomeAnalyzer()
        with pytest.raises(ValueError, match="empty"):
            analyzer.interactome_path = str(csv)

    def test_empty_cluster_csv_raises(self, tmp_path):
        csv = tmp_path / "empty_cluster.csv"
        csv.write_text("PPI,cluster_id\n")
        analyzer = InteractomeAnalyzer()
        with pytest.raises(ValueError, match="empty"):
            analyzer.cluster_path = str(csv)


# ---------------------------------------------------------------------------
# Foldseek helpers — unit tests with mocked HTTP
# ---------------------------------------------------------------------------

def _make_tsv_targz(rows: list[str]) -> bytes:
    """Build an in-memory tar.gz containing a single results.tsv."""
    tsv_content = "\n".join(rows).encode()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        info = tarfile.TarInfo(name="results.tsv")
        info.size = len(tsv_content)
        tar.addfile(info, io.BytesIO(tsv_content))
    return buf.getvalue()


_FAKE_TSV_ROWS = [
    "protA\ttarget1\t0.9\t100\t5\t2\t1\t100\t1\t100\t1e-50\t250",
    "protA\ttarget2\t0.7\t80\t10\t3\t1\t80\t5\t85\t1e-10\t120",
    "protA\ttarget3\t0.5\t60\t15\t4\t1\t60\t10\t70\t0.5\t50",  # above e-value cutoff
]


class TestSubmitFoldseekJob:
    def _client(self):
        with patch("requests.post"), patch("requests.get"):
            return FoldseekClient()

    def test_returns_ticket_id(self):
        client = self._client()
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"id": "abc123"}
        with patch.object(client, "_requests") as mock_req:
            mock_req.post.return_value = mock_resp
            ticket = client._submit("CIF_CONTENT", ["pdb100"])
        assert ticket == "abc123"

    def test_raises_on_http_error(self):
        client = self._client()
        mock_resp = MagicMock()
        mock_resp.status_code = 500
        mock_resp.text = "Internal Server Error"
        with patch.object(client, "_requests") as mock_req:
            mock_req.post.return_value = mock_resp
            with pytest.raises(RuntimeError, match="500"):
                client._submit("CIF", ["pdb100"])

    def test_sends_all_databases(self):
        client = self._client()
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"id": "x1"}
        with patch.object(client, "_requests") as mock_req:
            mock_req.post.return_value = mock_resp
            client._submit("CIF", ["afdb-swissprot", "pdb100"])
        payload = mock_req.post.call_args.kwargs["data"]
        assert payload["database[]"] == ["afdb-swissprot", "pdb100"]


class TestPollFoldseekJob:
    def _client(self):
        with patch("requests.post"), patch("requests.get"):
            return FoldseekClient()

    def test_returns_on_complete(self):
        client = self._client()
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"status": "COMPLETE"}
        with patch.object(client, "_requests") as mock_req, patch("time.sleep"):
            mock_req.get.return_value = mock_resp
            client._poll("abc123")  # should not raise

    def test_raises_on_error_status(self):
        client = self._client()
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"status": "ERROR"}
        with patch.object(client, "_requests") as mock_req, patch("time.sleep"):
            mock_req.get.return_value = mock_resp
            with pytest.raises(RuntimeError, match="ERROR"):
                client._poll("abc123")

    def test_raises_on_timeout(self):
        client = self._client()
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"status": "RUNNING"}
        with patch.object(client, "_requests") as mock_req, patch("time.sleep"):
            mock_req.get.return_value = mock_resp
            with pytest.raises(TimeoutError):
                client._poll("abc123", poll_interval=1, timeout=2)


class TestDownloadFoldseekResults:
    def _client(self):
        with patch("requests.post"), patch("requests.get"):
            return FoldseekClient()

    def test_writes_tsv_file(self, tmp_path):
        client = self._client()
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.content = _make_tsv_targz(_FAKE_TSV_ROWS[:2])
        with patch.object(client, "_requests") as mock_req:
            mock_req.get.return_value = mock_resp
            tsv = client._download("abc123", tmp_path, "protA")
        assert tsv.exists()
        assert tsv.name == "protA.tsv"

    def test_raises_on_http_error(self, tmp_path):
        client = self._client()
        mock_resp = MagicMock()
        mock_resp.status_code = 404
        mock_resp.text = "Not found"
        with patch.object(client, "_requests") as mock_req:
            mock_req.get.return_value = mock_resp
            with pytest.raises(RuntimeError, match="404"):
                client._download("bad_id", tmp_path, "protA")

    def test_plain_tsv_fallback(self, tmp_path):
        """If server returns plain TSV instead of tar.gz, it is still saved."""
        client = self._client()
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.content = "\n".join(_FAKE_TSV_ROWS).encode()
        with patch.object(client, "_requests") as mock_req:
            mock_req.get.return_value = mock_resp
            tsv = client._download("abc123", tmp_path, "protA")
        assert tsv.read_text()


# ---------------------------------------------------------------------------
# Network topology — compute_network_properties + plot_network
# ---------------------------------------------------------------------------

def _make_analyzer(tmp_path, ppis, weights, weight_col="Best_iLIS"):
    """Helper: build an InteractomeAnalyzer from explicit PPI/weight lists."""
    df = pd.DataFrame({
        "PPI": ppis,
        "Folder": ["/fake"] * len(ppis),
        weight_col: weights,
    })
    csv = tmp_path / "interactome_data.csv"
    df.to_csv(csv, index=False)
    a = InteractomeAnalyzer()
    a.interactome_path = str(csv)
    return a


class TestComputeNetworkProperties:

    _EXPECTED_COLS = {
        "protein", "degree", "weighted_degree",
        "betweenness_centrality", "closeness_centrality",
        "eigenvector_centrality", "clustering_coefficient",
        "is_hub", "is_bottleneck",
    }

    def test_no_data_raises(self):
        with pytest.raises(RuntimeError, match="not loaded"):
            InteractomeAnalyzer().compute_network_properties()

    def test_missing_weight_col_raises(self, analyzer_with_data):
        with pytest.raises(ValueError, match="not found"):
            analyzer_with_data.compute_network_properties(weight_col="nonexistent_col")

    def test_invalid_model_agg_raises(self, analyzer_with_data):
        with pytest.raises(ValueError, match="model_agg"):
            analyzer_with_data.compute_network_properties(model_agg="bad_agg")

    def test_expected_columns_present(self, analyzer_with_data):
        result = analyzer_with_data.compute_network_properties()
        assert self._EXPECTED_COLS.issubset(result.columns)

    def test_one_row_per_protein(self, analyzer_with_data):
        # fixture has 6 proteins: A B C D E F
        result = analyzer_with_data.compute_network_properties()
        assert len(result) == 6
        assert result["protein"].nunique() == 6

    def test_degree_matches_expected(self, tmp_path):
        # Star: A connected to B, C, D, E → A degree=4, leaves degree=1
        ppis = ["A__B", "A__C", "A__D", "A__E"]
        a = _make_analyzer(tmp_path, ppis, [0.5] * 4)
        result = a.compute_network_properties().set_index("protein")
        assert result.at["A", "degree"] == 4
        for leaf in ("B", "C", "D", "E"):
            assert result.at[leaf, "degree"] == 1

    def test_hub_detected_in_star(self, tmp_path):
        ppis = ["A__B", "A__C", "A__D", "A__E"]
        a = _make_analyzer(tmp_path, ppis, [0.5] * 4)
        result = a.compute_network_properties().set_index("protein")
        assert result.at["A", "is_hub"]
        for leaf in ("B", "C", "D", "E"):
            assert not result.at[leaf, "is_hub"]

    def test_bottleneck_detected_in_star(self, tmp_path):
        # In a star all shortest paths between leaves pass through centre
        ppis = ["A__B", "A__C", "A__D", "A__E"]
        a = _make_analyzer(tmp_path, ppis, [0.5] * 4)
        result = a.compute_network_properties().set_index("protein")
        assert result.at["A", "is_bottleneck"]
        for leaf in ("B", "C", "D", "E"):
            assert not result.at[leaf, "is_bottleneck"]

    def test_hub_bottleneck_are_bool(self, analyzer_with_data):
        result = analyzer_with_data.compute_network_properties()
        assert result["is_hub"].dtype == bool
        assert result["is_bottleneck"].dtype == bool

    def test_triangle_clustering_coefficient(self, tmp_path):
        # Complete triangle → every node's neighbours are also connected → cc=1
        ppis = ["A__B", "B__C", "A__C"]
        a = _make_analyzer(tmp_path, ppis, [0.5] * 3)
        result = a.compute_network_properties().set_index("protein")
        for node in ("A", "B", "C"):
            assert result.at[node, "clustering_coefficient"] == pytest.approx(1.0)

    def test_min_weight_excludes_weak_edges(self, tmp_path):
        ppis = ["A__B", "B__C"]
        a = _make_analyzer(tmp_path, ppis, [0.3, 0.3])
        result = a.compute_network_properties(min_weight=0.5)
        assert result.empty

    def test_min_weight_keeps_strong_edges(self, tmp_path):
        ppis = ["A__B", "B__C", "A__C"]
        a = _make_analyzer(tmp_path, ppis, [0.8, 0.2, 0.8])
        result = a.compute_network_properties(min_weight=0.5)
        # only A__B and A__C survive; B__C is excluded
        assert set(result["protein"]) == {"A", "B", "C"}
        assert result.set_index("protein").at["B", "degree"] == 1

    def test_model_agg_mean_averages_ranks(self, tmp_path):
        # Two rows for same PPI with different weights
        df = pd.DataFrame({
            "PPI": ["X__Y", "X__Y"],
            "Folder": ["/f", "/f"],
            "Best_iLIS": [0.2, 0.8],
        })
        csv = tmp_path / "interactome_data.csv"
        df.to_csv(csv, index=False)
        a = InteractomeAnalyzer()
        a.interactome_path = str(csv)
        result = a.compute_network_properties(model_agg="mean")
        assert result.set_index("protein").at["X", "weighted_degree"] == pytest.approx(0.5, abs=1e-3)

    def test_model_agg_best_picks_max_rank(self, tmp_path):
        df = pd.DataFrame({
            "PPI": ["X__Y", "X__Y"],
            "Folder": ["/f", "/f"],
            "Best_iLIS": [0.2, 0.8],
        })
        csv = tmp_path / "interactome_data.csv"
        df.to_csv(csv, index=False)
        a = InteractomeAnalyzer()
        a.interactome_path = str(csv)
        result = a.compute_network_properties(model_agg="best")
        assert result.set_index("protein").at["X", "weighted_degree"] == pytest.approx(0.8, abs=1e-3)

    def test_sorted_by_degree_descending(self, analyzer_with_data):
        result = analyzer_with_data.compute_network_properties()
        degrees = result["degree"].tolist()
        assert degrees == sorted(degrees, reverse=True)

    def test_custom_weight_col(self, tmp_path):
        df = pd.DataFrame({
            "PPI": ["A__B", "A__C"],
            "Folder": ["/f", "/f"],
            "ipSAE_AB": [0.6, 0.7],
        })
        csv = tmp_path / "interactome_data.csv"
        df.to_csv(csv, index=False)
        a = InteractomeAnalyzer()
        a.interactome_path = str(csv)
        result = a.compute_network_properties(weight_col="ipSAE_AB")
        assert len(result) == 3

    def test_malformed_ppi_skipped_with_warning(self, tmp_path, caplog):
        import logging
        ppis = ["A__B", "malformed_ppi"]
        a = _make_analyzer(tmp_path, ppis, [0.5, 0.5])
        with caplog.at_level(logging.WARNING):
            result = a.compute_network_properties()
        assert "Cannot parse PPI" in caplog.text
        assert set(result["protein"]) == {"A", "B"}

    def test_eigenvector_convergence_failure_yields_nan(self, tmp_path, monkeypatch, caplog):
        import logging
        import networkx as nx

        def _raise(*args, **kwargs):
            raise nx.PowerIterationFailedConvergence(100)

        monkeypatch.setattr(nx, "eigenvector_centrality", _raise)
        ppis = ["A__B", "A__C"]
        a = _make_analyzer(tmp_path, ppis, [0.5, 0.5])
        with caplog.at_level(logging.WARNING):
            result = a.compute_network_properties()
        assert "failed to converge" in caplog.text
        assert result["eigenvector_centrality"].isna().all()

    def test_weighted_diamond_betweenness_routes_through_strong_edges(self, tmp_path):
        """Diamond A-B-D (w=0.9) vs A-C-D (w=0.1): shortest path uses distance=1/w so B has higher betweenness than C."""
        ppis = ["A__B", "B__D", "A__C", "C__D"]
        weights = [0.9, 0.9, 0.1, 0.1]
        a = _make_analyzer(tmp_path, ppis, weights)
        result = a.compute_network_properties().set_index("protein")

        # Shortest A-D path goes exclusively via B (distance 2/0.9 vs 2/0.1)
        assert result.at["B", "betweenness_centrality"] > result.at["C", "betweenness_centrality"]
        assert result.at["B", "betweenness_centrality"] == pytest.approx(1.0 / 3.0, abs=1e-4)
        assert result.at["C", "betweenness_centrality"] == pytest.approx(0.0)
        assert bool(result.at["B", "is_bottleneck"]) is True
        assert bool(result.at["C", "is_bottleneck"]) is False
        # Strength weights preserved for weighted_degree
        assert result.at["B", "weighted_degree"] == pytest.approx(1.8)
        assert result.at["C", "weighted_degree"] == pytest.approx(0.2)

    def test_homodimer_self_loop_excluded_by_default_and_optional(self, tmp_path):
        """Homodimer A__A is skipped by default (include_self_loops=False) and included when True."""
        ppis = ["A__A", "A__B", "A__C"]
        weights = [0.9, 0.5, 0.5]
        a = _make_analyzer(tmp_path, ppis, weights)

        default_res = a.compute_network_properties().set_index("protein")
        assert default_res.at["A", "degree"] == 2
        assert default_res.at["A", "weighted_degree"] == pytest.approx(1.0)

        with_loops = a.compute_network_properties(include_self_loops=True).set_index("protein")
        assert with_loops.at["A", "degree"] == 4
        assert with_loops.at["A", "weighted_degree"] == pytest.approx(1.0 + 2 * 0.9)

    def test_nan_and_zero_weight_edges_skipped_with_negative_min_weight(self, tmp_path):
        """NaN and non-positive weights are skipped cleanly even when min_weight=-1.0."""
        ppis = ["A__B", "B__C", "A__D"]
        weights = [0.8, np.nan, 0.0]
        a = _make_analyzer(tmp_path, ppis, weights)

        result = a.compute_network_properties(min_weight=-1.0).set_index("protein")
        assert set(result.index) == {"A", "B"}
        assert result.at["B", "degree"] == 1
        assert result.at["B", "weighted_degree"] == pytest.approx(0.8)


class TestPlotNetwork:

    def test_no_data_raises(self):
        with pytest.raises(RuntimeError, match="not loaded"):
            InteractomeAnalyzer().plot_network()

    def test_saves_file(self, tmp_path):
        ppis = ["A__B", "A__C", "B__C"]
        a = _make_analyzer(tmp_path, ppis, [0.5, 0.6, 0.4])
        out = tmp_path / "network.png"
        a.plot_network(output_path=out)
        assert out.exists()

    def test_accepts_precomputed_network_df(self, tmp_path):
        ppis = ["A__B", "A__C", "B__C"]
        a = _make_analyzer(tmp_path, ppis, [0.5, 0.6, 0.4])
        net_df = a.compute_network_properties()
        out = tmp_path / "network2.png"
        a.plot_network(network_df=net_df, output_path=out)
        assert out.exists()

    def test_empty_graph_does_not_raise(self, tmp_path, caplog):
        import logging
        ppis = ["A__B"]
        a = _make_analyzer(tmp_path, ppis, [0.1])
        # min_weight above all weights → empty graph
        with caplog.at_level(logging.WARNING):
            a.plot_network(min_weight=0.9, output_path=tmp_path / "net.png")
        assert "no nodes" in caplog.text



# ---------------------------------------------------------------------------
# Helpers shared by database cross-validation tests
# ---------------------------------------------------------------------------

def _make_validated_analyzer(tmp_path, ppis, tiers, ipsae_vals=None):
    """InteractomeAnalyzer loaded from CSV with Tier column."""
    df = pd.DataFrame({
        "PPI": ppis,
        "Folder": ["/fake"] * len(ppis),
        "ipSAE_AB": ipsae_vals if ipsae_vals is not None else [0.5] * len(ppis),
        "Tier": tiers,
    })
    csv = tmp_path / "interactome_data.csv"
    df.to_csv(csv, index=False)
    a = InteractomeAnalyzer()
    a.interactome_path = str(csv)
    return a


def _make_db_client(tmp_path, pairs, name="db.csv"):
    """DatabaseClient from an in-memory pair list."""
    rows = "protein_A,protein_B\n" + "".join(f"{a},{b}\n" for a, b in pairs)
    p = tmp_path / name
    p.write_text(rows)
    return DatabaseClient.from_file(p)


# ---------------------------------------------------------------------------
# TestValidateAgainstDatabase
# ---------------------------------------------------------------------------

class TestValidateAgainstDatabase:

    def test_no_data_raises(self, tmp_path):
        client = _make_db_client(tmp_path, [("A", "B")])
        with pytest.raises(RuntimeError, match="not loaded"):
            InteractomeAnalyzer().validate_against_database(client)

    def test_supported_true_for_known_pair(self, tmp_path):
        a = _make_validated_analyzer(tmp_path, ["A__B"], ["Tier 1"])
        client = _make_db_client(tmp_path, [("A", "B")])
        result = a.validate_against_database(client)
        assert result.loc[result["PPI"] == "A__B", "experimental_support"].item() is True

    def test_unconfirmed_false_when_both_proteins_known(self, tmp_path):
        a = _make_validated_analyzer(tmp_path, ["A__B", "A__C"], ["Tier 1", "Tier 1"])
        # DB knows A, B, C (via A-B and B-C) but does not record A-C → False
        client = _make_db_client(tmp_path, [("A", "B"), ("B", "C")])
        result = a.validate_against_database(client)
        assert result.loc[result["PPI"] == "A__C", "experimental_support"].item() is False

    def test_nan_when_protein_absent_from_db(self, tmp_path):
        a = _make_validated_analyzer(tmp_path, ["A__X"], ["Tier 2"])
        client = _make_db_client(tmp_path, [("A", "B")])  # X not in DB
        result = a.validate_against_database(client)
        assert pd.isna(result.loc[result["PPI"] == "A__X", "experimental_support"].item())

    def test_order_independent_lookup(self, tmp_path):
        """Input 'B__A' matches ('A', 'B') in known_ppis and appears under canonical 'A__B'."""
        a = _make_validated_analyzer(tmp_path, ["B__A"], ["Tier 1"])
        client = _make_db_client(tmp_path, [("A", "B")])
        result = a.validate_against_database(client)
        assert len(result) == 1
        assert result["PPI"].item() == "A__B"
        assert result.loc[result["PPI"] == "A__B", "experimental_support"].item() is True

    def test_id_map_applied(self, tmp_path):
        a = _make_validated_analyzer(tmp_path, ["orf1__orf2"], ["Tier 1"])
        client = _make_db_client(tmp_path, [("geneA", "geneB")])
        result = a.validate_against_database(
            client, id_map={"orf1": "geneA", "orf2": "geneB"}
        )
        assert result["experimental_support"].item() is True

    def test_id_map_unmapped_gives_nan(self, tmp_path):
        a = _make_validated_analyzer(tmp_path, ["orf1__orf3"], ["Tier 1"])
        client = _make_db_client(tmp_path, [("geneA", "geneB")])
        result = a.validate_against_database(
            client, id_map={"orf1": "geneA"}  # orf3 not in map
        )
        assert pd.isna(result["experimental_support"].item())

    def test_one_row_per_ppi(self, tmp_path):
        # Two model rows for same PPI → aggregated to one
        df = pd.DataFrame({
            "PPI": ["A__B", "A__B"],
            "Folder": ["/f", "/f"],
            "ipSAE_AB": [0.6, 0.8],
            "Tier": ["Tier 1", "Tier 1"],
        })
        csv = tmp_path / "interactome_data.csv"
        df.to_csv(csv, index=False)
        a = InteractomeAnalyzer()
        a.interactome_path = str(csv)
        client = _make_db_client(tmp_path, [("A", "B")])
        result = a.validate_against_database(client)
        assert len(result) == 1

    def test_tier_column_preserved(self, tmp_path):
        a = _make_validated_analyzer(tmp_path, ["A__B"], ["Tier 1"])
        client = _make_db_client(tmp_path, [("A", "B")])
        result = a.validate_against_database(client)
        assert "Tier" in result.columns

    def test_model_agg_best_auto_and_explicit_weight_col(self, tmp_path):
        """model_agg='best' auto-resolves ipSAE_AB by default and respects explicit weight_col."""
        df = pd.DataFrame({
            "PPI": ["A__B", "A__B"],
            "Folder": ["/f/r0", "/f/r1"],
            "ipSAE_AB": [0.2, 0.85],
            "Best_iLIS": [0.9, 0.1],
            "Tier": ["Low Confidence", "Tier 1 (High Confidence)"],
        })
        csv = tmp_path / "interactome_data.csv"
        df.to_csv(csv, index=False)
        a = InteractomeAnalyzer()
        a.interactome_path = str(csv)
        client = _make_db_client(tmp_path, [("A", "B")])

        # Auto-resolved weight_col prioritizes ipSAE_AB -> selects row 1
        res_auto = a.validate_against_database(client, model_agg="best")
        assert len(res_auto) == 1
        assert res_auto["ipSAE_AB"].item() == pytest.approx(0.85)
        assert res_auto["Tier"].item() == "Tier 1 (High Confidence)"
        assert res_auto["experimental_support"].item() is True

        # Explicit weight_col='Best_iLIS' -> selects row 0
        res_explicit = a.validate_against_database(client, model_agg="best", weight_col="Best_iLIS")
        assert len(res_explicit) == 1
        assert res_explicit["Best_iLIS"].item() == pytest.approx(0.9)
        assert res_explicit["Tier"].item() == "Low Confidence"

    def test_model_agg_best_auto_resolve_prefers_iptm_over_best_ilis(self, tmp_path):
        """When ipSAE columns are absent, auto-resolve picks ipTM before Best_iLIS."""
        df = pd.DataFrame({
            "PPI": ["A__B", "A__B"],
            "Folder": ["/f/r0", "/f/r1"],
            "ipTM": [0.3, 0.85],
            "Best_iLIS": [0.95, 0.1],
            "Tier": ["Low Confidence", "Tier 1 (High Confidence)"],
        })
        csv = tmp_path / "interactome_data.csv"
        df.to_csv(csv, index=False)
        a = InteractomeAnalyzer()
        a.interactome_path = str(csv)
        client = _make_db_client(tmp_path, [("A", "B")])

        res = a.validate_against_database(client, model_agg="best")
        assert len(res) == 1
        assert res["ipTM"].item() == pytest.approx(0.85)
        assert res["Best_iLIS"].item() == pytest.approx(0.1)
        assert res["Tier"].item() == "Tier 1 (High Confidence)"
        assert res["experimental_support"].item() is True

    def test_reversed_duplicates_collapse_no_tp_double_count(self, tmp_path):
        """A__B and B__A collapse to 1 canonical PPI so TP is never double-counted."""
        a = _make_validated_analyzer(
            tmp_path, ["A__B", "B__A"], ["Tier 1", "Tier 1"], ipsae_vals=[0.7, 0.9]
        )
        client = _make_db_client(tmp_path, [("A", "B")])
        validated = a.validate_against_database(client)
        assert len(validated) == 1
        assert validated["PPI"].item() == "A__B"
        assert validated["experimental_support"].item() is True

        summary = a.validation_summary(validated, known_ppis=client)
        overall = summary[summary["Tier"] == "Overall"].iloc[0]
        assert overall["n_supported"] == 1
        assert overall["n_reachable_experimental"] == 1
        assert overall["recall"] == pytest.approx(1.0)
        assert overall["recall"] <= 1.0


# ---------------------------------------------------------------------------
# TestValidationSummary
# ---------------------------------------------------------------------------

class TestValidationSummary:

    @pytest.fixture
    def validated_df(self):
        return pd.DataFrame({
            "PPI":                  ["A__B", "A__C", "B__C", "D__E"],
            "Tier":                 ["Tier 1", "Tier 1", "Tier 2", "Tier 2"],
            "experimental_support": [True,    False,    True,     None],
        })

    def test_missing_experimental_support_raises(self, validated_df):
        a = InteractomeAnalyzer.__new__(InteractomeAnalyzer)
        a._interactome_data = validated_df
        bad = validated_df.drop(columns=["experimental_support"])
        with pytest.raises(ValueError, match="experimental_support"):
            a.validation_summary(bad)

    def test_missing_group_by_raises(self, validated_df):
        a = InteractomeAnalyzer.__new__(InteractomeAnalyzer)
        a._interactome_data = validated_df
        with pytest.raises(ValueError, match="nonexistent"):
            a.validation_summary(validated_df, group_by="nonexistent")

    def test_overall_row_always_present(self, validated_df):
        a = InteractomeAnalyzer.__new__(InteractomeAnalyzer)
        a._interactome_data = validated_df
        result = a.validation_summary(validated_df)
        assert "Overall" in result["Tier"].values

    def test_precision_per_group(self, validated_df):
        a = InteractomeAnalyzer.__new__(InteractomeAnalyzer)
        a._interactome_data = validated_df
        result = a.validation_summary(validated_df)
        tier1 = result[result["Tier"] == "Tier 1"].iloc[0]
        assert tier1["n_supported"] == 1
        assert tier1["n_unconfirmed"] == 1
        assert tier1["precision"] == pytest.approx(0.5)

    def test_overall_precision(self, validated_df):
        a = InteractomeAnalyzer.__new__(InteractomeAnalyzer)
        a._interactome_data = validated_df
        result = a.validation_summary(validated_df)
        overall = result[result["Tier"] == "Overall"].iloc[0]
        # assessable: A__B(T), A__C(F), B__C(T) → 3; supported: 2
        assert overall["n_assessable"] == 3
        assert overall["n_supported"] == 2
        assert overall["precision"] == pytest.approx(2 / 3)

    def test_no_recall_col_without_known_ppis(self, validated_df):
        a = InteractomeAnalyzer.__new__(InteractomeAnalyzer)
        a._interactome_data = validated_df
        result = a.validation_summary(validated_df)
        assert "recall" not in result.columns
        assert "f1" not in result.columns

    def test_recall_added_with_known_ppis(self, tmp_path, validated_df):
        a = InteractomeAnalyzer.__new__(InteractomeAnalyzer)
        a._interactome_data = validated_df
        client = _make_db_client(tmp_path, [("A", "B"), ("A", "C"), ("B", "C")])
        result = a.validation_summary(validated_df, known_ppis=client)
        assert "recall" in result.columns
        assert "f1" in result.columns

    def test_n_reachable_correct(self, tmp_path, validated_df):
        a = InteractomeAnalyzer.__new__(InteractomeAnalyzer)
        a._interactome_data = validated_df
        # Proteins in interactome: A,B,C,D,E. DB has A-B and A-C → both reachable.
        client = _make_db_client(tmp_path, [("A", "B"), ("A", "C")])
        result = a.validation_summary(validated_df, known_ppis=client)
        assert result["n_reachable_experimental"].iloc[0] == 2

    def test_recall_zero_when_no_supported(self, tmp_path):
        df = pd.DataFrame({
            "PPI":  ["A__B"],
            "Tier": ["Tier 1"],
            "experimental_support": [False],
        })
        a = InteractomeAnalyzer.__new__(InteractomeAnalyzer)
        a._interactome_data = df
        client = _make_db_client(tmp_path, [("A", "B")])
        result = a.validation_summary(df, known_ppis=client)
        overall = result[result["Tier"] == "Overall"].iloc[0]
        assert overall["recall"] == pytest.approx(0.0)
        assert pd.isna(overall["f1"])

    def test_id_map_gives_exact_reachable_recall_and_f1(self, tmp_path):
        """End-to-end validate_against_database + validation_summary with id_map computes exact recall and F1."""
        a = _make_validated_analyzer(
            tmp_path,
            ppis=["orf1__orf2", "orf1__orf3", "orf2__orf3"],
            tiers=["Tier 1", "Tier 1", "Tier 2"],
            ipsae_vals=[0.8, 0.7, 0.5],
        )
        id_map = {"orf1": "P1", "orf2": "P2", "orf3": "P3"}
        # P1-P2 and P2-P3 are reachable; P1-P9 is unreachable (P9 not in interactome)
        client = _make_db_client(tmp_path, [("P1", "P2"), ("P2", "P3"), ("P1", "P9")])

        validated = a.validate_against_database(client, id_map=id_map)
        summary = a.validation_summary(validated, known_ppis=client, id_map=id_map)

        tier1 = summary[summary["Tier"] == "Tier 1"].iloc[0]
        assert tier1["n_reachable_experimental"] == 2
        assert tier1["n_supported"] == 1
        assert tier1["precision"] == pytest.approx(0.5)
        assert tier1["recall"] == pytest.approx(0.5)
        assert tier1["f1"] == pytest.approx(0.5)

        tier2 = summary[summary["Tier"] == "Tier 2"].iloc[0]
        assert tier2["n_reachable_experimental"] == 2
        assert tier2["n_supported"] == 1
        assert tier2["precision"] == pytest.approx(1.0)
        assert tier2["recall"] == pytest.approx(0.5)
        assert tier2["f1"] == pytest.approx(2.0 / 3.0)

        overall = summary[summary["Tier"] == "Overall"].iloc[0]
        assert overall["n_reachable_experimental"] == 2
        assert overall["n_supported"] == 2
        assert overall["precision"] == pytest.approx(2.0 / 3.0)
        assert overall["recall"] == pytest.approx(1.0)
        assert overall["f1"] == pytest.approx(0.8)

    def test_id_map_ignores_unmapped_and_none_entries(self, tmp_path):
        """Unmapped ORFs or None values in id_map are ignored cleanly when computing n_reachable_experimental."""
        a = _make_validated_analyzer(
            tmp_path,
            ppis=["orf1__orf2", "orf1__orf4", "orf2__orf5"],
            tiers=["Tier 1", "Tier 1", "Tier 1"],
        )
        # orf4 explicitly maps to None; orf5 is absent from id_map
        id_map = {"orf1": "P1", "orf2": "P2", "orf4": None}
        client = _make_db_client(tmp_path, [("P1", "P2"), ("P1", "P9")])

        validated = a.validate_against_database(client, id_map=id_map)
        summary = a.validation_summary(validated, known_ppis=client, id_map=id_map)
        overall = summary[summary["Tier"] == "Overall"].iloc[0]
        assert overall["n_reachable_experimental"] == 1
        assert overall["n_supported"] == 1
        assert overall["recall"] == pytest.approx(1.0)
        assert overall["f1"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# FoldseekClient — init validation + search orchestration
# ---------------------------------------------------------------------------

class TestFoldseekClientInit:
    def test_negative_plddt_raises(self):
        with pytest.raises(ValueError, match="pLDDT"):
            FoldseekClient(plddt_threshold=-1)

    def test_over_100_plddt_raises(self):
        with pytest.raises(ValueError, match="pLDDT"):
            FoldseekClient(plddt_threshold=101)

    def test_valid_plddt_at_boundary(self):
        client = FoldseekClient(plddt_threshold=100)
        assert client.plddt_threshold == 100

    def test_import_requests_raises_when_missing(self):
        import sys
        with patch.dict(sys.modules, {"requests": None}):
            with pytest.raises(ImportError, match="requests"):
                FoldseekClient._import_requests()


class TestFoldseekSearch:
    def _client(self):
        return FoldseekClient()

    def test_missing_cif_raises(self, tmp_path):
        client = self._client()
        with pytest.raises(FileNotFoundError):
            client.search(tmp_path / "nonexistent.cif", ["pdb100"])

    def test_existing_tsv_reused_without_submit(self, tmp_path):
        cif = tmp_path / "prot.cif"
        cif.write_text("mock")
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        existing_tsv = out_dir / "result.tsv"
        existing_tsv.write_text("col1\tcol2\nA\tB")

        client = self._client()
        with patch.object(client, "_submit") as mock_sub:
            result = client.search(cif, ["pdb100"], out_dir=out_dir)
        mock_sub.assert_not_called()
        assert result == existing_tsv

    def test_full_pipeline_orchestration(self, tmp_path):
        cif = tmp_path / "myprotein.cif"
        cif.write_text("CIF content here")
        out_dir = tmp_path / "out"
        fake_tsv = out_dir / "myprotein.tsv"

        client = self._client()
        with patch.object(client, "_submit", return_value="ticket42") as mock_sub, \
             patch.object(client, "_poll") as mock_poll, \
             patch.object(client, "_download", return_value=fake_tsv) as mock_dl:
            result = client.search(cif, ["pdb100"], out_dir=out_dir)

        mock_sub.assert_called_once()
        mock_poll.assert_called_once_with("ticket42")
        mock_dl.assert_called_once_with("ticket42", out_dir, "myprotein")
        assert result == fake_tsv

    def test_submit_none_warns_and_returns_none(self, tmp_path):
        cif = tmp_path / "prot.cif"
        cif.write_text("content")
        client = self._client()
        with patch.object(client, "_submit", return_value=None), \
             pytest.warns(UserWarning):
            result = client.search(cif, ["pdb100"], out_dir=tmp_path / "out")
        assert result is None

    def test_protein_id_defaults_to_stem(self, tmp_path):
        cif = tmp_path / "myprot.cif"
        cif.write_text("content")
        out_dir = tmp_path / "out"
        fake_tsv = out_dir / "myprot.tsv"

        client = self._client()
        with patch.object(client, "_submit", return_value="t1"), \
             patch.object(client, "_poll"), \
             patch.object(client, "_download", return_value=fake_tsv) as mock_dl:
            client.search(cif, ["pdb100"], out_dir=out_dir)
        assert mock_dl.call_args[0][2] == "myprot"

    def test_out_dir_created_if_missing(self, tmp_path):
        cif = tmp_path / "prot.cif"
        cif.write_text("content")
        out_dir = tmp_path / "nested" / "deep" / "out"

        client = self._client()
        with patch.object(client, "_submit", return_value="t1"), \
             patch.object(client, "_poll"), \
             patch.object(client, "_download", return_value=out_dir / "prot.tsv"):
            client.search(cif, ["pdb100"], out_dir=out_dir)
        assert out_dir.exists()


class TestFoldseekSearchPlddtFilter:
    """search() with plddt_threshold > 0 filters the structure before submission."""

    def test_filters_structure_and_submits_filtered_pdb(self, tmp_path):
        import shutil
        cif = tmp_path / "myprotein.cif"
        shutil.copy(AF3_CIF, cif)
        out_dir = tmp_path / "out"
        fake_tsv = out_dir / "myprotein.tsv"

        client = FoldseekClient(plddt_threshold=50.0)
        with patch.object(client, "_submit", return_value="ticket1") as mock_sub, \
             patch.object(client, "_poll"), \
             patch.object(client, "_download", return_value=fake_tsv):
            client.search(cif, ["pdb100"], out_dir=out_dir)

        filtered_path = out_dir / "myprotein_filtered.pdb"
        assert filtered_path.exists()
        mock_sub.assert_called_once()

    def test_threshold_zero_skips_filtering(self, tmp_path):
        import shutil
        cif = tmp_path / "myprotein.cif"
        shutil.copy(AF3_CIF, cif)
        out_dir = tmp_path / "out"
        fake_tsv = out_dir / "myprotein.tsv"

        client = FoldseekClient(plddt_threshold=0)
        with patch.object(client, "_submit", return_value="ticket1"), \
             patch.object(client, "_poll"), \
             patch.object(client, "_download", return_value=fake_tsv):
            client.search(cif, ["pdb100"], out_dir=out_dir)

        filtered_path = out_dir / "myprotein_filtered.pdb"
        assert not filtered_path.exists()


class TestSubmitMissingId:
    def _client(self):
        return FoldseekClient()

    def test_warns_and_returns_none_when_id_missing(self):
        client = self._client()
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"status": "PENDING"}
        with patch.object(client, "_requests") as mock_req, \
             pytest.warns(UserWarning):
            mock_req.post.return_value = mock_resp
            result = client._submit("CIF", ["pdb100"])
        assert result is None
