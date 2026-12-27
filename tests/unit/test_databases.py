import logging
from pathlib import Path

import pandas as pd
import pytest

from virus_interactome.databases import DatabaseClient
from virus_interactome.interactome_analyzer import InteractomeAnalyzer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_csv(tmp_path: Path, content: str, suffix: str = ".csv") -> Path:
    p = tmp_path / f"db{suffix}"
    p.write_text(content)
    return p


# ---------------------------------------------------------------------------
# from_file
# ---------------------------------------------------------------------------

class TestDatabaseClientFromFile:

    def test_loads_basic_csv(self, tmp_path):
        p = _write_csv(tmp_path, "prot_a,prot_b\nA,B\nC,D\n")
        client = DatabaseClient.from_file(p, col_a="prot_a", col_b="prot_b")
        assert len(client) == 2

    def test_tsv_auto_detected(self, tmp_path):
        p = _write_csv(tmp_path, "prot_a\tprot_b\nA\tB\n", suffix=".tsv")
        client = DatabaseClient.from_file(p, col_a="prot_a", col_b="prot_b")
        assert len(client) == 1

    @pytest.mark.parametrize("suffix", [".TSV", ".TXT", ".txt"])
    def test_case_insensitive_tab_extensions(self, tmp_path, suffix):
        p = _write_csv(tmp_path, "prot_a\tprot_b\nA\tB\n", suffix=suffix)
        client = DatabaseClient.from_file(p, col_a="prot_a", col_b="prot_b")
        assert len(client) == 1
        assert ("A", "B") in client

    def test_default_col_names(self, tmp_path):
        p = _write_csv(tmp_path, "protein_A,protein_B\nA,B\n")
        client = DatabaseClient.from_file(p)
        assert frozenset({"A", "B"}) in client.ppis

    def test_reversed_duplicates_count_as_one_ppi(self, tmp_path):
        p = _write_csv(tmp_path, "prot_a,prot_b\nA,B\nB,A\n")
        client = DatabaseClient.from_file(p, col_a="prot_a", col_b="prot_b")
        assert len(client) == 1
        assert ("A", "B") in client
        assert ("B", "A") in client

    def test_blank_cells_dropped_with_warning(self, tmp_path, caplog):
        p = _write_csv(tmp_path, "prot_a,prot_b\nA,B\n,C\nD,\n   ,E\nF,   \n")
        caplog.set_level(logging.WARNING)
        client = DatabaseClient.from_file(p, col_a="prot_a", col_b="prot_b")
        assert len(client) == 1
        assert len(client.metadata) == 1
        assert client.metadata["prot_a"].tolist() == ["A"]
        assert client.metadata["prot_b"].tolist() == ["B"]
        assert ("A", "B") in client
        assert "nan" not in client.proteins
        assert "" not in client.proteins
        assert any(r.levelno >= logging.WARNING for r in caplog.records)
        assert "4" in caplog.text

    def test_blank_cells_dropped_after_filters(self, tmp_path, caplog):
        """Blank rows already excluded by filters do not trigger blank-drop warnings."""
        p = _write_csv(tmp_path, "prot_a,prot_b,conf\nA,B,high\n,C,low\n")
        caplog.set_level(logging.WARNING)
        client = DatabaseClient.from_file(
            p, col_a="prot_a", col_b="prot_b", filters={"conf": ["high"]}
        )
        assert len(client) == 1
        assert ("A", "B") in client
        assert not any(r.levelno >= logging.WARNING for r in caplog.records)

    def test_literal_na_and_none_ids_preserved_verbatim(self, tmp_path):
        p = _write_csv(tmp_path, "prot_a,prot_b\nNA,B\nNone,C\n")
        client = DatabaseClient.from_file(p, col_a="prot_a", col_b="prot_b")
        assert len(client) == 2
        assert ("NA", "B") in client
        assert ("None", "C") in client
        assert {"NA", "None", "B", "C"} == client.proteins
        assert "nan" not in client.proteins

    def test_whitespace_stripped_in_ids_and_filters(self, tmp_path):
        p = _write_csv(tmp_path, "prot_a,prot_b,conf\n  A , B  ,  high \n C,D, low \n")
        client = DatabaseClient.from_file(
            p, col_a="prot_a", col_b="prot_b", filters={"conf": [" high "]}
        )
        assert len(client) == 1
        assert ("A", "B") in client
        assert client.proteins == {"A", "B"}
        assert client.metadata["prot_a"].tolist() == ["A"]
        assert client.metadata["prot_b"].tolist() == ["B"]

    def test_filter_keeps_matching_rows(self, tmp_path):
        p = _write_csv(tmp_path, "prot_a,prot_b,conf\nA,B,high\nC,D,low\n")
        client = DatabaseClient.from_file(
            p, col_a="prot_a", col_b="prot_b", filters={"conf": ["high"]}
        )
        assert len(client) == 1
        assert frozenset({"A", "B"}) in client.ppis

    def test_multi_key_anded_filters(self, tmp_path):
        p = _write_csv(
            tmp_path,
            "prot_a,prot_b,conf,method\nA,B,high,Y2H\nC,D,high,AP-MS\nE,F,low,Y2H\n",
        )
        client = DatabaseClient.from_file(
            p,
            col_a="prot_a",
            col_b="prot_b",
            filters={"conf": ["high"], "method": ["Y2H"]},
        )
        assert len(client) == 1
        assert ("A", "B") in client

    def test_bare_string_or_bytes_filter_raises_type_error(self, tmp_path):
        p = _write_csv(tmp_path, "prot_a,prot_b,conf\nA,B,high\n")
        with pytest.raises(TypeError):
            DatabaseClient.from_file(
                p, col_a="prot_a", col_b="prot_b", filters={"conf": "high"}
            )
        with pytest.raises(TypeError):
            DatabaseClient.from_file(
                p, col_a="prot_a", col_b="prot_b", filters={"conf": b"high"}
            )

    def test_filter_all_rows_removed(self, tmp_path):
        p = _write_csv(tmp_path, "prot_a,prot_b,conf\nA,B,low\n")
        client = DatabaseClient.from_file(
            p, col_a="prot_a", col_b="prot_b", filters={"conf": ["high"]}
        )
        assert len(client) == 0

    def test_extra_cols_retained_in_metadata(self, tmp_path):
        p = _write_csv(tmp_path, "prot_a,prot_b,conf\nA,B,high\n")
        client = DatabaseClient.from_file(
            p, col_a="prot_a", col_b="prot_b", extra_cols=["conf"]
        )
        assert "conf" in client.metadata.columns

    def test_overlapping_extra_cols_deduplicated_without_collapsing_pairs(self, tmp_path):
        p = _write_csv(tmp_path, "prot_a,prot_b,conf\nA,B,high\nC,D,low\n")
        client = DatabaseClient.from_file(
            p, col_a="prot_a", col_b="prot_b", extra_cols=["prot_a", "prot_b", "conf", "conf"]
        )
        assert len(client) == 2
        assert len(client.metadata) == 2
        assert client.metadata["prot_a"].tolist() == ["A", "C"]
        assert ("A", "B") in client
        assert ("C", "D") in client
        assert list(client.metadata.columns) == ["prot_a", "prot_b", "conf"]

    def test_same_col_a_and_col_b_deduplicated_as_homodimers(self, tmp_path):
        p = _write_csv(tmp_path, "prot_a,other\nA,x\nC,y\n")
        client = DatabaseClient.from_file(p, col_a="prot_a", col_b="prot_a")
        assert list(client.metadata.columns) == ["prot_a"]
        assert len(client.metadata) == 2
        assert len(client) == 2
        assert ("A", "A") in client
        assert ("C", "C") in client

    def test_missing_extra_cols_skipped(self, tmp_path):
        p = _write_csv(tmp_path, "prot_a,prot_b\nA,B\n")
        client = DatabaseClient.from_file(
            p, col_a="prot_a", col_b="prot_b", extra_cols=["nonexistent"]
        )
        assert "nonexistent" not in client.metadata.columns

    def test_missing_col_a_raises(self, tmp_path):
        p = _write_csv(tmp_path, "x,prot_b\nA,B\n")
        with pytest.raises(ValueError, match="prot_a"):
            DatabaseClient.from_file(p, col_a="prot_a", col_b="prot_b")

    def test_missing_filter_col_raises(self, tmp_path):
        p = _write_csv(tmp_path, "prot_a,prot_b\nA,B\n")
        with pytest.raises(ValueError, match="conf"):
            DatabaseClient.from_file(
                p, col_a="prot_a", col_b="prot_b", filters={"conf": ["high"]}
            )


# ---------------------------------------------------------------------------
# Interface: __contains__, __len__, proteins, __repr__
# ---------------------------------------------------------------------------

class TestDatabaseClientInterface:

    @pytest.fixture
    def client(self, tmp_path):
        p = _write_csv(tmp_path, "prot_a,prot_b\nA,B\nB,C\nA,A\n")
        return DatabaseClient.from_file(p, col_a="prot_a", col_b="prot_b")

    def test_len(self, client):
        assert len(client) == 3

    def test_contains_tuple_ordered(self, client):
        assert ("A", "B") in client

    def test_contains_tuple_reversed(self, client):
        assert ("B", "A") in client

    def test_contains_homodimer_tuple_and_frozenset(self, client):
        assert ("A", "A") in client
        assert frozenset({"A"}) in client
        assert {"A"} in client
        assert ("B", "B") not in client
        assert frozenset({"B"}) not in client

    def test_contains_frozenset_and_set(self, client):
        assert frozenset({"A", "B"}) in client
        assert {"A", "B"} in client

    def test_contains_list_heterodimer_and_homodimer(self, client):
        assert ["A", "B"] in client
        assert ["B", "A"] in client
        assert ["A", "A"] in client
        assert ["A", "C"] not in client

    def test_not_contains(self, client):
        assert ("A", "C") not in client

    @pytest.mark.parametrize(
        "bad_pair",
        [
            "AB",
            b"AB",
            ("A",),
            ("A", "B", "C"),
            ["A"],
            ["A", "B", "C"],
            set(),
            frozenset(),
            frozenset({"A", "B", "C"}),
            (float("nan"), "B"),
            (None, "B"),
            (1, "B"),
            {None, "A"},
            {1, "A"},
            frozenset({1}),
            frozenset({float("nan")}),
            123,
        ],
    )
    def test_contains_invalid_inputs_raise_type_error(self, client, bad_pair):
        with pytest.raises(TypeError):
            _ = bad_pair in client

    def test_proteins_covers_all_ids(self, client):
        assert client.proteins == {"A", "B", "C"}

    def test_repr(self, client):
        assert "3" in repr(client)
        assert "DatabaseClient" in repr(client)


# ---------------------------------------------------------------------------
# End-to-end homodimer validation with InteractomeAnalyzer
# ---------------------------------------------------------------------------

class TestHomodimerEndToEndValidation:

    def test_homodimer_validate_against_database_and_summary(self, tmp_path):
        db_path = _write_csv(tmp_path, "protein_A,protein_B\nA,A\nA,B\n")
        client = DatabaseClient.from_file(db_path)

        interactome_csv = tmp_path / "interactome.csv"
        pd.DataFrame({
            "PPI": ["A__A", "A__B", "B__B"],
            "Folder": ["/f1", "/f2", "/f3"],
            "ipSAE_AB": [0.9, 0.8, 0.7],
            "Tier": ["Tier 1", "Tier 1", "Tier 1"],
        }).to_csv(interactome_csv, index=False)

        analyzer = InteractomeAnalyzer()
        analyzer.interactome_path = str(interactome_csv)

        validated = analyzer.validate_against_database(client)
        support = dict(zip(validated["PPI"], validated["experimental_support"]))
        assert support["A__A"] is True
        assert support["A__B"] is True
        assert support["B__B"] is False

        summary = analyzer.validation_summary(validated, known_ppis=client)
        overall = summary[summary["Tier"] == "Overall"].iloc[0]
        assert overall["n_supported"] == 2
        assert overall["n_assessable"] == 3
        assert overall["n_reachable_experimental"] == 2
        assert overall["precision"] == pytest.approx(2 / 3)
        assert overall["recall"] == pytest.approx(1.0)
