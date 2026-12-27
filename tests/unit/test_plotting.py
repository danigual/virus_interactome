"""Unit tests for virus_interactome.plotting."""
import logging
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import virus_interactome.plotting as plotting_mod
import virus_interactome.utils as utils_mod
from virus_interactome.plotting import (
    batch_plotting_colabfold,
    plot_boxplots,
    plot_confidence_landscape,
    plot_interactive_landscape,
    plot_iptm_vs_ptm,
    plot_network,
    plot_pae_clusters,
    plot_paes,
    plot_plddt,
)

DATA = Path(__file__).parent.parent / "data"
COLABFOLD_DUMMY = DATA / "colabfold_dummy_example"


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def pae_matrix():
    rng = np.random.default_rng(0)
    return rng.uniform(0, 25, (20, 20))


@pytest.fixture
def chain_boundaries():
    return {"A": (0, 9), "B": (10, 19)}


@pytest.fixture
def plddts():
    rng = np.random.default_rng(0)
    return rng.uniform(40, 100, 20)


@pytest.fixture
def interactome_df():
    rng = np.random.default_rng(0)
    n = 10
    return pd.DataFrame({
        "PPI":        [f"P{i}__Q{i}" for i in range(n)],
        "ORF_A":      [f"P{i}" for i in range(n)],
        "ORF_B":      [f"Q{i}" for i in range(n)],
        "ipSAE_AB":   rng.uniform(0, 1, n),
        "pDockQ2_AB": rng.uniform(0, 1, n),
        "pLDDT_mean": rng.uniform(40, 100, n),
        "msa_depth":  rng.integers(1, 200, n).astype(float),
        "ipTM":       rng.uniform(0, 1, n),
        "pTM":        rng.uniform(0, 1, n),
    })


@pytest.fixture
def network_df():
    return pd.DataFrame({
        "protein":                ["A", "B", "C", "D"],
        "degree":                 [3, 2, 1, 1],
        "weighted_degree":        [1.2, 0.8, 0.3, 0.3],
        "betweenness_centrality": [0.5, 0.3, 0.1, 0.0],
        "closeness_centrality":   [0.6, 0.5, 0.3, 0.3],
        "eigenvector_centrality": [0.7, 0.5, 0.2, 0.2],
        "clustering_coefficient": [0.3, 0.2, 0.0, 0.0],
        "is_hub":                 [True, False, False, False],
        "is_bottleneck":          [False, True, False, False],
    })


# ── plot_paes ─────────────────────────────────────────────────────────────────

class TestPlotPaes:
    def test_saves_file(self, tmp_path, pae_matrix, chain_boundaries):
        out = tmp_path / "pae.png"
        plot_paes(pae_matrix, chain_boundaries=chain_boundaries, save_name=str(out))
        assert out.exists()

    def test_no_chain_boundaries(self, tmp_path, pae_matrix):
        out = tmp_path / "pae.png"
        plot_paes(pae_matrix, save_name=str(out))
        assert out.exists()

    def test_with_title(self, tmp_path, pae_matrix):
        out = tmp_path / "pae.png"
        plot_paes(pae_matrix, title="Test PAE", save_name=str(out))
        assert out.exists()

    def test_with_caller_ax_does_not_close_figure(self, pae_matrix, chain_boundaries, monkeypatch):
        shown = []
        monkeypatch.setattr(plt, "show", lambda: shown.append(True))
        fig, ax = plt.subplots()
        try:
            plot_paes(pae_matrix, chain_boundaries=chain_boundaries, ax=ax)
            assert plt.fignum_exists(fig.number)
            assert shown == []
        finally:
            plt.close(fig)

    def test_no_figure_leak_on_save_and_exception(self, tmp_path, pae_matrix, chain_boundaries):
        before = set(plt.get_fignums())
        plot_paes(pae_matrix, chain_boundaries=chain_boundaries, save_name=str(tmp_path / "pae.png"))
        assert set(plt.get_fignums()) == before

        with pytest.raises(OSError):
            plot_paes(
                pae_matrix,
                chain_boundaries=chain_boundaries,
                save_name=str(tmp_path / "missing_dir" / "pae.png"),
            )
        assert set(plt.get_fignums()) == before


# ── plot_plddt ────────────────────────────────────────────────────────────────

class TestPlotPlddt:
    def test_saves_file(self, tmp_path, plddts, chain_boundaries):
        out = tmp_path / "plddt.png"
        plot_plddt(plddts, chain_boundaries=chain_boundaries, save_name=str(out))
        assert out.exists()

    def test_no_chain_boundaries(self, tmp_path, plddts):
        out = tmp_path / "plddt.png"
        plot_plddt(plddts, save_name=str(out))
        assert out.exists()

    def test_empty_plddts_raises_value_error(self):
        with pytest.raises(ValueError):
            plot_plddt(np.array([]))
        with pytest.raises(ValueError):
            plot_plddt([])

    def test_with_caller_ax_boundaries_ticks_and_legend(self, plddts, chain_boundaries, monkeypatch):
        """Passing ax= works without UnboundLocalError or closing caller figure;
        chain_boundaries={'A': (0, 9), 'B': (10, 19)} draws exactly 1 separator
        between chains (not at x=20), keeps both 'A' and 'B' x-tick labels,
        and builds a 4-Patch colored legend."""
        shown = []
        monkeypatch.setattr(plt, "show", lambda: shown.append(True))
        fig, ax = plt.subplots()
        try:
            plot_plddt(plddts, chain_boundaries=chain_boundaries, ax=ax)
            assert plt.fignum_exists(fig.number)
            assert shown == []

            # Exactly 1 red dashed separator between A and B at x = 9 + 1.5 = 10.5
            vlines = [
                line for line in ax.get_lines()
                if len(line.get_xdata()) == 2
                and line.get_xdata()[0] == line.get_xdata()[1]
                and line.get_linestyle() in ("--", "dashed")
            ]
            assert len(vlines) == 1
            assert vlines[0].get_xdata()[0] == pytest.approx(10.5)
            assert matplotlib.colors.to_rgb(vlines[0].get_color()) == (1.0, 0.0, 0.0)

            # Both chain labels kept at 1-based midpoints
            tick_labels = [t.get_text() for t in ax.get_xticklabels()]
            assert tick_labels == ["A", "B"]
            assert list(ax.get_xticks()) == pytest.approx([5.5, 15.5])

            # 4 colored Patch handles in legend
            legend = ax.get_legend()
            assert legend is not None
            handles = getattr(legend, "legend_handles", None) or legend.legendHandles
            assert len(handles) == 4
            assert all(isinstance(h, mpatches.Patch) for h in handles)
            assert len({tuple(h.get_facecolor()) for h in handles}) == 4
        finally:
            plt.close(fig)

    def test_three_chain_boundaries_draws_two_separators_and_three_ticks(self, plddts):
        """Three chains {'A': (0, 5), 'B': (6, 11), 'C': (12, 19)} on len=20 ->
        2 red dashed separators (6.5, 12.5) and 3 centered tick labels."""
        three_chains = {"A": (0, 5), "B": (6, 11), "C": (12, 19)}
        fig, ax = plt.subplots()
        try:
            plot_plddt(plddts, chain_boundaries=three_chains, ax=ax)
            vlines = [
                line for line in ax.get_lines()
                if len(line.get_xdata()) == 2
                and line.get_xdata()[0] == line.get_xdata()[1]
                and line.get_linestyle() in ("--", "dashed")
            ]
            assert len(vlines) == 2
            assert sorted(line.get_xdata()[0] for line in vlines) == pytest.approx([6.5, 12.5])
            assert [t.get_text() for t in ax.get_xticklabels()] == ["A", "B", "C"]
            assert list(ax.get_xticks()) == pytest.approx([3.5, 9.5, 16.5])
        finally:
            plt.close(fig)

    def test_no_figure_leak_on_save_and_exception(self, tmp_path, plddts, chain_boundaries):
        before = set(plt.get_fignums())
        plot_plddt(plddts, chain_boundaries=chain_boundaries, save_name=str(tmp_path / "plddt.png"))
        assert set(plt.get_fignums()) == before

        with pytest.raises(OSError):
            plot_plddt(
                plddts,
                chain_boundaries=chain_boundaries,
                save_name=str(tmp_path / "missing_dir" / "plddt.png"),
            )
        assert set(plt.get_fignums()) == before


# ── plot_pae_clusters ─────────────────────────────────────────────────────────

class TestPlotPaeClusters:
    def test_saves_file(self, tmp_path, pae_matrix):
        rng = np.random.default_rng(0)
        coords = rng.integers(0, 20, (15, 2))
        labels = rng.integers(-1, 3, 15)
        out = tmp_path / "clusters.png"
        plot_pae_clusters(pae_matrix, coords, labels, save_name=str(out))
        assert out.exists()

    def test_python_list_coords(self, tmp_path, pae_matrix):
        coords = [[1, 2], [3, 4], [10, 12], [11, 13]]
        labels = [0, 0, 1, -1]
        out = tmp_path / "clusters_list.png"
        plot_pae_clusters(pae_matrix, coords, labels, save_name=str(out))
        assert out.exists()

    def test_empty_coords(self, tmp_path, pae_matrix):
        out = tmp_path / "clusters_empty.png"
        plot_pae_clusters(pae_matrix, np.empty((0, 2), dtype=int), np.array([]), save_name=str(out))
        assert out.exists()

    def test_no_figure_leak_on_save_and_exception(self, tmp_path, pae_matrix):
        before = set(plt.get_fignums())
        plot_pae_clusters(pae_matrix, [[1, 2], [3, 4]], [0, 1], save_name=str(tmp_path / "c.png"))
        assert set(plt.get_fignums()) == before

        with pytest.raises(OSError):
            plot_pae_clusters(
                pae_matrix,
                [[1, 2], [3, 4]],
                [0, 1],
                save_name=str(tmp_path / "missing_dir" / "c.png"),
            )
        assert set(plt.get_fignums()) == before


# ── plot_boxplots ─────────────────────────────────────────────────────────────

class TestPlotBoxplots:
    def test_plddt(self, tmp_path):
        rng = np.random.default_rng(0)
        values = [rng.uniform(50, 100, 20) for _ in range(5)]
        labels = np.array([f"ORF{i}" for i in range(5)])
        plot_boxplots("pLDDT", np.array(values, dtype=object), labels, output_path=str(tmp_path))
        assert (tmp_path / "pLDDT_boxplot.png").exists()

    def test_pae(self, tmp_path):
        rng = np.random.default_rng(0)
        values = [rng.uniform(0, 25, 20) for _ in range(5)]
        labels = np.array([f"ORF{i}" for i in range(5)])
        plot_boxplots("PAE", np.array(values, dtype=object), labels, output_path=str(tmp_path))
        assert (tmp_path / "PAE_boxplot.png").exists()

    def test_output_path_none_calls_show(self, monkeypatch):
        rng = np.random.default_rng(0)
        values = [rng.uniform(50, 100, 10) for _ in range(3)]
        labels = np.array(["ORF0", "ORF1", "ORF2"])
        shown = []
        monkeypatch.setattr(plt, "show", lambda: shown.append(True))
        plot_boxplots("pLDDT", np.array(values, dtype=object), labels, output_path=None)
        assert len(shown) == 1

    def test_invalid_data_type_raises_value_error(self):
        values = np.array([np.array([1.0, 2.0])], dtype=object)
        labels = np.array(["ORF0"])
        before = set(plt.get_fignums())
        with pytest.raises(ValueError):
            plot_boxplots("ipTM", values, labels, output_path=None)
        assert set(plt.get_fignums()) == before

    def test_no_figure_leak_on_exception(self, tmp_path):
        values = np.array([np.array([60.0, 80.0])], dtype=object)
        labels = np.array(["ORF0"])
        before = set(plt.get_fignums())
        with pytest.raises(OSError):
            plot_boxplots("pLDDT", values, labels, output_path=str(tmp_path / "missing_dir"))
        assert set(plt.get_fignums()) == before


# ── plot_iptm_vs_ptm ──────────────────────────────────────────────────────────

class TestPlotIptmVsPtm:
    def test_saves_file(self, tmp_path, interactome_df):
        before = set(plt.get_fignums())
        plot_iptm_vs_ptm(interactome_df, output_path=str(tmp_path))
        assert (tmp_path / "iptm_vs_ptm_scatterplot.png").exists()
        assert set(plt.get_fignums()) == before

    def test_output_path_none_calls_show_with_distinct_vline_labels(
        self, interactome_df, monkeypatch
    ):
        shown = []
        legend_labels = []

        def _capture_show():
            shown.append(True)
            ax = plt.gcf().axes[0]
            legend = ax.get_legend()
            if legend is not None:
                legend_labels.extend(t.get_text() for t in legend.get_texts())

        monkeypatch.setattr(plt, "show", _capture_show)
        before = set(plt.get_fignums())
        plot_iptm_vs_ptm(interactome_df, output_path=None)
        assert len(shown) == 1
        assert "ipTM 0.6" in legend_labels
        assert "ipTM 0.8" in legend_labels
        assert len(legend_labels) == len(set(legend_labels))
        assert set(plt.get_fignums()) == before

    def test_no_figure_leak_on_exception(self, tmp_path, interactome_df):
        before = set(plt.get_fignums())
        with pytest.raises(OSError):
            plot_iptm_vs_ptm(interactome_df, output_path=str(tmp_path / "missing_dir"))
        assert set(plt.get_fignums()) == before


# ── batch_plotting_colabfold ──────────────────────────────────────────────────

class TestBatchPlottingColabfold:
    def test_output_dir_leaves_input_untouched_skips_when_cached_and_overwrites_on_force(
        self, tmp_path, monkeypatch
    ):
        ppi_folder = tmp_path / "pVI__protease"
        shutil.copytree(COLABFOLD_DUMMY, ppi_folder)
        before_files = set(p.name for p in ppi_folder.iterdir())
        out_dir = tmp_path / "plots_out"

        batch_plotting_colabfold(str(ppi_folder), force=False, output_dir=str(out_dir))

        # Nothing written inside the input folder
        assert set(p.name for p in ppi_folder.iterdir()) == before_files
        target_dir = out_dir / ppi_folder.name
        assert target_dir.is_dir()
        pngs = sorted(target_dir.glob("*.png"))
        assert len(pngs) == 2

        # Replace PNGs with sentinel bytes to test cache reuse vs force=True without mtime
        for p in pngs:
            p.write_bytes(b"STALE_PNG")

        real_parse = plotting_mod.process_full_data_colabfold
        calls = []

        def _spy(*args, **kwargs):
            calls.append((args, kwargs))
            return real_parse(*args, **kwargs)

        monkeypatch.setattr(plotting_mod, "process_full_data_colabfold", _spy)
        monkeypatch.setattr(utils_mod, "process_full_data_colabfold", _spy)

        # Second run with force=False skips parsing and keeps cached files untouched
        batch_plotting_colabfold(str(ppi_folder), force=False, output_dir=str(out_dir))
        assert calls == []
        for p in pngs:
            assert p.read_bytes() == b"STALE_PNG"

        # Third run with force=True re-parses and overwrites both PNGs in output_dir
        batch_plotting_colabfold(str(ppi_folder), force=True, output_dir=str(out_dir))
        assert len(calls) == 1
        assert set(p.name for p in ppi_folder.iterdir()) == before_files
        for p in pngs:
            assert p.read_bytes().startswith(b"\x89PNG")

    def test_output_dir_none_writes_sibling_pngs(self, tmp_path):
        ppi_folder = tmp_path / "pVI__protease"
        shutil.copytree(COLABFOLD_DUMMY, ppi_folder)

        outputs = batch_plotting_colabfold(str(ppi_folder), force=False, output_dir=None)
        assert len(outputs) == 2
        assert all(Path(p).parent == ppi_folder and Path(p).exists() for p in outputs)

    def test_invalid_model_logs_warning_instead_of_printing(self, tmp_path, caplog, capsys):
        ppi_folder = tmp_path / "broken_ppi"
        ppi_folder.mkdir()
        # Model PDB without matching scores JSON triggers FileNotFoundError in parser
        (ppi_folder / "A__B_unrelaxed_rank_001_alphafold2_multimer_v3_model_1_seed_000.pdb").write_text("")
        caplog.set_level(logging.WARNING)
        outputs = batch_plotting_colabfold(str(ppi_folder), output_dir=str(tmp_path / "out"))
        assert outputs == []
        assert any(r.levelno >= logging.WARNING for r in caplog.records)
        assert capsys.readouterr().out == ""


# ── plot_confidence_landscape ─────────────────────────────────────────────────

class TestPlotConfidenceLandscape:
    def test_saves_file(self, tmp_path, interactome_df):
        out = tmp_path / "landscape.png"
        plot_confidence_landscape(interactome_df, output_path=str(out))
        assert out.exists()

    def test_missing_columns_logs_error(self, tmp_path, caplog):
        df = pd.DataFrame({"PPI": ["A__B"], "ipTM": [0.5]})
        out = tmp_path / "out.png"
        caplog.set_level(logging.ERROR)
        plot_confidence_landscape(df, output_path=str(out))
        assert not out.exists()
        assert any(r.levelno >= logging.ERROR for r in caplog.records)

    def test_no_msa_depth(self, tmp_path, interactome_df):
        df = interactome_df.drop(columns=["msa_depth"])
        out = tmp_path / "landscape.png"
        plot_confidence_landscape(df, output_path=str(out))
        assert out.exists()

    def test_no_plddt(self, tmp_path, interactome_df):
        df = interactome_df.drop(columns=["pLDDT_mean"])
        out = tmp_path / "landscape.png"
        plot_confidence_landscape(df, output_path=str(out))
        assert out.exists()

    def test_no_figure_leak_on_save_and_exception(self, tmp_path, interactome_df):
        before = set(plt.get_fignums())
        plot_confidence_landscape(interactome_df, output_path=str(tmp_path / "ok.png"))
        assert set(plt.get_fignums()) == before

        with pytest.raises(OSError):
            plot_confidence_landscape(
                interactome_df, output_path=str(tmp_path / "missing_dir" / "bad.png")
            )
        assert set(plt.get_fignums()) == before


# ── plot_interactive_landscape ────────────────────────────────────────────────

class TestPlotInteractiveLandscape:
    def test_saves_html(self, tmp_path, interactome_df):
        out = tmp_path / "landscape.html"
        plot_interactive_landscape(interactome_df, output_path=str(out))
        assert out.exists()

    def test_missing_columns_logs_error(self, tmp_path, caplog):
        df = pd.DataFrame({"PPI": ["A__B"], "ipTM": [0.5]})
        out = tmp_path / "out.html"
        caplog.set_level(logging.ERROR)
        plot_interactive_landscape(df, output_path=str(out))
        assert not out.exists()
        assert any(r.levelno >= logging.ERROR for r in caplog.records)

    def test_without_msa_depth(self, tmp_path, interactome_df):
        df = interactome_df.drop(columns=["msa_depth"])
        out = tmp_path / "no_msa.html"
        plot_interactive_landscape(df, output_path=str(out))
        assert out.exists()

    def test_without_plddt_mean(self, tmp_path, interactome_df):
        df = interactome_df.drop(columns=["pLDDT_mean"])
        out = tmp_path / "no_plddt.html"
        plot_interactive_landscape(df, output_path=str(out))
        assert out.exists()

    def test_without_orf_columns_and_ppi(self, tmp_path, interactome_df):
        df = interactome_df.drop(columns=["ORF_A", "ORF_B", "PPI", "msa_depth", "pLDDT_mean"])
        out = tmp_path / "minimal.html"
        plot_interactive_landscape(df, output_path=str(out))
        assert out.exists()

    def test_plddt_zero_not_dropped_to_nan(self, tmp_path, interactome_df):
        df = interactome_df.copy()
        df["pLDDT_mean"] = 0.0
        out = tmp_path / "plddt_zero.html"
        plot_interactive_landscape(df, output_path=str(out))
        assert out.exists()
        html = out.read_text()
        assert "P0__Q0" in html
        # With include_lowest=True, pLDDT_mean==0.0 is binned into "Very Low (<50)" rather than NaN
        # (Plotly JSON-escapes '<' as '\u003c' in embedded HTML)
        assert "Very Low (<50)" in html or r"Very Low (\u003c50)" in html
        assert "#FF7D45" in html


# ── plot_network ──────────────────────────────────────────────────────────────

class TestPlotNetwork:
    def _make_graph(self):
        import networkx as nx
        G = nx.Graph()
        G.add_edge("A", "B", weight=0.8)
        G.add_edge("A", "C", weight=0.5)
        G.add_edge("A", "D", weight=0.3)
        G.add_edge("B", "C", weight=0.4)
        return G

    def test_saves_file(self, tmp_path, network_df):
        G = self._make_graph()
        out = tmp_path / "network.png"
        plot_network(G, network_df, output_path=str(out))
        assert out.exists()

    def test_empty_df_no_crash(self, tmp_path, caplog):
        import networkx as nx
        G = nx.Graph()
        out = tmp_path / "net.png"
        caplog.set_level(logging.WARNING)
        plot_network(G, pd.DataFrame(), output_path=str(out))
        assert not out.exists()
        assert any(r.levelno >= logging.WARNING for r in caplog.records)

    def test_color_by_degree(self, tmp_path, network_df):
        G = self._make_graph()
        out = tmp_path / "network.png"
        plot_network(G, network_df, color_by="degree", size_by="weighted_degree", output_path=str(out))
        assert out.exists()

    def test_unweighted_edges_and_missing_hub_bottleneck_cols(self, tmp_path, network_df):
        import networkx as nx
        G = nx.Graph()
        G.add_edges_from([("A", "B"), ("A", "C"), ("A", "D"), ("B", "C")])
        df = network_df.drop(columns=["is_hub", "is_bottleneck"])
        out = tmp_path / "network_minimal.png"
        plot_network(G, df, output_path=str(out))
        assert out.exists()

    def test_no_figure_leak_on_save_and_exception(self, tmp_path, network_df):
        G = self._make_graph()
        before = set(plt.get_fignums())
        plot_network(G, network_df, output_path=str(tmp_path / "net_ok.png"))
        assert set(plt.get_fignums()) == before

        with pytest.raises(OSError):
            plot_network(G, network_df, output_path=str(tmp_path / "missing_dir" / "net.png"))
        assert set(plt.get_fignums()) == before
