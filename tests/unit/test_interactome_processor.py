import functools
import os
import pickle
from types import SimpleNamespace
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from unittest.mock import patch, MagicMock
from virus_interactome.interactome_processor import InteractomeMode, InteractomeProcessor


class _AttrProxy:
    """Lightweight read-only attribute proxy that overrides selected attributes
    without requiring underlying properties to have setters."""
    def __init__(self, inner, **overrides):
        self._inner = inner
        self._overrides = overrides

    def __getattr__(self, name):
        if name in self._overrides:
            return self._overrides[name]
        return getattr(self._inner, name)


# ---------------------------------------------------------------------------
# Initialization tests
# ---------------------------------------------------------------------------

class TestProcessorInit:
    def test_valid_af3(self):
        proc = InteractomeProcessor(["/fake/model.cif"], engine="af3")
        assert proc.engine == "af3"
        assert len(proc.model_paths) == 1

    def test_valid_boltz(self):
        proc = InteractomeProcessor(["/fake/model.cif"], engine="boltz")
        assert proc.engine == "boltz"

    def test_valid_colabfold(self):
        proc = InteractomeProcessor(["/fake/model.cif"], engine="colabfold")
        assert proc.engine == "colabfold"

    def test_case_insensitive(self):
        proc = InteractomeProcessor([], engine="AF3")
        assert proc.engine == "af3"

    def test_invalid_engine_raises(self):
        with pytest.raises(ValueError, match="Engine should be one of"):
            InteractomeProcessor([], engine="rosettafold")

    def test_engine_enum_input(self):
        from virus_interactome.model import Engine
        proc = InteractomeProcessor([], engine=Engine.AF3)
        assert proc.engine == "af3"

    def test_empty_model_list(self):
        proc = InteractomeProcessor([], engine="af3")
        assert proc.model_paths == []
        assert proc.df_het is None
        assert proc.df_hom is None
        assert proc.cluster_data is None


# ---------------------------------------------------------------------------
# cluster_pae — static method
# ---------------------------------------------------------------------------

class TestClusterPAE:
    def test_basic_cluster(self):
        """Dense low-PAE block should produce at least one cluster."""
        pae = np.full((50, 50), 30.0)
        # Insert a 20x20 low-PAE block
        pae[5:25, 10:30] = 3.0
        coords, labels = InteractomeProcessor.cluster_pae(pae, threshold=15.0, eps=3.0, min_samples=5)
        assert coords.shape[0] > 0
        assert coords.shape[1] == 2
        # At least one real cluster (label >= 0)
        assert np.any(labels >= 0)

    def test_no_contacts(self):
        """All-high PAE matrix → no contacts, empty arrays."""
        pae = np.full((30, 30), 50.0)
        coords, labels = InteractomeProcessor.cluster_pae(pae, threshold=15.0)
        assert coords.shape == (0, 2)
        assert labels.shape == (0,)

    def test_all_below_threshold(self):
        """All-low PAE → everything is a contact, should cluster."""
        pae = np.full((20, 20), 2.0)
        coords, labels = InteractomeProcessor.cluster_pae(pae, threshold=15.0, eps=5.0, min_samples=3)
        assert coords.shape[0] == 20 * 20
        assert np.any(labels >= 0)

    def test_custom_threshold(self):
        pae = np.full((20, 20), 10.0)
        # With threshold=5, nothing passes
        coords_strict, labels_strict = InteractomeProcessor.cluster_pae(pae, threshold=5.0)
        assert coords_strict.shape[0] == 0
        # With threshold=15, everything passes
        coords_lax, labels_lax = InteractomeProcessor.cluster_pae(pae, threshold=15.0, eps=3.0, min_samples=3)
        assert coords_lax.shape[0] == 20 * 20

    def test_sparse_contacts_noise(self):
        """Scattered low-PAE points with strict DBSCAN → all noise (label -1)."""
        pae = np.full((100, 100), 30.0)
        # Place 5 isolated low-PAE points far apart
        for i in range(0, 100, 25):
            pae[i, i] = 3.0
        coords, labels = InteractomeProcessor.cluster_pae(pae, threshold=15.0, eps=2.0, min_samples=5)
        # Points exist but all should be noise
        assert coords.shape[0] > 0
        assert np.all(labels == -1)


# ---------------------------------------------------------------------------
# cluster_info — static method
# ---------------------------------------------------------------------------

class TestClusterInfo:
    def test_basic_structure(self):
        """Check output DataFrame has all expected columns."""
        coords = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [10, 10], [10, 11], [11, 10], [11, 11]])
        labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        result = InteractomeProcessor.cluster_info(coords, labels)
        expected_cols = {
            "cluster_id", "num_points", "x_len", "y_len",
            "x_min", "x_max", "y_min", "y_max",
            "center_x", "center_y", "cluster_ratio",
        }
        assert expected_cols == set(result.columns)
        assert len(result) == 2

    def test_noise_ignored(self):
        """Points labeled -1 (noise) should not appear in output."""
        coords = np.array([[0, 0], [0, 1], [50, 50]])
        labels = np.array([0, 0, -1])
        result = InteractomeProcessor.cluster_info(coords, labels)
        assert len(result) == 1
        assert result.iloc[0]["cluster_id"] == 0
        assert result.iloc[0]["num_points"] == 2

    def test_empty_input(self):
        """Empty coords + labels → empty DataFrame with correct columns."""
        coords = np.empty((0, 2), dtype=int)
        labels = np.array([], dtype=int)
        result = InteractomeProcessor.cluster_info(coords, labels)
        assert len(result) == 0
        assert "cluster_id" in result.columns

    def test_bounding_box_values(self):
        """Verify bounding box geometry for a known cluster."""
        coords = np.array([[2, 5], [2, 10], [8, 5], [8, 10]])
        labels = np.array([0, 0, 0, 0])
        result = InteractomeProcessor.cluster_info(coords, labels)
        row = result.iloc[0]
        # Rows → Y, Cols → X
        assert row["y_min"] == 2
        assert row["y_max"] == 8
        assert row["x_min"] == 5
        assert row["x_max"] == 10
        assert row["y_len"] == 6
        assert row["x_len"] == 5

    def test_aspect_ratio_square(self):
        """Square cluster should have aspect_ratio = 1.0."""
        coords = np.array([[0, 0], [0, 10], [10, 0], [10, 10]])
        labels = np.array([0, 0, 0, 0])
        result = InteractomeProcessor.cluster_info(coords, labels)
        assert result.iloc[0]["cluster_ratio"] == pytest.approx(1.0)

    def test_aspect_ratio_elongated(self):
        """Elongated cluster should have high aspect_ratio."""
        coords = np.array([[0, 0], [0, 1], [100, 0], [100, 1]])
        labels = np.array([0, 0, 0, 0])
        result = InteractomeProcessor.cluster_info(coords, labels)
        assert result.iloc[0]["cluster_ratio"] == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# Integration: cluster_pae → cluster_info pipeline
# ---------------------------------------------------------------------------

class TestClusterPipeline:
    def test_pae_to_info_pipeline(self):
        """Full pipeline: synthetic PAE → cluster_pae → cluster_info."""
        pae = np.full((60, 40), 30.0)
        # Block 1: rows 0-19, cols 0-9 (compact)
        pae[0:20, 0:10] = 2.0
        # Block 2: rows 30-55, cols 5-8 (elongated)
        pae[30:56, 5:9] = 2.0

        coords, labels = InteractomeProcessor.cluster_pae(pae, threshold=15.0, eps=3.0, min_samples=5)
        info = InteractomeProcessor.cluster_info(coords, labels)

        # Should find 2 clusters
        assert len(info) == 2
        # Both should have reasonable num_points
        assert all(info["num_points"] > 10)
        # The elongated block should have higher aspect_ratio
        ratios = info.sort_values("cluster_ratio", ascending=False)
        assert ratios.iloc[0]["cluster_ratio"] > ratios.iloc[1]["cluster_ratio"]


# ---------------------------------------------------------------------------
# _process_ppi — full static method test with real AF3 dummy data
# ---------------------------------------------------------------------------

import shutil

@pytest.fixture
def af3_model_in_ppi_dir(tmp_path, data_dir):
    """Copies AF3 dummy CIF + JSON files into a PPI-named directory for _process_ppi."""
    ppi_dir = tmp_path / "ProtA__ProtB"
    ppi_dir.mkdir()
    src = data_dir / "af3_dummy_example"
    # Copy explicitly — iterdir() order can be unreliable
    for name in [
        "fold_adv5_pvi_protease_model_0.cif",
        "fold_adv5_pvi_protease_full_data_0.json",
        "fold_adv5_pvi_protease_summary_confidences_0.json",
    ]:
        shutil.copy2(src / name, ppi_dir / name)
    cif = ppi_dir / "fold_adv5_pvi_protease_model_0.cif"
    assert cif.exists(), f"CIF not found: {cif}"
    assert (ppi_dir / "fold_adv5_pvi_protease_full_data_0.json").exists()
    return cif


@pytest.fixture
def af3_proc(af3_model_in_ppi_dir):
    return InteractomeProcessor([str(af3_model_in_ppi_dir)], engine="af3")


@pytest.mark.slow
class TestProcessPpi:
    def test_returns_tuple(self, af3_model_in_ppi_dir, af3_proc):
        result = af3_proc._process_ppi(str(af3_model_in_ppi_dir))
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_summary_dict_keys(self, af3_model_in_ppi_dir, af3_proc):
        summary, _ = af3_proc._process_ppi(str(af3_model_in_ppi_dir))
        required = {"PPI", "ORF_A", "ORF_B", "Folder", "Model_num", "ipTM", "pTM"}
        assert required.issubset(set(summary.keys()))

    def test_ppi_parsed_from_dir_name(self, af3_model_in_ppi_dir, af3_proc):
        summary, _ = af3_proc._process_ppi(str(af3_model_in_ppi_dir))
        assert summary["PPI"] == "ProtA__ProtB"
        assert summary["ORF_A"] == "ProtA"
        assert summary["ORF_B"] == "ProtB"

    def test_extracts_idx_zero(self, af3_model_in_ppi_dir, af3_proc):
        summary, _ = af3_proc._process_ppi(str(af3_model_in_ppi_dir))
        assert summary["Model_num"] == 0

    def test_cluster_data_non_empty_for_heteromer(self, af3_model_in_ppi_dir, af3_proc):
        _, clusters = af3_proc._process_ppi(str(af3_model_in_ppi_dir))
        assert not clusters.empty
        assert "cluster_id" in clusters.columns
        assert "PPI" in clusters.columns
        assert "cluster_ratio" in clusters.columns

    def test_plots_created(self, af3_model_in_ppi_dir, af3_proc):
        af3_proc._process_ppi(str(af3_model_in_ppi_dir))
        parent = af3_model_in_ppi_dir.parent
        stem = af3_model_in_ppi_dir.stem
        assert (parent / f"{stem}_plddt.png").exists()
        assert (parent / f"{stem}_pae.png").exists()
        assert (parent / f"{stem}_cluster.png").exists()

    def test_invalid_engine_raises(self, af3_model_in_ppi_dir):
        with pytest.raises(ValueError, match="Engine should be one of"):
            InteractomeProcessor([str(af3_model_in_ppi_dir)], engine="InvalidEngine")

    def test_prefix_stripping(self, af3_model_in_ppi_dir, af3_proc):
        summary, _ = af3_proc._process_ppi(str(af3_model_in_ppi_dir), prefix="Prot")
        assert summary["PPI"] == "A__ProtB"
        assert summary["ORF_A"] == "A"
        assert summary["ORF_B"] == "ProtB"

    def test_plot_dir_writes_to_subdir_leaving_input_untouched(self, af3_model_in_ppi_dir, af3_proc, tmp_path):
        """_process_ppi with plot_dir and save_plots=True writes PNGs under plot_dir/<parent.name>
        and leaves the input directory untouched."""
        parent = af3_model_in_ppi_dir.parent
        initial_files = {p.name for p in parent.iterdir()}
        out_plots = tmp_path / "out_plots"

        af3_proc._process_ppi(str(af3_model_in_ppi_dir), plot_dir=out_plots, save_plots=True)

        assert {p.name for p in parent.iterdir()} == initial_files
        subdir = out_plots / parent.name
        stem = af3_model_in_ppi_dir.stem
        assert (subdir / f"{stem}_plddt.png").exists()
        assert (subdir / f"{stem}_pae.png").exists()
        assert (subdir / f"{stem}_cluster.png").exists()

    def test_save_plots_false_writes_no_pngs(self, af3_model_in_ppi_dir, af3_proc, tmp_path):
        """_process_ppi with save_plots=False writes zero PNGs anywhere."""
        parent = af3_model_in_ppi_dir.parent
        out_plots = tmp_path / "unused_plots"

        af3_proc._process_ppi(str(af3_model_in_ppi_dir), plot_dir=out_plots, save_plots=False)

        assert list(parent.glob("*.png")) == []
        assert not out_plots.exists() or list(out_plots.rglob("*.png")) == []

    def test_none_iptm_and_chain_pair_handled_safely(self, af3_model_in_ppi_dir, af3_proc, tmp_path):
        """m.iptm_chain_pair is None and m.iptm/m.ptm are None must not raise TypeError,
        and PAE plot title must format None as 'N/A' rather than 'None'."""
        from virus_interactome.model import Model as RealModel
        from virus_interactome.plotting import plot_paes as real_plot_paes

        def _wrapped_model(*args, **kwargs):
            real = RealModel(*args, **kwargs)
            metrics_proxy = _AttrProxy(
                real.metrics,
                iptm_chain_pair=None,
                iptm=None,
                ptm=None,
            )
            return _AttrProxy(real, metrics=metrics_proxy)

        plot_dir = tmp_path / "plots"
        with patch("virus_interactome.interactome_processor.Model", side_effect=_wrapped_model), \
             patch("virus_interactome.interactome_processor.plot_paes", wraps=real_plot_paes) as mock_plot_paes:
            summary, clusters = af3_proc._process_ppi(
                str(af3_model_in_ppi_dir), plot_dir=plot_dir, save_plots=True
            )

        assert np.isnan(summary["pTM_chain_A"])
        assert np.isnan(summary["pTM_chain_B"])
        assert summary["ipTM"] is None
        assert summary["pTM"] is None
        assert isinstance(clusters, pd.DataFrame)
        stem = af3_model_in_ppi_dir.stem
        assert (plot_dir / af3_model_in_ppi_dir.parent.name / f"{stem}_pae.png").exists()
        mock_plot_paes.assert_called_once()
        title_arg = mock_plot_paes.call_args.kwargs.get(
            "title", mock_plot_paes.call_args.args[3]
        )
        assert "N/A" in title_arg
        assert "None" not in title_arg

    def test_colabfold_model_num_uses_rank_not_filename_regex(self, af3_model_in_ppi_dir, tmp_path):
        """ColabFold filename with rank_002, model_5, seed_000 must report Model_num == 2 via model.model_num."""
        from virus_interactome.model import Engine, Model as RealModel

        cf_dir = tmp_path / "ProtA__ProtB_cf"
        cf_dir.mkdir()
        cf_cif = cf_dir / "ProtA__ProtB_unrelaxed_rank_002_alphafold2_multimer_v3_model_5_seed_000.cif"
        shutil.copy(af3_model_in_ppi_dir, cf_cif)

        real_af3 = RealModel(af3_model_in_ppi_dir, engine=Engine.AF3)
        proxy = _AttrProxy(real_af3, model_num=2)

        proc = InteractomeProcessor([str(cf_cif)], engine="colabfold")
        with patch("virus_interactome.interactome_processor.Model", return_value=proxy):
            summary, _ = proc._process_ppi(str(cf_cif), save_plots=False)

        assert summary["Model_num"] == 2

    def test_model_num_none_stored_cleanly(self, af3_model_in_ppi_dir, tmp_path):
        """When model.model_num is None (and filename has no model_<n>), Model_num is stored as None without crashing."""
        from virus_interactome.model import Engine, Model as RealModel

        unnumbered_dir = tmp_path / "ProtA__ProtB_unnumbered"
        unnumbered_dir.mkdir()
        unnumbered_cif = unnumbered_dir / "prediction_unnumbered.cif"
        shutil.copy(af3_model_in_ppi_dir, unnumbered_cif)

        real_af3 = RealModel(af3_model_in_ppi_dir, engine=Engine.AF3)
        proxy = _AttrProxy(real_af3, model_num=None)

        proc = InteractomeProcessor([str(unnumbered_cif)], engine="af3")
        with patch("virus_interactome.interactome_processor.Model", return_value=proxy):
            summary, clusters = proc._process_ppi(str(unnumbered_cif), save_plots=False)

        assert summary["Model_num"] is None
        assert isinstance(clusters, pd.DataFrame)

    def test_token_chain_ids_as_plain_list(self, af3_model_in_ppi_dir, af3_proc):
        """_process_ppi must work cleanly when md.token_chain_ids is a plain Python list (not np.ndarray)."""
        from virus_interactome.model import Model as RealModel

        def _wrapped_model(*args, **kwargs):
            real = RealModel(*args, **kwargs)
            md_proxy = _AttrProxy(
                real.model_data,
                token_chain_ids=list(real.model_data.token_chain_ids),
            )
            return _AttrProxy(real, model_data=md_proxy)

        with patch("virus_interactome.interactome_processor.Model", side_effect=_wrapped_model):
            summary, clusters = af3_proc._process_ppi(str(af3_model_in_ppi_dir), save_plots=False)

        assert summary["PPI"] == "ProtA__ProtB"
        assert summary["Model_num"] == 0
        assert not clusters.empty

    @pytest.mark.parametrize("mode", [InteractomeMode.MONOMER, "single", InteractomeMode.HOMOMERS, "homomers"])
    def test_monomer_and_homomers_early_return(self, af3_model_in_ppi_dir, mode, tmp_path):
        """InteractomeMode.MONOMER ('single') and HOMOMERS return early summary dict + empty cluster DataFrame."""
        proc = InteractomeProcessor([str(af3_model_in_ppi_dir)], engine="af3", mode=mode)
        plot_dir = tmp_path / "plots"
        summary, clusters = proc._process_ppi(
            str(af3_model_in_ppi_dir), plot_dir=plot_dir, save_plots=False
        )
        assert isinstance(summary, dict)
        expected_keys = {
            "PPI", "ORF", "Num_copies", "Model_num",
            "mean_plddt", "mean_pae", "ipTM", "pTM", "Path",
        }
        assert expected_keys.issubset(summary.keys())
        assert summary["PPI"] == "ProtA__ProtB"
        assert summary["ORF"] == "ProtA"
        assert summary["Num_copies"] == "ProtB"
        assert summary["Model_num"] == 0
        assert np.isfinite(summary["mean_plddt"])
        assert np.isfinite(summary["mean_pae"])
        assert isinstance(clusters, pd.DataFrame)
        assert clusters.empty
        assert not plot_dir.exists() or list(plot_dir.rglob("*.png")) == []


# ---------------------------------------------------------------------------
# _process_ppi — Boltz engine (L1726)
# ---------------------------------------------------------------------------

@pytest.fixture
def boltz_model_in_ppi_dir(tmp_path, data_dir):
    """Copies Boltz2 dummy files into a PPI-named directory for _process_ppi."""
    ppi_dir = tmp_path / "pvi__protease"
    ppi_dir.mkdir()
    src = data_dir / "boltz_dummy_example"
    for name in [
        "pvi__protease_model_0.cif",
        "confidence_pvi__protease_model_0.json",
        "pae_pvi__protease_model_0.npz",
        "plddt_pvi__protease_model_0.npz",
        "pde_pvi__protease_model_0.npz",
    ]:
        shutil.copy2(src / name, ppi_dir / name)
    return ppi_dir / "pvi__protease_model_0.cif"


@pytest.fixture
def boltz_proc(boltz_model_in_ppi_dir):
    return InteractomeProcessor([str(boltz_model_in_ppi_dir)], engine="boltz")


@pytest.mark.slow
class TestProcessPpiBoltz:
    def test_boltz_returns_tuple(self, boltz_model_in_ppi_dir, boltz_proc):
        result = boltz_proc._process_ppi(str(boltz_model_in_ppi_dir))
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_boltz_summary_keys(self, boltz_model_in_ppi_dir, boltz_proc):
        summary, _ = boltz_proc._process_ppi(str(boltz_model_in_ppi_dir))
        assert {"PPI", "ORF_A", "ORF_B", "Model_num", "ipTM", "pTM"}.issubset(summary.keys())

    def test_boltz_ppi_parsed_from_dir_name(self, boltz_model_in_ppi_dir, boltz_proc):
        summary, _ = boltz_proc._process_ppi(str(boltz_model_in_ppi_dir))
        assert summary["PPI"] == "pvi__protease"
        assert summary["ORF_A"] == "pvi"
        assert summary["ORF_B"] == "protease"


# ---------------------------------------------------------------------------
# process_models — orchestration (L1836-1932)
# ---------------------------------------------------------------------------

class _SyncPool:
    """Drop-in replacement for ProcessPoolExecutor that runs synchronously."""
    def __init__(self, **kw):
        pass
    def __enter__(self):
        return self
    def __exit__(self, *a):
        pass
    def map(self, fn, iterable):
        return list(map(fn, iterable))


@pytest.mark.slow
class TestProcessModels:
    def test_creates_output_csvs(self, af3_model_in_ppi_dir, tmp_path):
        """L1836-1932: process_models produces interactome_data.csv and clusters_data.csv."""
        from unittest.mock import patch
        proc = InteractomeProcessor([str(af3_model_in_ppi_dir)], engine="af3")
        out_dir = tmp_path / "output"
        with patch("concurrent.futures.ProcessPoolExecutor", _SyncPool):
            proc.process_models(str(out_dir))
        assert (out_dir / "interactome_data.csv").exists()
        df = pd.read_csv(out_dir / "interactome_data.csv")
        assert len(df) == 1
        assert "PPI" in df.columns

    def test_resume_skips_already_processed(self, af3_model_in_ppi_dir, tmp_path):
        """Second call skips models already in existing CSV."""
        from unittest.mock import patch
        proc = InteractomeProcessor([str(af3_model_in_ppi_dir)], engine="af3")
        out_dir = tmp_path / "output"
        with patch("concurrent.futures.ProcessPoolExecutor", _SyncPool):
            proc.process_models(str(out_dir))
        # Second call: all models already processed → early return, no re-processing
        call_count = {"n": 0}
        original_ppi = InteractomeProcessor._process_ppi
        def counting_ppi(self_inst, *args, **kwargs):
            call_count["n"] += 1
            return original_ppi(self_inst, *args, **kwargs)
        with patch("concurrent.futures.ProcessPoolExecutor", _SyncPool):
            with patch.object(InteractomeProcessor, "_process_ppi", counting_ppi):
                proc.process_models(str(out_dir))
        assert call_count["n"] == 0

    def test_read_only_input_dir_writes_plots_to_output(self, af3_model_in_ppi_dir, tmp_path):
        """process_models must never write into input dir; PNGs go under output_path/plots/<dir_name>/."""
        in_dir = af3_model_in_ppi_dir.parent
        initial_files = {p.name for p in in_dir.iterdir()}
        out_dir = tmp_path / "output_ro"
        proc = InteractomeProcessor([str(af3_model_in_ppi_dir)], engine="af3")

        os.chmod(in_dir, 0o555)
        try:
            if os.access(in_dir, os.W_OK):
                pytest.skip("Directory remains writable after chmod 0o555 (e.g. running as root)")
            with patch("concurrent.futures.ProcessPoolExecutor", _SyncPool):
                proc.process_models(str(out_dir))

            assert {p.name for p in in_dir.iterdir()} == initial_files
            plot_subdir = out_dir / "plots" / in_dir.name
            stem = af3_model_in_ppi_dir.stem
            assert (plot_subdir / f"{stem}_plddt.png").exists()
            assert (plot_subdir / f"{stem}_pae.png").exists()
            assert (plot_subdir / f"{stem}_cluster.png").exists()
            assert (out_dir / "interactome_data.csv").exists()
            assert (out_dir / "clusters_data.csv").exists()
        finally:
            os.chmod(in_dir, 0o755)

    def test_save_plots_false_creates_zero_pngs(self, af3_model_in_ppi_dir, tmp_path):
        """save_plots=False must produce zero PNGs in both input and output directories."""
        in_dir = af3_model_in_ppi_dir.parent
        out_dir = tmp_path / "output_no_plots"
        proc = InteractomeProcessor([str(af3_model_in_ppi_dir)], engine="af3")
        with patch("concurrent.futures.ProcessPoolExecutor", _SyncPool):
            proc.process_models(str(out_dir), save_plots=False)

        assert list(out_dir.rglob("*.png")) == []
        assert list(in_dir.glob("*.png")) == []
        assert (out_dir / "interactome_data.csv").exists()

    def test_csv_rounded_to_4_decimals(self, tmp_path):
        """interactome_data.csv and clusters_data.csv must preserve 4 decimal places (not truncate to 2)."""
        fake_cif = tmp_path / "ProtA__ProtB" / "model_0.cif"
        fake_cif.parent.mkdir(parents=True)
        fake_cif.write_text("")
        out_dir = tmp_path / "output_round4"

        fake_summary = {
            "PPI": "ProtA__ProtB",
            "ORF_A": "ProtA",
            "ORF_B": "ProtB",
            "Folder": str(fake_cif.parent),
            "Path": str(fake_cif),
            "Model_num": 0,
            "ipTM": 0.22344,
            "pTM": 0.56789,
            "Best_iLIS": 0.12341,
        }
        fake_clusters = pd.DataFrame([{
            "PPI": "ProtA__ProtB",
            "model_num": 0,
            "path": str(fake_cif),
            "cluster_id": 0,
            "cluster_ratio": 1.23456,
        }])

        proc = InteractomeProcessor([str(fake_cif)], engine="af3")
        with patch.object(InteractomeProcessor, "_process_ppi", return_value=(fake_summary, fake_clusters)), \
             patch("concurrent.futures.ProcessPoolExecutor", _SyncPool):
            proc.process_models(str(out_dir))

        df = pd.read_csv(out_dir / "interactome_data.csv")
        cdf = pd.read_csv(out_dir / "clusters_data.csv")
        assert df.iloc[0]["ipTM"] == pytest.approx(0.2234)
        assert df.iloc[0]["pTM"] == pytest.approx(0.5679)
        assert df.iloc[0]["Best_iLIS"] == pytest.approx(0.1234)
        assert cdf.iloc[0]["cluster_ratio"] == pytest.approx(1.2346)


# ---------------------------------------------------------------------------
# _extract_monomer_plddt — static method
# ---------------------------------------------------------------------------

class TestExtractMonomerpLDDT:
    """Tests for InteractomeProcessor._extract_monomer_plddt."""

    def _mock_model(self, plddts: np.ndarray):
        """Expose only public .metrics.ca_plddts (never private ._metrics)."""
        return SimpleNamespace(metrics=SimpleNamespace(ca_plddts=plddts))

    def test_returns_correct_keys(self, tmp_path):
        cif = tmp_path / "mono_model_0.cif"
        cif.write_text("")
        with patch("virus_interactome.interactome_processor.Model", return_value=self._mock_model(np.full(10, 80.0))):
            result = InteractomeProcessor._extract_monomer_plddt(cif, "af3")
        assert set(result.keys()) == {"plddt_mean", "plddt_median", "n_residues"}

    def test_correct_plddt_values(self, tmp_path):
        cif = tmp_path / "mono_model_0.cif"
        cif.write_text("")
        plddts = np.array([70.0, 80.0, 90.0, 85.0, 75.0])
        with patch("virus_interactome.interactome_processor.Model", return_value=self._mock_model(plddts)):
            result = InteractomeProcessor._extract_monomer_plddt(cif, "af3")
        assert result["plddt_mean"] == pytest.approx(np.mean(plddts))
        assert result["plddt_median"] == pytest.approx(np.median(plddts))
        assert result["n_residues"] == 5

    def test_boltz_engine(self, tmp_path):
        cif = tmp_path / "mono_model_0.cif"
        cif.write_text("")
        with patch("virus_interactome.interactome_processor.Model", return_value=self._mock_model(np.full(20, 75.0))):
            result = InteractomeProcessor._extract_monomer_plddt(cif, "boltz")
        assert result["n_residues"] == 20

    @pytest.mark.parametrize("engine_arg", ["boltz2", "BOLTZ2", "Boltz2"])
    def test_boltz2_alias(self, tmp_path, engine_arg):
        from virus_interactome.model import Engine
        cif = tmp_path / "mono_model_0.cif"
        cif.write_text("")
        with patch("virus_interactome.interactome_processor.Model", return_value=self._mock_model(np.full(15, 85.0))) as mock_cls:
            result = InteractomeProcessor._extract_monomer_plddt(cif, engine_arg)
        assert result["n_residues"] == 15
        assert result["plddt_mean"] == pytest.approx(85.0)
        mock_cls.assert_called_once()
        args, kwargs = mock_cls.call_args
        passed_engine = kwargs.get("engine") if "engine" in kwargs else (args[1] if len(args) >= 2 else None)
        assert passed_engine is Engine.BOLTZ

    def test_engine_enum_input_passed_directly(self, tmp_path):
        from virus_interactome.model import Engine
        cif = tmp_path / "mono_model_0.cif"
        cif.write_text("")
        with patch("virus_interactome.interactome_processor.Model", return_value=self._mock_model(np.full(12, 77.5))) as mock_cls:
            result = InteractomeProcessor._extract_monomer_plddt(cif, Engine.BOLTZ)
        assert result["n_residues"] == 12
        assert result["plddt_mean"] == pytest.approx(77.5)
        mock_cls.assert_called_once()
        args, kwargs = mock_cls.call_args
        passed_engine = kwargs.get("engine") if "engine" in kwargs else (args[1] if len(args) >= 2 else None)
        assert passed_engine is Engine.BOLTZ

    def test_colabfold_engine(self, tmp_path):
        cif = tmp_path / "mono_model_0.cif"
        cif.write_text("")
        with patch("virus_interactome.interactome_processor.Model", return_value=self._mock_model(np.full(8, 90.0))):
            result = InteractomeProcessor._extract_monomer_plddt(cif, "colabfold")
        assert result["plddt_mean"] == pytest.approx(90.0)

    def test_parse_failure_returns_nan(self, tmp_path):
        cif = tmp_path / "mono_model_0.cif"
        cif.write_text("")
        with patch("virus_interactome.interactome_processor.Model", side_effect=RuntimeError("parse error")):
            result = InteractomeProcessor._extract_monomer_plddt(cif, "af3")
        assert np.isnan(result["plddt_mean"])
        assert np.isnan(result["plddt_median"])
        assert np.isnan(result["n_residues"])

    def test_corrupt_and_missing_cif_return_nan_without_mock(self, tmp_path):
        """Real corrupt or non-existent CIF files must be caught and return NaNs (only invalid engine raises)."""
        missing_cif = tmp_path / "does_not_exist_model_0.cif"
        res_missing = InteractomeProcessor._extract_monomer_plddt(missing_cif, "af3")
        assert np.isnan(res_missing["plddt_mean"])
        assert np.isnan(res_missing["plddt_median"])
        assert np.isnan(res_missing["n_residues"])

        corrupt_cif = tmp_path / "corrupt_model_0.cif"
        corrupt_cif.write_text("NOT A VALID MMCIF FILE\x00\xff")
        res_corrupt = InteractomeProcessor._extract_monomer_plddt(corrupt_cif, "af3")
        assert np.isnan(res_corrupt["plddt_mean"])
        assert np.isnan(res_corrupt["plddt_median"])
        assert np.isnan(res_corrupt["n_residues"])

    def test_unsupported_engine_raises(self, tmp_path):
        cif = tmp_path / "mono_model_0.cif"
        cif.write_text("")
        with pytest.raises(ValueError):
            InteractomeProcessor._extract_monomer_plddt(cif, "rosettafold")


# ---------------------------------------------------------------------------
# process_monomers — instance method
# ---------------------------------------------------------------------------

class TestProcessMonomers:
    """Tests for InteractomeProcessor.process_monomers."""

    def _make_cif_dir(self, tmp_path: Path, proteins: list) -> tuple:
        """Create monomer folder structure and return (model_paths, cif_root)."""
        cif_paths = []
        for pid in proteins:
            d = tmp_path / pid
            d.mkdir(parents=True)
            cif = d / f"{pid}_model_0.cif"
            cif.write_text("")
            cif_paths.append(cif)
        return cif_paths, tmp_path

    def _fake_result(self, n: int = 10, val: float = 80.0) -> dict:
        return {"plddt_mean": val, "plddt_median": val, "n_residues": n}

    def _mock_extract(self, n: int = 10, val: float = 80.0):
        result = self._fake_result(n, val)
        return staticmethod(lambda *a, **k: result)

    def test_creates_monomer_csv(self, tmp_path):
        cif_paths, _ = self._make_cif_dir(tmp_path / "models", ["protA", "protB"])
        proc = InteractomeProcessor([str(p) for p in cif_paths], engine="af3")
        out_dir = tmp_path / "out"
        with patch.object(InteractomeProcessor, "_extract_monomer_plddt", self._mock_extract()), \
             patch("concurrent.futures.ProcessPoolExecutor", _SyncPool):
            df = proc.process_monomers(str(out_dir))
        assert (out_dir / "monomer_data.csv").exists()
        assert len(df) == 2

    def test_output_columns(self, tmp_path):
        cif_paths, _ = self._make_cif_dir(tmp_path / "models", ["protA"])
        proc = InteractomeProcessor([str(p) for p in cif_paths], engine="af3")
        out_dir = tmp_path / "out"
        with patch.object(InteractomeProcessor, "_extract_monomer_plddt", self._mock_extract(12, 85.0)), \
             patch("concurrent.futures.ProcessPoolExecutor", _SyncPool):
            df = proc.process_monomers(str(out_dir))
        assert set(df.columns) >= {"protein_id", "cif_path", "n_residues", "plddt_mean", "plddt_median"}

    def test_protein_id_from_folder_name(self, tmp_path):
        cif_paths, _ = self._make_cif_dir(tmp_path / "models", ["hexon"])
        proc = InteractomeProcessor([str(p) for p in cif_paths], engine="af3")
        out_dir = tmp_path / "out"
        with patch.object(InteractomeProcessor, "_extract_monomer_plddt", self._mock_extract()), \
             patch("concurrent.futures.ProcessPoolExecutor", _SyncPool):
            df = proc.process_monomers(str(out_dir))
        assert df.iloc[0]["protein_id"] == "hexon"

    def test_resume_skips_existing(self, tmp_path):
        cif_paths, _ = self._make_cif_dir(tmp_path / "models", ["protA", "protB"])
        proc = InteractomeProcessor([str(p) for p in cif_paths], engine="af3")
        out_dir = tmp_path / "out"
        with patch.object(InteractomeProcessor, "_extract_monomer_plddt", self._mock_extract()), \
             patch("concurrent.futures.ProcessPoolExecutor", _SyncPool):
            proc.process_monomers(str(out_dir))
        call_count = {"n": 0}
        def counting(*args, **kwargs):
            call_count["n"] += 1
            return self._fake_result()
        with patch.object(InteractomeProcessor, "_extract_monomer_plddt", staticmethod(counting)), \
             patch("concurrent.futures.ProcessPoolExecutor", _SyncPool):
            proc.process_monomers(str(out_dir))
        assert call_count["n"] == 0

    def test_empty_model_list_returns_empty_df(self, tmp_path):
        proc = InteractomeProcessor([], engine="af3")
        out_dir = tmp_path / "out"
        with patch("concurrent.futures.ProcessPoolExecutor", _SyncPool):
            df = proc.process_monomers(str(out_dir))
        assert df.empty

    def test_monomer_csv_rounded_to_4_decimals(self, tmp_path):
        cif_paths, _ = self._make_cif_dir(tmp_path / "models", ["ProtA__ProtB"])
        proc = InteractomeProcessor([str(p) for p in cif_paths], engine="af3")
        out_dir = tmp_path / "out"
        precise = {"plddt_mean": 81.23456, "plddt_median": 79.87654, "n_residues": 42}
        with patch.object(InteractomeProcessor, "_extract_monomer_plddt", staticmethod(lambda *a, **k: precise)), \
             patch("concurrent.futures.ProcessPoolExecutor", _SyncPool):
            proc.process_monomers(str(out_dir), prefix="Prot")
        csv_df = pd.read_csv(out_dir / "monomer_data.csv")
        assert csv_df.iloc[0]["protein_id"] == "A__ProtB"
        assert csv_df.iloc[0]["plddt_mean"] == pytest.approx(81.2346)
        assert csv_df.iloc[0]["plddt_median"] == pytest.approx(79.8765)

    @pytest.mark.slow
    def test_real_process_pool_executor_end_to_end(self, tmp_path, data_dir):
        """Real ProcessPoolExecutor(max_workers=2) (no _SyncPool) on copied AF3 files."""
        from virus_interactome.model import Engine

        # Verify _monomer_worker partial is genuinely picklable
        worker = functools.partial(InteractomeProcessor._monomer_worker, engine=Engine.AF3, prefix="Prot")
        assert pickle.loads(pickle.dumps(worker)) is not None

        src = data_dir / "af3_dummy_example"
        af3_files = [
            "fold_adv5_pvi_protease_model_0.cif",
            "fold_adv5_pvi_protease_full_data_0.json",
            "fold_adv5_pvi_protease_summary_confidences_0.json",
        ]
        cifs = []
        for folder_name in ("ProtA__ProtB", "ProtC"):
            d = tmp_path / "models" / folder_name
            d.mkdir(parents=True)
            for fname in af3_files:
                shutil.copy2(src / fname, d / fname)
            cifs.append(str(d / af3_files[0]))

        raw_stats = InteractomeProcessor._extract_monomer_plddt(Path(cifs[0]), Engine.AF3)

        out_dir = tmp_path / "out_mp"
        proc = InteractomeProcessor(cifs, engine="af3")
        df = proc.process_monomers(str(out_dir), prefix="Prot", max_workers=2)

        csv_path = out_dir / "monomer_data.csv"
        assert csv_path.exists()
        csv_df = pd.read_csv(csv_path)
        assert len(csv_df) == 2
        assert len(df) == 2
        assert set(csv_df["protein_id"]) == {"A__ProtB", "C"}
        assert (csv_df["n_residues"] == raw_stats["n_residues"]).all()
        assert np.allclose(csv_df["plddt_mean"].values, round(raw_stats["plddt_mean"], 4), atol=1e-6)
        assert np.allclose(csv_df["plddt_median"].values, round(raw_stats["plddt_median"], 4), atol=1e-6)


# ── InteractomeProcessor._size_correct_iptm ───────────────────────────────────

class TestSizeCorrectIptm:

    def test_known_value(self):
        import numpy as np
        from virus_interactome.interactome_processor import InteractomeProcessor
        iptm = 0.5
        len_a, len_b = 100, 200
        expected_correction = -0.036255571 + 0.004470512 * np.sqrt(300)
        result = InteractomeProcessor._size_correct_iptm(iptm, len_a, len_b)
        assert abs(result - (iptm - expected_correction)) < 1e-9

    def test_larger_proteins_get_more_correction(self):
        from virus_interactome.interactome_processor import InteractomeProcessor
        sc_small = InteractomeProcessor._size_correct_iptm(0.5, 50, 50)
        sc_large = InteractomeProcessor._size_correct_iptm(0.5, 500, 500)
        # Larger proteins → larger expected_iptm → smaller corrected value
        assert sc_large < sc_small

    def test_returns_float(self):
        from virus_interactome.interactome_processor import InteractomeProcessor
        result = InteractomeProcessor._size_correct_iptm(0.3, 100, 100)
        assert isinstance(result, float)

    def test_high_iptm_stays_positive_for_typical_proteins(self):
        from virus_interactome.interactome_processor import InteractomeProcessor
        # For typical viral proteins (~200-500 aa), a confident ipTM of 0.8
        # should remain positive after correction
        result = InteractomeProcessor._size_correct_iptm(0.8, 200, 300)
        assert result > 0


# ---------------------------------------------------------------------------
# Helpers shared by pooled tests
# ---------------------------------------------------------------------------

_CHAINS = ["A", "B", "C"]
_N = {"A": 3, "B": 2, "C": 2}  # residues per chain
_CHAIN_TO_PROTEIN = {"A": "prot_A", "B": "prot_B", "C": "prot_C"}

# iptm_chain_pair[i, j] for chains sorted alphabetically (A=0, B=1, C=2)
_IPTM_MATRIX = np.array([
    [0.90, 0.70, 0.30],
    [0.70, 0.80, 0.40],
    [0.30, 0.40, 0.85],
])

_N_RES = sum(_N.values())  # 7


def _make_chain_ids():
    return np.array(["A"] * _N["A"] + ["B"] * _N["B"] + ["C"] * _N["C"])


def _make_mock_model():
    """Return a mock Model whose .metrics and .model_data mimic a 3-chain ColabFold output."""
    chain_ids = _make_chain_ids()

    mock_metrics = MagicMock()
    mock_metrics.pae = np.zeros((_N_RES, _N_RES))
    mock_metrics.cb_plddts = np.array(
        [80.0] * _N["A"] + [70.0] * _N["B"] + [60.0] * _N["C"]
    )
    mock_metrics.iptm_chain_pair = _IPTM_MATRIX.copy()

    mock_data = MagicMock()
    mock_data.token_chain_ids = chain_ids

    mock_model = MagicMock()
    mock_model.metrics = mock_metrics
    mock_model.model_data = mock_data
    return mock_model


def _make_ipsae_df(chains=_CHAINS):
    from itertools import permutations
    return pd.DataFrame([
        {"chain1": c1, "chain2": c2,
         "ipSAE": 0.5, "ipSAE_d0chn": 0.4, "ipSAE_d0dom": 0.6}
        for c1, c2 in permutations(chains, 2)
    ])


def _make_lis_df(chains=_CHAINS):
    from itertools import permutations
    return pd.DataFrame([
        {"chain1": c1, "chain2": c2,
         "LIS": 0.3, "LIA": 10.0, "cLIS": 0.2, "cLIA": 5.0,
         "iLIS": 0.245, "iLIA": 7.07, "LIR": "0,1", "cLIR": "0"}
        for c1, c2 in permutations(chains, 2)
    ])


def _make_pdockq2_df(chains=_CHAINS):
    from itertools import permutations
    return pd.DataFrame([
        {"chain1": c1, "chain2": c2, "pDockQ2": 0.15}
        for c1, c2 in permutations(chains, 2)
    ])


# ---------------------------------------------------------------------------
# _process_pool_model
# ---------------------------------------------------------------------------

REQUIRED_COLS = {
    "PPI", "ORF_A", "ORF_B", "Path", "ipTM", "size_corrected_ipTM",
    "pTM_chain_A", "pTM_chain_B",
    "pLDDT_mean", "pLDDT_mean_A", "pLDDT_mean_B",
    "pae_mean", "pae_mean_AB",
    "pDockQ2_AB", "pDockQ2_BA",
    "LIS_AB", "LIS_BA", "LIA_AB", "LIA_BA",
    "iLIS_AB", "iLIS_BA", "Best_LIS", "Best_iLIS",
    "ipSAE_AB", "ipSAE_BA", "max_ipSAE",
    "ipSAE_d0dom_AB", "ipSAE_d0dom_BA",
}


@pytest.fixture
def pool_model_patches():
    """Patch Model + metric functions so _process_pool_model runs without CIF files."""
    with patch("virus_interactome.interactome_processor.Model", return_value=_make_mock_model()), \
         patch("virus_interactome.interactome_processor.calculate_ipsae", return_value=_make_ipsae_df()), \
         patch("virus_interactome.interactome_processor.calculate_LIS_family", return_value=_make_lis_df()), \
         patch("virus_interactome.interactome_processor.calculate_pdockq2", return_value=_make_pdockq2_df()):
        yield


class TestProcessPoolModel:

    def test_returns_n_choose_2_pairs(self, pool_model_patches, tmp_path):
        fake_cif = tmp_path / "pool_0000_rank_001.cif"
        from virus_interactome.model import Engine
        results = InteractomeProcessor._process_pool_model(
            fake_cif, _CHAIN_TO_PROTEIN, Engine.COLABFOLD
        )
        assert len(results) == 3  # C(3,2)

    def test_ppi_names_use_separator(self, pool_model_patches, tmp_path):
        fake_cif = tmp_path / "pool_0000_rank_001.cif"
        from virus_interactome.model import Engine
        results = InteractomeProcessor._process_pool_model(
            fake_cif, _CHAIN_TO_PROTEIN, Engine.COLABFOLD, ppi_separator="__"
        )
        ppis = {r["PPI"] for r in results}
        assert ppis == {"prot_A__prot_B", "prot_A__prot_C", "prot_B__prot_C"}

    def test_iptm_from_chain_pair_matrix(self, pool_model_patches, tmp_path):
        fake_cif = tmp_path / "pool_0000_rank_001.cif"
        from virus_interactome.model import Engine
        results = InteractomeProcessor._process_pool_model(
            fake_cif, _CHAIN_TO_PROTEIN, Engine.COLABFOLD
        )
        ab = next(r for r in results if r["PPI"] == "prot_A__prot_B")
        ac = next(r for r in results if r["PPI"] == "prot_A__prot_C")
        bc = next(r for r in results if r["PPI"] == "prot_B__prot_C")
        assert ab["ipTM"] == pytest.approx(_IPTM_MATRIX[0, 1])
        assert ac["ipTM"] == pytest.approx(_IPTM_MATRIX[0, 2])
        assert bc["ipTM"] == pytest.approx(_IPTM_MATRIX[1, 2])

    def test_ptm_chain_a_and_b_from_diagonal(self, pool_model_patches, tmp_path):
        fake_cif = tmp_path / "pool_0000_rank_001.cif"
        from virus_interactome.model import Engine
        results = InteractomeProcessor._process_pool_model(
            fake_cif, _CHAIN_TO_PROTEIN, Engine.COLABFOLD
        )
        ab = next(r for r in results if r["PPI"] == "prot_A__prot_B")
        assert ab["pTM_chain_A"] == pytest.approx(_IPTM_MATRIX[0, 0])  # A diagonal
        assert ab["pTM_chain_B"] == pytest.approx(_IPTM_MATRIX[1, 1])  # B diagonal

    def test_size_correction_differs_from_raw(self, pool_model_patches, tmp_path):
        fake_cif = tmp_path / "pool_0000_rank_001.cif"
        from virus_interactome.model import Engine
        results = InteractomeProcessor._process_pool_model(
            fake_cif, _CHAIN_TO_PROTEIN, Engine.COLABFOLD
        )
        for r in results:
            assert r["size_corrected_ipTM"] != pytest.approx(r["ipTM"])

    def test_plddt_mean_a_from_chain_a_residues_only(self, pool_model_patches, tmp_path):
        fake_cif = tmp_path / "pool_0000_rank_001.cif"
        from virus_interactome.model import Engine
        results = InteractomeProcessor._process_pool_model(
            fake_cif, _CHAIN_TO_PROTEIN, Engine.COLABFOLD
        )
        # Chain A has 3 residues all with pLDDT=80.0
        ab = next(r for r in results if r["PPI"] == "prot_A__prot_B")
        assert ab["pLDDT_mean_A"] == pytest.approx(80.0)
        assert ab["pLDDT_mean_B"] == pytest.approx(70.0)

    def test_required_columns_present(self, pool_model_patches, tmp_path):
        fake_cif = tmp_path / "pool_0000_rank_001.cif"
        from virus_interactome.model import Engine
        results = InteractomeProcessor._process_pool_model(
            fake_cif, _CHAIN_TO_PROTEIN, Engine.COLABFOLD
        )
        for r in results:
            assert REQUIRED_COLS <= set(r.keys()), f"Missing: {REQUIRED_COLS - set(r.keys())}"

    def test_orf_a_b_match_proteins(self, pool_model_patches, tmp_path):
        fake_cif = tmp_path / "pool_0000_rank_001.cif"
        from virus_interactome.model import Engine
        results = InteractomeProcessor._process_pool_model(
            fake_cif, _CHAIN_TO_PROTEIN, Engine.COLABFOLD
        )
        ab = next(r for r in results if r["PPI"] == "prot_A__prot_B")
        assert ab["ORF_A"] == "prot_A"
        assert ab["ORF_B"] == "prot_B"

    def test_canonical_pair_ordering_and_pair_scoped_means(self, tmp_path):
        """3-chain pool (A=prot_Z, B=prot_A, C=prot_M): canonicalizes (A,B) -> prot_A__prot_Z,
        aligns all oriented metrics to (chain B, chain A), and excludes chain C from pair means."""
        from virus_interactome.model import Engine

        chain_to_protein = {"A": "prot_Z", "B": "prot_A", "C": "prot_M"}
        # Lengths: A=3, B=2, C=4 (total 9); non-uniform pLDDTs so mean != median on A
        chain_ids = np.array(["A"] * 3 + ["B"] * 2 + ["C"] * 4)
        plddts = np.array([30.0, 42.0, 48.0, 75.0, 85.0, 99.0, 99.0, 99.0, 99.0])

        # PAE: extreme 30.0 everywhere involving chain C; low known values on A & B
        pae = np.full((9, 9), 30.0)
        pae[0:3, 0:3] = 2.0  # A-A (9 entries)
        pae[3:5, 3:5] = 4.0  # B-B (4 entries)
        pae[0:3, 3:5] = 6.0  # A-B (6 entries)
        pae[3:5, 0:3] = 8.0  # B-A (6 entries)

        # Asymmetric iptm_chain_pair indexed by sorted chains A=0, B=1, C=2
        asym_iptm = np.array([
            [0.91, 0.22, 0.33],
            [0.77, 0.82, 0.44],
            [0.55, 0.66, 0.95],
        ])

        mock_metrics = MagicMock()
        mock_metrics.pae = pae
        mock_metrics.cb_plddts = plddts
        mock_metrics.iptm_chain_pair = asym_iptm
        mock_data = MagicMock()
        mock_data.token_chain_ids = chain_ids
        mock_model = MagicMock()
        mock_model.metrics = mock_metrics
        mock_model.model_data = mock_data

        # Directional metric DataFrames with distinct values for (B, A) vs (A, B)
        from itertools import permutations
        ipsae_rows, lis_rows, pdock_rows = [], [], []
        for c1, c2 in permutations(["A", "B", "C"], 2):
            val = 0.81 if (c1, c2) == ("B", "A") else (0.31 if (c1, c2) == ("A", "B") else 0.50)
            ipsae_rows.append({
                "chain1": c1, "chain2": c2,
                "ipSAE": val, "ipSAE_d0chn": val - 0.1, "ipSAE_d0dom": val + 0.05,
            })
            lis_rows.append({
                "chain1": c1, "chain2": c2,
                "LIS": val, "LIA": 10.0 * val, "cLIS": val * 0.5, "cLIA": 5.0 * val,
                "iLIS": val * 0.8, "iLIA": 8.0 * val, "LIR": f"{c1}_{c2}", "cLIR": f"c_{c1}_{c2}",
            })
            pdock_rows.append({"chain1": c1, "chain2": c2, "pDockQ2": val * 0.5})

        fake_cif = tmp_path / "pool_asym_rank_001.cif"
        with patch("virus_interactome.interactome_processor.Model", return_value=mock_model), \
             patch("virus_interactome.interactome_processor.calculate_ipsae", return_value=pd.DataFrame(ipsae_rows)), \
             patch("virus_interactome.interactome_processor.calculate_LIS_family", return_value=pd.DataFrame(lis_rows)), \
             patch("virus_interactome.interactome_processor.calculate_pdockq2", return_value=pd.DataFrame(pdock_rows)):
            results = InteractomeProcessor._process_pool_model(fake_cif, chain_to_protein, Engine.COLABFOLD)

        ppis = {r["PPI"] for r in results}
        assert ppis == {"prot_A__prot_Z", "prot_A__prot_M", "prot_M__prot_Z"}

        az = next(r for r in results if r["PPI"] == "prot_A__prot_Z")
        assert az["ORF_A"] == "prot_A"
        assert az["ORF_B"] == "prot_Z"
        # Oriented to canonical (chain B = prot_A, chain A = prot_Z)
        assert az["pLDDT_mean_A"] == pytest.approx(80.0)
        assert az["pLDDT_mean_B"] == pytest.approx(40.0)
        assert az["pLDDT_median_A"] == pytest.approx(80.0)
        assert az["pLDDT_median_B"] == pytest.approx(42.0)
        assert az["pae_mean_A"] == pytest.approx(4.0)  # chain B self-PAE
        assert az["pae_mean_B"] == pytest.approx(2.0)  # chain A self-PAE
        assert az["ipTM"] == pytest.approx(asym_iptm[1, 0])  # [idx_B, idx_A] == 0.77
        assert az["size_corrected_ipTM"] == pytest.approx(
            InteractomeProcessor._size_correct_iptm(float(asym_iptm[1, 0]), 2, 3)
        )
        assert az["pTM_chain_A"] == pytest.approx(asym_iptm[1, 1])  # 0.82
        assert az["pTM_chain_B"] == pytest.approx(asym_iptm[0, 0])  # 0.91
        assert az["ipSAE_AB"] == pytest.approx(0.81)
        assert az["ipSAE_BA"] == pytest.approx(0.31)
        assert az["ipSAE_d0chn_AB"] == pytest.approx(0.71)
        assert az["ipSAE_d0chn_BA"] == pytest.approx(0.21)
        assert az["ipSAE_d0dom_AB"] == pytest.approx(0.86)
        assert az["ipSAE_d0dom_BA"] == pytest.approx(0.36)
        assert az["LIS_AB"] == pytest.approx(0.81)
        assert az["LIS_BA"] == pytest.approx(0.31)
        assert az["LIA_AB"] == pytest.approx(8.1)
        assert az["LIA_BA"] == pytest.approx(3.1)
        assert az["cLIS_AB"] == pytest.approx(0.405)
        assert az["cLIS_BA"] == pytest.approx(0.155)
        assert az["cLIA_AB"] == pytest.approx(4.05)
        assert az["cLIA_BA"] == pytest.approx(1.55)
        assert az["iLIS_AB"] == pytest.approx(0.648)
        assert az["iLIS_BA"] == pytest.approx(0.248)
        assert az["iLIA_AB"] == pytest.approx(6.48)
        assert az["iLIA_BA"] == pytest.approx(2.48)
        assert az["LIR_AB"] == "B_A"
        assert az["cLIR_AB"] == "c_B_A"
        assert az["pDockQ2_AB"] == pytest.approx(0.405)
        assert az["pDockQ2_BA"] == pytest.approx(0.155)
        # Pair-scoped means (unaffected by chain C's pLDDT=99 and PAE=30)
        expected_pair_plddt = (30.0 + 42.0 + 48.0 + 75.0 + 85.0) / 5.0  # 56.0
        expected_pair_pae = (9 * 2.0 + 4 * 4.0 + 6 * 6.0 + 6 * 8.0) / 25.0  # 4.72
        assert az["pLDDT_mean"] == pytest.approx(expected_pair_plddt)
        assert az["pae_mean"] == pytest.approx(expected_pair_pae)

    def test_homodimer_in_pool_keeps_original_chain_order(self, tmp_path):
        """When protein_a == protein_b in a pool, original chain order (A, B) is preserved without error."""
        from itertools import permutations
        from virus_interactome.model import Engine

        chain_to_protein = {"A": "prot_X", "B": "prot_X"}
        chain_ids = np.array(["A", "A", "B", "B"])
        plddts = np.array([85.0, 85.0, 65.0, 65.0])
        pae = np.array([
            [1.0, 1.0, 5.0, 5.0],
            [1.0, 1.0, 5.0, 5.0],
            [7.0, 7.0, 3.0, 3.0],
            [7.0, 7.0, 3.0, 3.0],
        ])
        asym_iptm = np.array([[0.90, 0.72], [0.41, 0.80]])

        mock_metrics = MagicMock()
        mock_metrics.pae = pae
        mock_metrics.cb_plddts = plddts
        mock_metrics.iptm_chain_pair = asym_iptm
        mock_data = MagicMock()
        mock_data.token_chain_ids = chain_ids
        mock_model = MagicMock()
        mock_model.metrics = mock_metrics
        mock_model.model_data = mock_data

        ipsae_rows, lis_rows, pdock_rows = [], [], []
        for c1, c2 in permutations(["A", "B"], 2):
            val = 0.75 if (c1, c2) == ("A", "B") else 0.25
            ipsae_rows.append({
                "chain1": c1, "chain2": c2,
                "ipSAE": val, "ipSAE_d0chn": val - 0.05, "ipSAE_d0dom": val + 0.05,
            })
            lis_rows.append({
                "chain1": c1, "chain2": c2,
                "LIS": val, "LIA": 10.0 * val, "cLIS": val * 0.5, "cLIA": 5.0 * val,
                "iLIS": val * 0.8, "iLIA": 8.0 * val, "LIR": f"{c1}_{c2}", "cLIR": f"c_{c1}_{c2}",
            })
            pdock_rows.append({"chain1": c1, "chain2": c2, "pDockQ2": val * 0.5})

        fake_cif = tmp_path / "pool_hom_rank_001.cif"
        with patch("virus_interactome.interactome_processor.Model", return_value=mock_model), \
             patch("virus_interactome.interactome_processor.calculate_ipsae", return_value=pd.DataFrame(ipsae_rows)), \
             patch("virus_interactome.interactome_processor.calculate_LIS_family", return_value=pd.DataFrame(lis_rows)), \
             patch("virus_interactome.interactome_processor.calculate_pdockq2", return_value=pd.DataFrame(pdock_rows)):
            results = InteractomeProcessor._process_pool_model(fake_cif, chain_to_protein, Engine.COLABFOLD)

        assert len(results) == 1
        r = results[0]
        assert r["PPI"] == "prot_X__prot_X"
        assert r["ORF_A"] == "prot_X"
        assert r["ORF_B"] == "prot_X"
        assert r["pLDDT_mean_A"] == pytest.approx(85.0)
        assert r["pLDDT_mean_B"] == pytest.approx(65.0)
        assert r["ipTM"] == pytest.approx(0.72)  # [idx_A, idx_B], not swapped
        assert r["LIR_AB"] == "A_B"
        assert r["cLIR_AB"] == "c_A_B"
        assert r["ipSAE_AB"] == pytest.approx(0.75)
        assert r["ipSAE_BA"] == pytest.approx(0.25)
        assert r["ipSAE_d0chn_AB"] == pytest.approx(0.70)
        assert r["ipSAE_d0chn_BA"] == pytest.approx(0.20)
        assert r["ipSAE_d0dom_AB"] == pytest.approx(0.80)
        assert r["ipSAE_d0dom_BA"] == pytest.approx(0.30)

    def test_none_iptm_chain_pair_sets_nan(self, tmp_path):
        """When m.iptm_chain_pair is None, ipTM, size_corrected_ipTM, pTM_chain_A/B are NaN."""
        from virus_interactome.model import Engine

        mock_model = _make_mock_model()
        mock_model.metrics.iptm_chain_pair = None
        fake_cif = tmp_path / "pool_none_rank_001.cif"
        with patch("virus_interactome.interactome_processor.Model", return_value=mock_model), \
             patch("virus_interactome.interactome_processor.calculate_ipsae", return_value=_make_ipsae_df()), \
             patch("virus_interactome.interactome_processor.calculate_LIS_family", return_value=_make_lis_df()), \
             patch("virus_interactome.interactome_processor.calculate_pdockq2", return_value=_make_pdockq2_df()):
            results = InteractomeProcessor._process_pool_model(fake_cif, _CHAIN_TO_PROTEIN, Engine.COLABFOLD)

        assert len(results) == 3
        for r in results:
            assert np.isnan(r["ipTM"])
            assert np.isnan(r["size_corrected_ipTM"])
            assert np.isnan(r["pTM_chain_A"])
            assert np.isnan(r["pTM_chain_B"])


# ---------------------------------------------------------------------------
# process_pooled
# ---------------------------------------------------------------------------

def _make_pool_record(ppi, orf_a, orf_b, iptm, pool_id):
    """Minimal per-model record returned by _process_pool_model."""
    return {
        "PPI": ppi, "ORF_A": orf_a, "ORF_B": orf_b,
        "pool_id": pool_id, "Path": f"/fake/{pool_id}/rank_001.cif",
        "ipTM": iptm, "size_corrected_ipTM": iptm - 0.05,
        "pLDDT_mean": 75.0, "pLDDT_mean_A": 80.0, "pLDDT_mean_B": 70.0,
        "pLDDT_median_A": 80.0, "pLDDT_median_B": 70.0,
        "pae_mean": 10.0, "pae_mean_A": 5.0, "pae_mean_B": 8.0, "pae_mean_AB": 12.0,
        "pDockQ2_AB": 0.15, "pDockQ2_BA": 0.12,
        "LIS_AB": 0.3, "LIS_BA": 0.25, "LIA_AB": 10.0, "LIA_BA": 8.0,
        "cLIS_AB": 0.2, "cLIS_BA": 0.18, "cLIA_AB": 5.0, "cLIA_BA": 4.0,
        "iLIS_AB": 0.245, "iLIS_BA": 0.21, "iLIA_AB": 7.0, "iLIA_BA": 5.7,
        "Best_LIS": 0.3, "Best_LIA": 10.0, "Best_iLIS": 0.245, "Best_iLIA": 7.0,
        "LIR_AB": "0,1", "cLIR_AB": "0",
        "ipSAE_AB": 0.5, "ipSAE_BA": 0.45, "max_ipSAE": 0.5,
        "ipSAE_d0chn_AB": 0.4, "ipSAE_d0chn_BA": 0.38,
        "ipSAE_d0dom_AB": 0.6, "ipSAE_d0dom_BA": 0.55,
        "pTM_chain_A": 0.9, "pTM_chain_B": 0.8,
    }


@pytest.fixture
def pooled_env(tmp_path):
    """
    Filesystem + manifest for two pools:
      pool_0000: prot_A, prot_B, prot_C  → pairs A__B (ipTM=0.6), A__C (0.4), B__C (0.3)
      pool_0001: prot_A, prot_B, prot_D  → pairs A__B (ipTM=0.8), A__D (0.5), B__D (0.2)
    prot_A__prot_B appears in both pools → n_pools=2, mean ipTM=0.7
    """
    import csv

    manifest_rows = [
        {"pool_id": "pool_0000", "proteins": "prot_A,prot_B,prot_C", "n_proteins": 3, "total_aa": 90, "n_pairs": 3},
        {"pool_id": "pool_0001", "proteins": "prot_A,prot_B,prot_D", "n_proteins": 3, "total_aa": 85, "n_pairs": 3},
    ]
    manifest_path = tmp_path / "pool_manifest.csv"
    with open(manifest_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)

    # Create pool directories with a dummy .cif file each
    for pid in ("pool_0000", "pool_0001"):
        d = tmp_path / "cf_output" / pid
        d.mkdir(parents=True)
        (d / f"{pid}_rank_001.cif").touch()

    # Side-effect function for _process_pool_model
    pool_data = {
        "pool_0000": [
            _make_pool_record("prot_A__prot_B", "prot_A", "prot_B", 0.6, "pool_0000"),
            _make_pool_record("prot_A__prot_C", "prot_A", "prot_C", 0.4, "pool_0000"),
            _make_pool_record("prot_B__prot_C", "prot_B", "prot_C", 0.3, "pool_0000"),
        ],
        "pool_0001": [
            _make_pool_record("prot_A__prot_B", "prot_A", "prot_B", 0.8, "pool_0001"),
            _make_pool_record("prot_A__prot_D", "prot_A", "prot_D", 0.5, "pool_0001"),
            _make_pool_record("prot_B__prot_D", "prot_B", "prot_D", 0.2, "pool_0001"),
        ],
    }

    def _fake_process(cif_path, chain_to_protein, engine, ppi_separator="__"):
        pool_id = cif_path.parent.name
        return pool_data[pool_id]

    return {
        "manifest": manifest_path,
        "cf_dir": tmp_path / "cf_output",
        "out_dir": tmp_path / "results",
        "fake_process": _fake_process,
    }


class TestProcessPooled:

    def test_creates_output_csv(self, pooled_env):
        with patch.object(InteractomeProcessor, "_process_pool_model",
                          side_effect=pooled_env["fake_process"]):
            InteractomeProcessor.process_pooled(
                pooled_env["manifest"], pooled_env["cf_dir"], pooled_env["out_dir"]
            )
        assert (pooled_env["out_dir"] / "interactome_data.csv").exists()

    def test_one_row_per_unique_ppi(self, pooled_env):
        with patch.object(InteractomeProcessor, "_process_pool_model",
                          side_effect=pooled_env["fake_process"]):
            df = InteractomeProcessor.process_pooled(
                pooled_env["manifest"], pooled_env["cf_dir"], pooled_env["out_dir"]
            )
        assert len(df) == 5  # A__B, A__C, B__C, A__D, B__D

    def test_n_pools_counted_correctly(self, pooled_env):
        with patch.object(InteractomeProcessor, "_process_pool_model",
                          side_effect=pooled_env["fake_process"]):
            df = InteractomeProcessor.process_pooled(
                pooled_env["manifest"], pooled_env["cf_dir"], pooled_env["out_dir"]
            )
        ab = df.loc[df["PPI"] == "prot_A__prot_B", "n_pools"].values[0]
        assert ab == 2
        ac = df.loc[df["PPI"] == "prot_A__prot_C", "n_pools"].values[0]
        assert ac == 1

    def test_iptm_averaged_across_pools(self, pooled_env):
        with patch.object(InteractomeProcessor, "_process_pool_model",
                          side_effect=pooled_env["fake_process"]):
            df = InteractomeProcessor.process_pooled(
                pooled_env["manifest"], pooled_env["cf_dir"], pooled_env["out_dir"]
            )
        ab_iptm = df.loc[df["PPI"] == "prot_A__prot_B", "ipTM"].values[0]
        assert ab_iptm == pytest.approx((0.6 + 0.8) / 2, abs=1e-4)

    def test_single_pool_iptm_unchanged(self, pooled_env):
        with patch.object(InteractomeProcessor, "_process_pool_model",
                          side_effect=pooled_env["fake_process"]):
            df = InteractomeProcessor.process_pooled(
                pooled_env["manifest"], pooled_env["cf_dir"], pooled_env["out_dir"]
            )
        ac_iptm = df.loc[df["PPI"] == "prot_A__prot_C", "ipTM"].values[0]
        assert ac_iptm == pytest.approx(0.4, abs=1e-4)

    def test_missing_pool_dir_skipped(self, pooled_env, caplog):
        import logging
        import shutil
        shutil.rmtree(pooled_env["cf_dir"] / "pool_0001")
        with patch.object(InteractomeProcessor, "_process_pool_model",
                          side_effect=pooled_env["fake_process"]):
            with caplog.at_level(logging.WARNING, logger="virus_interactome.interactome"):
                df = InteractomeProcessor.process_pooled(
                    pooled_env["manifest"], pooled_env["cf_dir"], pooled_env["out_dir"]
                )
        # Only pool_0000 processed → 3 PPIs
        assert len(df) == 3
        assert any("not found" in r.message.lower() for r in caplog.records)

    def test_empty_pool_dir_skipped(self, pooled_env, caplog):
        import logging
        # Remove the CIF from pool_0001 so glob returns nothing
        for f in (pooled_env["cf_dir"] / "pool_0001").glob("*.cif"):
            f.unlink()
        with patch.object(InteractomeProcessor, "_process_pool_model",
                          side_effect=pooled_env["fake_process"]):
            with caplog.at_level(logging.WARNING, logger="virus_interactome.interactome"):
                df = InteractomeProcessor.process_pooled(
                    pooled_env["manifest"], pooled_env["cf_dir"], pooled_env["out_dir"]
                )
        assert len(df) == 3
        assert any("no cif" in r.message.lower() for r in caplog.records)

    def test_reversed_pair_order_across_pools_aggregates_to_single_row(self, tmp_path):
        """Pool 1 has prot_A,prot_B and Pool 2 has prot_B,prot_A -> 1 aggregated row with n_pools == 2."""
        import csv

        manifest_rows = [
            {"pool_id": "pool_0000", "proteins": "prot_A,prot_B", "n_proteins": 2, "total_aa": 50, "n_pairs": 1},
            {"pool_id": "pool_0001", "proteins": "prot_B,prot_A", "n_proteins": 2, "total_aa": 50, "n_pairs": 1},
        ]
        manifest_path = tmp_path / "pool_manifest.csv"
        with open(manifest_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(manifest_rows[0].keys()))
            w.writeheader()
            w.writerows(manifest_rows)

        cf_dir = tmp_path / "cf_output"
        for pid in ("pool_0000", "pool_0001"):
            d = cf_dir / pid
            d.mkdir(parents=True)
            (d / f"{pid}_rank_001.cif").touch()

        chains = ["A", "B"]

        def _model_for_pool(cif_path, engine):
            # In pool_0000 (A=prot_A, B=prot_B): prot_A=80, prot_B=60.
            # In pool_0001 (A=prot_B, B=prot_A): prot_B=60, prot_A=80.
            is_rev = "pool_0001" in str(cif_path)
            plddts = np.array([60.0, 60.0, 80.0, 80.0]) if is_rev else np.array([80.0, 80.0, 60.0, 60.0])
            mock_metrics = MagicMock()
            mock_metrics.pae = np.full((4, 4), 5.0)
            mock_metrics.cb_plddts = plddts
            mock_metrics.iptm_chain_pair = np.array([[0.90, 0.70], [0.70, 0.80]])
            mock_data = MagicMock()
            mock_data.token_chain_ids = np.array(["A", "A", "B", "B"])
            mock_model = MagicMock()
            mock_model.metrics = mock_metrics
            mock_model.model_data = mock_data
            return mock_model

        out_dir = tmp_path / "results_rev"
        with patch("virus_interactome.interactome_processor.Model", side_effect=_model_for_pool), \
             patch("virus_interactome.interactome_processor.calculate_ipsae", return_value=_make_ipsae_df(chains)), \
             patch("virus_interactome.interactome_processor.calculate_LIS_family", return_value=_make_lis_df(chains)), \
             patch("virus_interactome.interactome_processor.calculate_pdockq2", return_value=_make_pdockq2_df(chains)):
            df = InteractomeProcessor.process_pooled(manifest_path, cf_dir, out_dir)

        assert len(df) == 1
        assert df.iloc[0]["PPI"] == "prot_A__prot_B"
        assert df.iloc[0]["ORF_A"] == "prot_A"
        assert df.iloc[0]["ORF_B"] == "prot_B"
        assert df.iloc[0]["n_pools"] == 2
        assert df.iloc[0]["pLDDT_mean_A"] == pytest.approx(80.0)
        assert df.iloc[0]["pLDDT_mean_B"] == pytest.approx(60.0)
