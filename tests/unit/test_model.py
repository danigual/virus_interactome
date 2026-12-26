import json
import shutil
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from virus_interactome.model import Model, Engine, ModelType, ModelMetrics, ModelData

DATA = Path(__file__).parent.parent / "data"
AF3_CIF    = DATA / "af3_dummy_example" / "fold_adv5_pvi_protease_model_0.cif"
AF3_FULL   = DATA / "af3_dummy_example" / "fold_adv5_pvi_protease_full_data_0.json"
AF3_SUMM   = DATA / "af3_dummy_example" / "fold_adv5_pvi_protease_summary_confidences_0.json"
BOLTZ_CIF  = DATA / "boltz_dummy_example" / "pvi__protease_model_0.cif"
BOLTZ_CONF = DATA / "boltz_dummy_example" / "confidence_pvi__protease_model_0.json"
BOLTZ_PAE  = DATA / "boltz_dummy_example" / "pae_pvi__protease_model_0.npz"
BOLTZ_BAD_PAE = DATA / "boltz_dummy_example" / "bad_pae_pvi__protease_model_0.npz"
BOLTZ_PLDDT = DATA / "boltz_dummy_example" / "plddt_pvi__protease_model_0.npz"
BOLTZ_BAD_PLDDT = DATA / "boltz_dummy_example" / "bad_plddt_pvi__protease_model_0.npz"
BOLTZ_PDE  = DATA / "boltz_dummy_example" / "pde_pvi__protease_model_0.npz"
CF_PDB     = DATA / "colabfold_dummy_example" / (
    "pVI__protease_unrelaxed_rank_001_alphafold2_multimer_v3_model_3_seed_000.pdb"
)
CF_SCORES  = DATA / "colabfold_dummy_example" / (
    "pVI__protease_scores_rank_001_alphafold2_multimer_v3_model_3_seed_000.json"
)


@pytest.fixture(scope="module")
def af3_model():
    return Model(AF3_CIF, engine="af3")


@pytest.fixture(scope="module")
def boltz_model():
    return Model(BOLTZ_CIF, engine="boltz")


@pytest.fixture(scope="module")
def cf_model():
    return Model(CF_PDB, engine="colabfold")


# ---------------------------------------------------------------------------
# Engine enum
# ---------------------------------------------------------------------------

class TestEngine:
    def test_af3_value(self):
        assert Engine("af3") == Engine.AF3

    def test_colabfold_value(self):
        assert Engine("colabfold") == Engine.COLABFOLD

    def test_boltz_value(self):
        assert Engine("boltz") == Engine.BOLTZ

    def test_invalid_raises(self):
        with pytest.raises(ValueError):
            Engine("unknown_engine")


# ---------------------------------------------------------------------------
# Init — path parsing for all three engines
# ---------------------------------------------------------------------------

class TestModelInitAF3:
    def test_engine_set(self, af3_model):
        assert af3_model.engine == Engine.AF3

    def test_model_num(self, af3_model):
        assert af3_model.model_num == 0

    def test_model_path(self, af3_model):
        assert af3_model.model_path == Path(AF3_CIF)

    def test_id_is_string(self, af3_model):
        assert af3_model.id == "adv5_pvi_protease"

    def test_metrics_loaded(self, af3_model):
        assert af3_model.metrics is not None
        assert af3_model.metrics.ca_plddts is not None
        assert len(af3_model.metrics.ca_plddts) > 0

    def test_model_data_loaded(self, af3_model):
        assert af3_model.model_data is not None
        assert af3_model.model_data.chain_boundaries_by_res is not None


class TestModelInitBoltz:
    def test_engine_set(self, boltz_model):
        assert boltz_model.engine == Engine.BOLTZ

    def test_id_parsed(self, boltz_model):
        assert boltz_model.id == "pvi__protease"

    def test_model_num(self, boltz_model):
        assert boltz_model.model_num == 0

    def test_pae_is_2d(self, boltz_model):
        pae = boltz_model.metrics.pae
        assert pae.ndim == 2
        assert pae.shape[0] == pae.shape[1]


class TestModelInitColabfold:
    def test_engine_set(self, cf_model):
        assert cf_model.engine == Engine.COLABFOLD

    def test_id_parsed(self, cf_model):
        assert cf_model.id == "pVI__protease"

    def test_model_num(self, cf_model):
        assert cf_model.model_num == 1

    def test_two_chains_detected(self, cf_model):
        chains = cf_model.model_data.chain_boundaries_by_res
        assert len(chains) == 2


# ---------------------------------------------------------------------------
# Shared properties and summary
# ---------------------------------------------------------------------------

class TestModelProperties:
    def test_pae_summary_has_all_mean(self, af3_model):
        s = af3_model.pae_summary
        assert "all_mean" in s.index
        assert isinstance(s["all_mean"], float)

    def test_plddt_summary_has_all_mean(self, af3_model):
        s = af3_model.plddt_summary
        assert "all_mean" in s.index
        assert 0 <= s["all_mean"] <= 100

    def test_plddt_summary_per_chain(self, af3_model):
        s = af3_model.plddt_summary
        # expect at least one chain-specific key
        chain_keys = [k for k in s.index if "_mean" in k and k != "all_mean"]
        assert len(chain_keys) >= 1

    def test_model_type_complex(self, af3_model):
        assert af3_model.model_type == ModelType.COMPLEX

    def test_model_type_explicit_monomer(self):
        m = Model(BOLTZ_CIF, engine="boltz", is_complex=False)
        assert m.model_type == ModelType.MONOMER

    def test_model_type_explicit_complex(self):
        m = Model(AF3_CIF, engine="af3", is_complex=True)
        assert m.model_type == ModelType.COMPLEX

    def test_plddt_lazy_property(self, af3_model):
        plddt = af3_model.plddt
        assert isinstance(plddt, np.ndarray)
        assert len(plddt) > 0

    def test_chain_lazy_property(self, af3_model):
        chain = af3_model.chain
        assert isinstance(chain, np.ndarray)
        assert len(chain) > 0

    def test_resname_lazy_property(self, af3_model):
        resname = af3_model.resname
        assert isinstance(resname, np.ndarray)
        assert len(resname) > 0

    def test_resid_lazy_property(self, af3_model):
        resid = af3_model.resid
        assert isinstance(resid, np.ndarray)
        assert len(resid) > 0


class TestExtraFilesOverride:
    def test_explicit_extra_files_merged(self):
        custom = {"custom_key": Path("/tmp/custom.json")}
        m = Model(AF3_CIF, engine="af3", extra_files=custom)
        assert m._extra_files["custom_key"] == Path("/tmp/custom.json")
        # auto-resolved entries are preserved alongside the override
        assert "scores" in m._extra_files


class TestModelSummary:
    def test_summary_returns_series(self, af3_model):
        s = af3_model.summary()
        assert isinstance(s, pd.Series)

    def test_summary_keys(self, af3_model):
        s = af3_model.summary()
        for key in ("id", "model_num", "engine", "ptm", "iptm", "mean_plddt", "mean_pae", "path"):
            assert key in s.index

    def test_repr_is_string(self, af3_model):
        r = repr(af3_model)
        assert isinstance(r, str)
        assert len(r) > 0


# ---------------------------------------------------------------------------
# _build_chimerax_script (pure string building — no launch)
# ---------------------------------------------------------------------------

class TestBuildChimeraXScript:
    def test_plddt_mode(self, af3_model):
        script = af3_model._build_chimerax_script("plddt")
        assert "color bfactor" in script
        assert "cartoons" in script

    def test_chain_mode(self, af3_model):
        script = af3_model._build_chimerax_script("chain")
        assert "rainbow chain" in script

    def test_surface_mode(self, af3_model):
        script = af3_model._build_chimerax_script("surface")
        assert "surface" in script

    def test_script_contains_model_path(self, af3_model):
        script = af3_model._build_chimerax_script("plddt")
        assert str(af3_model.model_path) in script


# ---------------------------------------------------------------------------
# view() — script writing + optional ChimeraX launch
# ---------------------------------------------------------------------------

class TestView:
    def _model_in_tmp(self, tmp_path, name="af3"):
        import shutil
        dst_dir = tmp_path / name
        shutil.copytree(AF3_CIF.parent, dst_dir)
        return Model(dst_dir / AF3_CIF.name, engine="af3")

    def test_writes_script_without_launch(self, tmp_path):
        m = self._model_in_tmp(tmp_path)
        script_path = m.view(mode="plddt", launch=False)
        assert script_path == m.model_path.parent / "visualize.cxc"
        assert script_path.exists()
        assert "color bfactor" in script_path.read_text()

    def test_launch_calls_chimerax(self, tmp_path, monkeypatch):
        from unittest.mock import MagicMock
        m = self._model_in_tmp(tmp_path, name="af3_launch")
        mock_run = MagicMock()
        monkeypatch.setattr("subprocess.run", mock_run)
        script_path = m.view(mode="chain", launch=True)
        mock_run.assert_called_once_with(["chimerax", str(script_path)])


# ---------------------------------------------------------------------------
# calculate_ipsae
# ---------------------------------------------------------------------------

class TestCalculateIpsae:
    def test_returns_data_for_complex(self, af3_model):
        result = af3_model.calculate_ipsae()
        assert result is not None

    def test_returns_none_for_monomer(self):
        m = Model(BOLTZ_CIF, engine="boltz", is_complex=False)
        assert m.calculate_ipsae() is None


# ---------------------------------------------------------------------------
# ColabFold loader — PAE/pLDDT vs CA-atom-count validation
# ---------------------------------------------------------------------------

class TestColabfoldSizeValidation:
    def test_pae_size_mismatch_raises(self, monkeypatch):
        import virus_interactome.model as model_mod
        real_load_json = model_mod.load_json

        def fake_load_json(path):
            data = real_load_json(path)
            if "pae" in data:
                data["pae"] = [[0.0, 0.0], [0.0, 0.0]]
            return data

        monkeypatch.setattr(model_mod, "load_json", fake_load_json)
        with pytest.raises(ValueError, match="PAE size"):
            Model(CF_PDB, engine="colabfold")

    def test_plddt_length_mismatch_raises(self, monkeypatch):
        import virus_interactome.model as model_mod
        real_load_json = model_mod.load_json

        def fake_load_json(path):
            data = real_load_json(path)
            if "plddt" in data:
                data["plddt"] = [50.0, 60.0]
            return data

        monkeypatch.setattr(model_mod, "load_json", fake_load_json)
        with pytest.raises(ValueError, match="pLDDT length"):
            Model(CF_PDB, engine="colabfold")


# ---------------------------------------------------------------------------
# Block 1B: ID / model_num parsing, anchored ColabFold, monomer safety,
# and validation parity
# ---------------------------------------------------------------------------

class TestIdAndModelNumParsing:
    def test_af3_fold_prefix_stripped_and_model_num(self, tmp_path):
        cif = tmp_path / "fold_e3_cr1_alpha0_3mer_model_2.cif"
        shutil.copy2(AF3_CIF, cif)
        shutil.copy2(AF3_FULL, tmp_path / "fold_e3_cr1_alpha0_3mer_full_data_2.json")
        shutil.copy2(AF3_SUMM, tmp_path / "fold_e3_cr1_alpha0_3mer_summary_confidences_2.json")

        m = Model(cif, engine="af3")
        assert m.id == "e3_cr1_alpha0_3mer"
        assert m.model_num == 2

    def test_af3_without_fold_prefix(self, tmp_path):
        cif = tmp_path / "e3_cr1_model_0.cif"
        shutil.copy2(AF3_CIF, cif)
        shutil.copy2(AF3_FULL, tmp_path / "e3_cr1_full_data_0.json")
        shutil.copy2(AF3_SUMM, tmp_path / "e3_cr1_summary_confidences_0.json")

        m = Model(cif, engine="af3")
        assert m.id == "e3_cr1"
        assert m.model_num == 0

    def test_af3_id_containing_model_substring(self, tmp_path):
        cif = tmp_path / "my_model_prot_model_0.cif"
        expected_full = tmp_path / "my_model_prot_full_data_0.json"
        expected_summ = tmp_path / "my_model_prot_summary_confidences_0.json"
        shutil.copy2(AF3_CIF, cif)
        shutil.copy2(AF3_FULL, expected_full)
        shutil.copy2(AF3_SUMM, expected_summ)

        m = Model(cif, engine="af3")
        assert m.id == "my_model_prot"
        assert m.model_num == 0
        resolved = m._resolve_extra_files()
        assert resolved["scores"] == expected_full
        assert resolved["summary"] == expected_summ

    def test_boltz_id_containing_model_substring(self, tmp_path):
        cif = tmp_path / "my_model_prot_model_0.cif"
        shutil.copy2(BOLTZ_CIF, cif)
        shutil.copy2(BOLTZ_PAE, tmp_path / "pae_my_model_prot_model_0.npz")
        shutil.copy2(BOLTZ_PLDDT, tmp_path / "plddt_my_model_prot_model_0.npz")
        shutil.copy2(BOLTZ_PDE, tmp_path / "pde_my_model_prot_model_0.npz")
        shutil.copy2(BOLTZ_CONF, tmp_path / "confidence_my_model_prot_model_0.json")

        m = Model(cif, engine="boltz")
        assert m.id == "my_model_prot"
        assert m.model_num == 0

    def test_colabfold_model_num_is_1based_rank(self, tmp_path):
        pdb = tmp_path / "protA__protB_unrelaxed_rank_004_alphafold2_multimer_v3_model_5_seed_000.pdb"
        scores = tmp_path / "protA__protB_scores_rank_004_alphafold2_multimer_v3_model_5_seed_000.json"
        shutil.copy2(CF_PDB, pdb)
        shutil.copy2(CF_SCORES, scores)

        m = Model(pdb, engine="colabfold")
        assert m.id == "protA__protB"
        assert m.model_num == 4

    def test_non_matching_stem_returns_none_model_num(self, tmp_path, af3_model, boltz_model):
        cf_plain = tmp_path / "plain_structure.pdb"
        shutil.copy2(CF_PDB, cf_plain)
        m_cf = Model(cf_plain, engine="colabfold", extra_files={"scores": CF_SCORES})
        assert m_cf.model_num is None

        cf_bad_rank = tmp_path / "protA__protB_unrelaxed_rank_abc_model_1.pdb"
        shutil.copy2(CF_PDB, cf_bad_rank)
        m_cf_bad = Model(cf_bad_rank, engine="colabfold", extra_files={"scores": CF_SCORES})
        assert m_cf_bad.model_num is None

        af3_plain = tmp_path / "plain_af3_structure.cif"
        shutil.copy2(AF3_CIF, af3_plain)
        m_af3 = Model(af3_plain, engine="af3", extra_files=dict(af3_model._extra_files))
        assert m_af3.model_num is None

        af3_bad_num = tmp_path / "fold_prot_model_abc.cif"
        shutil.copy2(AF3_CIF, af3_bad_num)
        m_af3_bad = Model(af3_bad_num, engine="af3", extra_files=dict(af3_model._extra_files))
        assert m_af3_bad.model_num is None

        boltz_plain = tmp_path / "plain_boltz_structure.cif"
        shutil.copy2(BOLTZ_CIF, boltz_plain)
        m_boltz = Model(boltz_plain, engine="boltz", extra_files=dict(boltz_model._extra_files))
        assert m_boltz.model_num is None

        boltz_bad_num = tmp_path / "prot_model_abc.cif"
        shutil.copy2(BOLTZ_CIF, boltz_bad_num)
        m_boltz_bad = Model(boltz_bad_num, engine="boltz", extra_files=dict(boltz_model._extra_files))
        assert m_boltz_bad.model_num is None


class TestAnchoredColabfoldHandling:
    def test_relaxed_pdb_with_unrelaxed_and_relaxed_in_protein_names(self, tmp_path):
        pdb = tmp_path / "unrelaxed_prot__relaxed_partner_relaxed_rank_001_alphafold2_multimer_v3_model_1.pdb"
        scores = tmp_path / "unrelaxed_prot__relaxed_partner_scores_rank_001_alphafold2_multimer_v3_model_1.json"
        shutil.copy2(CF_PDB, pdb)
        shutil.copy2(CF_SCORES, scores)

        m = Model(pdb, engine="colabfold")
        assert m.id == "unrelaxed_prot__relaxed_partner"
        assert m.model_num == 1
        assert (
            m._resolve_extra_files()["scores"].name
            == "unrelaxed_prot__relaxed_partner_scores_rank_001_alphafold2_multimer_v3_model_1.json"
        )


class TestMonomerSafetyAndValidationParity:
    def test_colabfold_monomer_missing_iptm_and_ptm(self, tmp_path):
        pdb = tmp_path / "mono_unrelaxed_rank_001_alphafold2_multimer_v3_model_1_seed_000.pdb"
        scores = tmp_path / "mono_scores_rank_001_alphafold2_multimer_v3_model_1_seed_000.json"
        shutil.copy2(CF_PDB, pdb)
        raw = json.loads(CF_SCORES.read_text())
        raw.pop("iptm", None)
        raw.pop("ptm", None)
        scores.write_text(json.dumps(raw))

        m = Model(pdb, engine="colabfold", is_complex=False)
        assert m.metrics.iptm is None
        assert m.metrics.ptm is None

    def test_colabfold_missing_pae_raises_key_error(self, tmp_path):
        pdb = tmp_path / "no_pae_unrelaxed_rank_001_alphafold2_multimer_v3_model_1_seed_000.pdb"
        scores = tmp_path / "no_pae_scores_rank_001_alphafold2_multimer_v3_model_1_seed_000.json"
        shutil.copy2(CF_PDB, pdb)
        raw = json.loads(CF_SCORES.read_text())
        raw.pop("pae", None)
        scores.write_text(json.dumps(raw))

        with pytest.raises(KeyError, match="pae"):
            Model(pdb, engine="colabfold")

    @pytest.mark.parametrize("pair_chains_mode", ["missing", "none"])
    def test_boltz_monomer_missing_pair_chains_iptm_ptm_iptm(self, tmp_path, pair_chains_mode):
        cif = tmp_path / f"mono_{pair_chains_mode}_model_0.cif"
        shutil.copy2(BOLTZ_CIF, cif)
        shutil.copy2(BOLTZ_PAE, tmp_path / f"pae_mono_{pair_chains_mode}_model_0.npz")
        shutil.copy2(BOLTZ_PLDDT, tmp_path / f"plddt_mono_{pair_chains_mode}_model_0.npz")
        shutil.copy2(BOLTZ_PDE, tmp_path / f"pde_mono_{pair_chains_mode}_model_0.npz")

        conf = json.loads(BOLTZ_CONF.read_text())
        if pair_chains_mode == "missing":
            conf.pop("pair_chains_iptm", None)
        else:
            conf["pair_chains_iptm"] = None
        conf.pop("ptm", None)
        conf.pop("iptm", None)
        (tmp_path / f"confidence_mono_{pair_chains_mode}_model_0.json").write_text(json.dumps(conf))

        m = Model(cif, engine="boltz", is_complex=False)
        assert m.metrics.iptm_chain_pair is None
        assert m.metrics.ptm is None
        assert m.metrics.iptm is None

    def test_boltz_pae_shape_mismatch_raises_value_error(self, tmp_path):
        cif = tmp_path / "bad_pae_model_0.cif"
        shutil.copy2(BOLTZ_CIF, cif)
        shutil.copy2(BOLTZ_BAD_PAE, tmp_path / "pae_bad_pae_model_0.npz")
        shutil.copy2(BOLTZ_PLDDT, tmp_path / "plddt_bad_pae_model_0.npz")
        shutil.copy2(BOLTZ_PDE, tmp_path / "pde_bad_pae_model_0.npz")
        shutil.copy2(BOLTZ_CONF, tmp_path / "confidence_bad_pae_model_0.json")

        with pytest.raises(ValueError, match=r"(?i)pae"):
            Model(cif, engine="boltz")

    def test_boltz_plddt_shape_mismatch_raises_value_error(self, tmp_path):
        cif = tmp_path / "bad_plddt_model_0.cif"
        shutil.copy2(BOLTZ_CIF, cif)
        shutil.copy2(BOLTZ_PAE, tmp_path / "pae_bad_plddt_model_0.npz")
        shutil.copy2(BOLTZ_BAD_PLDDT, tmp_path / "plddt_bad_plddt_model_0.npz")
        shutil.copy2(BOLTZ_PDE, tmp_path / "pde_bad_plddt_model_0.npz")
        shutil.copy2(BOLTZ_CONF, tmp_path / "confidence_bad_plddt_model_0.json")

        with pytest.raises(ValueError, match=r"(?i)plddt"):
            Model(cif, engine="boltz")

    def test_af3_missing_pae_raises_key_error(self, tmp_path):
        cif = tmp_path / "fold_no_pae_model_0.cif"
        shutil.copy2(AF3_CIF, cif)
        full_data = json.loads(AF3_FULL.read_text())
        full_data.pop("pae", None)
        (tmp_path / "fold_no_pae_full_data_0.json").write_text(json.dumps(full_data))
        shutil.copy2(AF3_SUMM, tmp_path / "fold_no_pae_summary_confidences_0.json")

        with pytest.raises(KeyError, match="pae"):
            Model(cif, engine="af3")

    def test_af3_chain_boundaries_by_atom_are_python_ints(self, af3_model):
        boundaries = af3_model.model_data.chain_boundaries_by_atom
        assert boundaries
        for start, end in boundaries.values():
            assert type(start) is int
            assert type(end) is int

    def test_af3_missing_ptm_iptm_returns_none(self, tmp_path):
        cif = tmp_path / "fold_no_conf_model_0.cif"
        shutil.copy2(AF3_CIF, cif)
        shutil.copy2(AF3_FULL, tmp_path / "fold_no_conf_full_data_0.json")
        (tmp_path / "fold_no_conf_summary_confidences_0.json").write_text(json.dumps({}))

        m = Model(cif, engine="af3")
        assert m.metrics.ptm is None
        assert m.metrics.iptm is None

    def test_af3_non_protein_hetatm_chain_does_not_crash(self, tmp_path):
        cif = tmp_path / "fold_with_ligand_model_0.cif"
        cif_text = AF3_CIF.read_text()
        hetatm_line = "HETATM 3521 ZN ZN . ZN Z 3 1 ? 0.000 0.000 0.000 1.00 90.00 1 Z 1 "
        assert cif_text.rstrip().endswith("#")
        cif.write_text(cif_text.rstrip()[:-1] + hetatm_line + "\n#\n")

        full_data = json.loads(AF3_FULL.read_text())
        full_data["token_chain_ids"].append("Z")
        full_data["atom_chain_ids"].append("Z")
        full_data["atom_plddts"].append(90.0)
        (tmp_path / "fold_with_ligand_full_data_0.json").write_text(json.dumps(full_data))
        shutil.copy2(AF3_SUMM, tmp_path / "fold_with_ligand_summary_confidences_0.json")

        m = Model(cif, engine="af3")
        assert m.model_data.chain_boundaries_by_res == {"A": (0, 249), "B": (250, 453)}
        assert "Z" not in m.model_data.chain_boundaries_by_res
        for start, end in m.model_data.chain_boundaries_by_atom.values():
            assert type(start) is int
            assert type(end) is int

    def test_boltz_non_protein_hetatm_chain_does_not_crash(self, tmp_path):
        cif = tmp_path / "with_ligand_model_0.cif"
        cif_text = BOLTZ_CIF.read_text()
        anchor = "ATOM 3518 C CE . MET 204 204 ? B 11.08400 10.74650 7.79210 1 2 B MET 47.354 1"
        hetatm_line = "HETATM 3519 ZN ZN . ZN 1 1 ? Z 0.00000 0.00000 0.00000 1 3 Z ZN 90.000 1"
        assert anchor in cif_text
        cif.write_text(cif_text.replace(anchor, f"{anchor}\n{hetatm_line}", 1))

        shutil.copy2(BOLTZ_PAE, tmp_path / "pae_with_ligand_model_0.npz")
        shutil.copy2(BOLTZ_PLDDT, tmp_path / "plddt_with_ligand_model_0.npz")
        shutil.copy2(BOLTZ_PDE, tmp_path / "pde_with_ligand_model_0.npz")
        shutil.copy2(BOLTZ_CONF, tmp_path / "confidence_with_ligand_model_0.json")

        m = Model(cif, engine="boltz")
        assert m.model_data.chain_boundaries_by_res == {"A": (0, 249), "B": (250, 453)}
        assert "Z" not in m.model_data.chain_boundaries_by_res
