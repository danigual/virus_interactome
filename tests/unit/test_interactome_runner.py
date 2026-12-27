"""Phase 7 — InteractomeRunner tests using mock filesystem structures."""

import json
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import yaml

import virus_interactome.interactome_runner as runner_mod
from virus_interactome.interactome_runner import InteractomeRunner
from virus_interactome.writer import InteractomeWriter


# ---------------------------------------------------------------------------
# Fixtures — mock directory structures
# ---------------------------------------------------------------------------

def _write_af3_job(input_dir: Path, name: str, sequences: list) -> Path:
    """Writes a single AF3 input JSON and returns the path."""
    job = {"name": name, "sequences": sequences}
    path = input_dir / f"{name}.json"
    path.write_text(json.dumps(job))
    return path


def _write_boltz_job(input_dir: Path, name: str, sequences: list) -> Path:
    """Writes a single Boltz2 input YAML and returns the path."""
    yaml_data = {
        "version": 1,
        "sequences": [
            {"protein": {"id": [chr(65 + i)], "sequence": s["proteinChain"]["sequence"]}}
            for i, s in enumerate(sequences)
        ],
    }
    path = input_dir / f"{name}.yaml"
    path.write_text(yaml.dump(yaml_data))
    return path


def _make_cif_outputs(output_dir: Path, name: str, count: int):
    """Creates empty CIF files to simulate completed model outputs."""
    job_dir = output_dir / name
    job_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        (job_dir / f"fold_model_{i}.cif").touch()


def _make_pdb_outputs(output_dir: Path, name: str, count: int):
    """Creates empty PDB files to simulate ColabFold outputs."""
    job_dir = output_dir / name
    job_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        (job_dir / f"{name}_rank_{i:03d}_model_{i+1}_seed_000.pdb").touch()


SEQS_AB = [
    {"proteinChain": {"sequence": "MKTAYIAK", "count": 1}},
    {"proteinChain": {"sequence": "GVALSKGE", "count": 1}},
]
SEQS_CD = [
    {"proteinChain": {"sequence": "LLKSDGQV", "count": 1}},
    {"proteinChain": {"sequence": "MKQLQKDL", "count": 2}},
]


@pytest.fixture
def af3_dirs(tmp_path):
    """AF3 input/output directory pair with 2 jobs."""
    inp = tmp_path / "af3_input"
    out = tmp_path / "af3_output"
    inp.mkdir()
    _write_af3_job(inp, "ProtA__ProtB", SEQS_AB)
    _write_af3_job(inp, "ProtC__ProtD", SEQS_CD)
    return inp, out


@pytest.fixture
def boltz_dirs(tmp_path):
    """Boltz2 input/output directory pair with 2 jobs."""
    inp = tmp_path / "boltz_input"
    out = tmp_path / "boltz_output"
    inp.mkdir()
    _write_boltz_job(inp, "ProtA__ProtB", SEQS_AB)
    _write_boltz_job(inp, "ProtC__ProtD", SEQS_CD)
    return inp, out


@pytest.fixture
def colabfold_dirs(tmp_path):
    """ColabFold input/output directory pair with 2 jobs."""
    inp = tmp_path / "cf_input"
    out = tmp_path / "cf_output"
    inp.mkdir()
    (inp / "ProtA__ProtB.fasta").write_text(">ProtA__ProtB\nMKTAYIAK:GVALSKGE\n")
    (inp / "ProtC__ProtD.fasta").write_text(">ProtC__ProtD\nLLKSDGQV:MKQLQKDL\n")
    return inp, out


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------

class TestRunnerInit:
    def test_init_af3(self, af3_dirs):
        inp, out = af3_dirs
        runner = InteractomeRunner(str(inp), str(out), mode="af3")
        assert runner.mode == "af3"
        assert len(runner.inputs) == 2
        assert runner.output_dir.exists()

    def test_init_boltz2(self, boltz_dirs):
        inp, out = boltz_dirs
        runner = InteractomeRunner(str(inp), str(out), mode="boltz2")
        assert runner.mode == "boltz2"
        assert len(runner.inputs) == 2

    def test_init_colabfold(self, colabfold_dirs):
        inp, out = colabfold_dirs
        runner = InteractomeRunner(str(inp), str(out), mode="colabfold")
        assert runner.mode == "colabfold"
        assert len(runner.inputs) == 2

    def test_invalid_mode_raises(self, af3_dirs):
        inp, out = af3_dirs
        with pytest.raises(ValueError, match="invalid"):
            InteractomeRunner(str(inp), str(out), mode="rosetta")

    def test_missing_input_dir_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            InteractomeRunner(str(tmp_path / "nonexistent"), str(tmp_path / "out"))

    def test_output_dir_created(self, af3_dirs):
        inp, out = af3_dirs
        assert not out.exists()
        InteractomeRunner(str(inp), str(out), mode="af3")
        assert out.exists()

    @pytest.mark.parametrize("raw_mode,expected_mode", [
        ("AF3", "af3"),
        ("boltz", "boltz2"),
        ("BOLTZ", "boltz2"),
        ("Boltz2", "boltz2"),
        ("ColabFold", "colabfold"),
    ])
    def test_case_insensitive_mode_and_boltz_alias(
        self, af3_dirs, boltz_dirs, colabfold_dirs, raw_mode, expected_mode,
    ):
        dirs = {"af3": af3_dirs, "boltz2": boltz_dirs, "colabfold": colabfold_dirs}[expected_mode]
        inp, out = dirs
        runner = InteractomeRunner(str(inp), str(out), mode=raw_mode)
        assert runner.mode == expected_mode


# ---------------------------------------------------------------------------
# check_run — AF3
# ---------------------------------------------------------------------------

class TestCheckRunAF3:
    def test_all_pending_no_outputs(self, af3_dirs):
        inp, out = af3_dirs
        runner = InteractomeRunner(str(inp), str(out), mode="af3")
        df = runner.status
        assert len(df) == 2
        assert (df["status"] == "PENDING").all()
        assert (df["num_models"] == 0).all()

    def test_empty_output_dir_is_failed(self, af3_dirs):
        inp, out = af3_dirs
        (out / "ProtA__ProtB").mkdir(parents=True)  # exists, 0 CIFs -> FAILED
        # ProtC__ProtD dir does not exist -> PENDING
        runner = InteractomeRunner(str(inp), str(out), mode="af3")
        df = runner.status
        row_ab = df[df["PPI"] == "ProtA__ProtB"].iloc[0]
        row_cd = df[df["PPI"] == "ProtC__ProtD"].iloc[0]
        assert row_ab["status"] == "FAILED"
        assert row_ab["num_models"] == 0
        assert row_cd["status"] == "PENDING"
        assert row_cd["num_models"] == 0

    def test_all_completed(self, af3_dirs):
        inp, out = af3_dirs
        out.mkdir(parents=True, exist_ok=True)
        _make_cif_outputs(out, "ProtA__ProtB", 10)
        _make_cif_outputs(out, "ProtC__ProtD", 10)
        runner = InteractomeRunner(str(inp), str(out), mode="af3")
        df = runner.status
        assert (df["status"] == "COMPLETED").all()

    def test_partial_running(self, af3_dirs):
        inp, out = af3_dirs
        out.mkdir(parents=True, exist_ok=True)
        _make_cif_outputs(out, "ProtA__ProtB", 5)  # < 10 expected
        runner = InteractomeRunner(str(inp), str(out), mode="af3")
        df = runner.status
        row = df[df["PPI"] == "ProtA__ProtB"].iloc[0]
        assert row["status"] == "RUNNING"

    def test_mixed_statuses(self, af3_dirs):
        inp, out = af3_dirs
        out.mkdir(parents=True, exist_ok=True)
        _make_cif_outputs(out, "ProtA__ProtB", 10)  # COMPLETED
        # ProtC__ProtD has no output dir → PENDING
        runner = InteractomeRunner(str(inp), str(out), mode="af3")
        df = runner.status
        completed = df[df["status"] == "COMPLETED"]
        pending = df[df["status"] == "PENDING"]
        assert len(completed) == 1
        assert len(pending) == 1

    def test_custom_expected_models(self, af3_dirs):
        inp, out = af3_dirs
        out.mkdir(parents=True, exist_ok=True)
        _make_cif_outputs(out, "ProtA__ProtB", 3)
        runner = InteractomeRunner(str(inp), str(out), mode="af3")
        df = runner.check_run(expected_models=3)
        row = df[df["PPI"] == "ProtA__ProtB"].iloc[0]
        assert row["status"] == "COMPLETED"

    def test_chain_and_residue_counts(self, af3_dirs):
        inp, out = af3_dirs
        runner = InteractomeRunner(str(inp), str(out), mode="af3")
        df = runner.status
        row_ab = df[df["PPI"] == "ProtA__ProtB"].iloc[0]
        assert row_ab["num_chain"] == 2  # 1 + 1
        assert row_ab["num_aa"] == 16    # 8 + 8
        row_cd = df[df["PPI"] == "ProtC__ProtD"].iloc[0]
        assert row_cd["num_chain"] == 3  # 1 + 2
        assert row_cd["num_aa"] == 24    # 8 + 8*2

    def test_status_is_categorical_sorted(self, af3_dirs):
        inp, out = af3_dirs
        out.mkdir(parents=True, exist_ok=True)
        _make_cif_outputs(out, "ProtA__ProtB", 10)
        runner = InteractomeRunner(str(inp), str(out), mode="af3")
        df = runner.status
        # PENDING should come before COMPLETED
        statuses = df["status"].tolist()
        assert statuses[0] == "PENDING"
        assert statuses[-1] == "COMPLETED"

    def test_four_state_categorical_sorting(self, tmp_path):
        inp = tmp_path / "af3_in"
        out = tmp_path / "af3_out"
        inp.mkdir()
        _write_af3_job(inp, "Job_Completed", SEQS_AB)
        _write_af3_job(inp, "Job_Pending", SEQS_AB)
        _write_af3_job(inp, "Job_Running", SEQS_AB)
        _write_af3_job(inp, "Job_Failed", SEQS_AB)

        _make_cif_outputs(out, "Job_Completed", 10)
        _make_cif_outputs(out, "Job_Running", 4)
        (out / "Job_Failed").mkdir(parents=True)
        # Job_Pending output dir intentionally absent

        runner = InteractomeRunner(str(inp), str(out), mode="af3")
        assert runner.status["status"].tolist() == [
            "FAILED", "RUNNING", "PENDING", "COMPLETED",
        ]

    def test_af3_sanitised_name_fallback_on_linux(self, tmp_path):
        inp = tmp_path / "af3_in"
        out = tmp_path / "af3_out"
        inp.mkdir()
        jobs = [
            ("AdV5_E1A E1B/19K", "adv5_e1a_e1b19k", 10, "COMPLETED"),
            ("AdV5_Hexon (Chain A)", "adv5_hexon_chain_a", 4, "RUNNING"),
            ("AdV5_pIX-1.2/Knob", "adv5_pix-1.2knob", 0, "FAILED"),
            ("AdV5_Penton Base", None, 0, "PENDING"),
        ]
        for idx, (job_name, san_dir, n_cifs, _) in enumerate(jobs):
            (inp / f"af3_special_{idx}.json").write_text(
                json.dumps({"name": job_name, "sequences": SEQS_AB})
            )
            if san_dir is not None:
                if n_cifs > 0:
                    _make_cif_outputs(out, san_dir, n_cifs)
                else:
                    (out / san_dir).mkdir(parents=True, exist_ok=True)

        runner = InteractomeRunner(str(inp), str(out), mode="af3")
        df = runner.status
        for job_name, _, expected_models, expected_status in jobs:
            row = df[df["PPI"] == job_name].iloc[0]
            assert row["status"] == expected_status, f"{job_name}: expected {expected_status}, got {row['status']}"
            assert row["num_models"] == expected_models


# ---------------------------------------------------------------------------
# check_run — Boltz2
# ---------------------------------------------------------------------------

class TestCheckRunBoltz:
    def test_all_completed_boltz(self, boltz_dirs):
        inp, out = boltz_dirs
        out.mkdir(parents=True, exist_ok=True)
        _make_cif_outputs(out, "ProtA__ProtB", 5)
        _make_cif_outputs(out, "ProtC__ProtD", 5)
        runner = InteractomeRunner(str(inp), str(out), mode="boltz2")
        df = runner.status
        assert (df["status"] == "COMPLETED").all()

    def test_all_pending_boltz(self, boltz_dirs):
        inp, out = boltz_dirs
        runner = InteractomeRunner(str(inp), str(out), mode="boltz2")
        assert (runner.status["status"] == "PENDING").all()

    def test_empty_output_dir_is_failed_boltz(self, boltz_dirs):
        inp, out = boltz_dirs
        (out / "ProtA__ProtB").mkdir(parents=True)
        runner = InteractomeRunner(str(inp), str(out), mode="boltz2")
        df = runner.status
        assert df.loc[df["PPI"] == "ProtA__ProtB", "status"].iloc[0] == "FAILED"
        assert df.loc[df["PPI"] == "ProtC__ProtD", "status"].iloc[0] == "PENDING"


# ---------------------------------------------------------------------------
# check_colabfold_run
# ---------------------------------------------------------------------------

class TestCheckColabfoldRun:
    def test_all_completed(self, colabfold_dirs):
        inp, out = colabfold_dirs
        out.mkdir(parents=True, exist_ok=True)
        _make_pdb_outputs(out, "ProtA__ProtB", 5)
        _make_pdb_outputs(out, "ProtC__ProtD", 5)
        runner = InteractomeRunner(str(inp), str(out), mode="colabfold")
        df = runner.status
        assert (df["status"] == "COMPLETED").all()

    def test_all_pending(self, colabfold_dirs):
        inp, out = colabfold_dirs
        runner = InteractomeRunner(str(inp), str(out), mode="colabfold")
        assert (runner.status["status"] == "PENDING").all()

    def test_empty_output_dir_is_failed(self, colabfold_dirs):
        inp, out = colabfold_dirs
        (out / "ProtA__ProtB").mkdir(parents=True)
        runner = InteractomeRunner(str(inp), str(out), mode="colabfold")
        df = runner.status
        assert df.loc[df["PPI"] == "ProtA__ProtB", "status"].iloc[0] == "FAILED"
        assert df.loc[df["PPI"] == "ProtA__ProtB", "num_models"].iloc[0] == 0
        assert df.loc[df["PPI"] == "ProtC__ProtD", "status"].iloc[0] == "PENDING"

    def test_partial_running(self, colabfold_dirs):
        inp, out = colabfold_dirs
        out.mkdir(parents=True, exist_ok=True)
        _make_pdb_outputs(out, "ProtA__ProtB", 3)  # < 5 expected
        runner = InteractomeRunner(str(inp), str(out), mode="colabfold")
        df = runner.status
        row = df[df["PPI"] == "ProtA__ProtB"].iloc[0]
        assert row["status"] == "RUNNING"

    def test_four_state_categorical_sorting_colabfold(self, tmp_path):
        inp = tmp_path / "cf_in"
        out = tmp_path / "cf_out"
        inp.mkdir()
        for name in ("Job_Completed", "Job_Pending", "Job_Running", "Job_Failed"):
            (inp / f"{name}.fasta").write_text(f">{name}\nMKTAY:GVALS\n")

        _make_pdb_outputs(out, "Job_Completed", 5)
        _make_pdb_outputs(out, "Job_Running", 2)
        (out / "Job_Failed").mkdir(parents=True)

        runner = InteractomeRunner(str(inp), str(out), mode="colabfold")
        assert runner.status["status"].tolist() == [
            "FAILED", "RUNNING", "PENDING", "COMPLETED",
        ]

    def test_check_run_delegates_to_colabfold(self, colabfold_dirs):
        inp, out = colabfold_dirs
        _make_pdb_outputs(out, "ProtA__ProtB", 5)
        runner = InteractomeRunner(str(inp), str(out), mode="colabfold")
        df = runner.check_run()
        assert df.loc[df["PPI"] == "ProtA__ProtB", "status"].iloc[0] == "COMPLETED"
        assert df.loc[df["PPI"] == "ProtC__ProtD", "status"].iloc[0] == "PENDING"

        df_custom = runner.check_run(expected_models=6)
        assert df_custom.loc[df_custom["PPI"] == "ProtA__ProtB", "status"].iloc[0] == "RUNNING"

    def test_one_based_ranks_completed(self, colabfold_dirs):
        inp, out = colabfold_dirs
        job_dir = out / "ProtA__ProtB"
        job_dir.mkdir(parents=True)
        for rank in range(1, 6):
            (
                job_dir
                / f"ProtA__ProtB_unrelaxed_rank_{rank:03d}_alphafold2_multimer_v3_model_{rank}_seed_000.pdb"
            ).touch()
        runner = InteractomeRunner(str(inp), str(out), mode="colabfold")
        row = runner.status[runner.status["PPI"] == "ProtA__ProtB"].iloc[0]
        assert row["num_models"] == 5
        assert row["status"] == "COMPLETED"

    def test_deduplicates_unrelaxed_and_relaxed_by_rank(self, colabfold_dirs):
        """3 unrelaxed + 2 relaxed = 5 PDB files, but only 3 unique ranks -> RUNNING."""
        inp, out = colabfold_dirs
        job_dir = out / "ProtA__ProtB"
        job_dir.mkdir(parents=True)
        for rank in (1, 2, 3):
            (
                job_dir
                / f"ProtA__ProtB_unrelaxed_rank_{rank:03d}_alphafold2_multimer_v3_model_{rank}_seed_000.pdb"
            ).touch()
        for rank in (1, 2):
            (
                job_dir
                / f"ProtA__ProtB_relaxed_rank_{rank:03d}_alphafold2_multimer_v3_model_{rank}_seed_000.pdb"
            ).touch()

        runner = InteractomeRunner(str(inp), str(out), mode="colabfold")
        row = runner.status[runner.status["PPI"] == "ProtA__ProtB"].iloc[0]
        assert row["num_models"] == 3
        assert row["status"] == "RUNNING"

    def test_no_inputs_uses_output_dirs(self, tmp_path):
        """When no FASTA inputs exist, job names are derived from output subdirs."""
        inp = tmp_path / "empty_input"
        out = tmp_path / "cf_out"
        inp.mkdir()
        out.mkdir()
        _make_pdb_outputs(out, "JobX", 5)
        runner = InteractomeRunner(str(inp), str(out), mode="colabfold")
        df = runner.status
        assert len(df) == 1
        assert df.iloc[0]["PPI"] == "JobX"
        assert df.iloc[0]["status"] == "COMPLETED"


# ---------------------------------------------------------------------------
# write_status
# ---------------------------------------------------------------------------

class TestWriteStatus:
    def test_default_path(self, af3_dirs):
        inp, out = af3_dirs
        runner = InteractomeRunner(str(inp), str(out), mode="af3")
        runner.write_status()
        csv_path = inp / "JOB_STATUS.csv"
        assert csv_path.exists()
        df = pd.read_csv(csv_path)
        assert "PPI" in df.columns
        assert "status" in df.columns
        assert len(df) == 2

    def test_custom_path(self, af3_dirs, tmp_path):
        inp, out = af3_dirs
        runner = InteractomeRunner(str(inp), str(out), mode="af3")
        custom = tmp_path / "custom_status.csv"
        runner.write_status(file_name=str(custom))
        assert custom.exists()

    def test_update_flag(self, af3_dirs):
        inp, out = af3_dirs
        out.mkdir(parents=True, exist_ok=True)
        runner = InteractomeRunner(str(inp), str(out), mode="af3")
        assert (runner.status["status"] == "PENDING").all()
        # Now add outputs and update
        _make_cif_outputs(out, "ProtA__ProtB", 10)
        runner.write_status(update=True)
        csv_path = inp / "JOB_STATUS.csv"
        df = pd.read_csv(csv_path)
        assert (df.loc[df["PPI"] == "ProtA__ProtB", "status"] == "COMPLETED").all()

    def test_update_flag_colabfold(self, colabfold_dirs):
        inp, out = colabfold_dirs
        runner = InteractomeRunner(str(inp), str(out), mode="colabfold")
        assert (runner.status["status"] == "PENDING").all()
        _make_pdb_outputs(out, "ProtA__ProtB", 5)
        runner.write_status(update=True)
        csv_path = inp / "JOB_STATUS.csv"
        assert csv_path.exists()
        df = pd.read_csv(csv_path)
        assert df.loc[df["PPI"] == "ProtA__ProtB", "status"].iloc[0] == "COMPLETED"
        assert df.loc[df["PPI"] == "ProtC__ProtD", "status"].iloc[0] == "PENDING"

    def test_update_flag_boltz_alias_with_path(self, boltz_dirs, tmp_path):
        inp, out = boltz_dirs
        runner = InteractomeRunner(str(inp), str(out), mode="boltz")
        assert runner.mode == "boltz2"
        assert (runner.status["status"] == "PENDING").all()
        _make_cif_outputs(out, "ProtA__ProtB", 5)
        custom_csv = tmp_path / "boltz_alias_status.csv"  # Path object, not str
        runner.write_status(file_name=custom_csv, update=True)
        assert custom_csv.exists()
        df = pd.read_csv(custom_csv)
        assert df.loc[df["PPI"] == "ProtA__ProtB", "status"].iloc[0] == "COMPLETED"
        assert df.loc[df["PPI"] == "ProtC__ProtD", "status"].iloc[0] == "PENDING"


# ---------------------------------------------------------------------------
# write_missing_jobs
# ---------------------------------------------------------------------------

class TestWriteMissingJobs:
    def test_copies_failed_inputs(self, af3_dirs):
        inp, out = af3_dirs
        runner = InteractomeRunner(str(inp), str(out), mode="af3")
        missing_dir = inp.parent / "input_missing"
        runner.write_missing_jobs()
        assert missing_dir.exists()
        copied = list(missing_dir.glob("*.json"))
        assert len(copied) == 2  # Both jobs are PENDING

    def test_copies_to_custom_path(self, af3_dirs, tmp_path):
        inp, out = af3_dirs
        runner = InteractomeRunner(str(inp), str(out), mode="af3")
        custom = tmp_path / "my_missing"
        runner.write_missing_jobs(output_path=str(custom))
        assert custom.exists()
        assert len(list(custom.glob("*.json"))) == 2

    def test_no_missing_when_all_completed(self, af3_dirs):
        inp, out = af3_dirs
        out.mkdir(parents=True, exist_ok=True)
        _make_cif_outputs(out, "ProtA__ProtB", 10)
        _make_cif_outputs(out, "ProtC__ProtD", 10)
        runner = InteractomeRunner(str(inp), str(out), mode="af3")
        missing_dir = inp.parent / "input_missing"
        runner.write_missing_jobs()
        # Directory may or may not be created, but no files should exist
        if missing_dir.exists():
            assert len(list(missing_dir.glob("*.json"))) == 0

    def test_boltz_copies_yaml(self, boltz_dirs):
        inp, out = boltz_dirs
        runner = InteractomeRunner(str(inp), str(out), mode="boltz2")
        runner.write_missing_jobs()
        missing_dir = inp.parent / "input_missing"
        assert len(list(missing_dir.glob("*.yaml"))) == 2

    def test_colabfold_fasta_copies_incomplete_skips_completed(self, tmp_path):
        inp = tmp_path / "cf_in"
        out = tmp_path / "cf_out"
        inp.mkdir()
        for name in ("Job_Done", "Job_Pending", "Job_Failed", "Job_Running"):
            (inp / f"{name}.fasta").write_text(f">{name}\nMKTAY:GVALS\n")

        _make_pdb_outputs(out, "Job_Done", 5)
        (out / "Job_Failed").mkdir(parents=True)
        _make_pdb_outputs(out, "Job_Running", 2)

        runner = InteractomeRunner(str(inp), str(out), mode="colabfold")
        missing_dir = tmp_path / "cf_missing"
        runner.write_missing_jobs(output_path=str(missing_dir))
        copied = {p.name for p in missing_dir.glob("*.fasta")}
        assert copied == {"Job_Pending.fasta", "Job_Failed.fasta", "Job_Running.fasta"}

    def test_colabfold_csv_batch_mode_warns_and_copies_zero(self, tmp_path, caplog):
        inp = tmp_path / "cf_csv_in"
        out = tmp_path / "cf_csv_out"
        inp.mkdir()
        (inp / "colabfold_input.csv").write_text("id,sequence\nJobPartial,MKTAY:GVALS\n")
        _make_pdb_outputs(out, "JobPartial", 2)  # incomplete subdir, no .fasta inputs

        runner = InteractomeRunner(str(inp), str(out), mode="colabfold")
        assert runner.inputs == []
        missing_dir = tmp_path / "cf_csv_missing"
        with caplog.at_level(logging.WARNING):
            runner.write_missing_jobs(output_path=str(missing_dir))
        assert any(
            r.levelno >= logging.WARNING
            and "requires per-job fasta inputs" in r.message.lower()
            for r in caplog.records
        )
        assert not missing_dir.exists()

    def test_roundtrip_writer_to_runner_af3(self, tmp_path):
        fasta = tmp_path / "prot.fasta"
        fasta.write_text(">P1\nMKTAYIAK\n>P2\nGVALSKGE\n>P3\nLLKSDGQV\n")
        inp = tmp_path / "af3_in"
        out = tmp_path / "af3_out"
        w = InteractomeWriter(fasta)
        metas = w.write_interactome_jobs("af3", str(inp), mode="intra_pairs")
        assert len(metas) == 3
        assert all(Path(m["file_path"]).name.startswith("af3_") for m in metas)

        # Complete the first job (AF3 lowercases output dir on Linux)
        completed_name = metas[0]["name"]
        _make_cif_outputs(out, completed_name.lower(), 10)

        runner = InteractomeRunner(str(inp), str(out), mode="af3")
        assert (runner.status["status"] == "COMPLETED").sum() == 1
        assert (runner.status["status"] == "PENDING").sum() == 2

        missing_dir = tmp_path / "af3_missing"
        runner.write_missing_jobs(output_path=str(missing_dir))
        copied = {p.name for p in missing_dir.glob("*.json")}
        expected_missing = {Path(m["file_path"]).name for m in metas[1:]}
        assert copied == expected_missing

    def test_roundtrip_writer_to_runner_boltz2(self, tmp_path):
        fasta = tmp_path / "prot.fasta"
        fasta.write_text(">P1\nMKTAYIAK\n>P2\nGVALSKGE\n>P3\nLLKSDGQV\n")
        inp = tmp_path / "boltz_in"
        out = tmp_path / "boltz_out"
        w = InteractomeWriter(fasta)
        metas = w.write_interactome_jobs("boltz2", str(inp), mode="intra_pairs")
        assert len(metas) == 3
        assert all(Path(m["file_path"]).name.startswith("boltz2_") for m in metas)

        runner_initial = InteractomeRunner(str(inp), str(out), mode="boltz2")
        assert len(runner_initial.status) == 3
        completed_ppi = runner_initial.status["PPI"].iloc[0]
        _make_cif_outputs(out, completed_ppi, 5)

        runner = InteractomeRunner(str(inp), str(out), mode="boltz2")
        assert (runner.status["status"] == "COMPLETED").sum() == 1
        assert (runner.status["status"] == "PENDING").sum() == 2

        missing_dir = tmp_path / "boltz_missing"
        runner.write_missing_jobs(output_path=str(missing_dir))
        copied = {p.name for p in missing_dir.glob("*.yaml")}
        all_written = {Path(m["file_path"]).name for m in metas}
        assert len(copied) == 2
        assert copied.issubset(all_written)
        completed_file = next(
            Path(m["file_path"]).name
            for m in metas
            if Path(m["file_path"]).stem == completed_ppi or m["name"] == completed_ppi
        )
        assert completed_file not in copied

    def test_multijob_af3_batch_json_copied_once(self, tmp_path):
        inp = tmp_path / "batch_in"
        out = tmp_path / "batch_out"
        inp.mkdir()
        batch_jobs = [
            {"name": "BatchA__B", "sequences": SEQS_AB},
            {"name": "BatchC__D", "sequences": SEQS_CD},
        ]
        (inp / "batch.json").write_text(json.dumps(batch_jobs))

        runner = InteractomeRunner(str(inp), str(out), mode="af3")
        assert len(runner.status) == 2
        assert (runner.status["status"] == "PENDING").all()

        missing_dir = tmp_path / "batch_missing"
        runner.write_missing_jobs(output_path=str(missing_dir))
        copied = list(missing_dir.glob("*.json"))
        assert len(copied) == 1
        assert copied[0].name == "batch.json"

    def test_preserves_original_filenames_and_accepts_path_output(self, tmp_path):
        # AF3: source file is af3_ProtA__ProtB.json while internal job name is ProtA__ProtB
        af3_in = tmp_path / "af3_in"
        af3_out = tmp_path / "af3_out"
        af3_in.mkdir()
        af3_src = af3_in / "af3_ProtA__ProtB.json"
        af3_payload = json.dumps({"name": "ProtA__ProtB", "sequences": SEQS_AB})
        af3_src.write_text(af3_payload)

        af3_missing = tmp_path / "af3_missing_path"  # Path object (not str)
        af3_missing.mkdir()
        sentinel = af3_missing / "keep.txt"
        sentinel.write_text("do not delete")

        af3_runner = InteractomeRunner(str(af3_in), str(af3_out), mode="af3")
        af3_runner.write_missing_jobs(output_path=af3_missing)
        # Re-running against existing Path output_path must not crash or erase unrelated files
        af3_runner.write_missing_jobs(output_path=af3_missing)

        copied_af3 = af3_missing / "af3_ProtA__ProtB.json"
        assert copied_af3.exists()
        assert not (af3_missing / "ProtA__ProtB.json").exists()
        assert copied_af3.read_text() == af3_payload
        assert sentinel.read_text() == "do not delete"

        # Boltz2: source file is boltz2_ProtA__ProtB.yaml
        boltz_in = tmp_path / "boltz_in"
        boltz_out = tmp_path / "boltz_out"
        boltz_in.mkdir()
        boltz_src = boltz_in / "boltz2_ProtA__ProtB.yaml"
        boltz_payload = yaml.dump({
            "version": 1,
            "sequences": [
                {"protein": {"id": ["A"], "sequence": "MKTAYIAK"}},
                {"protein": {"id": ["B"], "sequence": "GVALSKGE"}},
            ],
        })
        boltz_src.write_text(boltz_payload)

        boltz_missing = tmp_path / "boltz_missing_path"  # Path object (not str)
        boltz_runner = InteractomeRunner(str(boltz_in), str(boltz_out), mode="boltz2")
        boltz_runner.write_missing_jobs(output_path=boltz_missing)

        copied_boltz = boltz_missing / "boltz2_ProtA__ProtB.yaml"
        assert copied_boltz.exists()
        assert copied_boltz.read_text() == boltz_payload


# ---------------------------------------------------------------------------
# _build_colabfold_command (static method)
# ---------------------------------------------------------------------------

class TestBuildColabfoldCommand:
    def test_basic_command(self):
        cmd = InteractomeRunner._build_colabfold_command(
            colabfold_bin="colabfold_batch",
            num_recycle=3, num_models=5, model_order="1,2,3,4,5",
            amber=True, templates=True, use_gpu_relax=True,
            random_seed=42, extra_flags=[],
        )
        assert cmd[0] == "colabfold_batch"
        assert "--num-recycle" in cmd
        assert "3" in cmd
        assert "--amber" in cmd
        assert "--templates" in cmd
        assert "--use-gpu-relax" in cmd
        assert "--random-seed" in cmd
        assert "42" in cmd

    def test_no_amber_no_templates(self):
        cmd = InteractomeRunner._build_colabfold_command(
            colabfold_bin="cf", num_recycle=1, num_models=3,
            model_order="1,2,3", amber=False, templates=False,
            use_gpu_relax=False, random_seed=0, extra_flags=["--custom"],
        )
        assert "--amber" not in cmd
        assert "--templates" not in cmd
        assert "--use-gpu-relax" not in cmd
        assert "--custom" in cmd

    def test_extra_flags_appended(self):
        cmd = InteractomeRunner._build_colabfold_command(
            colabfold_bin="cf", num_recycle=1, num_models=1,
            model_order="1", amber=False, templates=False,
            use_gpu_relax=False, random_seed=0,
            extra_flags=["--msa-mode", "single_sequence"],
        )
        assert "--msa-mode" in cmd
        assert "single_sequence" in cmd

    def test_use_gpu_relax_omitted_when_amber_false(self):
        cmd = InteractomeRunner._build_colabfold_command(
            colabfold_bin="colabfold_batch",
            num_recycle=3, num_models=5, model_order="1,2,3,4,5",
            amber=False, templates=False, use_gpu_relax=True,
            random_seed=0, extra_flags=[],
        )
        assert "--amber" not in cmd
        assert "--use-gpu-relax" not in cmd

    def test_use_gpu_relax_included_when_amber_true(self):
        cmd = InteractomeRunner._build_colabfold_command(
            colabfold_bin="colabfold_batch",
            num_recycle=3, num_models=5, model_order="1,2,3,4,5",
            amber=True, templates=False, use_gpu_relax=True,
            random_seed=0, extra_flags=[],
        )
        assert "--amber" in cmd
        assert "--use-gpu-relax" in cmd


# ---------------------------------------------------------------------------
# _run_single_colabfold_job — dry_run mode only (no real subprocess)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# check_colabfold_run — edge cases
# ---------------------------------------------------------------------------

class TestCheckColabfoldRunEdge:
    def test_empty_dirs_returns_empty_df(self, tmp_path):
        """No inputs and no output subdirs → empty DataFrame."""
        inp = tmp_path / "empty_in"
        out = tmp_path / "empty_out"
        inp.mkdir()
        out.mkdir()
        runner = InteractomeRunner(str(inp), str(out), mode="colabfold")
        df = runner.status
        assert len(df) == 0
        assert "PPI" in df.columns

    def test_relaxed_pdb_fallback_without_rank(self, tmp_path):
        """When PDBs lack _rank_(\\d+), fallback deduplicates relaxed/unrelaxed pairs per model."""
        inp = tmp_path / "cf_in"
        out = tmp_path / "cf_out"
        inp.mkdir()
        (inp / "JobX.fasta").write_text(">JobX\nAAAA\n")
        (inp / "JobY.fasta").write_text(">JobY\nGGGG\n")

        job_x_dir = out / "JobX"
        job_x_dir.mkdir(parents=True)
        for i in range(1, 6):
            (job_x_dir / f"JobX_relaxed_model_{i}.pdb").touch()
            (job_x_dir / f"JobX_unrelaxed_model_{i}.pdb").touch()

        job_y_dir = out / "JobY"
        job_y_dir.mkdir(parents=True)
        for i in range(1, 4):
            (job_y_dir / f"JobY_relaxed_model_{i}.pdb").touch()
            (job_y_dir / f"JobY_unrelaxed_model_{i}.pdb").touch()

        runner = InteractomeRunner(str(inp), str(out), mode="colabfold")
        row_x = runner.status[runner.status["PPI"] == "JobX"].iloc[0]
        assert row_x["num_models"] == 5
        assert row_x["status"] == "COMPLETED"

        row_y = runner.status[runner.status["PPI"] == "JobY"].iloc[0]
        assert row_y["num_models"] == 3
        assert row_y["status"] == "RUNNING"


class TestWriteMissingJobsSourceMissing:
    def test_source_file_not_found_logs_error(self, tmp_path, caplog):
        """Line 1237: logs error when source input file is absent from input_dir."""
        import logging
        caplog.set_level(logging.ERROR)
        inp = tmp_path / "inp"
        out = tmp_path / "out"
        inp.mkdir()
        # Runner whose status reports a FAILED job but no .json exists for it
        runner = InteractomeRunner.__new__(InteractomeRunner)
        runner.input_dir = inp
        runner.output_dir = out
        runner.mode = "af3"
        runner.inputs = []
        runner.status = pd.DataFrame({"PPI": ["Ghost__Job"], "status": ["FAILED"]})
        missing_dir = tmp_path / "missing"
        runner.write_missing_jobs(output_path=str(missing_dir))
        assert "Source file not found" in caplog.text
        # No file should have been copied
        assert len(list(missing_dir.glob("*.json"))) == 0


class TestRequeueMissingJobsEdge:
    def test_empty_status_warns(self, tmp_path, caplog):
        """write_missing_jobs logs warning and returns when status is None."""
        import logging
        caplog.set_level(logging.WARNING)
        inp = tmp_path / "inp"
        out = tmp_path / "out"
        inp.mkdir()
        runner = InteractomeRunner.__new__(InteractomeRunner)
        runner.input_dir = inp
        runner.output_dir = out
        runner.mode = "af3"
        runner.inputs = []
        runner.status = None
        runner.write_missing_jobs()
        assert "empty" in caplog.text.lower() or "Status" in caplog.text

    def test_empty_df_status_warns(self, tmp_path, caplog):
        """write_missing_jobs logs warning when status is empty DataFrame."""
        import logging
        caplog.set_level(logging.WARNING)
        inp = tmp_path / "inp"
        out = tmp_path / "out"
        inp.mkdir()
        runner = InteractomeRunner.__new__(InteractomeRunner)
        runner.input_dir = inp
        runner.output_dir = out
        runner.mode = "af3"
        runner.inputs = []
        runner.status = pd.DataFrame()
        runner.write_missing_jobs()
        assert "empty" in caplog.text.lower() or "Status" in caplog.text


class TestRunColabfoldCsv:
    def test_missing_csv_raises(self, tmp_path):
        """run_colabfold_csv raises FileNotFoundError for missing CSV."""
        inp = tmp_path / "inp"
        out = tmp_path / "out"
        inp.mkdir()
        runner = InteractomeRunner.__new__(InteractomeRunner)
        runner.input_dir = inp
        runner.output_dir = out
        runner.mode = "colabfold"
        with pytest.raises(FileNotFoundError, match="not found"):
            runner.run_colabfold_csv(str(tmp_path / "missing.csv"), str(out))

    def test_csv_dry_run(self, tmp_path):
        """run_colabfold_csv in dry_run mode returns without subprocess."""
        inp = tmp_path / "inp"
        out = tmp_path / "out"
        inp.mkdir()
        csv = tmp_path / "batch.csv"
        csv.write_text("id,sequence\ntest,AAAA\n")
        runner = InteractomeRunner.__new__(InteractomeRunner)
        runner.input_dir = inp
        runner.output_dir = out
        runner.mode = "colabfold"
        result = runner.run_colabfold_csv(str(csv), str(out), dry_run=True)
        assert result["status"] == "DRY_RUN"
        assert result["returncode"] == 0


class TestRunSingleColabfoldJobMocked:
    def test_failed_subprocess(self, tmp_path):
        """Non-zero returncode yields FAILED status."""
        from unittest.mock import patch, MagicMock
        fasta = tmp_path / "test.fasta"
        fasta.write_text(">test\nAAAA\n")
        out = tmp_path / "out"
        mock_proc = MagicMock()
        mock_proc.returncode = 1
        with patch("subprocess.run", return_value=mock_proc):
            result = InteractomeRunner._run_single_colabfold_job(
                name="fail_job", fasta_path=fasta, output_dir=out,
                base_cmd=["colabfold_batch"],
            )
        assert result["status"] == "FAILED"
        assert result["returncode"] == 1

    def test_missing_binary_raises(self, tmp_path):
        """FileNotFoundError raised when colabfold_batch not found."""
        from unittest.mock import patch
        fasta = tmp_path / "test.fasta"
        fasta.write_text(">test\nAAAA\n")
        out = tmp_path / "out"
        with patch("subprocess.run", side_effect=FileNotFoundError("not found")):
            with pytest.raises(FileNotFoundError):
                InteractomeRunner._run_single_colabfold_job(
                    name="missing", fasta_path=fasta, output_dir=out,
                    base_cmd=["colabfold_batch"],
                )

    def test_successful_subprocess(self, tmp_path):
        """Returncode 0 yields COMPLETED status."""
        from unittest.mock import patch, MagicMock
        fasta = tmp_path / "test.fasta"
        fasta.write_text(">test\nAAAA\n")
        out = tmp_path / "out"
        mock_proc = MagicMock()
        mock_proc.returncode = 0
        with patch("subprocess.run", return_value=mock_proc):
            result = InteractomeRunner._run_single_colabfold_job(
                name="ok_job", fasta_path=fasta, output_dir=out,
                base_cmd=["echo"],
            )
        assert result["status"] == "COMPLETED"
        assert result["returncode"] == 0


class TestRunColabfoldFastas:
    def test_dry_run_sequential(self, colabfold_dirs):
        """Runs pending jobs sequentially in dry_run mode without creating dirs or flipping status."""
        inp, out = colabfold_dirs
        runner = InteractomeRunner(str(inp), str(out), mode="colabfold")
        assert (runner.status["status"] == "PENDING").all()
        results = runner.run_colabfold_fastas(dry_run=True)
        assert len(results) == 2
        assert all(r["status"] == "DRY_RUN" for r in results)
        assert all(r["returncode"] == 0 for r in results)
        # dry_run must NOT create output directories, so even a fresh check stays PENDING
        assert not (out / "ProtA__ProtB").exists()
        assert not (out / "ProtC__ProtD").exists()
        refreshed = runner.check_colabfold_run()
        assert (refreshed["status"] == "PENDING").all()

    def test_dry_run_parallel(self, colabfold_dirs):
        """L1319-1326: ThreadPoolExecutor branch with max_workers=2."""
        inp, out = colabfold_dirs
        runner = InteractomeRunner(str(inp), str(out), mode="colabfold")
        results = runner.run_colabfold_fastas(dry_run=True, max_workers=2)
        assert len(results) == 2
        assert all(r["status"] == "DRY_RUN" for r in results)

    def test_all_completed_returns_empty(self, colabfold_dirs):
        """L1296-1298: all jobs completed → returns [] immediately."""
        inp, out = colabfold_dirs
        out.mkdir()
        _make_pdb_outputs(out, "ProtA__ProtB", 5)
        _make_pdb_outputs(out, "ProtC__ProtD", 5)
        runner = InteractomeRunner(str(inp), str(out), mode="colabfold")
        results = runner.run_colabfold_fastas()
        assert results == []

    def test_missing_fasta_skipped(self, colabfold_dirs, caplog):
        """L1305-1307: job in status with no FASTA → skipped with warning."""
        import logging
        from unittest.mock import patch
        caplog.set_level(logging.WARNING)
        inp, out = colabfold_dirs
        runner = InteractomeRunner(str(inp), str(out), mode="colabfold")
        # Inject a ghost job (no FASTA file) into the pending list
        fake_status = pd.DataFrame({
            "PPI": ["Ghost__Job", "ProtA__ProtB", "ProtC__ProtD"],
            "status": ["FAILED", "FAILED", "FAILED"],
        })
        with patch.object(runner, "check_colabfold_run", return_value=fake_status):
            results = runner.run_colabfold_fastas(dry_run=True)
        assert len(results) == 2  # Ghost__Job skipped, 2 real jobs ran
        assert "FASTA not found" in caplog.text

    @pytest.mark.parametrize("bad_mode", ["af3", "boltz2"])
    def test_non_colabfold_mode_raises(self, af3_dirs, boltz_dirs, bad_mode):
        inp, out = af3_dirs if bad_mode == "af3" else boltz_dirs
        runner = InteractomeRunner(str(inp), str(out), mode=bad_mode)
        with pytest.raises(ValueError, match="colabfold"):
            runner.run_colabfold_fastas(dry_run=True)

    def test_refreshes_status_after_execution(self, colabfold_dirs):
        inp, out = colabfold_dirs
        runner = InteractomeRunner(str(inp), str(out), mode="colabfold")
        assert (runner.status["status"] == "PENDING").all()

        def fake_run(cmd, *args, **kwargs):
            cmd_str = " ".join(str(c) for c in cmd)
            for name in ("ProtA__ProtB", "ProtC__ProtD"):
                if name in cmd_str:
                    _make_pdb_outputs(out, name, 5)
            proc = MagicMock()
            proc.returncode = 0
            return proc

        with patch("subprocess.run", side_effect=fake_run):
            results = runner.run_colabfold_fastas(dry_run=False)

        assert len(results) == 2
        assert all(r["status"] == "COMPLETED" for r in results)
        assert (runner.status["status"] == "COMPLETED").all()
        assert (runner.status["num_models"] == 5).all()


class TestRunColabfoldCsvMocked:
    def test_csv_failed_subprocess_skips_reorganize_and_keeps_flat_files(self, tmp_path):
        """Non-zero returncode yields FAILED and leaves flat outputs untouched."""
        csv = tmp_path / "batch.csv"
        csv.write_text("id,sequence\nProtA__ProtB,AAAA:GGGG\n")
        out = tmp_path / "out"
        out.mkdir()
        flat_pdb = out / "ProtA__ProtB_unrelaxed_rank_001_alphafold2_multimer_v3_model_1_seed_000.pdb"
        flat_done = out / "ProtA__ProtB.done.txt"
        flat_pdb.touch()
        flat_done.touch()

        runner = InteractomeRunner.__new__(InteractomeRunner)
        runner.input_dir = tmp_path
        runner.output_dir = out
        runner.mode = "colabfold"

        mock_proc = MagicMock()
        mock_proc.returncode = 1

        with patch("subprocess.run", return_value=mock_proc), \
             patch(
                 "virus_interactome.interactome_runner.reorganize_colabfold_outputs",
                 wraps=runner_mod.reorganize_colabfold_outputs,
             ) as reorg_spy:
            result = runner.run_colabfold_csv(str(csv), str(out))

        assert result["status"] == "FAILED"
        assert result["returncode"] == 1
        reorg_spy.assert_not_called()
        assert flat_pdb.exists()
        assert flat_done.exists()
        assert not (out / "ProtA__ProtB").exists()

    def test_csv_missing_binary_raises(self, tmp_path):
        """FileNotFoundError propagated when binary not found."""
        csv = tmp_path / "batch.csv"
        csv.write_text("id,sequence\ntest,AAAA\n")
        out = tmp_path / "out"
        runner = InteractomeRunner.__new__(InteractomeRunner)
        runner.input_dir = tmp_path
        runner.output_dir = out
        runner.mode = "colabfold"
        with patch("subprocess.run", side_effect=FileNotFoundError("not found")):
            with pytest.raises(FileNotFoundError):
                runner.run_colabfold_csv(str(csv), str(out))

    def test_csv_successful_subprocess_calls_reorganize(self, tmp_path):
        """returncode=0 logs success, returns COMPLETED, and calls reorganize_colabfold_outputs."""
        csv = tmp_path / "batch.csv"
        csv.write_text("id,sequence\nProtA__ProtB,AAAA:GGGG\n")
        out = tmp_path / "out"
        out.mkdir()
        flat_pdb = out / "ProtA__ProtB_unrelaxed_rank_001_alphafold2_multimer_v3_model_1_seed_000.pdb"
        flat_pdb.touch()

        runner = InteractomeRunner.__new__(InteractomeRunner)
        runner.input_dir = tmp_path
        runner.output_dir = out
        runner.mode = "colabfold"

        mock_proc = MagicMock()
        mock_proc.returncode = 0

        with patch("subprocess.run", return_value=mock_proc), \
             patch(
                 "virus_interactome.interactome_runner.reorganize_colabfold_outputs",
                 wraps=runner_mod.reorganize_colabfold_outputs,
             ) as reorg_spy:
            result = runner.run_colabfold_csv(str(csv), str(out))

        assert result["status"] == "COMPLETED"
        assert result["returncode"] == 0
        reorg_spy.assert_called_once()
        assert Path(reorg_spy.call_args[0][0]) == out
        assert (out / "ProtA__ProtB" / flat_pdb.name).exists()
        assert not flat_pdb.exists()


class TestRunSingleColabfoldJob:
    def test_dry_run_returns_expected_dict(self, tmp_path):
        fasta = tmp_path / "test.fasta"
        fasta.write_text(">test\nAAAA\n")
        out = tmp_path / "job_out"
        result = InteractomeRunner._run_single_colabfold_job(
            name="test_job",
            fasta_path=fasta,
            output_dir=out,
            base_cmd=["colabfold_batch"],
            dry_run=True,
        )
        assert result["name"] == "test_job"
        assert result["status"] == "DRY_RUN"
        assert result["returncode"] == 0
        assert result["elapsed_s"] == 0.0

    def test_dry_run_does_not_create_output_dir(self, tmp_path):
        fasta = tmp_path / "test.fasta"
        fasta.write_text(">test\nAAAA\n")
        out = tmp_path / "new_dir"
        InteractomeRunner._run_single_colabfold_job(
            name="test", fasta_path=fasta, output_dir=out,
            base_cmd=["echo"], dry_run=True,
        )
        assert not out.exists()
