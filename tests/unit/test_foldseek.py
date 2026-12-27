"""Unit tests for virus_interactome.foldseek.FoldseekClient (all HTTP mocked)."""

import io
import shutil
import sys
import tarfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from virus_interactome.foldseek import FoldseekClient

DATA = Path(__file__).parent.parent / "data"
AF3_CIF = DATA / "af3_dummy_example" / "fold_adv5_pvi_protease_model_0.cif"
COLABFOLD_PDB = (
    DATA
    / "colabfold_dummy_example"
    / "pVI__protease_unrelaxed_rank_001_alphafold2_multimer_v3_model_3_seed_000.pdb"
)

_SYNTHETIC_TWO_RESIDUE_PDB = (
    "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 90.00           N  \n"
    "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 90.00           C  \n"
    "ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 90.00           C  \n"
    "ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 90.00           O  \n"
    "ATOM      5  N   GLY A   2       3.320   1.540   0.000  1.00 30.00           N  \n"
    "ATOM      6  CA  GLY A   2       3.960   2.840   0.000  1.00 30.00           C  \n"
    "ATOM      7  C   GLY A   2       5.460   2.740   0.000  1.00 30.00           C  \n"
    "ATOM      8  O   GLY A   2       6.060   1.680   0.000  1.00 30.00           O  \n"
    "END\n"
)

_SYNTHETIC_MULTICHAIN_SAME_RESID_PDB = (
    "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 90.00           N  \n"
    "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 90.00           C  \n"
    "ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 90.00           C  \n"
    "ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 90.00           O  \n"
    "ATOM      5  N   VAL B   1       3.320   1.540   0.000  1.00 30.00           N  \n"
    "ATOM      6  CA  VAL B   1       3.960   2.840   0.000  1.00 30.00           C  \n"
    "ATOM      7  C   VAL B   1       5.460   2.740   0.000  1.00 30.00           C  \n"
    "ATOM      8  O   VAL B   1       6.060   1.680   0.000  1.00 30.00           O  \n"
    "END\n"
)


def _make_targz(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _make_cm_response(status_code: int = 200, content: bytes = b"") -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.content = content
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


# ---------------------------------------------------------------------------
# __init__ validation
# ---------------------------------------------------------------------------

class TestFoldseekClientInit:
    def test_negative_plddt_raises(self):
        with pytest.raises(ValueError, match="pLDDT"):
            FoldseekClient(plddt_threshold=-1)

    def test_over_100_plddt_raises(self):
        with pytest.raises(ValueError, match="pLDDT"):
            FoldseekClient(plddt_threshold=101)

    @pytest.mark.parametrize("threshold", [0, 100])
    def test_valid_plddt_at_boundaries(self, threshold):
        client = FoldseekClient(plddt_threshold=threshold)
        assert client.plddt_threshold == threshold

    @pytest.mark.parametrize("poll_interval", [0, -1, -0.5])
    def test_non_positive_poll_interval_raises(self, poll_interval):
        with pytest.raises(ValueError):
            FoldseekClient(poll_interval=poll_interval)

    @pytest.mark.parametrize("timeout", [0, -10, -0.1])
    def test_non_positive_timeout_raises(self, timeout):
        with pytest.raises(ValueError):
            FoldseekClient(timeout=timeout)

    def test_import_requests_raises_when_missing(self):
        with patch.dict(sys.modules, {"requests": None}):
            with pytest.raises(ImportError, match="requests"):
                FoldseekClient._import_requests()


# ---------------------------------------------------------------------------
# search() orchestration & caching
# ---------------------------------------------------------------------------

class TestFoldseekSearch:
    def _client(self):
        return FoldseekClient()

    def test_missing_cif_raises(self, tmp_path):
        client = self._client()
        with pytest.raises(FileNotFoundError):
            client.search(tmp_path / "nonexistent.cif", ["pdb100"])

    @pytest.mark.parametrize(
        "bad_databases",
        [[], "pdb100", [""], ["pdb100", ""], ["   "], [123]],
    )
    def test_invalid_databases_raises(self, tmp_path, bad_databases):
        cif = tmp_path / "prot.cif"
        cif.write_text("mock")
        client = self._client()
        with pytest.raises(ValueError):
            client.search(cif, bad_databases, out_dir=tmp_path / "out")

    def test_exact_protein_tsv_reused_without_submit(self, tmp_path, capsys):
        cif = tmp_path / "prot.cif"
        cif.write_text("mock")
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        existing_tsv = out_dir / "prot.tsv"
        existing_tsv.write_text("col1\tcol2\nA\tB\n")

        client = self._client()
        with patch.object(client, "_submit") as mock_sub:
            result = client.search(cif, ["pdb100"], out_dir=out_dir)

        mock_sub.assert_not_called()
        assert result == existing_tsv
        assert capsys.readouterr().out == ""

    def test_cache_isolation_unrelated_tsv_not_reused(self, tmp_path):
        """An unrelated result.tsv or protA.tsv in out_dir must NOT be reused for protB."""
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        (out_dir / "result.tsv").write_text("old\tresult\n")
        (out_dir / "protA.tsv").write_text("protA\thit\n")

        cif_b = tmp_path / "protB.cif"
        cif_b.write_text("CIF B content")
        expected_b = out_dir / "protB.tsv"

        client = self._client()
        with patch.object(client, "_submit", return_value="ticketB") as mock_sub, \
             patch.object(client, "_poll") as mock_poll, \
             patch.object(client, "_download", return_value=expected_b) as mock_dl:
            result = client.search(cif_b, ["pdb100"], out_dir=out_dir)

        mock_sub.assert_called_once()
        mock_poll.assert_called_once_with("ticketB")
        mock_dl.assert_called_once_with("ticketB", out_dir, "protB")
        assert result == expected_b

    def test_zero_byte_tsv_not_treated_as_valid_cache(self, tmp_path):
        cif = tmp_path / "prot.cif"
        cif.write_text("mock")
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        empty_tsv = out_dir / "prot.tsv"
        empty_tsv.write_text("")

        client = self._client()
        with patch.object(client, "_submit", return_value="t1") as mock_sub, \
             patch.object(client, "_poll") as mock_poll, \
             patch.object(client, "_download", return_value=empty_tsv) as mock_dl:
            result = client.search(cif, ["pdb100"], out_dir=out_dir)

        mock_sub.assert_called_once()
        mock_poll.assert_called_once_with("t1")
        mock_dl.assert_called_once_with("t1", out_dir, "prot")
        assert result == empty_tsv

    def test_force_true_bypasses_non_empty_cache(self, tmp_path):
        cif = tmp_path / "prot.cif"
        cif.write_text("mock")
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        existing_tsv = out_dir / "prot.tsv"
        existing_tsv.write_text("cached\thit\n")

        client = self._client()
        with patch.object(client, "_submit", return_value="t_force") as mock_sub, \
             patch.object(client, "_poll") as mock_poll, \
             patch.object(client, "_download", return_value=existing_tsv) as mock_dl:
            result = client.search(cif, ["pdb100"], out_dir=out_dir, force=True)

        mock_sub.assert_called_once()
        mock_poll.assert_called_once_with("t_force")
        mock_dl.assert_called_once_with("t_force", out_dir, "prot")
        assert result == existing_tsv

    def test_full_pipeline_orchestration(self, tmp_path, capsys):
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
        assert capsys.readouterr().out == ""

    def test_explicit_protein_id_respected_for_cache_check(self, tmp_path, capsys):
        """Explicit protein_id governs cache lookup (reuses custom_name.tsv, ignores stem.tsv)."""
        cif = tmp_path / "original_stem.cif"
        cif.write_text("CIF content")
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        (out_dir / "original_stem.tsv").write_text("wrong\tcache\n")

        client = self._client()
        custom_tsv = out_dir / "custom_name.tsv"
        with patch.object(client, "_submit", return_value="t_custom") as mock_sub, \
             patch.object(client, "_poll") as mock_poll, \
             patch.object(client, "_download", return_value=custom_tsv) as mock_dl:
            result = client.search(cif, ["pdb100"], out_dir=out_dir, protein_id="custom_name")

        mock_sub.assert_called_once()
        mock_poll.assert_called_once_with("t_custom")
        mock_dl.assert_called_once_with("t_custom", out_dir, "custom_name")
        assert result == custom_tsv

        # Once custom_name.tsv exists and is non-empty, cache hits without submitting
        custom_tsv.write_text("custom\thit\n")
        with patch.object(client, "_submit") as mock_sub2:
            cached = client.search(cif, ["pdb100"], out_dir=out_dir, protein_id="custom_name")
        mock_sub2.assert_not_called()
        assert cached == custom_tsv
        assert capsys.readouterr().out == ""

    def test_submit_failure_propagates_runtime_error(self, tmp_path):
        cif = tmp_path / "prot.cif"
        cif.write_text("content")
        client = self._client()
        with patch.object(client, "_submit", side_effect=RuntimeError("submit failed")):
            with pytest.raises(RuntimeError, match="submit failed"):
                client.search(cif, ["pdb100"], out_dir=tmp_path / "out")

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


# ---------------------------------------------------------------------------
# pLDDT filtering in search()
# ---------------------------------------------------------------------------

class TestFoldseekSearchPlddtFilter:
    """search() with plddt_threshold > 0 filters the structure before submission."""

    def test_filters_real_cif_and_preserves_original_protein_id(self, tmp_path):
        cif = tmp_path / "myprotein.cif"
        shutil.copy(AF3_CIF, cif)
        out_dir = tmp_path / "out"
        fake_tsv = out_dir / "myprotein.tsv"

        client = FoldseekClient(plddt_threshold=50.0)
        with patch.object(client, "_submit", return_value="ticket1") as mock_sub, \
             patch.object(client, "_poll"), \
             patch.object(client, "_download", return_value=fake_tsv) as mock_dl:
            result = client.search(cif, ["pdb100"], out_dir=out_dir)

        filtered_path = out_dir / "myprotein_filtered.pdb"
        assert filtered_path.exists()
        assert filtered_path.stat().st_size > 0
        mock_sub.assert_called_once()
        # Submitted content must come from the filtered PDB, not raw CIF
        assert mock_sub.call_args[0][0] == filtered_path.read_text()
        # Output protein_id must remain original stem, NOT "myprotein_filtered"
        assert mock_dl.call_args[0][2] == "myprotein"
        assert result == fake_tsv

    def test_filters_real_colabfold_pdb(self, tmp_path):
        pdb = tmp_path / "cf_prot.pdb"
        shutil.copy(COLABFOLD_PDB, pdb)
        out_dir = tmp_path / "out"
        fake_tsv = out_dir / "cf_prot.tsv"

        client = FoldseekClient(plddt_threshold=50.0)
        with patch.object(client, "_submit", return_value="t_cf") as mock_sub, \
             patch.object(client, "_poll"), \
             patch.object(client, "_download", return_value=fake_tsv) as mock_dl:
            client.search(pdb, ["pdb100"], out_dir=out_dir)

        filtered_path = out_dir / "cf_prot_filtered.pdb"
        assert filtered_path.exists()
        assert mock_sub.call_args[0][0] == filtered_path.read_text()
        assert mock_dl.call_args[0][2] == "cf_prot"

    def test_keeps_high_plddt_residues_and_drops_low_plddt(self, tmp_path):
        pdb = tmp_path / "synth.pdb"
        pdb.write_text(_SYNTHETIC_TWO_RESIDUE_PDB)
        out_dir = tmp_path / "out"
        fake_tsv = out_dir / "synth.tsv"

        client = FoldseekClient(plddt_threshold=50.0)
        with patch.object(client, "_submit", return_value="t1") as mock_sub, \
             patch.object(client, "_poll"), \
             patch.object(client, "_download", return_value=fake_tsv):
            client.search(pdb, ["pdb100"], out_dir=out_dir)

        filtered_text = (out_dir / "synth_filtered.pdb").read_text()
        assert "ALA" in filtered_text
        assert "GLY" not in filtered_text
        assert mock_sub.call_args[0][0] == filtered_text

    def test_all_residues_filtered_out_raises_value_error(self, tmp_path):
        pdb = tmp_path / "synth.pdb"
        pdb.write_text(_SYNTHETIC_TWO_RESIDUE_PDB)
        out_dir = tmp_path / "out"

        client = FoldseekClient(plddt_threshold=95.0)
        with patch.object(client, "_submit") as mock_sub:
            with pytest.raises(ValueError):
                client.search(pdb, ["pdb100"], out_dir=out_dir)

        mock_sub.assert_not_called()

    def test_explicit_protein_id_used_for_filtered_pdb_and_tsv(self, tmp_path, capsys):
        pdb = tmp_path / "raw_stem.pdb"
        pdb.write_text(_SYNTHETIC_TWO_RESIDUE_PDB)
        out_dir = tmp_path / "out"
        fake_tsv = out_dir / "custom_name.tsv"

        client = FoldseekClient(plddt_threshold=50.0)
        with patch.object(client, "_submit", return_value="t_custom") as mock_sub, \
             patch.object(client, "_poll"), \
             patch.object(client, "_download", return_value=fake_tsv) as mock_dl:
            result = client.search(pdb, ["pdb100"], out_dir=out_dir, protein_id="custom_name")

        filtered_path = out_dir / "custom_name_filtered.pdb"
        assert filtered_path.exists()
        assert not (out_dir / "raw_stem_filtered.pdb").exists()
        assert mock_sub.call_args[0][0] == filtered_path.read_text()
        assert mock_dl.call_args[0][2] == "custom_name"
        assert result == fake_tsv
        assert capsys.readouterr().out == ""

    def test_multichain_same_resid_filters_by_chain_and_resid(self, tmp_path):
        """Low-pLDDT residue on chain B with the same resid as a high-pLDDT chain A residue is dropped."""
        pdb = tmp_path / "multichain.pdb"
        pdb.write_text(_SYNTHETIC_MULTICHAIN_SAME_RESID_PDB)
        out_dir = tmp_path / "out"
        fake_tsv = out_dir / "multichain.tsv"

        client = FoldseekClient(plddt_threshold=50.0)
        with patch.object(client, "_submit", return_value="t_mc"), \
             patch.object(client, "_poll"), \
             patch.object(client, "_download", return_value=fake_tsv):
            client.search(pdb, ["pdb100"], out_dir=out_dir)

        filtered_text = (out_dir / "multichain_filtered.pdb").read_text()
        assert "ALA" in filtered_text
        assert "VAL" not in filtered_text

    def test_threshold_zero_skips_filtering(self, tmp_path):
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


# ---------------------------------------------------------------------------
# _submit()
# ---------------------------------------------------------------------------

class TestFoldseekSubmit:
    def _client(self):
        return FoldseekClient()

    def test_returns_ticket_id_without_printing(self, capsys):
        client = self._client()
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"id": "ticket_123"}

        with patch.object(client._requests, "post", return_value=mock_resp):
            ticket_id = client._submit("CIF", ["pdb100"])

        assert ticket_id == "ticket_123"
        assert capsys.readouterr().out == ""

    def test_sends_all_databases_and_mode(self):
        client = self._client()
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"id": "x1"}

        with patch.object(client._requests, "post", return_value=mock_resp) as mock_post:
            client._submit("CIF_DATA", ["afdb-swissprot", "pdb100"], mode="tmalign")

        payload = mock_post.call_args.kwargs["data"]
        assert payload["q"] == "CIF_DATA"
        assert payload["mode"] == "tmalign"
        assert payload["database[]"] == ["afdb-swissprot", "pdb100"]

    def test_non_200_http_raises_runtime_error(self, capsys):
        client = self._client()
        mock_resp = MagicMock()
        mock_resp.status_code = 500
        mock_resp.text = "Internal Server Error"

        with patch.object(client._requests, "post", return_value=mock_resp):
            with pytest.raises(RuntimeError):
                client._submit("CIF", ["pdb100"])

        assert capsys.readouterr().out == ""

    def test_malformed_json_raises_runtime_error(self, capsys):
        client = self._client()
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.side_effect = ValueError("No JSON object could be decoded")

        with patch.object(client._requests, "post", return_value=mock_resp):
            with pytest.raises(RuntimeError):
                client._submit("CIF", ["pdb100"])

        assert capsys.readouterr().out == ""

    def test_missing_id_raises_runtime_error(self, capsys):
        client = self._client()
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"status": "PENDING"}

        with patch.object(client._requests, "post", return_value=mock_resp):
            with pytest.raises(RuntimeError):
                client._submit("CIF", ["pdb100"])

        assert capsys.readouterr().out == ""

    def test_empty_id_raises_runtime_error(self, capsys):
        client = self._client()
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"id": ""}

        with patch.object(client._requests, "post", return_value=mock_resp):
            with pytest.raises(RuntimeError):
                client._submit("CIF", ["pdb100"])

        assert capsys.readouterr().out == ""


# ---------------------------------------------------------------------------
# _poll()
# ---------------------------------------------------------------------------

class TestFoldseekPoll:
    def _client(self):
        return FoldseekClient(poll_interval=1, timeout=30)

    def test_complete_after_pending_running_ratelimit(self, monkeypatch):
        client = self._client()
        statuses = ["PENDING", "RUNNING", "RATELIMIT", "COMPLETE"]
        responses = []
        for st in statuses:
            r = MagicMock()
            r.status_code = 200
            r.json.return_value = {"status": st}
            responses.append(r)

        now = [0.0]
        monkeypatch.setattr("time.monotonic", lambda: now[0])
        monkeypatch.setattr("time.sleep", lambda dt: now.__setitem__(0, now[0] + dt))

        with patch.object(client._requests, "get", side_effect=responses) as mock_get:
            client._poll("ticket_ok")

        assert mock_get.call_count == 4

    @pytest.mark.parametrize("status", ["ERROR", "UNKNOWN", "MAINTENANCE"])
    def test_terminal_failure_statuses_fail_fast(self, status, monkeypatch):
        client = self._client()
        r = MagicMock()
        r.status_code = 200
        r.json.return_value = {"status": status}

        monkeypatch.setattr("time.sleep", lambda dt: None)

        with patch.object(client._requests, "get", return_value=r) as mock_get:
            with pytest.raises(RuntimeError):
                client._poll("ticket_fail")

        assert mock_get.call_count == 1

    def test_non_200_http_raises_runtime_error(self):
        client = self._client()
        r = MagicMock()
        r.status_code = 503
        r.text = "Service Unavailable"
        r.raise_for_status.side_effect = requests.HTTPError("503 Service Unavailable")

        with patch.object(client._requests, "get", return_value=r):
            with pytest.raises(RuntimeError):
                client._poll("ticket_503")

    def test_request_exception_raises_runtime_error(self):
        client = self._client()
        with patch.object(
            client._requests,
            "get",
            side_effect=requests.exceptions.ConnectionError("network down"),
        ):
            with pytest.raises(RuntimeError):
                client._poll("ticket_net")

    def test_malformed_json_raises_runtime_error(self):
        client = self._client()
        r = MagicMock()
        r.status_code = 200
        r.json.side_effect = ValueError("bad json")

        with patch.object(client._requests, "get", return_value=r):
            with pytest.raises(RuntimeError):
                client._poll("ticket_json")

    def test_monotonic_deadline_raises_timeout_error_on_slow_http(self, monkeypatch):
        """Monotonic deadline triggers TimeoutError across slow HTTP calls even when sleep is a no-op."""
        client = FoldseekClient(poll_interval=1, timeout=10)
        now = [0.0]

        def slow_get(*args, **kwargs):
            # Simulate a 6s HTTP round-trip
            now[0] += 6.0
            r = MagicMock()
            r.status_code = 200
            r.json.return_value = {"status": "PENDING"}
            return r

        monkeypatch.setattr("time.monotonic", lambda: now[0])
        monkeypatch.setattr("time.sleep", lambda dt: None)

        with patch.object(client._requests, "get", side_effect=slow_get) as mock_get:
            with pytest.raises(TimeoutError):
                client._poll("ticket_slow")

        # Must time out after 2 slow HTTP calls (12s >= 10s), NOT 10 calls of elapsed += interval
        assert mock_get.call_count <= 2

    @pytest.mark.parametrize("kwargs", [
        {"poll_interval": 0},
        {"poll_interval": -1},
        {"timeout": 0},
        {"timeout": -5},
    ])
    def test_non_positive_poll_interval_or_timeout_raises(self, kwargs):
        client = self._client()
        with pytest.raises(ValueError):
            client._poll("ticket_bad", **kwargs)


# ---------------------------------------------------------------------------
# _download()
# ---------------------------------------------------------------------------

class TestFoldseekDownload:
    def _client(self):
        return FoldseekClient()

    def test_multi_member_targz_joins_cleanly_and_ignores_unrelated(self, tmp_path):
        archive = _make_targz({
            "alis_pdb100.tsv": b"q1\tt1\t0.9\n\n",
            "alis_afdb.m8": b"q2\tt2\t0.8\r\n",
            "README.txt": b"ignore this metadata file\n",
        })
        resp = _make_cm_response(status_code=200, content=archive)

        client = self._client()
        with patch.object(client._requests, "get", return_value=resp):
            out_path = client._download("ticket1", tmp_path, "prot1")

        assert out_path == tmp_path / "prot1.tsv"
        text = out_path.read_text()
        assert text == "q1\tt1\t0.9\nq2\tt2\t0.8\n"
        assert "\n\n" not in text
        assert "ignore" not in text
        resp.__enter__.assert_called_once()
        resp.__exit__.assert_called_once()

    def test_targz_with_whitespace_only_m8_writes_empty_file(self, tmp_path):
        """A valid archive whose .m8/.tsv members have zero hits (empty/whitespace) writes empty output cleanly."""
        archive = _make_targz({
            "alis_pdb100.m8": b"   \n\n",
            "alis_afdb.tsv": b"",
        })
        resp = _make_cm_response(status_code=200, content=archive)

        client = self._client()
        with patch.object(client._requests, "get", return_value=resp):
            out_path = client._download("ticket_nohits", tmp_path, "prot_empty")

        assert out_path == tmp_path / "prot_empty.tsv"
        assert out_path.read_text() == ""
        resp.__enter__.assert_called_once()
        resp.__exit__.assert_called_once()

    def test_targz_with_mixed_whitespace_and_real_hits_has_no_blank_lines(self, tmp_path):
        archive = _make_targz({
            "alis_pdb100.m8": b"\n  \n",
            "alis_afdb.tsv": b"q1\tt1\t0.9\n",
            "alis_esm.m8": b"q2\tt2\t0.8\n",
        })
        resp = _make_cm_response(status_code=200, content=archive)

        client = self._client()
        with patch.object(client._requests, "get", return_value=resp):
            out_path = client._download("ticket_mix", tmp_path, "prot_mix")

        text = out_path.read_text()
        assert text == "q1\tt1\t0.9\nq2\tt2\t0.8\n"
        assert "\n\n" not in text

    def test_targz_with_zero_tsv_or_m8_members_raises_runtime_error(self, tmp_path):
        archive = _make_targz({"README.txt": b"only readme\n"})
        resp = _make_cm_response(status_code=200, content=archive)

        client = self._client()
        with patch.object(client._requests, "get", return_value=resp):
            with pytest.raises(RuntimeError):
                client._download("ticket_empty", tmp_path, "prot1")

        resp.__enter__.assert_called_once()
        resp.__exit__.assert_called_once()

    def test_plain_tsv_fallback_succeeds(self, tmp_path):
        resp = _make_cm_response(status_code=200, content=b"q1\tt1\t0.95\nq2\tt2\t0.70\n")

        client = self._client()
        with patch.object(client._requests, "get", return_value=resp):
            out_path = client._download("ticket_plain", tmp_path, "prot2")

        assert out_path == tmp_path / "prot2.tsv"
        assert out_path.read_text() == "q1\tt1\t0.95\nq2\tt2\t0.70\n"
        resp.__enter__.assert_called_once()
        resp.__exit__.assert_called_once()

    def test_non_utf8_garbage_raises_runtime_error(self, tmp_path):
        resp = _make_cm_response(status_code=200, content=b"\xff\xfe\x80\x81not-gzip-not-utf8")

        client = self._client()
        with patch.object(client._requests, "get", return_value=resp):
            with pytest.raises(RuntimeError):
                client._download("ticket_bin", tmp_path, "prot3")

        resp.__enter__.assert_called_once()
        resp.__exit__.assert_called_once()

    def test_non_200_http_raises_runtime_error(self, tmp_path):
        resp = _make_cm_response(status_code=404, content=b"Not Found")

        client = self._client()
        with patch.object(client._requests, "get", return_value=resp):
            with pytest.raises(RuntimeError):
                client._download("ticket_404", tmp_path, "prot4")

        resp.__enter__.assert_called_once()
        resp.__exit__.assert_called_once()

    def test_targz_with_non_utf8_member_raises_runtime_error(self, tmp_path):
        archive = _make_targz({"alis_pdb100.m8": b"\xff\xfe\x80\x81invalid-utf8"})
        resp = _make_cm_response(status_code=200, content=archive)

        client = self._client()
        with patch.object(client._requests, "get", return_value=resp):
            with pytest.raises(RuntimeError, match="archive member"):
                client._download("ticket_bad_member", tmp_path, "prot5")

        resp.__enter__.assert_called_once()
        resp.__exit__.assert_called_once()
