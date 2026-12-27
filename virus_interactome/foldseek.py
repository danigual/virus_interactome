"""
foldseek.py
-----------
Standalone client for submitting structural homology searches to the
Foldseek web API (https://search.foldseek.com).

Usage example
-------------
    client = FoldseekClient(plddt_threshold=70.0)
    results_tsv = client.search(
        cif_path="my_structure.cif",
        databases=["afdb-swissprot", "pdb100"],
        out_dir="foldseek_results",
    )
    print(results_tsv.read_text())
"""

from __future__ import annotations

from collections.abc import Iterable
import io
import logging
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class FoldseekClient:
    """
    Client for the Foldseek structural homology search web API.

    Parameters
    ----------
    poll_interval : float, optional
        Seconds between status-check requests while waiting for a job to
        finish. Must be > 0. Defaults to 10.
    plddt_threshold : float, optional
        Minimum CA pLDDT score (0–100) required to keep a residue before
        submission. ``0`` disables filtering. Defaults to 0.
    timeout : float, optional
        Maximum total wait time in seconds before raising ``TimeoutError``.
        Must be > 0. Defaults to 600 (10 minutes).
    """

    API_BASE = "https://search.foldseek.com/api"
    _TERMINAL_ERROR_STATUSES = frozenset({"ERROR", "UNKNOWN", "MAINTENANCE"})

    def __init__(
        self,
        poll_interval: float = 10,
        plddt_threshold: float = 0,
        timeout: float = 600,
    ) -> None:
        if poll_interval <= 0:
            raise ValueError("poll_interval must be > 0.")
        if timeout <= 0:
            raise ValueError("timeout must be > 0.")
        if plddt_threshold < 0 or plddt_threshold > 100:
            raise ValueError("pLDDT threshold must be between 0 and 100.")
        self.poll_interval = poll_interval
        self.timeout = timeout
        self.plddt_threshold = plddt_threshold
        self._requests = self._import_requests()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def search(
        self,
        cif_path: str | Path,
        databases: List[str],
        out_dir: str | Path = ".",
        mode: str = "3diaa",
        protein_id: Optional[str] = None,
        force: bool = False,
    ) -> Path:
        """
        Run a full Foldseek search: submit → poll → download.

        Parameters
        ----------
        cif_path : str or Path
            Path to the CIF/PDB structure file to search with.
        databases : list of str
            Non-empty sequence of Foldseek database identifiers, e.g.
            ``["afdb-swissprot", "pdb100"]``.
        out_dir : str or Path, optional
            Directory where ``{protein_id}.tsv`` is written. Created if it does
            not exist. Defaults to the current directory.
        mode : str, optional
            Search mode: ``"3diaa"`` (default) or ``"tmalign"``.
        protein_id : str, optional
            Stem used for the output filename (``{protein_id}.tsv``).
            Defaults to the original ``cif_path`` stem.
        force : bool, optional
            If ``True``, bypass an existing cached ``{protein_id}.tsv`` and
            re-submit. Note: 0-byte TSV files (e.g. from zero-hit or truncated
            downloads) are never treated as valid cache and will be re-submitted.
            Defaults to ``False``.

        Notes
        -----
        When ``self.plddt_threshold > 0``, filtering selects residues based on
        atoms named ``"CA"``; non-protein residues lacking a ``CA`` atom (such as
        nucleic acids or ligands in AF3/Boltz CIFs) are excluded before Foldseek
        submission.

        Returns
        -------
        Path
            Path to the downloaded TSV result file.

        Raises
        ------
        FileNotFoundError
            If ``cif_path`` does not exist.
        ValueError
            If ``databases`` is invalid/empty or pLDDT filtering drops all residues.
        RuntimeError
            On API/HTTP/archive errors.
        TimeoutError
            If the job does not finish within ``self.timeout`` seconds.
        """
        cif_path = Path(cif_path)
        if not cif_path.exists():
            raise FileNotFoundError(f"CIF file not found: {cif_path}")

        if isinstance(databases, (str, bytes)) or not isinstance(databases, Iterable):
            raise ValueError("databases must be a non-empty sequence of database names.")
        db_list = list(databases)
        if not db_list or any(not isinstance(db, str) or not db.strip() for db in db_list):
            raise ValueError("databases must be a non-empty sequence of non-empty strings.")

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Resolve protein_id from original cif_path BEFORE any pLDDT filtering
        resolved_id = protein_id if protein_id is not None else cif_path.stem
        expected_tsv = out_dir / f"{resolved_id}.tsv"

        # Exact per-protein cache check (non-empty file only)
        if not force and expected_tsv.exists() and expected_tsv.stat().st_size > 0:
            logger.info("[Foldseek] Using existing result: %s", expected_tsv)
            return expected_tsv

        submit_path = cif_path
        if self.plddt_threshold > 0:
            logger.info("[Foldseek] Applying pLDDT threshold: %s", self.plddt_threshold)
            from moleculekit.molecule import Molecule

            mol = Molecule(str(cif_path))
            ca_mask = mol.name == "CA"
            keep_ca = ca_mask & (mol.beta >= self.plddt_threshold)
            keep_pairs = set(zip(mol.chain[keep_ca], mol.resid[keep_ca]))
            if not keep_pairs:
                raise ValueError(
                    f"No residues in '{cif_path.name}' passed pLDDT >= {self.plddt_threshold}."
                )
            atom_mask = np.array(
                [(c, r) in keep_pairs for c, r in zip(mol.chain, mol.resid)],
                dtype=bool,
            )
            mol.filter(atom_mask)
            filtered_path = out_dir / f"{resolved_id}_filtered.pdb"
            mol.write(str(filtered_path))
            submit_path = filtered_path

        cif_content = submit_path.read_text(encoding="utf-8")

        logger.info("[Foldseek] Submitting job for '%s' …", resolved_id)
        ticket_id = self._submit(cif_content, db_list, mode)
        logger.info("[Foldseek] Ticket: %s. Waiting for completion …", ticket_id)

        self._poll(ticket_id)
        logger.info("[Foldseek] Job complete. Downloading results …")

        tsv_path = self._download(ticket_id, out_dir, resolved_id)
        logger.info("[Foldseek] Results written to: %s", tsv_path)
        return tsv_path

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _import_requests():
        try:
            import requests
            return requests
        except ImportError:
            raise ImportError(
                "The 'requests' package is required. "
                "Install it with:  pip install requests"
            )

    def _submit(
        self,
        cif_content: str,
        databases: List[str],
        mode: str = "3diaa",
    ) -> str:
        """POST the structure to /api/ticket and return the ticket ID."""
        payload: Dict[str, Any] = {"q": cif_content, "mode": mode}
        payload["database[]"] = databases

        try:
            response = self._requests.post(
                f"{self.API_BASE}/ticket",
                data=payload,
                timeout=30,
            )
        except self._requests.RequestException as exc:
            raise RuntimeError(f"Foldseek submission request failed: {exc}") from exc

        if response.status_code != 200:
            raise RuntimeError(
                f"Foldseek submission failed "
                f"(HTTP {response.status_code}): {response.text}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise RuntimeError(
                f"Foldseek submission returned malformed JSON: {exc}"
            ) from exc

        ticket_id = data.get("id") if isinstance(data, dict) else None
        if not isinstance(ticket_id, str) or not ticket_id.strip():
            raise RuntimeError(
                f"Foldseek submission response missing valid ticket 'id': {data!r}"
            )
        return ticket_id

    def _poll(
        self,
        ticket_id: str,
        poll_interval: Optional[float] = None,
        timeout: Optional[float] = None,
    ) -> None:
        """Block until the job is COMPLETE, or raise on terminal error / timeout."""
        interval = poll_interval if poll_interval is not None else self.poll_interval
        limit = timeout if timeout is not None else self.timeout
        if interval <= 0:
            raise ValueError("poll_interval must be > 0.")
        if limit <= 0:
            raise ValueError("timeout must be > 0.")

        deadline = time.monotonic() + limit
        while True:
            try:
                resp = self._requests.get(
                    f"{self.API_BASE}/ticket/{ticket_id}",
                    timeout=30,
                )
                resp.raise_for_status()
                data = resp.json()
            except (self._requests.RequestException, ValueError) as exc:
                raise RuntimeError(
                    f"Foldseek status check failed for ticket {ticket_id}: {exc}"
                ) from exc

            status = data.get("status", "") if isinstance(data, dict) else ""

            if status == "COMPLETE":
                return
            if status in self._TERMINAL_ERROR_STATUSES:
                raise RuntimeError(
                    f"Foldseek job {ticket_id} terminated with status '{status}'."
                )

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Foldseek job {ticket_id} did not complete within {limit}s."
                )

            time.sleep(min(interval, remaining))

            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Foldseek job {ticket_id} did not complete within {limit}s."
                )

    def _download(
        self,
        ticket_id: str,
        out_dir: Path,
        protein_id: str,
    ) -> Path:
        """Download the result archive and write a single TSV to *out_dir*."""
        try:
            with self._requests.get(
                f"{self.API_BASE}/result/download/{ticket_id}",
                timeout=120,
                stream=True,
            ) as resp:
                if resp.status_code != 200:
                    raise RuntimeError(
                        f"Failed to download Foldseek results for '{protein_id}' "
                        f"(HTTP {resp.status_code}): {resp.text}"
                    )
                raw_bytes = resp.content
        except self._requests.RequestException as exc:
            raise RuntimeError(
                f"Foldseek download request failed for '{protein_id}': {exc}"
            ) from exc

        tsv_path = out_dir / f"{protein_id}.tsv"

        # The API returns a tar.gz archive; fall back to plain TSV if not a tar archive
        try:
            with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:gz") as tar:
                tsv_chunks: List[str] = []
                matched_members = 0
                for member in tar.getmembers():
                    if member.name.endswith((".tsv", ".m8")):
                        matched_members += 1
                        f = tar.extractfile(member)
                        if f is not None:
                            try:
                                tsv_chunks.append(f.read().decode("utf-8"))
                            except UnicodeDecodeError as exc:
                                raise RuntimeError(
                                    f"Failed to decode archive member '{member.name}' "
                                    f"for '{protein_id}' as UTF-8: {exc}"
                                ) from exc
                if matched_members == 0:
                    raise RuntimeError(
                        f"Foldseek archive for '{protein_id}' contained no .tsv or .m8 files."
                    )
                cleaned = [chunk.rstrip("\r\n") for chunk in tsv_chunks if chunk.strip()]
                content = ("\n".join(cleaned) + "\n") if cleaned else ""
        except tarfile.TarError:
            try:
                content = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise RuntimeError(
                    f"Failed to decode Foldseek result for '{protein_id}' as UTF-8: {exc}"
                ) from exc

        tsv_path.write_text(content, encoding="utf-8")
        return tsv_path
