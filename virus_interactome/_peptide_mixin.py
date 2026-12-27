import os
import logging
import subprocess
from pathlib import Path
import pandas as pd
import numpy as np
from typing import List, Optional, Union
from moleculekit.molecule import Molecule
from sklearn.cluster import DBSCAN

logger = logging.getLogger(__name__)

_TEMP_CHAIN_CANDIDATES = "CDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
_BINDER_RESULT_COLS = ["Cluster_label", "Center_X", "Center_Y", "Center_Z", "Residues"]
_BINDER_CSV_COLS = ["Binder"] + _BINDER_RESULT_COLS


class _PeptidePipelineMixin:
    """Peptide-protein structural analysis pipeline methods for InteractomeAnalyzer."""

    def run_full_pipeline(self, ipsae_filter: Optional[float] = None, **kwargs):
        """
        Executes the complete analysis pipeline.

        Parameters
        ----------
        ipsae_filter : float, optional
            If provided, logs how many PPIs are above this confidence threshold.
            Structural analysis will proceed for ALL candidates regardless.
        **kwargs
            Arguments passed to downstream methods:
            - cluster_ratio_threshold (float, default=7.0)
            - min_peptide_len (int, default=5)
        """
        if self._cluster_data is None:
            logger.warning("Cannot run pipeline: Cluster data is missing.")
            return

        logger.info("Starting peptide-protein analysis pipeline...")

        # Default cluster ratio for peptides set to 7.0 as requested
        kwargs.setdefault('cluster_ratio_threshold', 7.0)

        # Log filtering info if requested, but DO NOT filter the structural pipeline
        if ipsae_filter is not None and self._interactome_data is not None:
            df = self._interactome_data
            ipsae_col = None
            for col in ["ipSAE_d0dom_AB", "ipSAE_d0_dom_AB", "ipSAE_AB", "ipSAE"]:
                if col in df.columns:
                    ipsae_col = col
                    break

            if ipsae_col:
                high_conf_ppis = df[df[ipsae_col] > ipsae_filter]["PPI"].unique()
                logger.info(f"Report: {len(high_conf_ppis)} PPIs are above {ipsae_col} > {ipsae_filter}.")

        # Run structural analysis for ALL candidates
        self.analyze_peptide_proteins_pairs(**kwargs)

    def _get_candidate_clusters(self, cluster_ratio_threshold: float = 5.0,
                                min_peptide_len: int = 5) -> pd.DataFrame:
        """
        Identifies candidate peptide-protein interactions based on cluster geometry.

        Filters clusters that have a high aspect ratio (elongated shape), suggesting
        a peptide binding to a larger protein surface. It determines which chain
        corresponds to the 'Binder' (protein) and which to the 'Peptide' based on
        the dimensions of the interaction interface.

        Parameters
        ----------
        cluster_ratio_threshold : float, optional
            The minimum aspect ratio (max_side / min_side) required to consider
            a cluster as a peptide candidate. Defaults to 5.0.
        min_peptide_len : int, optional
            The minimum length (in residues) of the interface to be considered valid.
            Defaults to 5.

        Returns
        -------
        pd.DataFrame
            A DataFrame containing candidate clusters with additional columns:
            - Binder_name, Binder_chain, Binder_start, Binder_end
            - Peptide_name, Peptide_chain, Peptide_start, Peptide_end
        """
        # 1. Validate Data Availability
        if self._cluster_data is None or self._cluster_data.empty:
            logger.warning("Cluster data is empty. No candidates to process.")
            return pd.DataFrame()

        #Generate a copy of the df with candidate clusters
        df = self._cluster_data.copy()

        # 2. Enforce post-59fc72c cluster_info schema (reject legacy inverted Cluster_ratio CSVs)
        if "cluster_ratio" not in df.columns:
            if "Cluster_ratio" in df.columns:
                raise ValueError(
                    "Legacy 'Cluster_ratio' column detected (pre-59fc72c inverted PAE axis convention). "
                    "Regenerate clusters_data.csv with the current InteractomeProcessor."
                )
            raise ValueError("Required column 'cluster_ratio' not found in cluster data.")
        ratio_col = "cluster_ratio"

        # 3. Apply Filters (Geometry & Thresholds)
        # Ensure dimensions are positive and ratio meets threshold
        mask = (
            (df["x_len"] > 0) &
            (df["y_len"] > 0) &
            (df[ratio_col] > cluster_ratio_threshold) &
            (df["x_len"] >= min_peptide_len) &
            (df["y_len"] >= min_peptide_len)
        )
        candidate_clusters = df[mask].copy()

        # 4. Process Candidates (Identify Binder vs Peptide)
        # InteractomeProcessor.cluster_info convention:
        #   rows [:, 0] -> y (Chain A, orf_a), 0-based
        #   cols [:, 1] -> x (Chain B, orf_b), 0-based
        # PDB resid is 1-based, so every matrix index is shifted by +1.
        new_cols = {
            "Binder_chain": [], "Binder_name": [], "Binder_start": [], "Binder_end": [],
            "Peptide_chain": [], "Peptide_name": [], "Peptide_start": [], "Peptide_end": []
        }

        for _, row in candidate_clusters.iterrows():
            # Robust split (take first two elements only) to handle names like "GenA__GenB__v2"
            parts = row["PPI"].split("__")
            if len(parts) >= 2:
                orf_a, orf_b = parts[:2]
            else:
                # Fallback for malformed PPI IDs
                orf_a, orf_b = row["PPI"], ""

            if row["y_len"] > row["x_len"]:
                # Chain A (y) spans more residues -> Binder = A, Peptide = B
                new_cols["Binder_chain"].append("A")
                new_cols["Peptide_chain"].append("B")
                new_cols["Binder_start"].append(int(row["y_min"]) + 1)
                new_cols["Binder_end"].append(int(row["y_max"]) + 1)
                new_cols["Peptide_start"].append(int(row["x_min"]) + 1)
                new_cols["Peptide_end"].append(int(row["x_max"]) + 1)
                new_cols["Binder_name"].append(orf_a)
                new_cols["Peptide_name"].append(orf_b)
            else:
                # Chain B (x) spans more or equal residues -> Binder = B, Peptide = A
                new_cols["Binder_chain"].append("B")
                new_cols["Peptide_chain"].append("A")
                new_cols["Binder_start"].append(int(row["x_min"]) + 1)
                new_cols["Binder_end"].append(int(row["x_max"]) + 1)
                new_cols["Peptide_start"].append(int(row["y_min"]) + 1)
                new_cols["Peptide_end"].append(int(row["y_max"]) + 1)
                new_cols["Binder_name"].append(orf_b)
                new_cols["Peptide_name"].append(orf_a)

        # 5. Assign new columns to DataFrame
        for col_name, data_list in new_cols.items():
            candidate_clusters[col_name] = data_list


        # Return with a clean index
        return candidate_clusters.reset_index(drop=True)

    def _curate_protein_peptide_models(self, data: pd.Series) -> Molecule:
        """
        Loads a PDB model and standardizes chain identifiers for analysis.

        This method ensures a consistent schema where:
        1. Chain A represents the 'Binder' (Protein).
        2. Chain B represents the 'Peptide'.
        3. Only the interface residues of the peptide are kept.

        Parameters
        ----------
        data : pd.Series
            A row from the candidate clusters DataFrame containing:
            - "path": Path to the PDB file.
            - "Peptide_chain": Original chain ID of the peptide ('A' or 'B').
            - "Peptide_start": Start residue index of the peptide interface.
            - "Peptide_end": End residue index of the peptide interface.

        Returns
        -------
        Molecule
            A MoleculeKit object with standardized chains and filtered atoms.
        """
        # Extract and cast types
        mol_path = str(data["path"])
        peptide_chain = str(data["Peptide_chain"])
        peptide_start = int(data["Peptide_start"])
        peptide_end = int(data["Peptide_end"])

        mol = Molecule(mol_path)

        # Standardize: Binder -> A, Peptide -> B
        if peptide_chain == "A":
            existing_chains = set(mol.chain)
            tmp_chain = next(
                (c for c in _TEMP_CHAIN_CANDIDATES if c not in existing_chains),
                None,
            )
            if tmp_chain is None:
                raise ValueError(
                    "Cannot swap chains A and B: all 34 candidate temporary single-character "
                    "chain IDs are already occupied."
                )
            mol.set("chain", tmp_chain, "chain A")  # Peptide(A) -> tmp
            mol.set("chain", "A", "chain B")        # Binder(B) -> A
            mol.set("chain", "B", f"chain {tmp_chain}")  # Peptide(tmp) -> B

        # Filter: Keep Binder (A) or Peptide (B) within interface range
        mol.filter(f"(chain A) or (chain B and resid {peptide_start} to {peptide_end})")
        return mol

    def _create_binder_alignments(self,
                                  model_to_align: str,
                                  reference_model: Union[str, Molecule]) -> Molecule:
        """
        Aligns a target protein model to a reference structure based on the Binder (Chain A).

        This method performs a structural alignment using the following steps:
        1. Loads the target model.
        2. Filters the target's Chain A to keep only residues present in the reference
           (ensuring a valid index-based alignment).
        3. Preserves Chain B (Peptide) entirely.
        4. Aligns the filtered target to the reference.

        Parameters
        ----------
        model_to_align : str
            Path to the PDB file of the model to be aligned.
        reference_model : str or Molecule
            The reference structure used as the fixed point. Can be a file path
            (str) or a loaded Molecule object.

        Returns
        -------
        Molecule
            The aligned Molecule object (containing filtered Chain A + Chain B).
        """
        # 1. Resolve Reference Model (Path vs Object)
        if isinstance(reference_model, (str, Path)):
            reference_mol = Molecule(str(reference_model))
        elif isinstance(reference_model, Molecule):
            reference_mol = reference_model
        else:
            raise ValueError("reference_model should be a path (str) or a Molecule instance")

        # 2. Load Target Model
        tmp_mol = Molecule(str(model_to_align))

        # 3. Intersect unique Chain A CA residue IDs between reference and target
        ref_ca_resids = set(
            reference_mol.resid[(reference_mol.chain == "A") & (reference_mol.name == "CA")]
        )
        tmp_ca_resids = set(
            tmp_mol.resid[(tmp_mol.chain == "A") & (tmp_mol.name == "CA")]
        )
        common_resids = sorted(ref_ca_resids & tmp_ca_resids)
        if not common_resids:
            raise ValueError(
                "No common Chain A CA residues found between target and reference model."
            )
        common_resid_str = " ".join(str(r) for r in common_resids)

        # 4. Filter Target: keep common Chain A residues + entire Chain B (Peptide)
        tmp_mol.filter(f"(chain A and resid {common_resid_str}) or (chain B)")

        # 5. Align on Chain A CA atoms (robust to sidechain/terminal atom differences)
        tmp_mol.align(
            "chain A and name CA",
            refmol=reference_mol,
            refsel=f"chain A and resid {common_resid_str} and name CA",
            mode="index",
        )
        return tmp_mol

    def _get_reference_structure_for_binder(self, all_structs: List[str]) -> Molecule:
        """
        Selects the best structural model to serve as a reference for alignment.

        The selection relies on the pLDDT score.
        It selects the model with the highest median pLDDT for Chain A (Binder)
        and trims it to keep only the high-confidence residues (pLDDT > 70).

        Parameters
        ----------
        all_structs : List[str]
            A list of file paths to the PDB models.

        Returns
        -------
        Molecule
            A MoleculeKit object of the reference binder, containing only
            Chain A residues with high structural confidence.
        """
        if len(all_structs) == 0:
            raise ValueError("all_structs must be non-empty.")

        # Stream PDBs one by one (O(1) RAM) to find the model with highest median Chain A pLDDT
        best_score = -np.inf
        best_path = None
        for struct_path in all_structs:
            mol = Molecule(str(struct_path))
            mask_a = mol.chain == "A"
            if np.any(mask_a):
                score = float(np.median(mol.beta[mask_a]))
            else:
                score = 0.0
            if score > best_score:
                best_score = score
                best_path = struct_path
            del mol

        reference_mol = Molecule(str(best_path))

        # 1. Filter: Keep only Chain A
        reference_mol.filter("chain A")

        # 2. Filter: Keep only high confidence residues (pLDDT > 70)
        # Get Residue IDs of CA atoms where Beta > 70
        # We use CA atoms as representative for the whole residue to avoid duplicates
        mask_ca = reference_mol.name == "CA"

        # Two-step masking:
        # 1. Get betas for CAs.
        # 2. Check which are > 70.
        # 3. Apply that boolean mask to the resids of CAs.
        high_conf_mask = reference_mol.beta[mask_ca] > 70
        reference_resids = reference_mol.resid[mask_ca][high_conf_mask]

        # Create selection string
        reference_resids = reference_resids.astype(str)
        reference_resid_str = ' '.join(reference_resids)

        # Apply final filter
        if reference_resid_str:
            reference_mol.filter(f"resid {reference_resid_str}")
        else:
            logger.warning("No high-confidence residues (pLDDT > 70) found in best model. Returning full Chain A.")

        return reference_mol

    def analyze_peptide_proteins_pairs(self, overwrite: bool = False, **kwargs):
        """
        Executes the structural analysis pipeline for peptide-protein interactions.
        """
        # 1. Setup Directories
        output_root = Path(self.output_path) / "prot_peptide"
        output_root.mkdir(parents=True, exist_ok=True)

        # Extract filtering arguments intended for _get_candidate_clusters
        filter_args = {
            'cluster_ratio_threshold': kwargs.pop('cluster_ratio_threshold', 5.0),
            'min_peptide_len': kwargs.pop('min_peptide_len', 5)
        }

        # 2. Identify Candidates
        self._candidate_clusters = self._get_candidate_clusters(**filter_args)

        if self._candidate_clusters is None or self._candidate_clusters.empty:
            logger.warning("No candidate peptide-protein clusters found. Skipping analysis.")
            return

        # Create folder structure for each unique binder
        for binder in self._candidate_clusters.Binder_name.unique():
            binder_dir = output_root / binder
            (binder_dir / "filtered").mkdir(parents=True, exist_ok=True)
            (binder_dir / "aligned").mkdir(parents=True, exist_ok=True)

        # 3. Prepare Working DataFrame
        cols = ["PPI", "model_num", "x_len", "y_len",
                "Binder_name", "Binder_chain", "Binder_start", "Binder_end",
                "Peptide_name", "Peptide_chain", "Peptide_start", "Peptide_end", "path"]

        df = self._candidate_clusters.loc[:, cols].copy()

        # Generate Unique IDs (PPI + Model + ClusterID)
        df.loc[:, "PPI"] = (
            df.PPI
            + "_" + self._candidate_clusters.model_num.astype(str)
            + "_" + self._candidate_clusters.cluster_id.astype(str)
        )

        # 4. Filtering Loop (Curate Structures)
        filtered_names = []
        for idx, row in df.iterrows():
            output_file = output_root / row.Binder_name / "filtered" / f"{row.PPI}.pdb"
            output_name = str(output_file)
            filtered_names.append(output_name)

            if overwrite or not output_file.exists():
                mol = self._curate_protein_peptide_models(row)
                mol.write(output_name)
            else:
                logger.info(f"Skipping {output_name}, already filtered...")
        df.loc[:, "filtered_path"] = filtered_names

        # 5. Analysis Loop per Binder
        binder_frames = []

        for binder in self._candidate_clusters.Binder_name.unique():
            binder_dir = output_root / binder
            aligned_dir = binder_dir / "aligned"

            ppi_data = df.loc[self._candidate_clusters.Binder_name == binder, :].copy()
            all_structs = ppi_data.filtered_path.values

            if len(all_structs) == 0:
                logger.warning(f"No valid models for binder {binder} after filtering. Skipping...")
                continue

            # A. Get/Create Reference Structure
            reference_file = binder_dir / f"reference_{binder}.pdb"
            reference_output_name = str(reference_file)
            if overwrite or not reference_file.exists():
                reference_molecule = self._get_reference_structure_for_binder(all_structs)
                reference_molecule.write(reference_output_name)
            else:
                reference_molecule = Molecule(reference_output_name)
                logger.info(f"Skipping reference generation for {binder}, exists...")

            # B. Alignment Loop (Path-based, never string-replace 'filtered')
            aligned_models = []
            for tmp_mol_name in all_structs:
                aligned_file = aligned_dir / Path(tmp_mol_name).name
                tmp_mol_name_aligned = str(aligned_file)

                if overwrite or not aligned_file.exists():
                    tmp_mol = self._create_binder_alignments(tmp_mol_name, reference_molecule)
                    tmp_mol.write(tmp_mol_name_aligned)
                else:
                    logger.debug(f"Skipping alignment for {tmp_mol_name_aligned}...")

                aligned_models.append(tmp_mol_name_aligned)

            ppi_data.loc[:, "aligned_path"] = aligned_models

            # C. Clustering (DBSCAN)
            tmp_df, cluster_info = self.cluster_protein_peptides(aligned_models, reference_output_name, **kwargs)

            labels = cluster_info.get("cluster_labels", np.array([]))
            centers = cluster_info.get("peptide_centers", np.empty((0, 3)))

            if len(labels) == 0:
                logger.warning(f"No spatial clusters found for {binder}. Skipping ChimeraX generation.")
                continue

            if not tmp_df.empty:
                tmp_df = tmp_df.copy()
                tmp_df.insert(0, "Binder", binder)
                binder_frames.append(tmp_df)

            # D. Visualization Preparation (ChimeraX)
            if len(labels) == len(ppi_data):
                ppi_data.loc[:, "Cluster_info"] = labels
                ppi_data.loc[:, "Center_X"] = centers[:, 0]
                ppi_data.loc[:, "Center_Y"] = centers[:, 1]
                ppi_data.loc[:, "Center_Z"] = centers[:, 2]

                self._create_chimera_session(ppi_data, reference_output_name, tmp_df)
            else:
                logger.error(f"Shape mismatch for {binder}: labels({len(labels)}) != data({len(ppi_data)}). Skipping.")

        # 6. Save Final Summary & populate self._binder_data
        binder_df = (
            pd.concat(binder_frames, ignore_index=True)
            if binder_frames
            else pd.DataFrame(columns=_BINDER_CSV_COLS)
        )
        self._binder_data = binder_df
        binder_df.to_csv(Path(self.output_path) / "peptide_binder_info.csv", index=False)

    def _create_chimera_session(self,
                                ppi_data: pd.DataFrame,
                                ref_model: str,
                                cluster_info: pd.DataFrame):
        """
        Generates and executes a ChimeraX script (.cxc) to visualize the analysis.

        This method writes a set of ChimeraX commands to:
        1. Load the reference binder structure.
        2. Color the binder's interface residues according to the cluster they interact with.
        3. Load and align all peptide structures, colored by their cluster ID.
        4. Represent cluster centroids as spheres.
        5. Save the session as a .cxs file for easy reopening.

        Parameters
        ----------
        ppi_data : pd.DataFrame
            DataFrame containing details of the peptide models (paths, cluster IDs, etc.).
        ref_model : str
            Path to the reference PDB file of the binder.
        cluster_info : pd.DataFrame
            Summary DataFrame containing cluster labels, centroids, and interacting residues.
        """
        ppi_data = ppi_data.copy()
        binder = ppi_data.Binder_name.values[0]

        # Use Pathlib for robust path handling
        base_dir = Path(self.output_path) / "prot_peptide" / binder
        base_dir.mkdir(parents=True, exist_ok=True)
        script_path = base_dir / f"{binder}_peptide_binding.cxc"
        session_path = base_dir / f"{binder}_peptide_binding.cxs"

        available_colors = ["cyan", "yellow", "magenta", "orange", "cornflower blue"]
        available_colors_ref = ["light coral", "medium slate blue", "orange", "green", "red", "yellow"]

        with open(script_path, "w") as f:
            ## Global settings
            f.write("graphics silhouettes true\n")
            f.write("lighting soft\n")
            f.write("set bg white\n")

            ## Load reference
            f.write(f"\n# --- {binder} REFERENCE ---\n")
            f.write(f"open \"{ref_model}\"\n")
            f.write(f"rename #1 {binder}_ref\n")

            ## Color ref residues based on cluster interactions
            for idx, cluster_data in cluster_info.iterrows():
                cluster_id = int(cluster_data["Cluster_label"])
                if cluster_id == -1:
                    continue  # Skip noise

                # Join residues for selection (guard empty list to avoid invalid 'color #1: ...')
                tmp_sel_str = ",".join(map(str, cluster_data["Residues"]))

                color_index = cluster_id % len(available_colors_ref)
                color_str = available_colors_ref[color_index]

                if tmp_sel_str:
                    f.write(f'color #1:{tmp_sel_str} "{color_str}"\n')

                ## Draw centroid sphere for the cluster (skip non-finite centers)
                cx, cy, cz = cluster_data["Center_X"], cluster_data["Center_Y"], cluster_data["Center_Z"]
                if np.all(np.isfinite([cx, cy, cz])):
                    super_id = f"#5.{cluster_id + 1}"
                    global_center_str = f"{cx},{cy},{cz}"
                    f.write(
                        f'shape sphere name Centroid_{cluster_id + 1}_Mean radius 3 '
                        f'center {global_center_str} color "{color_str}" model {super_id}\n'
                    )

            ## Resolve aligned_path safely via Pathlib (never .str.replace("filtered", "aligned"))
            if "aligned_path" not in ppi_data.columns:
                ppi_data["aligned_path"] = [
                    str(Path(p).parent.parent / "aligned" / Path(p).name)
                    for p in ppi_data["filtered_path"]
                ]

            any_sphere_overall = False
            for tmp_cluster in ppi_data["Cluster_info"].unique():
                tmp_cluster = int(tmp_cluster)
                current_sub_id = tmp_cluster + 2

                if tmp_cluster == -1:
                    color_str = "silver"
                    group_name = "Unclassified"
                else:
                    color_idx = tmp_cluster % len(available_colors)
                    color_str = available_colors[color_idx]
                    group_name = f"Cluster_{tmp_cluster + 1}"

                models_in_cluster = ppi_data.loc[ppi_data["Cluster_info"] == tmp_cluster, :]
                any_sphere_in_group = False

                for i, (idx, row) in enumerate(models_in_cluster.iterrows()):
                    # Model ID hierarchy: #3.ClusterID.ModelIndex
                    pep_id = f"#3.{current_sub_id}.{i + 1}"
                    cen_id = f"#4.{current_sub_id}.{i + 1}"

                    # Open peptide
                    f.write(f"open \"{row['aligned_path']}\" id {pep_id}\n")

                    if tmp_cluster == -1:
                        model_name = f"{row['PPI']}_unclassified"
                    else:
                        model_name = f"{row['PPI']}_c{current_sub_id}"

                    f.write(f"rename {pep_id} {model_name}\n")
                    f.write(f'color {pep_id} "{color_str}"\n')

                    cx, cy, cz = row["Center_X"], row["Center_Y"], row["Center_Z"]
                    if np.all(np.isfinite([cx, cy, cz])):
                        centroid_str = f"{cx},{cy},{cz}"
                        f.write(
                            f'shape sphere name {model_name} radius 1 '
                            f'center {centroid_str} color "{color_str}" model {cen_id}\n'
                        )
                        any_sphere_in_group = True
                        any_sphere_overall = True
                f.write(f"rename #3.{current_sub_id} {group_name}\n")
                if any_sphere_in_group:
                    f.write(f"rename #4.{current_sub_id} {group_name}_Center_of_mass\n")

            ## Final cleanup and save
            f.write("lighting depthCue false\n")
            f.write("rename #3 Peptides\n")
            f.write("hide #3/A cartoon\n")  # Hide the Binder chain in the aligned peptide models
            f.write("hide atoms\n")
            if any_sphere_overall:
                f.write("rename #4 Peptide_centers\n")
            f.write(f'save "{session_path}"\n')
            f.write("exit\n")

        logger.info(f"Executing ChimeraX script: {script_path}")
        try:
            subprocess.run(["chimerax", "--nogui", str(script_path)], check=True)
        except FileNotFoundError:
            logger.error("ChimeraX executable not found in PATH. Script generated but not executed.")
        except subprocess.CalledProcessError as e:
            logger.error(f"ChimeraX execution failed: {e}")

    def cluster_protein_peptides(self, aligned_models: List[str],
                                 reference_model: Union[str, Molecule],
                                 **kwargs) -> tuple:
        """
        Clusters peptide structures based on their spatial position relative to the binder.

        This method uses the DBSCAN algorithm to group peptides that bind to similar
        regions on the reference protein surface. It calculates the centroid (Center of Mass)
        of the peptide backbones (Chain B, CA atoms) and clusters these points.

        Parameters
        ----------
        aligned_models : List[str]
            List of file paths to the aligned PDB models.
        reference_model : str or Molecule
            The reference binder structure used to map the binding sites.
        **kwargs
            Arguments passed to the DBSCAN constructor (e.g., `eps=5`, `min_samples=3`).

        Returns
        -------
        pd.DataFrame
            Summary table with columns:
            - 'Cluster_label': The ID assigned by DBSCAN (-1 indicates noise).
            - 'Center_X/Y/Z': Geometric center of the cluster.
            - 'Residues': List of binder residues within 8Å of the cluster center.
        dict
            Dictionary containing raw 'cluster_labels' and 'peptide_centers' arrays.
        """

        # 1. Load Molecules
        mols = [Molecule(str(i)) for i in aligned_models]

        # 2. Resolve Reference
        if isinstance(reference_model, str):
            ref_mol = Molecule(reference_model)
        elif isinstance(reference_model, Molecule):
            ref_mol = reference_model
        else:
            raise ValueError("reference_model must be a path (str) or Molecule object")

        # 3. Get Reference Geometry
        xyz = ref_mol.get("coords", sel="protein")
        ref_resids = ref_mol.get("resid", sel="protein")

        # 4. Calculate Peptide Centroids (Chain B, Alpha Carbons)

        valid_centroids = []
        valid_indices = []
        for i, tmp_mol in enumerate(mols):
            coords = tmp_mol.get("coords", sel="chain B and name CA")
            if coords.size > 0:
                valid_centroids.append(coords.mean(axis=0))
                valid_indices.append(i)
            else:
                logger.warning(f"Model {aligned_models[i]} has no Chain B CA atoms. Skipping from clustering.")

        if not valid_centroids:
            return pd.DataFrame(), {"cluster_labels": np.array([]), "peptide_centers": np.array([])}

        mols_centroids = np.array(valid_centroids)

        # 5. Perform Clustering (DBSCAN)
        # kwargs allows passing eps, min_samples, etc.
        clustering = DBSCAN(**kwargs).fit(mols_centroids)

        # Adjust cluster labels for original input list
        full_labels = np.full(len(mols), -1, dtype=int)
        for idx, label in zip(valid_indices, clustering.labels_):
            full_labels[idx] = label

        # 6. Analyze Clusters (exclude DBSCAN noise label -1 from summary table)
        cluster_labels = []
        cluster_centers = []
        all_nearby_residues = []

        for cluster_label in np.unique(clustering.labels_):
            if cluster_label == -1:
                continue
            cluster_labels.append(cluster_label)

            # Calculate geometric center of the cluster (mean of peptide centroids)
            mask = clustering.labels_ == cluster_label
            cluster_center = mols_centroids[mask].mean(axis=0)
            cluster_centers.append(cluster_center)

            # 7. Identify Binding Site Residues
            tmp_centroid_distance = xyz - cluster_center
            tmp_euc = np.linalg.norm(tmp_centroid_distance, axis=1)
            nearby_residues = np.unique(ref_resids[tmp_euc < 8])
            all_nearby_residues.append(nearby_residues)

        # 8. Format Output
        if cluster_labels:
            cluster_centers_arr = np.array(cluster_centers)
            results_df = pd.DataFrame({
                "Cluster_label": cluster_labels,
                "Center_X": cluster_centers_arr[:, 0],
                "Center_Y": cluster_centers_arr[:, 1],
                "Center_Z": cluster_centers_arr[:, 2],
                "Residues": all_nearby_residues,
            })
        else:
            results_df = pd.DataFrame(columns=_BINDER_RESULT_COLS)

        valid_center_map = {idx: center for idx, center in zip(valid_indices, valid_centroids)}
        extra_info = {
            "cluster_labels": full_labels,
            "peptide_centers": np.array(
                [
                    valid_center_map[i] if i in valid_center_map else [np.nan, np.nan, np.nan]
                    for i in range(len(mols))
                ],
                dtype=float,
            ),
        }

        return results_df, extra_info
