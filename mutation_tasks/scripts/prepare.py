"""Import the benchmark once, verify it, and prepare the locked M1000 inputs."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from common import copy_config_snapshot, file_sha256, load_expression_frame, write_json
from embed_m1000 import prepared_identity
from make_task_panel import build_panel
from protocol import (
    BASELINES,
    BUNDLE,
    IMPORT_MANIFEST,
    MANIFESTS,
    N_GENES,
    OUTPUTS,
    PINS,
    ROOT,
    RUN_IDENTITY,
    assert_file,
    atomic_directory,
    code_records,
    committed,
    config,
    exclusive,
    panel_and_folds,
    read_csv,
    read_json,
    save_receipt,
    signature,
    verify_files,
    verify_runtime,
)
from verify_baselines import verify_baselines


def import_inputs(cfg: dict) -> None:
    def source_path(variable: str) -> Path:
        value = os.environ.get(variable)
        if not value:
            raise ValueError(f"Original-source bootstrap requires {variable}. See mutation_tasks/README.md.")
        return Path(value).expanduser().resolve(strict=True)

    figure = source_path("FOUNDATIONDX_MUTATION_FIGURE_INPUTS")
    raw = source_path("FOUNDATIONDX_MUTATION_RAW")
    expression = source_path("FOUNDATIONDX_MUTATION_EXPRESSION")
    pretraining = Path(os.environ.get("FOUNDATIONDX_MUTATION_PRETRAINING", ROOT.parent / "Pretraining")).resolve()
    model_source = pretraining / "M1000_128D_best_validation_step_558000"
    pins = read_json(PINS)
    records = {}

    def copy_file(source: Path, destination: Path, expected: str | None = None) -> None:
        assert_file(source, independent=False)
        relative = destination.relative_to(ROOT).as_posix()
        if destination.resolve() != destination:
            raise ValueError(f"Cannot import through a link at {destination}")
        if destination.exists():
            digest = expected or file_sha256(source)
            assert_file(destination, digest)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(f".{destination.name}.import")
            try:
                # The bootstrap lock serializes restarts. A leftover temporary
                # copy never counts as an imported file.
                if temporary.exists():
                    assert_file(temporary)
                    temporary.unlink()
                hasher = hashlib.sha256()
                with source.open("rb") as reader, temporary.open("xb") as writer:
                    for block in iter(lambda: reader.read(8 * 1024 * 1024), b""):
                        writer.write(block)
                        hasher.update(block)
                digest = hasher.hexdigest()
                if expected is not None and digest != expected:
                    raise ValueError(f"Source SHA-256 mismatch for {source}")
                os.replace(temporary, destination)
            finally:
                if temporary.exists():
                    temporary.unlink()
        records[relative] = {"sha256": digest, "bytes": destination.stat().st_size, "source": str(source)}

    def copy_tree(source: Path, destination: Path) -> None:
        if not source.is_dir():
            raise FileNotFoundError(source)
        for path in sorted(source.rglob("*")):
            relative = path.relative_to(source)
            if "__pycache__" in relative.parts or path.suffix == ".pyc":
                continue
            if path.is_symlink():
                raise ValueError(f"Unexpected source link in the import: {path}")
            if path.is_file():
                copy_file(path, destination / relative)

    print("[IMPORT] Published task and baseline files", flush=True)
    for relative, expected in pins["publication_files"].items():
        first = Path(relative).parts[0]
        dest = OUTPUTS if first in {"tasks", "folds", "metrics"} or "model_gene_orders/" in relative else ROOT / "provenance/figure2"
        copy_file(figure / relative, dest / relative, expected)
    for baseline in BASELINES:
        kind = "artifacts" if baseline == "raw_expression" else "embeddings"
        print(f"[IMPORT] {baseline} fold artifacts", flush=True)
        relative = Path(kind) / baseline
        copy_tree(figure / relative, OUTPUTS / relative)

    print("[IMPORT] TCGA inputs and M1000 export", flush=True)
    copy_file(
        expression,
        Path(cfg["expression_path"]),
        pins["expression_sha256"],
    )
    copy_file(raw / "TCGA_driverMutations.csv", Path(cfg["mutation_path"]), pins["mutation_sha256"])
    copy_file(model_source / "EXPORT_MANIFEST.json", BUNDLE / "EXPORT_MANIFEST.json", pins["m1000_export_sha256"])
    for relative, expected in read_json(BUNDLE / "EXPORT_MANIFEST.json")["files"].items():
        copy_file(model_source / relative, BUNDLE / relative, expected)

    assets = ROOT / "assets"
    baseline_assets = {
        "autoencoders": [
            "README.md",
            "autoencoder_archs4/CancerARCHS4_AE_recon_0.169.ckpt",
            "gene_symbol/geneid_symbol107.csv",
            "model_code/AE_model.py",
        ],
        "bulkrnabert": [
            "LICENSE.md",
            "README.md",
            "setup.py",
            "embed_all_tcga_bulkrnabert.py",
            "multiomics_open_research",
            "checkpoints/bulk_rna_bert_tcga",
            "data/bulkrnabert/common_gene_id.txt",
        ],
        "bulkformer": [
            "LICENSE",
            "README.md",
            "extract_tcga_bulkformer.py",
            "bulkformer.yaml",
            "model/config.py",
            "model/bulkformer_147M.pt",
            "data/G_tcga.pt",
            "data/G_tcga_weight.pt",
            "data/esm2_feature_concat.pt",
            "data/interested_gene_list.pt",
            "data/bulkformer_gene_info.csv",
            "utils",
        ],
    }
    for family, paths in baseline_assets.items():
        for relative in paths:
            source = pretraining / family / relative
            destination = assets / family / relative
            if source.is_dir():
                copy_tree(source, destination)
            else:
                copy_file(source, destination)

    print("[IMPORT] Published-cache inputs and local cache snapshots", flush=True)
    cache_differences = {}
    for family in ("bulkrnabert", "bulkformer"):
        provenance = read_json(ROOT / f"provenance/figure2/manifest/model_provenance/{family}_tcga.json")
        for cancer, archive in sorted(provenance["cache_files_by_cancer"].items()):
            cache_rel = Path("ourRun") / cancer / Path(archive["path"]).name
            value_verified = family == "bulkrnabert" and cancer in pins["bulkrnabert_value_verified_cancers"]
            expected = None if value_verified else archive["sha256"]
            destination = assets / family / cache_rel
            copy_file(pretraining / family / cache_rel, destination, expected)
            copied = records[destination.relative_to(ROOT).as_posix()]["sha256"]
            if copied != archive["sha256"]:
                cache_differences[cancer] = {"figure2_sha256": archive["sha256"], "local_sha256": copied}
        for archive in provenance["source_files_by_cancer"].values():
            historical = Path(archive["path"])
            # Recorded sources use raw/tcga_<cohort>/<matrix>.
            if not historical.parent.name.startswith("tcga_"):
                raise ValueError(f"Unexpected TCGA matrix location: {historical}")
            relative = Path(historical.parent.name) / historical.name
            source = raw / relative
            if source.stat().st_size != archive["size_bytes"]:
                raise ValueError(f"Source input size differs from the Figure 2 provenance for {source}")
            copy_file(source, ROOT / "inputs/bulkrnabert" / relative, archive.get("sha256"))

    write_json(IMPORT_MANIFEST, {"schema": 1, "files": records, "bulkrnabert_cache_byte_differences": cache_differences})


def verify_export_selection() -> dict:
    assert_file(BUNDLE / "EXPORT_MANIFEST.json", read_json(PINS)["m1000_export_sha256"])
    manifest = read_json(BUNDLE / "EXPORT_MANIFEST.json")
    selection = read_json(BUNDLE / "metadata/selection.json")
    history_file = BUNDLE / selection["history"]
    assert_file(history_file, selection["history_sha256"])
    history = read_csv(history_file)
    best = history.sort_values(["validation_loss", "step"]).iloc[0]
    if selection != manifest["selection"] or (manifest["model_id"], manifest["step"], manifest["embedding_dim"]) != (
        "M1000_128d", 558000, 128
    ):
        raise ValueError("M1000 export identity differs from the locked checkpoint")
    if (
        not np.isfinite(history.validation_loss).all()
        or not history.validation_samples.eq(selection["validation_samples"]).all()
        or (best.step, best.epoch, best.validation_loss, history.step.max())
        != (558000, 775, selection["validation_loss"], selection["selected_through_step"])
    ):
        raise ValueError("The validation history does not identify the selected M1000 checkpoint")
    return selection


def reproduce_panel(cfg: dict) -> None:
    with tempfile.TemporaryDirectory(prefix=".panel.", dir=OUTPUTS) as temporary:
        local = {**cfg, "output_root": temporary}
        build_panel(local)
        for relative in ("tasks/task_panel_top100.csv", "folds/fold_assignments.csv"):
            pd.testing.assert_frame_equal(read_csv(OUTPUTS / relative), read_csv(Path(temporary) / relative), check_exact=True)


def prepare_expression(cfg: dict, folds: pd.DataFrame, identity: dict) -> None:
    genes = (BUNDLE / "metadata/gene_names.txt").read_text().splitlines()
    if len(genes) != N_GENES or len(set(genes)) != N_GENES:
        raise ValueError("Unexpected M1000 gene order")
    expression = None
    for cancer, rows in folds.groupby("cancer", sort=True):
        sample_ids = sorted(rows.patient_id.unique())
        dest = OUTPUTS / "prepared" / cancer
        expected = prepared_identity(cancer, sample_ids, identity["signature"])
        if committed(dest, expected) is not None:
            continue
        if expression is None:
            expression = load_expression_frame(cfg["expression_path"])
        if not expression.loc[sample_ids, "cancer_type"].astype(str).str.strip().eq(cancer).all():
            raise ValueError(f"TCGA expression cancer metadata differs from the folds for {cancer}")
        values = expression.loc[sample_ids, genes].to_numpy(dtype=np.float32)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Expected complete finite nonnegative TPM inputs for {cancer}")
        with atomic_directory(dest) as temporary:
            np.save(temporary / "tpm.npy", values, allow_pickle=False)
            write_json(temporary / "patients.json", sample_ids)
            save_receipt(temporary, expected, shape=list(values.shape), input_scale="tpm")


def prepare(*, bootstrap: bool) -> None:
    cfg = config()
    runtime = verify_runtime()
    with exclusive("prepare"):
        if not IMPORT_MANIFEST.is_file():
            if not bootstrap:
                raise ValueError("Package inputs are missing. Use the one-time --bootstrap staging option.")
            import_inputs(cfg)
        imported = read_json(IMPORT_MANIFEST)
        verify_files(ROOT, imported["files"])
        selection = verify_export_selection()
        panel, folds = panel_and_folds()
        baselines = verify_baselines(cfg, panel, folds)
        write_json(
            MANIFESTS / "baseline_validation.json",
            {
                "import_manifest_sha256": file_sha256(IMPORT_MANIFEST),
                "baselines": baselines,
                "bulkrnabert_cache_byte_differences": imported["bulkrnabert_cache_byte_differences"],
                "matched_cached_train_and_test_values": True,
                "training_performed": False,
            },
        )
        copy_config_snapshot(cfg)
        payload = {
            "schema": 1,
            "code": code_records(),
            "import_manifest_sha256": file_sha256(IMPORT_MANIFEST),
            "selection": selection,
            "software_versions": runtime,
        }
        identity = {"payload": payload, "signature": signature(payload)}
        if RUN_IDENTITY.is_file():
            if read_json(RUN_IDENTITY) != identity:
                raise ValueError("Prepared run identity changed")
        else:
            reproduce_panel(cfg)
        prepare_expression(cfg, folds, identity)
        write_json(RUN_IDENTITY, identity)
        print(f"[OK] Verified {sum(row['fold_metrics'] for row in baselines.values())} baseline folds and staged {len(panel)} tasks")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true")
    args = parser.parse_args()
    prepare(bootstrap=args.bootstrap)


if __name__ == "__main__":
    main()
