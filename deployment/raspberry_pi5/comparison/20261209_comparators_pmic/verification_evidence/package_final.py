"""Package an already completed and audited Pi 5 batch; never start hardware work.

Run with the cnn-learning Python only after work/final_verification.json records a
successful audit. The script checks current evidence again, builds a ZIP, verifies
every ZIP member's SHA256 and CRC, then publishes one new output directory.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile
import zipfile


WORK = Path(__file__).resolve().parent
WORKSPACE = WORK.parent
DEFAULT_BATCH = WORKSPACE / "original_batch"
DEFAULT_OUTPUT = WORKSPACE / "outputs/final_results_20261209"
EVIDENCE_NAMES = (
    "final_verification.json", "original_partial_hashes.json", "failure_capture.json",
    "recovery_journal.json", "post_reboot_environment.json", "audit_final.py",
    "package_final.py",
)
FORBIDDEN_NAMES = {
    "ssh_session.py", "host_control.py", "finish_host.py", "recovery_control.py",
    ".env", "id_rsa", "id_ed25519", "id_ecdsa", "credentials", "credentials.json",
    "passwords.json", "secrets.json",
}
SECRET_KEYS = {"password", "passwd", "ssh_password", "private_key", "private_key_data",
               "access_token", "refresh_token", "secret_access_key"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def screen_for_credentials(path):
    """Refuse control/credential files; only explicitly allowed work evidence is used."""
    require(path.name.lower() not in FORBIDDEN_NAMES
            and path.suffix.lower() not in {".pem", ".key", ".p12", ".pfx", ".ppk"},
            f"Refusing to package a credential or operation-control file: {path}")
    if path.suffix.lower() in {".json", ".log", ".txt"}:
        content = path.read_text(encoding="utf-8-sig", errors="strict")
        require(not re.search(r"-----BEGIN (?:[A-Z0-9]+ )?PRIVATE KEY-----", content),
                f"Private-key material detected: {path}")
        if path.suffix.lower() == ".json":
            def scan(value):
                if isinstance(value, dict):
                    for key, item in value.items():
                        require(str(key).casefold() not in SECRET_KEYS or item in (None, "", False),
                                f"Credential field detected in {path.name}: {key}")
                        scan(item)
                elif isinstance(value, list):
                    for item in value:
                        scan(item)
            scan(json.loads(content))


def source_files(root):
    require(root.is_dir() and not root.is_symlink(), f"Invalid source directory: {root}")
    paths = []
    for path in root.rglob("*"):
        require(not path.is_symlink(), f"Symbolic links are not accepted in evidence: {path}")
        require(path.resolve().is_relative_to(root.resolve()), f"Evidence path escapes source: {path}")
        if path.is_file():
            screen_for_credentials(path)
            paths.append(path)
    require(paths, "Original batch directory is empty")
    return sorted(paths, key=lambda p: p.relative_to(root).as_posix())


def verified_copy(source, destination, expected):
    destination.parent.mkdir(parents=True, exist_ok=True)
    require(sha256(source) == expected, f"Source changed before copying: {source}")
    shutil.copy2(source, destination)
    require(sha256(destination) == expected and sha256(source) == expected,
            f"Copy mismatch or changing source: {source}")


def load_and_reverify(batch, verification):
    saved = read_json(verification)
    require(saved.get("passed") is True and saved.get("read_only") is True
            and saved.get("local_only") is True, "Final verification is missing or did not pass")
    require(Path(saved["batch"]).resolve() == batch.resolve(), "Audit refers to another batch")
    for key, count in (("completed_jobs", 50), ("raw_runs_verified", 50), ("models_verified", 10),
                       ("images_per_run", 2325), ("fp32_dtype_verified_runs", 50),
                       ("fp32_prediction_mismatches", 0)):
        require(saved.get(key) == count, f"Final verification has unexpected {key}")
    manifest = read_json(batch / "device/manifest.json")
    progress = read_json(batch / "device/results/progress.json")
    require(progress.get("status") == "completed"
            and progress.get("completed") == [job["job_id"] for job in manifest["jobs"]]
            and len(manifest["jobs"]) == 50, "Refusing to package an incomplete batch")
    # Re-read current inputs so a saved successful JSON cannot authorize packaging
    # data modified since that verification. This imports only the local auditor.
    spec = importlib.util.spec_from_file_location("pi5_final_auditor", WORK / "audit_final.py")
    require(spec is not None and spec.loader is not None, "Cannot load the local auditor")
    auditor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(auditor)
    fresh = {"passed": False, "read_only": True, "local_only": True,
             "batch": str(batch), "archive": saved["archive"]}
    auditor.audit(batch, Path(saved["archive"]), fresh,
                  failure_capture=WORK / "failure_capture.json",
                  original_partial=WORK / "original_partial_hashes.json",
                  recovery_journal=WORK / "recovery_journal.json")
    fresh["passed"] = True
    for key, value in fresh.items():
        if key == "batch":
            continue
        require(saved.get(key) == value, f"Saved verification no longer matches current evidence: {key}")
    return fresh


def report_text(audit, rows, summaries, generated):
    require(len(rows) == 50 and len(summaries) == 10, "Final tables are incomplete")
    recovery = audit["thermal_recovery"]
    failed_count = recovery["excluded_failed_attempts"]
    require(isinstance(failed_count, int) and failed_count >= 1, "Missing thermal failure accounting")
    maximum_gap = max(float(row[key]) for row in rows
                      for key in ("full_max_gap_s", "idle_max_gap_s"))
    require(math.isfinite(maximum_gap) and maximum_gap <= 1,
            "Unexpected sampling gap in validated tables")
    require(all(row[side] == "throttled=0x0" for row in rows
                for side in ("throttled_start", "throttled_end")),
            "An accepted run has a hardware-state flag")
    lines = [
        "# Raspberry Pi 5 power and energy per image for the comparison models", "",
        f"Generated {generated} (Beijing time).", "",
        "The 50 valid measurements cover 10 models trained with seeds 1111, 2222, 3333, 4444, and 5555. "
        "Each model and seed combination contributed one valid measurement. Each run processed the same 2,325 images in the same order. "
        "The table reports arithmetic means ± sample standard deviations across five seeds (variance denominator n − 1 = 4).", "",
        "| Model | Mean onboard PMIC rail power (W) | Energy per image (mJ) |",
        "|---|---:|---:|",
    ]
    for row in summaries:
        power = f"{float(row['rail_mean_w_mean']):.3f} ± {float(row['rail_mean_w_sample_sd']):.3f}"
        energy = f"{float(row['rail_gross_mj_per_image_mean']):.3f} ± {float(row['rail_gross_mj_per_image_sample_sd']):.3f}"
        lines.append(f"| {row['model']} | {power} | {energy} |")
    lines.extend([
        "", "## Measurement scope and statistics", "",
        "The power management integrated circuit (PMIC) provided paired voltage and current readings for 12 onboard rails at approximately 4 Hz. "
        "We summed V × I across the rails at each recorded timestamp, interpolated power at the exact window boundaries, and integrated over time. "
        "Mean power equals total energy divided by the run duration. Energy per image equals total energy divided by 2,325. "
        "Gross energy includes baseline consumption under load. The files runs.csv and model_summary.csv also give net values after subtraction of the idle baseline for each run.", "",
        "The window covered image reading, preprocessing, FP32 inference, and classification output. It excluded model loading, warm-up, separate forward-pass timing, and writing results to disk. "
        "The 12 rails exclude other loads and upstream power losses, so the measurements do not represent total USB-C input power. "
        "The sample standard deviation measures variation across training seeds. It does not measure repeatability across five runs with identical weights.", "",
        "## Thermal interruption and authorized recovery", "",
        "The first ResNet18 attempt with seed 2222 stopped at the hardware check after end-to-end processing. "
        "A diagnostic snapshot taken after the failure showed the historical soft temperature limit flag (throttled=0x80000). This reading does not establish the hardware state at the instant of failure. "
        "See the [Raspberry Pi documentation on status flags](https://www.raspberrypi.com/documentation/computers/os.html#get_throttled). "
        "We excluded this attempt because it lacked complete predictions and logits. "
        "We retained all four original files (phase.json, worker.log, rails.csv, and power_windows.json). "
        "Their SHA-256 hashes match the values recorded in failure_capture.json before recovery.", "",
        "For thermal interruptions, the user authorized preserving the failure evidence, waiting at least 300 seconds, restoring the hardware state, "
        "and rebooting if necessary to clear historical flags. The recovery procedure repeated only the interrupted run and continued with the remaining jobs. "
        f"The batch yielded 50 valid measurements. We retained the records of thermal failures (n = {failed_count}) but excluded them from the statistics. "
        f"There were {50 + failed_count} attempts in total. "
        "We did not repeat the 19 previously completed runs. All 152 files from those runs retained their pre-recovery hashes.", "",
        "Recovery used the original runner. The hardware status was throttled=0x0 before each dispatch. "
        "All previously completed files matched the hashes in the snapshot taken before each dispatch. "
        "The wait after the thermal interruption fell outside the energy measurement window. "
        "The SHA-256 hashes of runner.py, device_infer.py, legacy_meter.py, and the job manifest remained unchanged. "
        "The recovery log records the failure observation time, separately timestamped hardware readings, dispatch time, wait duration, boot ID, "
        "process ID, hashes of completed files, and all hashes of files from failed attempts. Each archived failure directory corresponds to one log entry. "
        f"The shortest recorded interval from observing a failure to dispatching the next run was {recovery['minimum_observed_wait_seconds']:.3f} seconds.", "",
        "## Verification and files", "",
        "All 50 runs passed checks of image paths, order, labels, FP32 data type, and prediction consistency for all 2,325 images per run. "
        "All 116,250 predictions matched both the historical Raspberry Pi classifications and the desktop ONNX reference classifications. "
        "The logits agreed within absolute and relative tolerances of 2 × 10⁻⁴ each. "
        f"The longest interval between consecutive samples in any valid measurement window was {maximum_gap:.6f} seconds. "
        "All hardware status flags were zero at the start and end of every included run.", "",
        "- [Per-run measurements](runs.csv)",
        "- [Five-seed statistics](model_summary.csv)",
        "- [Full verification results](verification.json)",
        "- [Original batch and verification evidence](complete_evidence.zip)",
        "- [ZIP contents and hashes](package_manifest.json)",
        "- [ZIP verification record](package_verification.json)",
        "- [ZIP SHA256](complete_evidence.zip.sha256)", "",
        "The evidence package includes every file in the original batch directory and the explicitly listed verification materials. "
        "It excludes local SSH credentials, the SSH session module, and host scripts for job dispatch, reboot, and recovery.",
    ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=DEFAULT_BATCH)
    parser.add_argument("--verification", type=Path, default=WORK / "final_verification.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    require(output.is_relative_to((WORKSPACE / "outputs").resolve()),
            "Deliverables must remain inside this chat's outputs directory")
    require(not output.exists(), "Output already exists; refusing to overwrite a delivered package")
    require(args.verification.resolve() == (WORK / "final_verification.json").resolve(),
            "Use the agreed work/final_verification.json evidence file")
    for name in EVIDENCE_NAMES:
        path = WORK / name
        require(path.is_file() and not path.is_symlink(), f"Missing required evidence: {name}")
        screen_for_credentials(path)
    audit = load_and_reverify(args.batch, args.verification)
    rows = csv_rows(args.batch / "runs.csv")
    summaries = csv_rows(args.batch / "model_summary.csv")
    generated = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")
    text = report_text(audit, rows, summaries, generated)
    original = source_files(args.batch)
    inputs = {"original_batch/" + p.relative_to(args.batch).as_posix(): p for p in original}
    inputs.update({"verification_evidence/" + name: WORK / name for name in EVIDENCE_NAMES})
    frozen = {relative: sha256(path) for relative, path in inputs.items()}
    with tempfile.TemporaryDirectory(prefix="package_final_", dir=WORK) as temporary:
        staging = Path(temporary).resolve()
        # Verify the directory that TemporaryDirectory will recursively clean up.
        require(staging.is_relative_to(WORK.resolve()), "Temporary directory escaped work")
        payload, deliverables = staging / "payload", staging / "deliverables"
        payload.mkdir()
        deliverables.mkdir()
        for relative, source in inputs.items():
            verified_copy(source, payload / relative, frozen[relative])
        for name in ("runs.csv", "model_summary.csv"):
            verified_copy(args.batch / name, deliverables / name, frozen["original_batch/" + name])
        verified_copy(args.verification, deliverables / "verification.json",
                      frozen["verification_evidence/final_verification.json"])
        (deliverables / "report_en.md").write_text(text, encoding="utf-8-sig")
        (payload / "report_en.md").write_bytes((deliverables / "report_en.md").read_bytes())
        manifest = {
            "format": "pi5-comparator-pmic-evidence-v1", "generated_beijing": generated,
            "valid_measurements": 50,
            "excluded_failed_attempts": audit["thermal_recovery"]["excluded_failed_attempts"],
            "total_attempts": audit["thermal_recovery"]["total_attempts_including_excluded_failures"],
            "original_completed_runs_unchanged": 19,
            "original_batch_source": str(args.batch.resolve()),
            "credential_policy": "Only the original measurement batch and explicitly allowlisted verification evidence; no SSH credentials or host operation-control scripts.",
            "files": {p.relative_to(payload).as_posix(): {"sha256": sha256(p), "bytes": p.stat().st_size}
                      for p in sorted(payload.rglob("*")) if p.is_file()},
        }
        write_json(payload / "package_manifest.json", manifest)
        shutil.copy2(payload / "package_manifest.json", deliverables / "package_manifest.json")
        archive = deliverables / "complete_evidence.zip"
        members = {p.relative_to(payload).as_posix(): p for p in payload.rglob("*") if p.is_file()}
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6,
                             allowZip64=True) as zipped:
            for relative, path in sorted(members.items()):
                zipped.write(path, relative)
        with zipfile.ZipFile(archive, "r") as zipped:
            require(len(zipped.namelist()) == len(members) and set(zipped.namelist()) == set(members),
                    "ZIP inventory differs or contains duplicate names")
            require(zipped.testzip() is None, "ZIP CRC verification failed")
            for relative, path in members.items():
                digest = hashlib.sha256()
                with zipped.open(relative) as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                require(digest.hexdigest() == sha256(path), f"ZIP member SHA256 mismatch: {relative}")
        # Recheck originals after packaging, including the tree inventory, so a
        # still-running writer cannot silently change the delivered snapshot.
        require({p.relative_to(args.batch).as_posix() for p in source_files(args.batch)}
                == {p.relative_to(args.batch).as_posix() for p in original},
                "Original batch inventory changed while packaging")
        for relative, source in inputs.items():
            require(sha256(source) == frozen[relative], f"Evidence changed while packaging: {relative}")
        zip_hash = sha256(archive)
        zip_bytes = archive.stat().st_size
        (deliverables / "complete_evidence.zip.sha256").write_text(
            f"{zip_hash}  complete_evidence.zip\n", encoding="ascii")
        write_json(deliverables / "package_verification.json", {
            "passed": True, "zip_crc_passed": True, "all_member_sha256_passed": True,
            "original_sources_unchanged_during_packaging": True,
            "zip_members": len(members), "zip_bytes": zip_bytes, "zip_sha256": zip_hash,
            "manifest_sha256": sha256(deliverables / "package_manifest.json"),
            "final_verification_sha256": sha256(deliverables / "verification.json"),
        })
        output.parent.mkdir(parents=True, exist_ok=True)
        require(not output.exists(), "Output appeared while packaging; refusing to overwrite")
        deliverables.rename(output)
    print(json.dumps({
        "passed": True, "output": str(output), "report": str(output / "report_en.md"),
        "runs": str(output / "runs.csv"), "model_summary": str(output / "model_summary.csv"),
        "zip": str(output / "complete_evidence.zip"), "zip_bytes": zip_bytes,
        "zip_mib": round(zip_bytes / (1024**2), 2), "zip_sha256": zip_hash,
        "excluded_failed_attempts": audit["thermal_recovery"]["excluded_failed_attempts"],
        "models": audit["independent_summary"],
    }, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print(json.dumps({"passed": False, "error": f"{type(error).__name__}: {error}"},
                         ensure_ascii=False))
        sys.exit(1)
