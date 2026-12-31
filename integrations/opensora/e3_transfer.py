"""Acknowledged cross-host transfer and deletion protection for E3 stages."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from safetensors.torch import load_file

from shape_balancer.e3_artifact_contract import (
    CheckpointIdentity,
    TransferReceipt,
    load_json,
    sha256_file,
    write_json_atomic,
)


LoadabilityCheck = Callable[[Path, CheckpointIdentity], bool]


def receive_stage(
    incoming_dir: Path,
    *,
    destination_root: Path,
    destination_host: str,
    accelerator_loadability_check: LoadabilityCheck,
) -> TransferReceipt:
    identity = CheckpointIdentity.from_dict(load_json(incoming_dir / "checkpoint.json"))
    for name in ("model.safetensors", "ema.safetensors"):
        path = incoming_dir / name
        if not path.is_file():
            raise ValueError(f"incoming stage missing {name}")
        load_file(str(path), device="cpu")
    final = (
        destination_root
        / identity.source_run_id
        / identity.e3_system
        / f"stage_{identity.logical_step:04d}"
    )
    if incoming_dir.resolve() == final.resolve():
        raise ValueError("incoming and verified stage paths must differ")
    partial = final.with_name(f"{final.name}.partial")
    if final.exists() or partial.exists():
        raise FileExistsError(f"verified stage already exists: {final}")
    partial.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copytree(incoming_dir, partial)
        if not accelerator_loadability_check(partial, identity):
            raise RuntimeError("accelerator loadability check failed")
        file_sha256 = {
            name: sha256_file(partial / name)
            for name in ("model.safetensors", "ema.safetensors")
        }
        os.replace(partial, final)
    except BaseException:
        if partial.exists():
            shutil.rmtree(partial)
        raise
    receipt = TransferReceipt(
        schema_version=1,
        source_run_id=identity.source_run_id,
        source_host=identity.source_host,
        destination_host=destination_host,
        e3_system=identity.e3_system,
        seed=identity.seed,
        logical_step=identity.logical_step,
        destination_path=str(final.resolve()),
        file_sha256=file_sha256,
        cpu_loadable=True,
        accelerator_loadable=True,
        received_at_utc=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    )
    write_json_atomic(final / "RECEIVED.json", receipt.to_dict())
    shutil.rmtree(incoming_dir)
    return receipt


def verify_receipt_before_delete(stage_dir: Path, receipt: TransferReceipt) -> None:
    resolved = stage_dir.resolve()
    if resolved.parent.name != "checkpoints" or not resolved.name.startswith("stage_"):
        raise ValueError("delete target must be one stage directly under checkpoints")
    if resolved.name == "resume_latest":
        raise ValueError("resume_latest cannot be deleted by stage transfer")
    identity = CheckpointIdentity.from_dict(load_json(resolved / "checkpoint.json"))
    identity_fields = (
        receipt.source_run_id == identity.source_run_id,
        receipt.source_host == identity.source_host,
        receipt.e3_system == identity.e3_system,
        receipt.seed == identity.seed,
        receipt.logical_step == identity.logical_step,
    )
    if not all(identity_fields):
        raise ValueError("receipt identity does not match stage")
    local_hashes = {
        name: sha256_file(resolved / "inference" / name)
        for name in ("model.safetensors", "ema.safetensors")
    }
    if receipt.file_sha256 != local_hashes:
        raise ValueError("receipt hash does not match local stage")
    receipt_dir = resolved.parent / "receipts"
    receipt_dir.mkdir(exist_ok=True)
    write_json_atomic(receipt_dir / f"{resolved.name}.RECEIVED.json", receipt.to_dict())
    shutil.rmtree(resolved)


def transfer_stage(
    stage_dir: Path,
    *,
    destination: str,
    ssh_alias: str,
    receiver_command: str,
) -> TransferReceipt:
    source = stage_dir / "inference"
    checkpoint = stage_dir / "checkpoint.json"
    if not source.is_dir() or not checkpoint.is_file():
        raise ValueError("stage is incomplete")
    remote_partial = f"{destination}.partial"
    subprocess.run(["ssh", ssh_alias, "mkdir", "-p", remote_partial], check=True)
    subprocess.run(
        ["rsync", "-a", "--partial", "--checksum", f"{source}/", f"{ssh_alias}:{remote_partial}/"],
        check=True,
    )
    subprocess.run(
        ["rsync", "-a", "--checksum", str(checkpoint), f"{ssh_alias}:{remote_partial}/checkpoint.json"],
        check=True,
    )
    result = subprocess.run(
        ["ssh", ssh_alias, *receiver_command.split(), "--incoming", remote_partial],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    return TransferReceipt.from_dict(payload)
