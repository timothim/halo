"""Run a shell command in the Halo Hopper image on Modal, on this checkout instead of the Halo the image ships.

The image holds Halo at ``/workspace`` as an editable install and carries no tests. The job replaces that copy with
the files git tracks here, plus the untracked files git does not ignore, then runs the command from ``/workspace``.
Nothing git ignores is shipped, so a ``.env`` stays on your machine: pass keys as Modal secrets. The Volume
``halo-runs`` is mounted at ``/mnt/halo`` and holds the Hub cache; write checkpoints and logs there to keep them.

    modal run scripts/cloud/modal_checkout.py --command "ruff check . && pytest -m cpu tests/cpu/conventions"
    modal run scripts/cloud/modal_checkout.py --gpu H100:2 --secrets huggingface-secret \\
        --command "halo launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml -n 2 \\
                   --output_dir=/mnt/halo/checkpoints/qwen3-4b-lora --report_to=none"

The exit status is the command's. ``--gpu`` takes any Hopper GPU string Modal knows (``H100``, ``H200:8``); without it
the job runs on CPU. ``--secrets`` is a comma-separated list of Modal secret names.
"""

import shutil
import subprocess
from pathlib import Path

import modal

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
CHECKOUT_MOUNT = "/checkout"
HALO_ROOT = "/workspace"
VOLUME_MOUNT = "/mnt/halo"


def _shipped_paths(repo_root: Path) -> frozenset[Path]:
    """Every file git tracks or would track under ``repo_root``, with its parent directories, relative to it."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    files = [Path(name) for name in listed.split("\0") if name]
    return frozenset(files).union(parent for file in files for parent in file.parents)


def _halo_image() -> modal.Image:
    image = (
        modal.Image.from_registry(IMAGE)
        .entrypoint([])
        .env(
            {
                "PYTHONPATH": HALO_ROOT,
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "HF_HOME": f"{VOLUME_MOUNT}/hf",
                "HF_DATASETS_CACHE": f"{VOLUME_MOUNT}/hf/datasets",
                "HALO_DATA_ROOT": VOLUME_MOUNT,
            }
        )
    )
    # Inside the container the module is imported again, where there is no checkout to list.
    if not modal.is_local():
        return image
    repo_root = Path(__file__).resolve().parents[2]
    shipped = _shipped_paths(repo_root)
    return image.add_local_dir(repo_root, CHECKOUT_MOUNT, ignore=lambda path: path not in shipped)


app = modal.App("halo-checkout")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.cls(image=_halo_image(), volumes={VOLUME_MOUNT: volume}, timeout=3600)
class Checkout:
    @modal.method()
    def run(self, command: str) -> int:
        """Replace the image's Halo with the shipped checkout, run ``command`` there and return its exit status."""
        root = Path(HALO_ROOT)
        # Emptied first: a file the checkout deleted would otherwise survive from the image's copy.
        for entry in root.iterdir():
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)
            else:
                entry.unlink()
        shutil.copytree(CHECKOUT_MOUNT, root, symlinks=True, dirs_exist_ok=True)
        Path(VOLUME_MOUNT, "hf", "datasets").mkdir(parents=True, exist_ok=True)
        status = subprocess.run(["bash", "-o", "pipefail", "-lc", command], cwd=root).returncode
        volume.commit()
        return status


@app.local_entrypoint()
def main(
    command: str, gpu: str = "", cpu: float = 8.0, memory: int = 32768, timeout: int = 3600, secrets: str = ""
) -> None:
    job = Checkout.with_options(
        gpu=gpu or None,
        cpu=cpu,
        memory=memory,
        timeout=timeout,
        secrets=[modal.Secret.from_name(name) for name in secrets.split(",") if name],
    )
    status = job().run.remote(command)
    if status != 0:
        raise SystemExit(status)
