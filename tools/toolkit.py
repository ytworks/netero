"""Stage the pinned Linux CUDA compiler and link dependencies without driver tools."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

BASE = "https://developer.download.nvidia.com/compute/cuda/redist/"
VERSION = "13.4.3"
DIGEST = "1420d5c676cad98a5ff423d529f116fee92f6b99559a3afdad41e782d6a11dba"
PACKAGES = ("cuda_nvcc", "cuda_crt", "cuda_cudart", "cccl", "cuda_cuobjdump", "cuda_nvrtc",
            "libnvvm", "cuda_nvdisasm", "libcufft", "libcublas")


def download(path, digest, tmp):
    subprocess.run(["curl", "--fail", "--location", "--retry", "4", "--silent", "--show-error",
                    BASE + path, "--output", tmp], check=True)
    with tmp.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError("CUDA archive checksum failed: " + path)


def stage(root):
    root.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d) / "archive"
        download(f"redistrib_{VERSION}.json", DIGEST, tmp)
        manifest = json.loads(tmp.read_text())
        (root / f"redistrib_{VERSION}.json").write_bytes(tmp.read_bytes())
        (root / "version.json").write_text(json.dumps({"cuda": {"version": VERSION}}))
        for name in PACKAGES:
            entry = manifest[name]["linux-x86_64"]
            print(name, entry["sha256"], flush=True)
            download(entry["relative_path"], entry["sha256"], tmp)
            ignore = ["--exclude=*.a"] if name in ("libcufft", "libcublas") else []
            subprocess.run(["tar", "-xJf", tmp, "--strip-components=1", *ignore,
                            "--exclude=*.a.*", "-C", root], check=True)
            tmp.unlink()
    (root / "lib64").symlink_to("lib", target_is_directory=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    stage(parser.parse_args().destination)
