#!/usr/bin/env python3
"""Build only the pinned ytworks OpenMM plugin on an unaccelerated Linux host."""

import argparse
from importlib.metadata import distribution
import json
import os
from pathlib import Path
import platform
import runpy
import shlex
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
API = runpy.run_path(str(ROOT / "python/openmm_uma/cupotential.py"))
PIN = API["PIN"]
digest = API["digest"]
PATCH = ROOT / "patches/cupotential-sm120.patch"


def run(*args, **kw):
    subprocess.run(args, check=True, **kw)


def output(*args, **kw):
    return subprocess.check_output(args, text=True, **kw).strip()


def prepare(source, work):
    """Read only Git objects. Never run build code from a modified checkout."""
    origin = output("git", "-C", source, "config", "--get", "remote.origin.url")
    if origin.removesuffix(".git") not in (PIN["repository"], "git@github.com:ytworks/cuPotential"):
        raise RuntimeError("Expected a checkout of https://github.com/ytworks/cuPotential")
    if digest(PATCH) != PIN["patch_sha256"]:
        raise RuntimeError("Unreviewed cuPotential patch")
    with tempfile.TemporaryFile() as archive:
        run("git", "-C", source, "archive", PIN["commit"], "plugins/openmm", "include",
            "fetch_cupo", ".cuda-version", "VERSION", "RELEASE_TAG", stdout=archive)
        archive.seek(0)
        run("tar", "-xf", "-", cwd=work, stdin=archive)
    if ((work / ".cuda-version").read_text().strip() != PIN["cuda_toolkit"]
            or "NVIDIA/cuPotential@" + (work / "RELEASE_TAG").read_text().strip() != PIN["runtime"]):
        raise RuntimeError("Source and dependency pins disagree")
    run("git", "apply", "--no-index", "--whitespace=error-all", PATCH, cwd=work,
        env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(work.parent)))
    run("bash", "-n", work / "plugins/openmm/run_build")
    print(f"Checked {PIN['repository']} {PIN['commit']} patch {digest(PATCH)}", flush=True)


def build_env(prefix, work, release):
    env = {name: os.environ[name] for name in
           ("HOME", "PATH", "LD_LIBRARY_PATH", "CMAKE_BUILD_PARALLEL_LEVEL",
            "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "SSL_CERT_FILE", "CUDA_HOME")
           if name in os.environ}
    env.update(OPENMM_PREFIX=str(prefix), CUPO_OPENMM_VERSION=PIN["openmm"],
               GITHUB_REPOSITORY="ytworks/cuPotential", GITHUB_RELEASE_TAG=PIN["commit"],
               CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void", CUDAARCHS="120",
               CUDA_ARCHITECTURES="120", CUPO_REPOSITORY="NVIDIA/cuPotential",
               OPENMM_PLUGIN_DIR=str(work / "empty"), PYTHONNOUSERSITE="1",
               PATH=f"{Path(sys.executable).parent}:{env['PATH']}", PIP_NO_INDEX="1",
               PIP_DISABLE_PIP_VERSION_CHECK="1")
    env.setdefault("CMAKE_BUILD_PARALLEL_LEVEL", "2")
    if release is not None:
        env["CUPO_RELEASE_URL"] = release.resolve(strict=True).as_uri()
    return env


def configure_linker(env, toolkit):
    # Skipping CMake's CUDA ABI probe also skips its implicit link directories.
    # The final C++ link needs both static archives from this exact toolkit.
    for directory in ("lib", "lib64", "targets/x86_64-linux/lib"):
        lib = toolkit / directory
        if all((lib / name).is_file() for name in ("libcudadevrt.a", "libcudart_static.a")):
            env["LIBRARY_PATH"] = str(lib)
            env["LDFLAGS"] = f'-L"{lib}"'
            return
    raise RuntimeError(f"Missing libcudadevrt.a or libcudart_static.a under {toolkit}")


def audit(build_dir, package, env):
    """Static inspection only. In particular, never run ldd or dlopen."""
    commands = json.loads((build_dir / "compile_commands.json").read_text())
    cuda = [item["command"] for item in commands if item["file"].endswith(".cu")]
    # Keep ytworks' CUDA math settings verbatim. Its explicit FTZ override
    # follows --use_fast_math and affects the MM plugin alone.
    expected = ["--use_fast_math", "--ftz=false"]
    if not cuda:
        raise RuntimeError("Missing cuPotential CUDA compilation")
    for command in cuda:
        args = shlex.split(command)
        flags = [arg for arg in args if arg.lstrip("-").startswith(
            ("use_fast_math", "ftz", "prec-div", "prec-sqrt", "fmad"))]
        if (flags != expected or "sm_120" not in command or "-ffast-math" in command
                or any(arg == "native" or "=native" in arg for arg in args)):
            raise RuntimeError("Expected SM120 with original ytworks CUDA math flags")
    lib = package / "lib/libOpenMMNvidiaCUDA.so"
    elf = output("readelf", "-d", lib, env=env)
    for required in ("libOpenMMCUDA.so", "libcupo.so", "libOpenMMNvidia.so"):
        if required not in elf:
            raise RuntimeError(f"Missing link to {required}")
    fatbin = output("cuobjdump", "--list-elf", lib, env=env)
    if "sm_120" not in fatbin:
        raise RuntimeError("No sm_120 code in the plugin")
    return {"cuda_objects": len(cuda), "cuda_math_flags": expected,
            "elf": elf, "fatbin": fatbin}


def build(work, prefix, release, destination):
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise RuntimeError("Requires GPU-free Linux x86_64 with CUDA Toolkit 13.4.3")
    env = build_env(prefix, work, release)
    (work / "empty").mkdir()
    python = Path(sys.executable)
    env["PYTHON_ROOT"] = sys.base_prefix
    env["SWIG_EXECUTABLE"] = shutil.which("swig", path=env["PATH"]) or ""
    if not env["SWIG_EXECUTABLE"]:
        raise RuntimeError("Install SWIG 4.3 or newer in the build environment")
    version = output(python, "-I", "-c",
                     "import sys;print('%s.%s' % sys.version_info[:2])", env=env)
    if version != PIN["python"]:
        raise RuntimeError(f"Wrong build Python {version}")
    for name in ("include/OpenMM.h", "lib/libOpenMM.so", "lib/plugins/libOpenMMCUDA.so"):
        if not (prefix / name).is_file():
            raise RuntimeError(f"Missing OpenMM file: {prefix / name}")
    if output("cmake", "--version", env=env).splitlines()[0] != "cmake version 3.31.10":
        raise RuntimeError("Use the reviewed CMake 3.31.10 CUDA compiler detection logic")
    nvcc = shutil.which("nvcc", path=env["PATH"])
    if not nvcc:
        raise RuntimeError("Missing CUDA Toolkit nvcc in PATH")
    toolkit = Path(nvcc).resolve().parents[1]
    env["CUDACXX"] = nvcc
    version = json.loads((toolkit / "version.json").read_text())["cuda"]["version"]
    if version != PIN["cuda_toolkit"]:
        raise RuntimeError(f"Wrong toolkit {version}")
    configure_linker(env, toolkit)
    plugin = work / "plugins/openmm"
    # This is the fork's own runtime installer, pinned exclusively to its
    # upstream libcupo release. Checks SHA256SUMS before extracting build/.
    run(python, work / "fetch_cupo", cwd=work, env=env)
    run("bash", plugin / "run_build", cwd=work, env=env)
    build_dir = plugin / "build/openmm-8.6"
    stage = build_dir / "package"
    package = stage / "python/nv_openmm_plugin"
    inspection = audit(build_dir, package, env)
    files = {path.relative_to(package).as_posix(): digest(path)
             for pattern in ("*.py", "*.so", "lib/*.so*") for path in package.glob(pattern)}
    linked = {p.name: digest(p) for p in (prefix / "lib/libOpenMM.so",
                                         prefix / "lib/plugins/libOpenMMCUDA.so")}
    metadata = package / "runtime_build.json"
    data = json.loads(metadata.read_text())
    data["netero"] = dict(PIN, files=files, openmm_files=linked)
    metadata.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    record = API["_verify_package"](package)
    wheels = work / "wheels"
    run(python, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
        "--no-index", "--no-cache-dir", "-w", wheels, stage, cwd=work, env=env)
    wheel, = wheels.glob(f"*-{PIN['build_tag']}-cp312-*.whl")
    # Verify the actual packaged files, preserving upstream licenses/notices.
    with ZipFile(wheel) as archive:
        archive.extractall(work / "verify")
    if record != API["_verify_package"](work / "verify/nv_openmm_plugin"):
        raise RuntimeError("Installed and staged wheel records differ")
    destination.mkdir(parents=True, exist_ok=True)
    report = dict(record, wheel=wheel.name, wheel_sha256=digest(wheel), inspection=inspection)
    shutil.copy2(wheel, destination)
    (destination / "provenance.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(destination / wheel.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="ytworks/cuPotential checkout")
    parser.add_argument("--runtime-release", type=Path, help="local SHA256SUMS and libcupo tarball")
    parser.add_argument("--openmm-prefix", type=Path, help="default: installed pip OpenMM.libs")
    parser.add_argument("--output", type=Path, default=Path("build/cupo"))
    parser.add_argument("--check-source", action="store_true",
                        help="archive, verify and patch sources without any build or download")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="netero-cupo-") as directory:
        work = Path(directory).resolve()
        prepare(args.source.resolve(), work)
        if not args.check_source:
            prefix = args.openmm_prefix or distribution("openmm").locate_file("OpenMM.libs")
            build(work, prefix.resolve(), args.runtime_release, args.output.resolve())


if __name__ == "__main__":
    main()
