"""CPU-only adapter contracts. Never import OpenMM or the CUDA plugin here."""

import json
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
cupo = SimpleNamespace(**runpy.run_path(str(ROOT / "python/openmm_uma/cupotential.py")))
builder = SimpleNamespace(**runpy.run_path(str(ROOT / "tools/cupo/build.py")))


class BuildTests(unittest.TestCase):
    def test_host_linker_gets_the_staged_cuda_static_libraries(self):
        with tempfile.TemporaryDirectory() as directory:
            toolkit = Path(directory)
            (toolkit / "lib").mkdir()
            for name in ("libcudadevrt.a", "libcudart_static.a"):
                (toolkit / "lib" / name).touch()
            env = {}
            builder.configure_linker(env, toolkit)
            self.assertEqual(env["LIBRARY_PATH"], str(toolkit / "lib"))
            self.assertEqual(env["LDFLAGS"], f'-L"{toolkit}/lib"')
            self.assertNotIn("LD_LIBRARY_PATH", env)

    def test_refusal_precedes_plugin_discovery(self):
        # Load the real guard directly for stdlib-only discovery on Python 3.9.
        folder = ROOT / "python/openmm_uma"
        approval = SimpleNamespace(**runpy.run_path(str(folder / "approval.py")))
        with patch.dict("os.environ", {"CI": "1"}), \
                patch.dict("sys.modules", {"offline_cupo.approval": approval}), \
                patch("importlib.util.find_spec", side_effect=AssertionError("premature lookup")):
            namespace = runpy.run_path(str(folder / "cupotential.py"),
                                       run_name="offline_cupo.cupotential")
            with self.assertRaisesRegex(RuntimeError, "GPU disabled"):
                namespace["apply_cupotential"](None)
            with self.assertRaisesRegex(RuntimeError, "GPU disabled"):
                namespace["create_integrator"](300, 1, .001, backend="cupotential")

    def test_patch_pin_and_no_native_or_gpu_launcher(self):
        diff = ROOT / "patches/cupotential-sm120.patch"
        self.assertEqual(cupo.digest(diff), cupo.PIN["patch_sha256"])
        with patch.dict("os.environ", {"NV_GPU": "0", "CI_TEST_STAGE": "skip",
                                       "CUDAARCHS": "native", "CUDAFLAGS": "--use_fast_math",
                                       "CUPO_RELEASE_URL": "file:///bad"}):
            env = builder.build_env(Path("/opt/openmm"), Path("/scratch"), None)
        for var in ("NV_GPU", "CI_TEST_STAGE", "CUDAFLAGS", "CUPO_RELEASE_URL"):
            self.assertNotIn(var, env)
        self.assertEqual(env["NVIDIA_VISIBLE_DEVICES"], "void")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(env["CUDA_ARCHITECTURES"], "120")
        self.assertEqual(env["CUDAARCHS"], "120")
        self.assertEqual(env["CUPO_REPOSITORY"], "NVIDIA/cuPotential")

    def test_rejects_unrelated_or_modified_wheel_without_importing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            meta = root / "runtime_build.json"
            meta.write_text("{}")
            with self.assertRaisesRegex(RuntimeError, "repository"):
                cupo._verify_package(root)
            (root / "lib").mkdir()
            names = ("__init__.py", "_nvplugin.so", "nvplugin.py", "lib/libcupo.so.0",
                     "lib/libOpenMMNvidia.so", "lib/libOpenMMNvidiaCUDA.so")
            for name in names:
                (root / name).write_bytes(name.encode())
            files = {name: cupo.digest(root / name) for name in names}
            data = dict(netero=dict(cupo.PIN, files=files), cuda_min="13.4", openmm_series="8.6",
                        library_sha256=files["lib/libcupo.so.0"],
                        plugin_library_sha256=files["lib/libOpenMMNvidiaCUDA.so"])
            meta.write_text(json.dumps(data))
            self.assertEqual(cupo._verify_package(root), data["netero"])
            for field in ("commit", "patch_sha256", "openmm", "arch"):
                with self.subTest(field=field):
                    wrong = dict(data, netero=dict(data["netero"], **{field: "different"}))
                    meta.write_text(json.dumps(wrong))
                    with self.assertRaisesRegex(RuntimeError, field):
                        cupo._verify_package(root)
            meta.write_text(json.dumps(data))
            (root / "lib/libOpenMMNvidiaCUDA.so").write_bytes(b"replacement")
            with self.assertRaisesRegex(RuntimeError, "hash mismatch"):
                cupo._verify_package(root)


class StockForce:
    PME, LJPME = 4, 5

    def getName(self):
        return "PME"

    def getForceGroup(self):
        return 3

    def getNonbondedMethod(self):
        return self.PME

    def getIncludeDirectSpace(self):
        return True

    def getReciprocalSpaceForceGroup(self):
        return -1

    def getEwaldErrorTolerance(self):
        return 5e-4

    def getNumExceptions(self):
        return 1

    def getExceptionsUsePeriodicBoundaryConditions(self):
        return True


class CustomForce:
    CutoffPeriodic = 2


class ConvertedForce:
    AutoBoxSafety = -1
    PME = 0

    def __init__(self, source, box, method):
        self.source, self.box, self.method = source, box, method

    def setDispersionCorrectionFollowsParameters(self, enabled):
        self.follow = enabled


class StockSystem(list):
    getNumForces = list.__len__
    getForce = list.__getitem__
    removeForce = list.pop

    def addForce(self, force):
        self.append(force)
        return len(self) - 1


mm = SimpleNamespace(NonbondedForce=StockForce, CustomNonbondedForce=CustomForce)
nv = SimpleNamespace(NonbondedForce=ConvertedForce)


class ConversionTests(unittest.TestCase):
    def test_unsupported_custom_definitions_stay_on_openmm(self):
        source = CustomForce()
        source.getNonbondedMethod = lambda: source.CutoffPeriodic
        features = ("getNumInteractionGroups", "getNumTabulatedFunctions",
                    "getNumComputedValues", "getNumEnergyParameterDerivatives")
        for method in features:
            setattr(source, method, Mock(return_value=0))
        self.assertIsNone(cupo._unsupported(source, mm))
        for method in features:
            with self.subTest(method=method), patch.object(source, method, return_value=1):
                self.assertIsNotNone(cupo._unsupported(source, mm))

    def test_refuses_empty_replacement_without_mutating(self):
        for method, value in (("getIncludeDirectSpace", False), ("getReciprocalSpaceForceGroup", 7),
                              ("getEwaldErrorTolerance", 1e-5), ("getNonbondedMethod", 0),
                              ("getExceptionsUsePeriodicBoundaryConditions", False)):
            with self.subTest(method=method):
                source = StockForce()
                setattr(source, method, Mock(return_value=value))
                system = StockSystem([source])
                with self.assertRaisesRegex(RuntimeError, "No compatible"):
                    cupo._replace(system, mm, nv)
                self.assertEqual(system, [source])

    def test_keeps_unsupported_and_converts_multiple_sources_exactly_once(self):
        first, reciprocal, second = StockForce(), StockForce(), StockForce()
        reciprocal.getIncludeDirectSpace = lambda: False
        system = StockSystem([first, reciprocal, second])
        report = cupo._replace(system, mm, nv)
        self.assertEqual(len(system), 3)
        self.assertIs(system[0], reciprocal)
        self.assertIn("reciprocal-only", report[1]["kept"])
        for i, source in ((0, first), (2, second)):
            replaced = system[report[i]["new_index"]]
            self.assertIs(replaced.source, source)
            self.assertEqual(replaced.method, ConvertedForce.PME)
            self.assertFalse(replaced.follow)
        with self.assertRaisesRegex(ValueError, "once"):
            cupo._replace(system, mm, nv)

    def test_failed_addition_leaves_the_stock_system_intact(self):
        first, second = StockForce(), StockForce()
        system = StockSystem([first, second])
        original = system.addForce

        def add(force):
            if len(system) == 3:
                raise RuntimeError("transfer failed")
            return original(force)

        system.addForce = add
        with self.assertRaisesRegex(RuntimeError, "transfer failed"):
            cupo._replace(system, mm, nv)
        self.assertEqual(system, [first, second])


if __name__ == "__main__":
    unittest.main()
