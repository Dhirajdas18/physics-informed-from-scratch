import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from pinn import spring

ROOT = Path(__file__).resolve().parents[1]


def test_spring_json_matches_exact():
    s = json.loads((ROOT / "site/data/spring.json").read_text())
    t = spring.grid()
    assert np.max(np.abs(np.array(s["t"]) - t)) < 1e-6
    assert np.max(np.abs(np.array(s["x"]) - spring.exact(t))) < 1e-6
    assert s["default_idx"] == spring.data(t)[1].tolist()


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_js():
    files = sorted(str(p) for p in (ROOT / "tests").glob("*.test.mjs"))
    assert len(files) == 2  # mlp + lab-core
    # explicit files: older Node (CI runners) can't take a folder after --test
    r = subprocess.run(["node", "--test", *files], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:]


def test_js_fixture_is_current():
    import importlib.util

    spec = importlib.util.spec_from_file_location("site_data", ROOT / "scripts/site_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    saved = json.loads((ROOT / "tests/fixtures/mlp_adam50.json").read_text())
    fresh = mod.fixture()
    # BLAS sums in a different order on Linux (OpenBLAS) than macOS (Accelerate): allow 1e-12.
    for key in ("init", "final"):
        for a, b in zip(saved[key], fresh[key], strict=True):
            for part in ("W", "b"):
                assert np.allclose(a[part], np.asarray(b[part]), rtol=0, atol=1e-12)
    assert saved["t"] == fresh["t"] and saved["steps"] == fresh["steps"]


def test_js_pinn_fixture_is_current():
    import importlib.util

    spec = importlib.util.spec_from_file_location("site_data", ROOT / "scripts/site_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    saved = json.loads((ROOT / "tests/fixtures/pinn_adam50.json").read_text())
    fresh = mod.pinn_fixture()
    for key in ("init", "final"):
        for a, b in zip(saved[key], fresh[key], strict=True):
            for part in ("W", "b"):
                assert np.allclose(a[part], np.asarray(b[part]), rtol=0, atol=1e-12)
    assert saved["t_phys"] == fresh["t_phys"] and saved["lam"] == fresh["lam"]


def test_js_fix_fixture_is_current():
    import importlib.util

    spec = importlib.util.spec_from_file_location("site_data", ROOT / "scripts/site_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    saved = json.loads((ROOT / "tests/fixtures/fix_adam50.json").read_text())
    fresh = mod.fix_fixture()
    assert saved["t_phys"] == fresh["t_phys"] and saved["steps"] == fresh["steps"]
    for fix in ("anneal", "causal"):
        assert saved[fix]["settings"] == fresh[fix]["settings"]
        assert saved[fix]["info"] == pytest.approx(fresh[fix]["info"], rel=1e-9)
        for a, b in zip(saved[fix]["final"], fresh[fix]["final"], strict=True):
            for part in ("W", "b"):
                assert np.allclose(a[part], np.asarray(b[part]), rtol=1e-9, atol=1e-12)


def test_js_inverse_fixture_is_current():
    import importlib.util

    spec = importlib.util.spec_from_file_location("site_data", ROOT / "scripts/site_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    saved = json.loads((ROOT / "tests/fixtures/inverse_adam50.json").read_text())
    fresh = mod.inverse_fixture()
    assert saved["x"] == pytest.approx(fresh["x"], abs=1e-15)
    assert (saved["d"], saved["w0"]) == pytest.approx((fresh["d"], fresh["w0"]), rel=1e-10)
    for a, b in zip(saved["final"], fresh["final"], strict=True):
        for part in ("W", "b"):
            assert np.allclose(a[part], np.asarray(b[part]), rtol=0, atol=1e-12)
