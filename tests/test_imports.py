"""The API image installs runtime dependencies only (no mlflow, shap, matplotlib).

Everything /predict and /explain will import must load without them. Checked in a fresh
Python process, because the test process itself may already have imported mlflow.
"""

import subprocess
import sys

API_MODULES = [
    "credit_risk.config",
    "credit_risk.features",
    "credit_risk.bureau",
    "credit_risk.pipeline",
    "credit_risk.evaluate",
    "credit_risk.policy",
    "credit_risk.explain",
    "credit_risk.tracking",
    "credit_risk.api.schemas",
    "credit_risk.predict",
    "credit_risk.api.app",
]
TRAINING_ONLY = ["mlflow", "shap", "matplotlib"]


def test_api_modules_do_not_import_training_only_packages():
    code = (
        "import importlib, sys\n"
        f"for m in {API_MODULES!r}: importlib.import_module(m)\n"
        f"print(','.join(p for p in {TRAINING_ONLY!r} if p in sys.modules))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "", f"API modules pulled in: {out.stdout.strip()}"


def test_every_module_imports():
    """Every module in the package imports (training ones included, with the dev extras).

    Catches a file overwritten by an old copy (e.g. a stale editor tab) that no longer
    matches what other modules import from it.
    """
    import importlib
    import pkgutil

    import credit_risk

    for module in pkgutil.walk_packages(credit_risk.__path__, prefix="credit_risk."):
        importlib.import_module(module.name)
