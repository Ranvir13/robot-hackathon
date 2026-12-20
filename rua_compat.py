"""Workaround for hebbian-rua 0.3.0 (PyPI wheel sha256 4251dd7d...).

Its native module does not export `NativeInteractiveJob`, but rua_client.py
uses that name as a dataclass annotation, so `import hebbian_rua` fails with
AttributeError. Every method the client calls is present. We preload the
native module and add a placeholder name. Import this BEFORE hebbian_rua.
Interactive jobs (arm.interactive_job) are not used in this project.
"""

import importlib.machinery
import importlib.util
import sys
from pathlib import Path

_NAME = "hebbian_rua.bindings._native"

if _NAME not in sys.modules:
    _spec = importlib.util.find_spec("hebbian_rua")
    assert _spec is not None and _spec.origin is not None, "hebbian-rua is not installed"
    _so = next((Path(_spec.origin).parent / "bindings").glob("_native*.so"))
    _loader = importlib.machinery.ExtensionFileLoader(_NAME, str(_so))
    _mod = importlib.util.module_from_spec(importlib.util.spec_from_loader(_NAME, _loader))
    _loader.exec_module(_mod)
    if not hasattr(_mod, "NativeInteractiveJob"):
        _mod.NativeInteractiveJob = object  # annotation-only placeholder
    sys.modules[_NAME] = _mod
