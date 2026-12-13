"""Check that public ``__all__`` exports are documented by Sphinx."""

import importlib
import pkgutil
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

from sphinx.util.inventory import InventoryFile

import cubie

_MISSING = object()
_INVENTORY_PATH = Path(__file__).resolve().parent / "build" / "objects.inv"


def walk_public_modules(package: ModuleType) -> Iterator[ModuleType]:
    """Yield public, non-vendored modules under ``package``."""
    yield package
    if not hasattr(package, "__path__"):
        return
    for info in pkgutil.iter_modules(package.__path__):
        if info.name.startswith("_") or info.name == "vendored":
            continue
        module = importlib.import_module(f"{package.__name__}.{info.name}")
        yield from walk_public_modules(module)


def main() -> int:
    """Check public ``__all__`` exports against ``objects.inv``."""
    with _INVENTORY_PATH.open("rb") as handle:
        inventory = InventoryFile.load(handle, "", lambda _b, uri: uri)
    doc_names = {
        name
        for role, entries in inventory.items()
        if role.startswith("py:")
        for name, item in entries.items()
        if item.uri.startswith("API_reference/")
    }
    modules = list(walk_public_modules(cubie))
    doc_objects = {}
    for name in doc_names:
        mod_name, _, attr = name.rpartition(".")
        mod = sys.modules.get(mod_name)
        obj = _MISSING if mod is None else getattr(mod, attr, _MISSING)
        if obj is not _MISSING:
            doc_objects[(attr, id(obj))] = obj
    missing = []
    for module in modules:
        for symbol in getattr(module, "__all__", None) or ():
            if symbol.startswith("_"):
                continue
            qualified_name = f"{module.__name__}.{symbol}"
            if qualified_name in doc_names:
                continue
            obj = getattr(module, symbol, _MISSING)
            if obj is not _MISSING and (symbol, id(obj)) in doc_objects:
                continue
            missing.append(qualified_name)
    if missing:
        print(f"Found {len(missing)} undocumented public __all__ exports:")
        print("\n".join(f"  {name}" for name in sorted(missing)))
        return 1
    print("All public __all__ exports are documented under API_reference/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
