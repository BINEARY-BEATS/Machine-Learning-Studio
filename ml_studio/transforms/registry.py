"""Transform Registry for auto-discovery."""

import importlib
import pkgutil
from typing import Type

from .base import BaseTransform

# Globals
_REGISTRY: dict[str, Type[BaseTransform]] = {}
_CATEGORIES: dict[str, list[Type[BaseTransform]]] = {}

def _auto_discover():
    """Discover all BaseTransform subclasses in the ml_studio.transforms package."""
    if _REGISTRY:
        return

    # Import all submodules to trigger class registration
    import ml_studio.transforms
    from ml_studio.app.logger import get_logger

    log = get_logger("transforms.registry")
    for _, module_name, _ in pkgutil.iter_modules(ml_studio.transforms.__path__):
        if module_name not in ["base", "registry"]:
            try:
                importlib.import_module(f"ml_studio.transforms.{module_name}")
            except Exception as exc:
                log.warning("Skipping transform module %s: %s", module_name, exc)


    def get_all_subclasses(cls):
        all_subclasses = []
        for subclass in cls.__subclasses__():
            all_subclasses.append(subclass)
            all_subclasses.extend(get_all_subclasses(subclass))
        return all_subclasses

    # Build registry
    for cls in get_all_subclasses(BaseTransform):
        # Skip abstract / unfinished / test-only spy transforms
        if cls.__name__ in ("BaseKFoldEncoder",) or "tests" in cls.__module__:
            continue
        name = cls.__name__
        _REGISTRY[name] = cls

        # Hidden from GUI picker (still constructible via get / clone_unfitted)
        if name in ("CustomPython", "AutoEncode", "DropContext"):
            continue

        module_name = cls.__module__.split('.')[-1]
        if module_name not in _CATEGORIES:
            _CATEGORIES[module_name] = []
        _CATEGORIES[module_name].append(cls)


def list_all() -> list[dict]:
    """Return a list of all available transforms."""
    _auto_discover()
    result = []
    for category, classes in _CATEGORIES.items():
        for cls in classes:
            result.append({
                "name": cls.__name__,
                "category": category,
                "schema": cls.get_schema(),
                "doc": cls.__doc__
            })
    return result

def get(name: str) -> Type[BaseTransform]:
    """Get a transform class by name."""
    _auto_discover()
    if name not in _REGISTRY:
        raise ValueError(f"Transform '{name}' not found in registry.")
    return _REGISTRY[name]

def get_by_category(category: str) -> list[Type[BaseTransform]]:
    """Get all transforms in a specific category."""
    _auto_discover()
    return _CATEGORIES.get(category, [])
