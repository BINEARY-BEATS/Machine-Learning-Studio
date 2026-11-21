"""Pipeline Recipe engine."""

import yaml
from pathlib import Path
from ml_studio.core.pipeline import Pipeline
from ml_studio.transforms.registry import get as get_transform


# Define the default recipes directory
RECIPES_DIR = Path(__file__).parent.parent.parent / "recipes"


def get_available_recipes() -> list[str]:
    """Return list of available recipe names (without .yaml)."""
    if not RECIPES_DIR.exists():
        return []
    return [p.stem for p in RECIPES_DIR.glob("*.yaml")]


def apply_recipe(recipe_name: str, schema_columns: dict) -> Pipeline:
    """Build a Pipeline from a recipe YAML file, expanding ``@`` column references."""
    recipe_path = RECIPES_DIR / f"{recipe_name}.yaml"
    if not recipe_path.exists():
        raise FileNotFoundError(f"Recipe '{recipe_name}' not found at {recipe_path}")
    with open(recipe_path, "r") as f:
        recipe_data = yaml.safe_load(f)
    pipeline = Pipeline()
    for step_config in recipe_data.get("steps", []):
        params = _expand_step_params(step_config.get("params", {}), schema_columns)
        cls = get_transform(step_config.get("transform"))
        pipeline.add(cls(**params))
    return pipeline


def _expand_step_params(raw_params: dict, schema_columns: dict) -> dict:
    params = dict(raw_params)
    for key in ("columns", "column", "time_column", "group_column"):
        if key not in params:
            continue
        val = params[key]
        if isinstance(val, str) and val.startswith("@"):
            expanded = _expand_column_reference(val, schema_columns)
            params[key] = (expanded[0] if expanded else None) if key != "columns" else expanded
        elif key == "columns" and isinstance(val, list):
            expanded = []
            for v in val:
                if isinstance(v, str) and v.startswith("@"):
                    expanded.extend(_expand_column_reference(v, schema_columns))
                else:
                    expanded.append(v)
            params["columns"] = list(dict.fromkeys(expanded))
    return params


def _expand_column_reference(ref: str, schema_columns: dict) -> list[str]:
    """Expand @numeric, @categorical, @feature etc., including suffixes like @datetime_month."""
    ref = ref.lower().strip()
    
    # Handle suffixes (e.g. @datetime_month -> all @datetime columns + '_month')
    if '_' in ref and ref.startswith('@'):
        base_ref, suffix = ref.split('_', 1)
        # Verify base_ref is a known reference type to avoid splitting valid future tags incorrectly
        if base_ref in ('@feature', '@target', '@numeric', '@categorical', '@datetime'):
            base_cols = _expand_column_reference(base_ref, schema_columns)
            return [f"{c}_{suffix}" for c in base_cols]
            
    result = []
    
    for col, info in schema_columns.items():
        role = info.get("role", "feature")
        kind = info.get("kind", "unknown")
        
        # Only expand over feature columns (ignore targets, ids) unless explicit
        if ref == "@feature" and role == "feature":
            result.append(col)
        elif ref == "@target" and role == "target":
            result.append(col)
        elif ref == "@numeric" and role == "feature" and kind == "numeric":
            result.append(col)
        elif ref == "@categorical" and role == "feature" and kind == "categorical":
            result.append(col)
        elif ref == "@datetime" and (
            (role == "feature" and kind == "datetime") or role == "time_index"
        ):
            result.append(col)
        elif ref == "@time_index" and (role == "time_index" or kind == "datetime"):
            result.append(col)
        elif ref == "@group" and role == "group":
            result.append(col)
            
    return result
