"""Wire SessionSchema between PreparePage, TrainPage, and AppController."""

from __future__ import annotations

from ml_studio.core.session_schema import SessionSchema, suggest_roles
from ml_studio.core.training.data_prep import suggest_training_columns
from ml_studio.core.training.task import TaskType


def init_roles_for_dataset(controller, dataset, pages) -> None:
    """Suggest roles on load, push to Prepare/Train, own SessionSchema."""
    roles, suggestions = suggest_roles(dataset.dataframe)
    # Prefer inferred target from training helpers when present
    try:
        target, _feats, task = suggest_training_columns(dataset.dataframe)
    except ValueError:
        target, task = str(dataset.dataframe.columns[-1]), TaskType.REGRESSION
    if target and target in roles and roles[target] == "feature":
        roles[target] = "target"
    from ml_studio.core.schema import infer_column_kind

    kinds = {
        str(c): infer_column_kind(dataset.dataframe[c]).value
        for c in dataset.dataframe.columns
    }
    schema = SessionSchema(roles=roles, kinds=kinds)
    controller.session_schema = schema
    dataset.target_column = schema.target()
    if "prepare" in pages:
        pages["prepare"].set_dataset(dataset, schema.roles)
        if hasattr(pages["prepare"], "apply_role_suggestions"):
            pages["prepare"].apply_role_suggestions(suggestions)
    if "train" in pages:
        pages["train"].set_dataset(
            dataset.name, list(dataset.dataframe.columns), target, task
        )
        pages["train"].apply_roles(schema.roles)


def on_roles_changed(controller, roles: dict, pages) -> None:
    schema = getattr(controller, "session_schema", None) or SessionSchema()
    schema.set_roles(roles)
    controller.session_schema = schema
    ds = controller.current_dataset
    if ds is not None:
        ds.target_column = schema.target()
    if "train" in pages and hasattr(pages["train"], "apply_roles"):
        pages["train"].apply_roles(schema.roles)
    controller.mark_project_dirty()
