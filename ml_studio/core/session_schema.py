"""Session-owned column roles — single source of truth for Prepare/Train."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from ml_studio.core.schema import ColumnKind, ColumnRole, infer_column_kind

_EXCLUDED = frozenset(
    {
        ColumnRole.ID.value,
        ColumnRole.GROUP.value,
        ColumnRole.TIME_INDEX.value,
        ColumnRole.WEIGHT.value,
        ColumnRole.DROP.value,
        ColumnRole.TARGET.value,
    }
)
_ID_NAME = re.compile(r"(^id$|_id$|^uuid$|^index$|customer_id|user_id)", re.I)


@dataclass
class RoleSuggestion:
    column: str
    role: str
    message: str


@dataclass
class SessionSchema:
    roles: dict[str, str] = field(default_factory=dict)
    kinds: dict[str, str] = field(default_factory=dict)

    def set_roles(self, roles: dict[str, str]) -> None:
        self.roles = {str(k): str(v) for k, v in (roles or {}).items()}

    def set_kinds(self, kinds: dict[str, str]) -> None:
        self.kinds = {str(k): str(v) for k, v in (kinds or {}).items()}

    def update_role(self, column: str, role: str) -> None:
        self.roles[str(column)] = str(role)

    def role_of(self, column: str) -> str:
        return self.roles.get(str(column), ColumnRole.FEATURE.value)

    def features(self) -> list[str]:
        return [c for c, r in self.roles.items() if r == ColumnRole.FEATURE.value]

    def target(self) -> str | None:
        return self._first(ColumnRole.TARGET.value)

    def group(self) -> str | None:
        return self._first(ColumnRole.GROUP.value)

    def weight(self) -> str | None:
        return self._first(ColumnRole.WEIGHT.value)

    def time_index(self) -> str | None:
        return self._first(ColumnRole.TIME_INDEX.value)

    def excluded(self) -> list[str]:
        return [c for c, r in self.roles.items() if r in _EXCLUDED]

    def protected_roles_map(self) -> dict[str, str]:
        """Roles dict suitable for DataFrame.attrs['roles']."""
        return dict(self.roles)

    def to_dict(self) -> dict[str, Any]:
        return {"roles": dict(self.roles), "kinds": dict(self.kinds)}

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> SessionSchema:
        data = data or {}
        return cls(
            roles=dict(data.get("roles") or {}),
            kinds=dict(data.get("kinds") or {}),
        )

    def _first(self, role: str) -> str | None:
        for col, r in self.roles.items():
            if r == role:
                return col
        return None


def suggest_roles(df: pd.DataFrame) -> tuple[dict[str, str], list[RoleSuggestion]]:
    """Infer default roles + UI suggestions (ID / time_index)."""
    roles: dict[str, str] = {}
    kinds: dict[str, str] = {}
    suggestions: list[RoleSuggestion] = []
    n = max(len(df), 1)
    for col in df.columns:
        name = str(col)
        series = df[col]
        kind = infer_column_kind(series)
        kinds[name] = kind.value
        role = ColumnRole.FEATURE.value
        nunique = int(series.nunique(dropna=True))
        if kind == ColumnKind.DATETIME:
            role = ColumnRole.TIME_INDEX.value
            suggestions.append(
                RoleSuggestion(
                    name,
                    role,
                    f"'{name}' looks like a time index — use chronological split?",
                )
            )
        elif _looks_like_id(name, series, nunique, n, kind):
            role = ColumnRole.ID.value
            suggestions.append(
                RoleSuggestion(
                    name,
                    role,
                    f"Looks like an ID — exclude '{name}'?",
                )
            )
        roles[name] = role
    return roles, suggestions


def _looks_like_id(name: str, series: pd.Series, nunique: int, n: int, kind: ColumnKind) -> bool:
    if _ID_NAME.search(name):
        return True
    if kind not in (ColumnKind.NUMERIC, ColumnKind.CATEGORICAL, ColumnKind.TEXT):
        return False
    # Near-unique int/str identifiers
    if nunique >= max(20, int(0.95 * n)):
        if kind == ColumnKind.NUMERIC and pd.api.types.is_integer_dtype(series.dropna()):
            return True
        if kind in (ColumnKind.CATEGORICAL, ColumnKind.TEXT):
            return True
    return False


def optional_series(df: pd.DataFrame, name: str | None) -> pd.Series | None:
    if not name or name not in df.columns:
        return None
    return df[name].copy()


def roles_map_for_training(
    feature_cols: list[str],
    *,
    target: str | None = None,
    group: str | None = None,
    weight: str | None = None,
    time_col: str | None = None,
) -> dict[str, str]:
    roles = {c: ColumnRole.FEATURE.value for c in feature_cols}
    if target:
        roles[target] = ColumnRole.TARGET.value
    for col, role in (
        (group, ColumnRole.GROUP.value),
        (weight, ColumnRole.WEIGHT.value),
        (time_col, ColumnRole.TIME_INDEX.value),
    ):
        if col:
            roles[col] = role
    return roles
