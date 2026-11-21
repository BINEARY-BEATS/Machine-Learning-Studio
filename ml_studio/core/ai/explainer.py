"""Plain-language AI explanations using ONLY aggregates (never raw DataFrame rows)."""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request
from typing import Any, Protocol

_KEYRING_SERVICE = "ml_studio"
_KEYRING_USER = "anthropic_api_key"
_MEM_KEYS: dict[str, str] = {}
_SCALAR_METRICS = (
    "r2", "accuracy", "f1", "balanced_accuracy", "roc_auc", "mae", "rmse",
    "mase", "smape", "silhouette", "baseline_score", "train_score",
)


class Provider(Protocol):
    name: str

    def explain(self, prompt: str) -> str: ...


def set_stored_api_key(api_key: str, account: str = _KEYRING_USER) -> None:
    """Store API key in OS keyring when available, else in memory only (never in project files)."""
    _MEM_KEYS[account] = api_key
    try:
        import keyring

        keyring.set_password(_KEYRING_SERVICE, account, api_key)
    except Exception:
        pass


def get_stored_api_key(account: str = _KEYRING_USER) -> str:
    """Retrieve API key from OS keyring or in-memory store."""
    try:
        import keyring

        val = keyring.get_password(_KEYRING_SERVICE, account)
        if val:
            return str(val)
    except Exception:
        pass
    return _MEM_KEYS.get(account, "")


class OllamaProvider:
    """Local Ollama HTTP provider (http://localhost:11434, model configurable)."""

    name = "ollama"

    def __init__(
        self,
        model: str = "llama3.2",
        base_url: str = "http://localhost:11434",
        timeout: float = 10.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)

    def explain(self, prompt: str) -> str:
        payload = json.dumps({"model": self.model, "prompt": prompt, "stream": False}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return str(body.get("response") or "").strip()
        except urllib.error.URLError as exc:
            raise ConnectionError(f"Ollama unreachable at {self.base_url}: {exc}") from exc

    def test_connection(self) -> tuple[bool, str]:
        req = urllib.request.Request(f"{self.base_url}/api/tags", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=min(self.timeout, 3.0)) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                names = [m.get("name", "") for m in (data.get("models") or [])]
                return True, f"Connected to Ollama ({len(names)} model(s) available)"
        except Exception as exc:
            return False, f"Ollama offline: {exc}"


class AnthropicProvider:
    """Anthropic Messages API provider (API key stored in keyring, never in project files)."""

    name = "anthropic"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "claude-3-5-haiku-latest",
        timeout: float = 15.0,
    ) -> None:
        if api_key:
            set_stored_api_key(api_key)
        self.model = model
        self.timeout = float(timeout)

    def _key(self) -> str:
        key = get_stored_api_key()
        if not key:
            raise ValueError("Anthropic API key is missing. Add it in Settings -> AI explanations.")
        return key

    def explain(self, prompt: str) -> str:
        key = self._key()
        payload = json.dumps(
            {
                "model": self.model,
                "max_tokens": 350,
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                blocks = body.get("content") or []
                return "\n".join(str(b.get("text", "")) for b in blocks if b.get("text")).strip()
        except urllib.error.URLError as exc:
            raise ConnectionError(f"Anthropic request failed: {exc}") from exc

    def test_connection(self) -> tuple[bool, str]:
        try:
            key = self._key()
            return (True, "Anthropic API key configured.") if len(key) >= 8 else (False, "Invalid API key.")
        except Exception as exc:
            return False, str(exc)


class PromptBuilder:
    """Builds strict aggregate-only prompts. NEVER inspects or serializes raw DataFrame rows."""

    @staticmethod
    def build_evaluation_context(
        *,
        task: str,
        metrics: dict[str, Any] | None = None,
        verdict: dict[str, Any] | None = None,
        feature_importance: list[tuple[str, float]] | dict[str, Any] | None = None,
        quality_issues: list[str] | None = None,
        drift_summary: dict[str, Any] | None = None,
        dataframe: Any = None,  # Accepted only to prove raw rows are NEVER read
    ) -> dict[str, Any]:
        del dataframe  # Explicitly discard any passed DataFrame
        m = dict(metrics or {})
        scalar_metrics = {
            k: round(float(m[k]), 4)
            for k in _SCALAR_METRICS
            if k in m and isinstance(m[k], (int, float))
        }
        v = dict(verdict or m.get("verdict") or {})
        top_feats = _normalize_importance(feature_importance)
        issues = [str(x)[:120] for x in (quality_issues or [])[:10]]
        drift_agg = _normalize_drift(drift_summary)
        return {
            "task": str(task),
            "metrics": scalar_metrics,
            "verdict_level": str(v.get("level") or "unknown"),
            "verdict_reasons": [str(r) for r in (v.get("reasons") or [])[:8]],
            "top_features": top_feats[:10],
            "quality_issues": issues,
            "drift_summary": drift_agg,
        }

    @classmethod
    def build_evaluation_prompt(cls, **kwargs: Any) -> str:
        ctx = cls.build_evaluation_context(**kwargs)
        return (
            "You are a concise ML assistant for spreadsheet users.\n"
            "Given ONLY these aggregate model results:\n"
            f"{json.dumps(ctx, sort_keys=True, indent=2)}\n\n"
            "Write:\n"
            "1. A short plain-language summary (2-3 sentences) comparing metrics against the baseline.\n"
            "2. Exactly 3 concrete next steps as bullet points."
        )

    @staticmethod
    def build_prediction_prompt(
        *,
        task: str,
        prediction: Any,
        top_factors: list[dict[str, Any]] | None = None,
        include_values: bool = False,
        feature_values: dict[str, Any] | None = None,
        dataframe: Any = None,
    ) -> str:
        del dataframe
        factors = [
            {"feature": str(f.get("feature", "")), "impact": round(float(f.get("impact", 0.0)), 4)}
            for f in (top_factors or [])[:8]
        ]
        ctx: dict[str, Any] = {"task": str(task), "top_factors": factors}
        if include_values:
            ctx["prediction"] = str(prediction)
            if feature_values:
                ctx["feature_values"] = {str(k): str(v) for k, v in feature_values.items()}
        return (
            "You are a concise ML assistant.\n"
            "Explain this single prediction in plain language (2 sentences) and list 3 concrete next steps "
            "using ONLY:\n"
            f"{json.dumps(ctx, sort_keys=True, indent=2)}"
        )


def _normalize_importance(imp: Any) -> list[dict[str, Any]]:
    if isinstance(imp, dict):
        feats = list(imp.get("features") or [])
        vals = list(imp.get("importances") or [])
        if feats and vals:
            return [{"feature": str(f), "importance": round(float(v), 4)} for f, v in zip(feats, vals)]
        return [{"feature": str(k), "importance": round(float(v), 4)} for k, v in imp.items() if isinstance(v, (int, float))]
    if isinstance(imp, list):
        out = []
        for item in imp:
            if isinstance(item, (tuple, list)) and len(item) == 2:
                out.append({"feature": str(item[0]), "importance": round(float(item[1]), 4)})
            elif isinstance(item, dict) and "feature" in item:
                out.append({"feature": str(item["feature"]), "importance": round(float(item.get("importance", item.get("impact", 0.0))), 4)})
        return out
    return []


def _normalize_drift(drift: dict[str, Any] | None) -> dict[str, Any]:
    if not drift:
        return {}
    return {
        "overall": str(drift.get("overall", "ok")),
        "schema_issues_count": len(drift.get("schema_issues") or []),
    }


class ExplainerService:
    """Caches provider responses by SHA-256 hash of the prompt context."""

    def __init__(self, provider: Provider) -> None:
        self.provider = provider
        self._cache: dict[str, str] = {}

    @staticmethod
    def context_hash(prompt: str) -> str:
        return hashlib.sha256(prompt.encode("utf-8")).hexdigest()

    def explain(self, prompt: str) -> str:
        key = self.context_hash(prompt)
        if key in self._cache:
            return self._cache[key]
        answer = self.provider.explain(prompt)
        self._cache[key] = answer
        return answer
