"""Background worker for optional AI explanations with graceful offline handling."""

from __future__ import annotations

from ml_studio.core.ai.explainer import ExplainerService, Provider
from ml_studio.gui.workers.base_worker import WorkerBase


class ExplainerWorker(WorkerBase):
    """Runs ExplainerService.explain off the UI thread."""

    def __init__(self, provider_or_service: Provider | ExplainerService, prompt: str) -> None:
        super().__init__()
        self._service = (
            provider_or_service
            if isinstance(provider_or_service, ExplainerService)
            else ExplainerService(provider_or_service)
        )
        self.prompt = prompt

    def do_work(self) -> str:
        self.progress.emit(20, "Requesting plain-language explanation…")
        try:
            text = self._service.explain(self.prompt)
        except Exception as exc:
            return f"AI explanation unavailable (offline or provider error): {exc}"
        self.progress.emit(100, "Explanation ready")
        return text
