from __future__ import annotations

import threading

_STATE_DEFAULTS = {
    "memory_session": None,
    "_sample_call_count": 0,
    "_external_progress": 0.0,
    "_last_action_chunk": None,
    "_lcm_prev_chunk": None,
    "_lcm_h": None,
}


def clear_runtime_state(model) -> None:
    for name, value in _STATE_DEFAULTS.items():
        setattr(model, name, value)


class ProgressAwarePolicy:
    """Serialize inference and keep episode caches separate for each client."""

    def __init__(self, base_policy, *, max_sessions: int = 128):
        if max_sessions < 1:
            raise ValueError("max_sessions must be positive")
        self._base = base_policy
        self._sessions = {}
        self._max_sessions = max_sessions
        self._lock = threading.Lock()

    @property
    def _model(self):
        return self._base._model  # noqa: SLF001

    @property
    def metadata(self):
        return {**self._base.metadata, "optimusvla_session_protocol": 1}

    def infer(self, element: dict):
        element = dict(element)
        client_id = element.pop("client_id", None)
        if not isinstance(client_id, str) or not client_id or len(client_id) > 128:
            raise ValueError("A non-empty client_id (at most 128 characters) is required; update the LIBERO client.")
        reset_flag = bool(element.pop("episode_reset", False))
        end_flag = bool(element.pop("episode_end", False))
        progress = element.pop("progress", None)

        # State restore, model execution, and state capture must be one transaction.
        with self._lock:
            if end_flag:
                self._sessions.pop(client_id, None)
                return {"episode_ended": True}
            if not reset_flag and client_id not in self._sessions:
                raise ValueError("Start a new client session with episode_reset=True.")
            if client_id not in self._sessions and len(self._sessions) >= self._max_sessions:
                raise RuntimeError(
                    "Session limit reached; send episode_end=True for finished clients or restart the server."
                )

            state = _STATE_DEFAULTS if reset_flag else self._sessions[client_id]
            for name, value in state.items():
                setattr(self._model, name, value)
            try:
                if getattr(self._model, "progress_mode", "client") == "client" and progress is not None:
                    self._model.set_progress(float(progress))
                result = self._base.infer(element)
                self._sessions[client_id] = {name: getattr(self._model, name) for name in _STATE_DEFAULTS}
                return result
            except BaseException:
                self._sessions.pop(client_id, None)
                raise
            finally:
                clear_runtime_state(self._model)
