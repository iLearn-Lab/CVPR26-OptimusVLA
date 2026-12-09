"""CPU-only regression tests; run with python -m unittest discover -s code/tests."""

# ruff: noqa: PT009, PT027, SLF001

import ast
from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
import time
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("session_policy", ROOT / "src/openpi/task_head/session_policy.py")
SESSION_POLICY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SESSION_POLICY)


class FakePolicy:
    def __init__(self):
        self.metadata = {"test": True}
        self._model = SimpleNamespace(progress_mode="client")
        self._model.set_progress = lambda progress: setattr(self._model, "_external_progress", progress)
        self.calls = 0

    def infer(self, element):
        assert not {"client_id", "episode_reset", "episode_end", "progress"}.intersection(element)
        model = self._model
        previous = {
            "count": model._sample_call_count,
            "progress": model._external_progress,
            "memory": list(model.memory_session or []),
            "last": model._last_action_chunk,
            "chunk": model._lcm_prev_chunk,
            "hidden": model._lcm_h,
        }
        time.sleep(0.001)
        if model.memory_session is None:
            model.memory_session = []
        model.memory_session.append(element["label"])
        model._sample_call_count += 1
        model._last_action_chunk = element["label"]
        model._lcm_prev_chunk = element["label"]
        model._lcm_h = element["label"]
        self.calls += 1
        if element.get("fail"):
            raise RuntimeError("test inference failure")
        return previous


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.base = FakePolicy()
        self.policy = SESSION_POLICY.ProgressAwarePolicy(self.base, max_sessions=2)

    def call(self, client_id, label, *, reset=False, **kwargs):
        return self.policy.infer({"client_id": client_id, "label": label, "episode_reset": reset, **kwargs})

    def test_interleaved_clients_keep_all_caches(self):
        request = {"client_id": "a", "episode_reset": True, "label": "a1", "progress": 0.2}
        self.policy.infer(request)
        self.assertIn("client_id", request)
        self.call("b", "b1", reset=True, progress=0.7)
        a = self.call("a", "a2")
        self.assertEqual(
            a, {"count": 1, "progress": 0.2, "memory": ["a1"], "last": "a1", "chunk": "a1", "hidden": "a1"}
        )
        self.call("b", "b2", reset=True)
        a = self.call("a", "a3")
        self.assertEqual(a["memory"], ["a1", "a2"])
        self.assertEqual(a["count"], 2)
        self.assertIsNone(self.base._model.memory_session)
        self.assertIsNone(self.base._model._lcm_h)

    def test_reset_clears_only_target_client(self):
        self.call("a", "a1", reset=True, progress=0.8)
        previous = self.call("a", "new", reset=True)
        self.assertEqual(
            previous, {"count": 0, "progress": 0.0, "memory": [], "last": None, "chunk": None, "hidden": None}
        )

    def test_end_releases_capacity_without_model_call(self):
        self.call("a", "a1", reset=True)
        self.call("b", "b1", reset=True)
        with self.assertRaisesRegex(RuntimeError, "Session limit"):
            self.call("c", "c1", reset=True)
        self.assertEqual(self.policy.infer({"client_id": "a", "episode_end": True}), {"episode_ended": True})
        self.assertEqual(self.base.calls, 2)
        self.call("c", "c1", reset=True)
        self.assertEqual(self.call("b", "b2")["memory"], ["b1"])

    def test_failed_call_discards_only_its_session(self):
        self.call("a", "a1", reset=True)
        self.call("b", "b1", reset=True)
        with self.assertRaisesRegex(RuntimeError, "test inference"):
            self.call("a", "bad", fail=True)
        self.assertIsNone(self.base._model._lcm_prev_chunk)
        with self.assertRaisesRegex(ValueError, "episode_reset"):
            self.call("a", "retry")
        self.assertEqual(self.call("b", "b2")["hidden"], "b1")

    def test_missing_identity_and_uninitialized_sessions_are_rejected(self):
        for value in [None, "", 123, "x" * 129]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.call(value, "bad", reset=True)
        with self.assertRaisesRegex(ValueError, "episode_reset"):
            self.call("new", "bad")
        self.assertEqual(self.base.calls, 0)

    def test_concurrent_requests_are_serialized(self):
        def run(client_id):
            for step in range(15):
                result = self.call(client_id, client_id, reset=step == 0)
                self.assertEqual(result["count"], step)
                self.assertEqual(result["memory"], [client_id] * step)

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(run, name) for name in ("a", "b")]
            for future in futures:
                future.result()

    def test_protocol_is_advertised_without_mutating_base_metadata(self):
        self.assertEqual(self.policy.metadata["optimusvla_session_protocol"], 1)
        self.assertNotIn("optimusvla_session_protocol", self.base.metadata)


class ClientCompatibilityTests(unittest.TestCase):
    def test_client_syntax_and_suite_limits(self):
        source = (ROOT / "examples/libero/main.py").read_text()
        tree = ast.parse(source, feature_version=8)
        function = next(
            node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_max_steps_for_suite"
        )
        namespace = {}
        exec(compile(ast.Module(body=[function], type_ignores=[]), "client_limits", "exec"), namespace)
        for suite, expected in [
            ("libero_spatial", 220),
            ("libero_object", 280),
            ("libero_goal", 300),
            ("libero_10", 520),
            ("libero_90", 400),
        ]:
            self.assertEqual(namespace["_max_steps_for_suite"](suite), expected)
        with self.assertRaises(ValueError):
            namespace["_max_steps_for_suite"]("unknown")


if __name__ == "__main__":
    unittest.main()
