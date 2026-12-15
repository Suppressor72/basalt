"""Validation-harness scope tests for PR #2311 token propagation (not part of the PR).

Covers Codex-review MUST #4: token uniqueness per pool model within one server process,
absence for non-pool models, and behaviour when the parent environment already carries
BASALT_RAM_TABLE_SHARE (child_env copies os.environ wholesale).
"""
import os
import unittest
from unittest import mock

from serve.engine.vision import child_env
from serve.server import replica_configs


def pool_cfg(stem):
    return {
        "model_name": stem,
        "log": f"/tmp/{stem}.log",
        "args": ["--ple-io", "ram"],
        "items": ["ctx=32768"],
        "gpu": [0, 1],
        "pool_plans": [
            {"devices": [0], "cards": [{"smi": 0, "visible": 0}], "notes": []},
            {"devices": [1], "cards": [{"smi": 1, "visible": 1}], "notes": []},
        ],
    }


class Base(unittest.TestCase):
    def setUp(self):
        self._env = mock.patch.dict(os.environ)
        self._env.start()
        os.environ.pop("BASALT_RAM_TABLE_SHARE", None)

    def tearDown(self):
        self._env.stop()


class PoolTokenScope(Base):
    def test_two_pool_models_get_distinct_tokens(self):
        a = replica_configs(pool_cfg("a"))
        b = replica_configs(pool_cfg("b"))
        self.assertEqual(a[0]["ram_table_share"], a[1]["ram_table_share"])
        self.assertEqual(b[0]["ram_table_share"], b[1]["ram_table_share"])
        self.assertNotEqual(a[0]["ram_table_share"], b[0]["ram_table_share"])

    def test_fresh_token_per_replica_configs_call(self):
        # replica_configs mints a new token per call; a service holds its cfg across
        # engine restarts, so stability across restarts depends on the cfg being reused.
        first = replica_configs(pool_cfg("a"))[0]["ram_table_share"]
        second = replica_configs(pool_cfg("a"))[0]["ram_table_share"]
        self.assertNotEqual(first, second)

    def test_non_pool_cfg_gets_no_token_and_no_env(self):
        cfg = pool_cfg("solo")
        del cfg["pool_plans"]
        reps = replica_configs(cfg)
        self.assertEqual(len(reps), 1)
        self.assertNotIn("ram_table_share", reps[0])
        self.assertNotIn("BASALT_RAM_TABLE_SHARE", child_env(reps[0]))

    def test_pool_child_env_overrides_parent_token(self):
        os.environ["BASALT_RAM_TABLE_SHARE"] = "parent-token"
        rep = replica_configs(pool_cfg("a"))[0]
        self.assertEqual(child_env(rep)["BASALT_RAM_TABLE_SHARE"], rep["ram_table_share"])

    def test_parent_token_leaks_to_non_pool_child(self):
        # Documents current behaviour: child_env copies os.environ and never scrubs
        # BASALT_RAM_TABLE_SHARE, so a token set in the server's own environment reaches
        # every engine child (pool or not, vision sidecars included).
        os.environ["BASALT_RAM_TABLE_SHARE"] = "parent-token"
        cfg = pool_cfg("solo")
        del cfg["pool_plans"]
        self.assertEqual(child_env(cfg)["BASALT_RAM_TABLE_SHARE"], "parent-token")


if __name__ == "__main__":
    unittest.main()
