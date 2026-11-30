"""Verifies exact (< 1e-6) numerical & decision parity between Rust `inference-scheduler`
(`AcaasDecisionEngine` + `HardwareCostModel`) and Python `integrations/vllm_acaas/acaas_core.py`.
"""

import json
import subprocess
import unittest
from pathlib import Path

from integrations.vllm_acaas.acaas_core import (
    AcaasDecisionEngine,
    ActiveLeaderObservation,
    HardwareCostModel,
    RequestObservation,
    SystemObservation,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _rust_action_kind(action_obj):
    if isinstance(action_obj, str):
        return action_obj
    if isinstance(action_obj, dict) and action_obj:
        return next(iter(action_obj.keys()))
    return str(action_obj)


class CrossLanguageParityTests(unittest.TestCase):
    def test_python_matches_rust_acaas_parity_vectors(self):
        out = subprocess.check_output(
            ["cargo", "run", "--quiet", "-p", "inference-bench", "--", "acaas-parity-vectors"],
            cwd=str(REPO_ROOT),
            text=True,
        )
        vectors = json.loads(out)
        self.assertGreaterEqual(len(vectors), 15)

        engine = AcaasDecisionEngine()
        for vec in vectors:
            name = vec["case_name"]
            cm_d = vec["cost_model"]
            cm = HardwareCostModel(**cm_d)
            req = RequestObservation(**vec["req"])
            leader = ActiveLeaderObservation(**vec["leader"])
            sys = SystemObservation(**vec["sys"])

            rust_coal = vec["coalesce_eval"]
            py_coal = engine.evaluate_coalesce(req, leader, sys, cm)
            self.assertEqual(
                py_coal.should_coalesce,
                rust_coal["should_coalesce"],
                f"{name}: coalesce mismatch",
            )
            self.assertAlmostEqual(
                py_coal.net_savings_us,
                rust_coal["net_savings_us"],
                delta=1e-6,
                msg=f"{name}: net_savings_us",
            )
            self.assertAlmostEqual(
                py_coal.independent_cost_us,
                rust_coal["independent_cost_us"],
                delta=1e-6,
                msg=f"{name}: independent_cost_us",
            )
            self.assertAlmostEqual(
                py_coal.coalesce_cost_us,
                rust_coal["coalesce_cost_us"],
                delta=1e-6,
                msg=f"{name}: coalesce_cost_us",
            )

            rust_adm = vec["admission_eval"]
            py_adm = engine.evaluate_admission(req, sys, cm)
            self.assertEqual(py_adm.defer, rust_adm["defer"], f"{name}: defer")
            self.assertEqual(
                py_adm.starvation_promoted,
                rust_adm["starvation_promoted"],
                f"{name}: starvation_promoted",
            )
            self.assertEqual(
                py_adm.recommended_chunk_cap,
                rust_adm["recommended_chunk_cap"],
                f"{name}: recommended_chunk_cap",
            )
            self.assertEqual(
                py_adm.action_kind,
                _rust_action_kind(rust_adm["action"]),
                f"{name}: action_kind",
            )
            self.assertAlmostEqual(
                py_adm.score, rust_adm["score"], delta=1e-6, msg=f"{name}: score"
            )

            py_ret = engine.compute_retention_bonus(req, sys)
            self.assertEqual(py_ret, vec["retention_bonus"], f"{name}: retention_bonus")


if __name__ == "__main__":
    unittest.main()
