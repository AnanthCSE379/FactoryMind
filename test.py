"""End-to-end verification tests for FactoryMind SQLite persistence & live simulator."""

import os
import tempfile
import unittest

from backend import database


class TestSQLitePersistence(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self._tmp.close()
        os.environ["FACTORYMIND_DB_PATH"] = self._tmp.name
        database.init_db()

    def tearDown(self):
        os.environ.pop("FACTORYMIND_DB_PATH", None)
        if os.path.exists(self._tmp.name):
            os.remove(self._tmp.name)

    def test_simulation_crud_and_cascade(self):
        snapshot = {
            "state": [0.0, 1.0],
            "assignments": {"0": -1},
        }
        initial_logs = [
            {"step": 1, "action": 5, "label": "Assign Worker 0 → Task 5", "source": "model", "reward": 0.42},
            {"step": 2, "action": 20, "label": "Send Worker 0 to Rest", "source": "custom", "reward": 0.15},
        ]

        created = database.create_simulation(
            name="Shift A Test",
            steps_done=2,
            total_steps=4000,
            cumulative_reward=0.57,
            hitl_overrides=1,
            snapshot=snapshot,
            step_logs=initial_logs,
        )
        sim_id = created["id"]
        self.assertEqual(created["name"], "Shift A Test")
        self.assertEqual(created["steps_done"], 2)
        self.assertEqual(created["hitl_overrides"], 1)

        # List & Load
        sims = database.list_simulations()
        self.assertEqual(len(sims), 1)
        loaded = database.get_simulation(sim_id)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["snapshot"], snapshot)

        # Append log & update
        database.append_step_log(sim_id, 3, 22, "Assign Worker 1 → Task 0", "greedy", 0.33)
        database.update_simulation(
            sim_id=sim_id,
            name="Shift A Updated",
            steps_done=3,
            total_steps=4000,
            cumulative_reward=0.90,
            hitl_overrides=1,
            snapshot=snapshot,
        )
        logs = database.get_step_logs(sim_id)
        self.assertEqual(len(logs), 3)
        self.assertEqual(logs[0]["step"], 3)
        self.assertEqual(logs[0]["source"], "greedy")

        # Delete & verify cascade
        self.assertTrue(database.delete_simulation(sim_id))
        self.assertIsNone(database.get_simulation(sim_id))
        self.assertEqual(database.get_step_logs(sim_id), [])


class TestFullSimulatorEndToEnd(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self._tmp.close()
        os.environ["FACTORYMIND_DB_PATH"] = self._tmp.name
        database.init_db()

    def tearDown(self):
        os.environ.pop("FACTORYMIND_DB_PATH", None)
        if os.path.exists(self._tmp.name):
            os.remove(self._tmp.name)

    def test_compute_apply_save_reset_load_resume(self):
        from backend.core.state_manager import StateManager

        sm = StateManager()

        # 1. Compute real RL + Greedy + Heuristic decisions
        decisions = sm.compute_decisions()
        self.assertIn("model_decision", decisions)
        self.assertIn("greedy_decision", decisions)
        self.assertIn("heuristic_decision", decisions)

        # 2. Apply model action + 1 custom action
        step1 = sm.apply_action(decisions["model_decision"]["action"], source="model")
        self.assertEqual(step1["state"]["step_count"], 3999)

        valid_actions = sm.get_valid_actions()
        self.assertGreater(len(valid_actions), 0)
        step2 = sm.apply_action(valid_actions[0]["action"], source="custom")
        self.assertEqual(step2["state"]["step_count"], 3998)
        self.assertEqual(step2["state"]["hitl_overrides"], 1)

        # 3. Save simulation to SQLite
        saved = sm.save_simulation("E2E Factory Shift")
        sim_id = saved["id"]
        self.assertEqual(saved["steps_done"], 2)
        self.assertEqual(saved["hitl_overrides"], 1)
        saved_state = sm.get_full_state()

        # 4. Reset simulator to fresh state
        fresh = sm.reset()
        self.assertEqual(fresh["step_count"], 4000)
        self.assertIsNone(fresh["active_simulation"])

        # 5. Load saved simulation back from SQLite & verify exact state restore
        loaded = sm.load_simulation(sim_id)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["state"]["step_count"], saved_state["step_count"])
        self.assertEqual(loaded["state"]["workers"], saved_state["workers"])
        self.assertEqual(loaded["state"]["tasks"], saved_state["tasks"])
        self.assertEqual(loaded["state"]["active_simulation"]["id"], sim_id)

        # 6. Step again while active -> auto-logged in SQLite
        decisions_after = sm.compute_decisions()
        sm.apply_action(decisions_after["greedy_decision"]["action"], source="greedy")
        logs = database.get_step_logs(sim_id)
        self.assertEqual(len(logs), 3)
        self.assertEqual(logs[0]["source"], "greedy")
        self.assertEqual(logs[0]["step"], 3)


if __name__ == "__main__":
    unittest.main()
