"""Integration checks using the shipped model and actual contact dynamics."""
import unittest
from robot_controller import G1AbstractRobotController


class CanGraspTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = G1AbstractRobotController()

    @classmethod
    def tearDownClass(cls):
        cls.robot.close()

    def test_anchor_numeric_fixture(self):
        self.assertLess(self.robot.ctrl.self_test(), 1e-4)

    def test_manual_hand_commands_keep_wrist_targets(self):
        c = self.robot
        for side in ("left", "right"):
            with self.subTest(side=side):
                c.reset()
                pos = c.tgt_pos.copy()
                quat = c.tgt_quat.copy()
                for preset in ("half", "grasp", "open"):
                    state = c.execute_action(f"{side}_{preset}")
                    self.assertEqual(state[f"{side}_gripper"], preset)
                    self.assertTrue((c.tgt_pos == pos).all())
                    self.assertTrue((c.tgt_quat == quat).all())
                    self.assertFalse(state["task"]["can_lifted"])

    def test_manual_wrap_after_switching_scenes(self):
        c = self.robot
        for scene, count in (("plate", 3), ("drawer", 5)):
            with self.subTest(scene=scene):
                c.switch_scene(scene)
                c.execute_action("step_medium")
                for action, steps in (("left_up", 2), ("left_right", count), ("left_down", 4)):
                    for _ in range(steps):
                        c.execute_action(action)
                state = c.execute_action("left_grasp")
                self.assertEqual(state["task"]["wrapped"], ["left"])
                self.assertFalse(state["task"]["can_lifted"])
                for _ in range(3):
                    c.execute_action("left_up")
                state = c.execute_action("hold")
                self.assertTrue(state["task"]["can_lifted"])
                self.assertTrue(state["task"]["robot_stable"])
                self.assertFalse(state["task"]["tipped"])

    def test_empty_closure_is_not_a_grasp(self):
        c = self.robot
        c.reset()
        state = c.execute_action("left_grasp")
        self.assertTrue(state["warning"])
        self.assertFalse(state["task"]["wrapped"])
        self.assertFalse(state["task"]["can_lifted"])


if __name__ == "__main__":
    unittest.main()
