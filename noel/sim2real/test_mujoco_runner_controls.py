import unittest
from unittest.mock import patch

from noel.sim2real.mujoco_runner import KeyboardVelocityCommands, parse_args


class KeyboardVelocityCommandsTests(unittest.TestCase):
    def setUp(self):
        ranges = {
            "lin_vel_x": [-0.1, 0.1],
            "lin_vel_y": [-0.08, 0.08],
            "ang_vel_z": [-0.2, 0.2],
        }
        self.commands = KeyboardVelocityCommands(ranges)

    def test_requires_stand_ready_and_enter_before_motion(self):
        self.commands.handle_key(ord("I"))
        self.assertEqual(self.commands.get_target(), (0.0, 0.0, 0.0))

        self.commands.set_ready()
        self.commands.handle_key(ord("I"))
        self.assertEqual(self.commands.get_target(), (0.0, 0.0, 0.0))

        self.commands.handle_key(257)
        self.commands.handle_key(ord("I"))
        self.assertEqual(self.commands.get_target(), (0.1, 0.0, 0.0))

    def test_maps_directions_clamps_and_can_resume_after_soft_stop(self):
        self.commands.set_ready()
        self.commands.handle_key(257)
        self.commands.handle_key(ord("I"))
        self.commands.handle_key(ord("J"))
        self.commands.handle_key(ord("U"))
        self.assertEqual(self.commands.get_target(), (0.1, 0.08, 0.2))

        self.commands.handle_key(32)
        self.assertEqual(self.commands.get_target(), (0.1, 0.08, 0.2))

        self.commands.handle_key(ord("X"))
        self.assertEqual(self.commands.get_target(), (0.0, 0.0, 0.0))

        self.commands.handle_key(ord("K"))
        self.assertEqual(self.commands.get_target(), (-0.1, 0.0, 0.0))

    def test_keyboard_mode_runs_until_viewer_closes_by_default(self):
        argv = [
            "mujoco_runner.py",
            "policy.pt",
            "deploy.yaml",
            "--xml",
            "robot.xml",
            "--keyboard",
            "--viewer",
        ]
        with patch("sys.argv", argv):
            args = parse_args()

        self.assertIsNone(args.duration)


if __name__ == "__main__":
    unittest.main()
