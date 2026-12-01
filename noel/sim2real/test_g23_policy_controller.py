import unittest

from noel.sim2real.g23_policy_controller import G1PolicyController


def make_config():
    return {
        "joint_ids_map": [0, 1],
        "step_dt": 0.02,
        "stiffness": [10.0, 20.0, 0.0],
        "damping": [1.0, 2.0, 0.0],
        "default_joint_pos": [0.1, -0.2],
        "actions": {
            "JointPositionAction": {
                "scale": [0.25, 0.5],
                "offset": [0.1, -0.2],
            }
        },
        "observations": {
            "base_ang_vel": {"scale": [0.2, 0.2, 0.2], "history_length": 2},
            "projected_gravity": {"scale": [1.0, 1.0, 1.0], "history_length": 2},
            "velocity_commands": {"scale": [1.0, 1.0, 1.0], "history_length": 2},
            "joint_pos_rel": {"scale": [1.0, 1.0], "history_length": 2},
            "joint_vel_rel": {"scale": [0.05, 0.05], "history_length": 2},
            "last_action": {"scale": [1.0, 1.0], "history_length": 2},
        },
    }


class G1PolicyControllerTests(unittest.TestCase):
    def setUp(self):
        self.controller = G1PolicyController(make_config(), lambda _: [2.0, -1.0])

    def step(self, **overrides):
        state = {
            "base_ang_vel": [1.0, 2.0, 3.0],
            "projected_gravity": [0.0, 0.0, -1.0],
            "velocity_commands": [0.2, 0.0, 0.1],
            "joint_pos": [0.3, -0.1],
            "joint_vel": [2.0, -4.0],
        }
        state.update(overrides)
        return self.controller.step(**state)

    def test_builds_history_and_scales_joint_targets(self):
        first = self.step()
        second = self.step(base_ang_vel=[2.0, 0.0, 0.0])

        self.assertEqual(len(first.observation), 30)
        for actual, expected in zip(first.observation[:6], (0.2, 0.4, 0.6) * 2):
            self.assertAlmostEqual(actual, expected)
        for actual, expected in zip(second.observation[:3], (0.2, 0.4, 0.6)):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(second.observation[3:6], (0.4, 0.0, 0.0))
        self.assertEqual(first.joint_targets, (0.6, -0.7))
        self.assertEqual(second.observation[-4:-2], (0.0, 0.0))
        self.assertEqual(second.observation[-2:], (2.0, -1.0))

    def test_rejects_bad_joint_vector_and_non_finite_input(self):
        with self.assertRaisesRegex(ValueError, "joint_pos must contain 2 values"):
            self.step(joint_pos=[0.0])
        with self.assertRaisesRegex(ValueError, "base_ang_vel contains a non-finite"):
            self.step(base_ang_vel=[0.0, float("nan"), 0.0])

    def test_rejects_wrong_policy_output_size(self):
        controller = G1PolicyController(make_config(), lambda _: [0.0])
        with self.assertRaisesRegex(ValueError, "policy action must contain 2 values"):
            controller.step(
                base_ang_vel=[0.0, 0.0, 0.0],
                projected_gravity=[0.0, 0.0, -1.0],
                velocity_commands=[0.0, 0.0, 0.0],
                joint_pos=[0.1, -0.2],
                joint_vel=[0.0, 0.0],
            )

    def test_blind_g1_observation_and_action_dimensions(self):
        joint_count = 23
        config = {
            "joint_ids_map": list(range(joint_count)),
            "step_dt": 0.02,
            "stiffness": [1.0] * 29,
            "damping": [1.0] * 29,
            "default_joint_pos": [0.0] * joint_count,
            "actions": {
                "JointPositionAction": {
                    "scale": [0.25] * joint_count,
                    "offset": [0.0] * joint_count,
                }
            },
            "observations": {
                "base_ang_vel": {"scale": [0.2] * 3, "history_length": 5},
                "projected_gravity": {"scale": [1.0] * 3, "history_length": 5},
                "velocity_commands": {"scale": [1.0] * 3, "history_length": 5},
                "joint_pos_rel": {"scale": [1.0] * joint_count, "history_length": 5},
                "joint_vel_rel": {"scale": [0.05] * joint_count, "history_length": 5},
                "last_action": {"scale": [1.0] * joint_count, "history_length": 5},
            },
        }
        controller = G1PolicyController(config, lambda _: [0.0] * joint_count)
        output = controller.step(
            base_ang_vel=[0.0] * 3,
            projected_gravity=[0.0, 0.0, -1.0],
            velocity_commands=[0.0] * 3,
            joint_pos=[0.0] * joint_count,
            joint_vel=[0.0] * joint_count,
        )

        self.assertEqual(len(output.observation), 390)
        self.assertEqual(len(output.action), 23)


if __name__ == "__main__":
    unittest.main()
