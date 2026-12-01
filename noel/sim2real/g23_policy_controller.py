"""Policy inference and observation-history handling for the blind G1 23-DoF policy."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Any


_OBSERVATION_DIMENSIONS = {
    "base_ang_vel": 3,
    "projected_gravity": 3,
    "velocity_commands": 3,
    "joint_pos_rel": None,
    "joint_vel_rel": None,
    "last_action": None,
}


@dataclass(frozen=True)
class ControllerOutput:
    observation: tuple[float, ...]
    action: tuple[float, ...]
    joint_targets: tuple[float, ...]


class G1PolicyController:
    """Convert simulator state into policy inputs and joint-position targets.

    This class has no simulator or Unitree SDK connection. The caller supplies
    state vectors and a policy inference function, so it can be shared by
    simulation adapters without sending commands to hardware.
    """

    def __init__(
        self,
        config: Mapping[str, Any],
        infer_policy: Callable[[Sequence[float]], Sequence[float]],
    ) -> None:
        self._infer_policy = infer_policy
        self.joint_ids_map = self._integer_vector(config, "joint_ids_map")
        if not self.joint_ids_map or len(set(self.joint_ids_map)) != len(self.joint_ids_map):
            raise ValueError("joint_ids_map must contain unique SDK joint indices")

        self.default_joint_pos = self._float_vector(config, "default_joint_pos")
        joint_count = len(self.joint_ids_map)
        if len(self.default_joint_pos) != joint_count:
            raise ValueError("default_joint_pos length must match joint_ids_map")

        sdk_stiffness = self._float_vector(config, "stiffness")
        sdk_damping = self._float_vector(config, "damping")
        if any(index < 0 or index >= len(sdk_stiffness) for index in self.joint_ids_map):
            raise ValueError("joint_ids_map contains an index outside the SDK arrays")
        if len(sdk_stiffness) != len(sdk_damping):
            raise ValueError("stiffness and damping must have equal lengths")
        self.stiffness = tuple(sdk_stiffness[index] for index in self.joint_ids_map)
        self.damping = tuple(sdk_damping[index] for index in self.joint_ids_map)

        actions = self._mapping(config, "actions")
        action_config = self._mapping(actions, "JointPositionAction")
        self.action_scale = self._float_vector(action_config, "scale")
        self.action_offset = self._float_vector(action_config, "offset")
        if len(self.action_scale) != joint_count or len(self.action_offset) != joint_count:
            raise ValueError("action scale and offset lengths must match joint_ids_map")

        step_dt = config.get("step_dt")
        if (
            isinstance(step_dt, bool)
            or not isinstance(step_dt, (int, float))
            or not isfinite(step_dt)
            or step_dt <= 0
        ):
            raise ValueError("step_dt must be a positive finite number")
        self.step_dt = float(step_dt)

        observations = self._mapping(config, "observations")
        self._observation_order = tuple(observations)
        if set(self._observation_order) != set(_OBSERVATION_DIMENSIONS):
            raise ValueError(
                "observations must contain exactly: "
                + ", ".join(_OBSERVATION_DIMENSIONS)
            )
        self._scales: dict[str, tuple[float, ...]] = {}
        self._history_lengths: dict[str, int] = {}
        for name in self._observation_order:
            observation_config = self._mapping(observations, name)
            scale = self._float_vector(observation_config, "scale")
            dimension = _OBSERVATION_DIMENSIONS[name] or joint_count
            if len(scale) != dimension:
                raise ValueError(f"{name} scale must contain {dimension} values")
            history_length = observation_config.get("history_length", 1)
            if (
                isinstance(history_length, bool)
                or not isinstance(history_length, int)
                or history_length < 1
            ):
                raise ValueError(f"{name} history_length must be a positive integer")
            self._scales[name] = scale
            self._history_lengths[name] = history_length
        self.reset()

    def reset(self) -> None:
        self._history: dict[str, list[tuple[float, ...]]] = {
            name: [] for name in self._observation_order
        }
        self._last_action = (0.0,) * len(self.joint_ids_map)

    def step(
        self,
        *,
        base_ang_vel: Sequence[float],
        projected_gravity: Sequence[float],
        velocity_commands: Sequence[float],
        joint_pos: Sequence[float],
        joint_vel: Sequence[float],
    ) -> ControllerOutput:
        raw_terms = {
            "base_ang_vel": self._checked_vector(base_ang_vel, 3, "base_ang_vel"),
            "projected_gravity": self._checked_vector(
                projected_gravity, 3, "projected_gravity"
            ),
            "velocity_commands": self._checked_vector(
                velocity_commands, 3, "velocity_commands"
            ),
            "joint_pos_rel": tuple(
                value - default
                for value, default in zip(
                    self._checked_vector(
                        joint_pos, len(self.joint_ids_map), "joint_pos"
                    ),
                    self.default_joint_pos,
                )
            ),
            "joint_vel_rel": self._checked_vector(
                joint_vel, len(self.joint_ids_map), "joint_vel"
            ),
            "last_action": self._last_action,
        }

        observation: list[float] = []
        for name in self._observation_order:
            scaled = tuple(
                value * scale
                for value, scale in zip(raw_terms[name], self._scales[name])
            )
            history = self._history[name]
            if not history:
                history.extend([scaled] * self._history_lengths[name])
            else:
                history.append(scaled)
                del history[0]
            for item in history:
                observation.extend(item)

        checked_observation = tuple(
            self._checked_vector(observation, len(observation), "observation")
        )
        action = self._checked_vector(
            self._infer_policy(checked_observation),
            len(self.joint_ids_map),
            "policy action",
        )
        targets = tuple(
            offset + scale * value
            for offset, scale, value in zip(
                self.action_offset, self.action_scale, action
            )
        )
        if not all(isfinite(value) for value in targets):
            raise ValueError("policy produced non-finite joint targets")
        self._last_action = action
        return ControllerOutput(checked_observation, action, targets)

    @staticmethod
    def _mapping(value: Mapping[str, Any], key: str) -> Mapping[str, Any]:
        result = value.get(key)
        if not isinstance(result, Mapping):
            raise ValueError(f"{key} must be a mapping in the deploy config")
        return result

    @classmethod
    def _float_vector(cls, value: Mapping[str, Any], key: str) -> tuple[float, ...]:
        raw = value.get(key)
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
            raise ValueError(f"{key} must be a numeric sequence")
        return cls._checked_vector(raw, len(raw), key)

    @classmethod
    def _integer_vector(cls, value: Mapping[str, Any], key: str) -> tuple[int, ...]:
        raw = value.get(key)
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
            raise ValueError(f"{key} must be an integer sequence")
        result: list[int] = []
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError(f"{key} must contain only integers")
            result.append(item)
        return tuple(result)

    @staticmethod
    def _checked_vector(
        values: Sequence[float], expected_length: int, name: str
    ) -> tuple[float, ...]:
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            raise ValueError(f"{name} must be a numeric sequence")
        if len(values) != expected_length:
            raise ValueError(
                f"{name} must contain {expected_length} values; got {len(values)}"
            )
        try:
            result = tuple(float(value) for value in values)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain only numbers") from exc
        if not all(isfinite(value) for value in result):
            raise ValueError(f"{name} contains a non-finite value")
        return result
