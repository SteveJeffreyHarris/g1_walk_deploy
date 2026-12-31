from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Dex3FixedHand:
    left_thumb_0: float
    right_thumb_0: float

    @classmethod
    def from_config(cls, config) -> "Dex3FixedHand":
        return cls(left_thumb_0=config.left_thumb_0, right_thumb_0=config.right_thumb_0)

    @staticmethod
    def joint_names() -> tuple[str, ...]:
        return (
            "left_hand_thumb_0_joint",
            "left_hand_thumb_1_joint",
            "left_hand_thumb_2_joint",
            "left_hand_middle_0_joint",
            "left_hand_middle_1_joint",
            "left_hand_index_0_joint",
            "left_hand_index_1_joint",
            "right_hand_thumb_0_joint",
            "right_hand_thumb_1_joint",
            "right_hand_thumb_2_joint",
            "right_hand_middle_0_joint",
            "right_hand_middle_1_joint",
            "right_hand_index_0_joint",
            "right_hand_index_1_joint",
        )

    def positions(self) -> tuple[float, ...]:
        return (
            self.left_thumb_0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            self.right_thumb_0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        )

    def as_dict(self) -> dict[str, float]:
        return dict(zip(self.joint_names(), self.positions()))
