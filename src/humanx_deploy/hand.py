from __future__ import annotations

from dataclasses import dataclass
import time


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


class Dex3HandCommander:
    """Independent Dex3-1 hand DDS commander; rubber hands are a no-op."""

    def __init__(self, config, domain: int = 0, iface: str | None = None, enabled: bool = True):
        self.config = config
        self.hand = Dex3FixedHand.from_config(config)
        self.enabled = bool(enabled and config.hand_type != "rubber_fixed")
        self.states: dict[str, object] = {}
        self.publishers: dict[str, object] = {}
        self.subscribers: dict[str, object] = {}
        if not self.enabled:
            return

        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_, HandState_

        ChannelFactoryInitialize(domain, iface) if iface else ChannelFactoryInitialize(domain)
        self._hand_cmd_type = HandCmd_
        for side in ("left", "right"):
            self.publishers[side] = ChannelPublisher(f"rt/dex3/{side}/cmd", HandCmd_)
            self.publishers[side].Init()
            self.subscribers[side] = ChannelSubscriber(f"rt/dex3/{side}/state", HandState_)
            self.subscribers[side].Init(lambda msg, side=side: self._on_state(side, msg), 10)

    def _on_state(self, side: str, msg) -> None:
        self.states[side] = msg

    def _publish(self, side: str, damping: bool = False) -> None:
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import MotorCmd_

        values = self.hand.positions()[:7] if side == "left" else self.hand.positions()[7:]
        motors = []
        for motor_id, q in enumerate(values):
            mode = motor_id | (1 << 4)
            motors.append(
                MotorCmd_(
                    mode=mode,
                    q=float(q),
                    dq=0.0,
                    tau=0.0,
                    kp=0.0 if damping else 1.5,
                    kd=0.0 if damping else 0.1,
                    reserve=0,
                )
            )
        msg = self._hand_cmd_type(motors, [0, 0, 0, 0])
        self.publishers[side].Write(msg)

    def send_ready(self) -> None:
        if self.enabled:
            self._publish("left")
            self._publish("right")

    def send_damp(self) -> None:
        if self.enabled:
            self._publish("left", damping=True)
            self._publish("right", damping=True)

    def ready(self, tolerance: float = 0.08, timeout: float = 2.0) -> bool:
        if not self.enabled:
            return True
        deadline = time.monotonic() + timeout
        target = self.hand.positions()
        while time.monotonic() < deadline:
            ok = True
            for side, offset in (("left", 0), ("right", 7)):
                state = self.states.get(side)
                if state is None:
                    ok = False
                    break
                q = [float(state.motor_state[i].q) for i in range(7)]
                if any(abs(q[i] - target[offset + i]) > tolerance for i in range(7)):
                    ok = False
                    break
            if ok:
                return True
            self.send_ready()
            time.sleep(0.05)
        return False
