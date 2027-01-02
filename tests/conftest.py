"""Synthetic ROS 1 / ROS 2 (sqlite3, mcap) bags with known signals."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
from rosbags.rosbag1 import Writer as Writer1
from rosbags.rosbag2 import StoragePlugin
from rosbags.rosbag2 import Writer as Writer2
from rosbags.typesys import Stores, get_typestore

JOINTS = ["shoulder", "elbow", "gripper"]
T0 = 1_700_000_000.0  # realistic epoch seconds, exercises float precision


def signal(t: np.ndarray | float) -> np.ndarray:
    """Joint positions as a function of time (s since start)."""
    t = np.asarray(t, dtype=np.float64)
    return np.stack([np.sin(t), np.cos(t), 0.1 * t], axis=-1)


def velocity_signal(t: np.ndarray | float) -> np.ndarray:
    """Joint velocities as a function of time (s since start): distinct from ``signal``
    (and offset well clear of its range) so a test combining both in one feature can
    tell the two blocks apart."""
    t = np.asarray(t, dtype=np.float64)
    return np.stack([10.0 + np.cos(t), 10.0 - np.sin(t), 10.0 + 0.1 * t], axis=-1)


@dataclass
class BagSpec:
    seconds: float = 3.0
    follower_hz: float = 100.0
    leader_hz: float = 50.0
    pose_hz: float = 30.0
    leader_start_s: float = 0.2  # leader starts late: exercises overlap trimming
    leader_gap: tuple[float, float] | None = None  # (start, end) seconds with no leader msgs
    shuffle_joints_every: int = 0  # publish follower joints in reversed order every N msgs
    duplicate_joint_name: bool = False  # publish a repeated name (e.g. 2x "shoulder") instead
    jitter_s: float = 0.002
    seed: int = 0
    extra_topics: dict[str, float] = field(default_factory=dict)  # topic -> hz, std_msgs/Float64
    camera_hz: float = 0.0  # > 0 publishes /cam/image_raw (sensor_msgs/Image, rgb8)
    camera_size: tuple[int, int] = (8, 6)  # (width, height)
    compressed_camera_hz: float = 0.0  # > 0 publishes /cam/image_compressed (jpeg)
    episode_starts: list[float] = field(default_factory=list)  # /episode_start times (s)
    episode_start_type: str = "bool"  # "bool" (std_msgs/Bool, data=True) or "empty"
    # (start, end) seconds where /episode_start (std_msgs/Bool) is held True continuously
    # at episode_start_hz, like a real "recording active" state topic -- not a momentary
    # pulse. A single False message marks the end of each span.
    episode_start_spans: list[tuple[float, float]] = field(default_factory=list)
    episode_start_hz: float = 20.0
    idle_gap: tuple[float, float] | None = None  # (start, end) seconds with no messages at all
    burst_topic: str | None = None  # topic to publish `burst_count` std_msgs msgs on
    burst_count: int = 0  # ...almost all at the same bag timestamp, like a static /tf replay
    burst_numeric: bool = False  # std_msgs/Float64 (data=1.0) instead of Empty, usable as a feature


def _times(hz: float, start: float, end: float, jitter: float, rng) -> np.ndarray:
    t = np.arange(start, end, 1.0 / hz)
    return np.sort(t + rng.uniform(-jitter, jitter, len(t)).clip(-0.4 / hz, 0.4 / hz))


def write_bag(path: Path, kind: str, spec: BagSpec) -> Path:
    rng = np.random.default_rng(spec.seed)
    store = Stores.ROS1_NOETIC if kind == "ros1" else Stores.ROS2_HUMBLE
    ts = get_typestore(store)
    T = ts.types
    Header, Time = T["std_msgs/msg/Header"], T["builtin_interfaces/msg/Time"]

    def header(t: float):
        sec = int(T0 + t)
        kw = dict(stamp=Time(sec=sec, nanosec=int(round((T0 + t - sec) * 1e9))), frame_id="base")
        if "seq" in Header.__dataclass_fields__:
            kw["seq"] = 0
        return Header(**kw)

    def joint_state(t: float, reverse: bool = False, offset: float = 0.0):
        pos = signal(t) + offset
        vel = velocity_signal(t)
        names = list(JOINTS)
        if spec.duplicate_joint_name:
            names = [JOINTS[0], JOINTS[0], JOINTS[1]]  # repeats JOINTS[0], drops JOINTS[2]
        if reverse:
            names, pos, vel = names[::-1], pos[::-1], vel[::-1]
        empty = np.array([], dtype=np.float64)
        return T["sensor_msgs/msg/JointState"](
            header=header(t),
            name=names,
            position=np.ascontiguousarray(pos, dtype=np.float64),
            velocity=np.ascontiguousarray(vel, dtype=np.float64),
            effort=empty,
        )

    def pose(t: float):
        P, Pt, Q = (
            T["geometry_msgs/msg/Pose"],
            T["geometry_msgs/msg/Point"],
            T["geometry_msgs/msg/Quaternion"],
        )
        return T["geometry_msgs/msg/PoseStamped"](
            header=header(t),
            pose=P(
                position=Pt(x=float(np.sin(t)), y=0.5, z=float(t)),
                orientation=Q(x=0.0, y=0.0, z=0.0, w=1.0),
            ),
        )

    def frame(t: float) -> np.ndarray:
        """Deterministic (H, W, 3) RGB frame: red ramps with t, green/blue are fixed."""
        w, h = spec.camera_size
        red = int(round((t / spec.seconds) * 255)) if spec.seconds else 0
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[..., 0] = np.clip(red, 0, 255)
        img[..., 1] = 60
        img[..., 2] = 180
        return img

    def image_msg(t: float):
        w, h = spec.camera_size
        data = np.ascontiguousarray(frame(t).reshape(-1), dtype=np.uint8)
        return T["sensor_msgs/msg/Image"](
            header=header(t),
            height=h,
            width=w,
            encoding="rgb8",
            is_bigendian=0,
            step=w * 3,
            data=data,
        )

    def compressed_image_msg(t: float):
        import io

        from PIL import Image as PILImage

        buf = io.BytesIO()
        PILImage.fromarray(frame(t)).save(buf, format="JPEG")
        data = np.frombuffer(buf.getvalue(), dtype=np.uint8)
        return T["sensor_msgs/msg/CompressedImage"](header=header(t), format="jpeg", data=data)

    msgs = []  # (t, topic, msgtype, msg)
    for i, t in enumerate(_times(spec.follower_hz, 0, spec.seconds, spec.jitter_s, rng)):
        rev = bool(spec.shuffle_joints_every) and i % spec.shuffle_joints_every == 1
        msgs.append(
            (t, "/follower/joint_states", "sensor_msgs/msg/JointState", joint_state(t, rev))
        )
    for t in _times(spec.leader_hz, spec.leader_start_s, spec.seconds, spec.jitter_s, rng):
        if spec.leader_gap and spec.leader_gap[0] <= t < spec.leader_gap[1]:
            continue
        msgs.append(
            (t, "/leader/joint_states", "sensor_msgs/msg/JointState", joint_state(t, offset=1.0))
        )
    for t in _times(spec.pose_hz, 0, spec.seconds, spec.jitter_s, rng):
        msgs.append((t, "/ee_pose", "geometry_msgs/msg/PoseStamped", pose(t)))
    if spec.camera_hz > 0:
        for t in _times(spec.camera_hz, 0, spec.seconds, spec.jitter_s, rng):
            msgs.append((t, "/cam/image_raw", "sensor_msgs/msg/Image", image_msg(t)))
    if spec.compressed_camera_hz > 0:
        for t in _times(spec.compressed_camera_hz, 0, spec.seconds, spec.jitter_s, rng):
            msgs.append(
                (
                    t,
                    "/cam/image_compressed",
                    "sensor_msgs/msg/CompressedImage",
                    compressed_image_msg(t),
                )
            )
    for topic, hz in spec.extra_topics.items():
        for t in _times(hz, 0, spec.seconds, spec.jitter_s, rng):
            msg = T["std_msgs/msg/Float64"](data=0.5 + 0.4 * float(np.sin(t)))
            msgs.append((t, topic, "std_msgs/msg/Float64", msg))
    if spec.episode_starts:
        is_bool = spec.episode_start_type == "bool"
        msgtype = "std_msgs/msg/Bool" if is_bool else "std_msgs/msg/Empty"
        for i, t in enumerate(spec.episode_starts):
            # a momentary reset before each later pulse: under rising-edge detection, a
            # later isolated True is only a boundary if something brought the signal low
            # first (the very first pulse needs no reset since the signal starts low).
            if is_bool and i > 0:
                msgs.append((t - 1e-3, "/episode_start", msgtype, T[msgtype](data=False)))
            msg = T[msgtype](data=True) if is_bool else T[msgtype]()
            msgs.append((t, "/episode_start", msgtype, msg))
    for start, end in spec.episode_start_spans:
        bool_t = T["std_msgs/msg/Bool"]
        for t in _times(spec.episode_start_hz, start, end, 0.0, rng):
            msgs.append((t, "/episode_start", "std_msgs/msg/Bool", bool_t(data=True)))
        msgs.append((end + 1e-3, "/episode_start", "std_msgs/msg/Bool", bool_t(data=False)))
    if spec.burst_topic and spec.burst_count > 1:
        msgtype = "std_msgs/msg/Float64" if spec.burst_numeric else "std_msgs/msg/Empty"
        burst_msg = T[msgtype](data=1.0) if spec.burst_numeric else T[msgtype]()
        # all but one message land on the exact same bag timestamp, then one more a
        # microsecond later (float64 precision near T0 can't resolve less than that):
        # reproduces a real /tf static-transform replay, where
        # (count - 1) / (last - first) blows up to an absurd rate.
        for _ in range(spec.burst_count - 1):
            msgs.append((0.0, spec.burst_topic, msgtype, burst_msg))
        msgs.append((1e-6, spec.burst_topic, msgtype, burst_msg))
    if spec.idle_gap:
        gap_start, gap_end = spec.idle_gap
        msgs = [m for m in msgs if not (gap_start <= m[0] < gap_end)]
    msgs.sort(key=lambda m: m[0])

    if kind == "ros1":
        writer = Writer1(path)
        serialize = ts.serialize_ros1
    else:
        plugin = StoragePlugin.MCAP if kind == "mcap" else StoragePlugin.SQLITE3
        writer = Writer2(path, version=9, storage_plugin=plugin)
        serialize = ts.serialize_cdr
    with writer:
        conns = {}
        for topic, msgtype in {(m[1], m[2]) for m in msgs}:
            conns[topic] = writer.add_connection(topic, msgtype, typestore=ts)
        for t, topic, msgtype, msg in msgs:
            # bag receive time lags the header stamp by a few ms, like a real recorder
            writer.write(conns[topic], int((T0 + t + 0.003) * 1e9), serialize(msg, msgtype))
    return path


CONFIG = """
fps: 30
robot_type: so101_follower
task: pick the cube
features:
  observation.state:
    topic: /follower/joint_states
    field: position
    names_from: name
  action:
    topic: /leader/joint_states
    field: position
    names_from: name
  observation.ee_pose:
    topic: /ee_pose
    fields: [pose.position, pose.orientation]
"""


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Keep ``network`` tests out of a plain ``pytest`` run.

    Unlike ``lerobot`` tests (which self-skip cheaply via ``importorskip`` when the
    package isn't installed), a ``network`` test makes a live HTTP call; it should only
    run when explicitly asked for with ``-m network`` (or an expression containing it),
    not on every default run of the suite.
    """
    if "network" in (config.getoption("markexpr") or ""):
        return
    skip_network = pytest.mark.skip(reason="network test; run explicitly with `-m network`")
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip_network)


@pytest.fixture
def config_file(tmp_path) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(CONFIG)
    return path


@pytest.fixture
def make_bag(tmp_path):
    def _make(kind: str = "mcap", spec: BagSpec | None = None, name: str | None = None) -> Path:
        suffix = ".bag" if kind == "ros1" else ""
        path = tmp_path / f"{name or kind}{suffix}"
        return write_bag(path, kind, spec or BagSpec())

    return _make
