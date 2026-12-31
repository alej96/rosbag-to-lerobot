import json

import numpy as np
import pandas as pd
import pytest

from bag2lerobot.config import load_config
from bag2lerobot.convert import convert
from bag2lerobot.extract import ExtractError
from tests.conftest import JOINTS, BagSpec, signal, velocity_signal

IMAGE_CONFIG = """
fps: 10
task: pick the cube
robot_type: so101_follower
features:
  observation.state:
    topic: /follower/joint_states
    field: position
    names_from: name
  observation.images.cam:
    topic: /cam/image_raw
    type: image
"""


def _read(out):
    info = json.loads((out / "meta" / "info.json").read_text())
    eps = pd.concat(
        pd.read_parquet(p)
        for p in sorted((out / "meta" / "episodes" / "chunk-000").glob("file-*.parquet"))
    ).reset_index(drop=True)
    data = pd.concat(
        pd.read_parquet(p) for p in sorted((out / "data" / "chunk-000").glob("file-*.parquet"))
    ).reset_index(drop=True)
    return info, data, eps


def test_append_adds_episodes_to_existing_dataset(make_bag, config_file, tmp_path):
    out = tmp_path / "ds"
    convert([make_bag(name="a")], load_config(config_file), out)
    info1, data1, eps1 = _read(out)
    assert info1["total_episodes"] == 1

    convert([make_bag(name="b", spec=BagSpec(seed=2))], load_config(config_file), out, append=True)
    info2, data2, eps2 = _read(out)

    assert info2["total_episodes"] == 2
    assert info2["total_frames"] == len(data2)
    assert list(eps2["episode_index"]) == [0, 1]
    # the first episode's frames are untouched, just a new file was added alongside them
    assert len(data2) > len(data1)
    pd.testing.assert_frame_equal(data2.iloc[: len(data1)].reset_index(drop=True), data1)
    assert (out / "data" / "chunk-000" / "file-001.parquet").exists()
    assert list(data2["index"]) == list(range(len(data2)))
    assert eps2.loc[1, "dataset_from_index"] == eps1.loc[0, "dataset_to_index"]


def test_append_keeps_frame_and_episode_indices_continuous(make_bag, config_file, tmp_path):
    out = tmp_path / "ds"
    bags = [make_bag(name="a"), make_bag(name="b", spec=BagSpec(seed=1))]
    convert(bags, load_config(config_file), out)
    convert([make_bag(name="c", spec=BagSpec(seed=2))], load_config(config_file), out, append=True)
    _, data, eps = _read(out)

    assert list(eps["episode_index"]) == [0, 1, 2]
    assert list(data["index"]) == list(range(len(data)))
    for _, group in data.groupby("episode_index"):
        assert list(group["frame_index"]) == list(range(len(group)))


def test_append_twice_keeps_incrementing_files_and_indices(make_bag, config_file, tmp_path):
    out = tmp_path / "ds"
    convert([make_bag(name="a")], load_config(config_file), out)
    convert([make_bag(name="b", spec=BagSpec(seed=2))], load_config(config_file), out, append=True)
    convert([make_bag(name="c", spec=BagSpec(seed=3))], load_config(config_file), out, append=True)

    info, data, eps = _read(out)
    assert info["total_episodes"] == 3
    assert list(eps["episode_index"]) == [0, 1, 2]
    assert list(data["index"]) == list(range(len(data)))
    assert (out / "data" / "chunk-000" / "file-002.parquet").exists()
    assert (out / "meta" / "episodes" / "chunk-000" / "file-002.parquet").exists()


def test_append_merges_tasks(make_bag, config_file, tmp_path):
    cfg = load_config(config_file)
    out = tmp_path / "ds"
    cfg.task = "pick the cube"
    convert([make_bag(name="a")], cfg, out)

    cfg2 = load_config(config_file)
    cfg2.task = "stack the cube"
    convert([make_bag(name="b", spec=BagSpec(seed=2))], cfg2, out, append=True)

    tasks = pd.read_parquet(out / "meta" / "tasks.parquet")
    assert set(tasks.index) == {"pick the cube", "stack the cube"}
    assert tasks.loc["pick the cube", "task_index"] == 0  # the original task keeps its index
    _, data, eps = _read(out)
    assert eps.loc[0, "tasks"] == ["pick the cube"]
    assert eps.loc[1, "tasks"] == ["stack the cube"]


def test_append_merges_global_stats(make_bag, config_file, tmp_path):
    out = tmp_path / "ds"
    convert([make_bag(name="a")], load_config(config_file), out)
    convert([make_bag(name="b", spec=BagSpec(seed=2))], load_config(config_file), out, append=True)

    _, data, _ = _read(out)
    stats = json.loads((out / "meta" / "stats.json").read_text())
    state = np.stack(data["observation.state"]).astype(np.float64)
    assert stats["observation.state"]["count"] == [len(data)]
    np.testing.assert_allclose(stats["observation.state"]["mean"], state.mean(axis=0), atol=1e-4)
    np.testing.assert_allclose(stats["observation.state"]["std"], state.std(axis=0), atol=1e-4)
    np.testing.assert_allclose(stats["observation.state"]["min"], state.min(axis=0))
    np.testing.assert_allclose(stats["observation.state"]["max"], state.max(axis=0))


def test_append_rejects_fps_mismatch(make_bag, config_file, tmp_path):
    out = tmp_path / "ds"
    convert([make_bag(name="a")], load_config(config_file), out)
    cfg = load_config(config_file)
    cfg.fps = 60
    with pytest.raises(ValueError, match="fps mismatch"):
        convert([make_bag(name="b")], cfg, out, append=True)


def test_append_rejects_feature_mismatch(make_bag, config_file, tmp_path):
    out = tmp_path / "ds"
    convert([make_bag(name="a")], load_config(config_file), out)
    cfg = load_config(config_file)
    cfg.features = cfg.features[:-1]  # drop observation.ee_pose
    with pytest.raises(ValueError, match="feature mismatch"):
        convert([make_bag(name="b")], cfg, out, append=True)


def test_append_rejects_explicit_names_mismatch(make_bag, tmp_path):
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        """
fps: 30
task: pick the cube
features:
  observation.state:
    topic: /follower/joint_states
    field: position
    names: [a, b, c]
"""
    )
    out = tmp_path / "ds"
    convert([make_bag(name="a")], load_config(cfg_path), out)

    cfg_path.write_text(cfg_path.read_text().replace("names: [a, b, c]", "names: [x, y, z]"))
    # same shape, but the explicit names changed: appending would otherwise silently
    # overwrite info.json's column labels for data already written under the old names
    with pytest.raises(ValueError, match="names"):
        convert([make_bag(name="b")], load_config(cfg_path), out, append=True)


def test_append_rejects_overwrite_combo(make_bag, config_file, tmp_path):
    out = tmp_path / "ds"
    convert([make_bag(name="a")], load_config(config_file), out)
    with pytest.raises(ValueError, match="--overwrite and --append"):
        convert([make_bag(name="b")], load_config(config_file), out, overwrite=True, append=True)


def test_append_to_missing_dataset_rejected(make_bag, config_file, tmp_path):
    out = tmp_path / "does-not-exist"
    with pytest.raises(FileNotFoundError, match="no dataset to append to"):
        convert([make_bag()], load_config(config_file), out, append=True)


def test_append_keeps_joint_order_stable_across_calls(make_bag, config_file, tmp_path):
    out = tmp_path / "ds"
    convert([make_bag(name="a")], load_config(config_file), out)
    # second bag's follower publishes joints in reverse order
    reversed_bag = make_bag(name="b", spec=BagSpec(seed=2, shuffle_joints_every=1))
    convert([reversed_bag], load_config(config_file), out, append=True)

    info, data, eps = _read(out)
    assert info["features"]["observation.state"]["names"] == ["shoulder", "elbow", "gripper"]
    ep1 = data[data["episode_index"] == 1]
    assert len(ep1) == eps.loc[1, "length"]


def test_seed_joint_order_reads_names_from_existing_dataset(make_bag, config_file, tmp_path):
    from bag2lerobot.convert import _seed_joint_order
    from bag2lerobot.extract import _canonical_order

    out = tmp_path / "ds"
    convert([make_bag(name="a")], load_config(config_file), out)
    cfg = load_config(config_file)
    joint_order = _seed_joint_order(out, cfg)
    assert joint_order == {
        "observation.state": ["shoulder", "elbow", "gripper"],
        "action": ["shoulder", "elbow", "gripper"],
    }

    # a later bag whose driver publishes a genuinely different joint set is rejected,
    # the same way it would be within a single multi-bag conversion.
    spec = cfg.feature("observation.state")
    with pytest.raises(ExtractError, match="joint names changed"):
        _canonical_order(np.zeros(3), ["shoulder", "elbow", "wrist"], spec, joint_order)


def test_append_with_multiple_fields_reorders_correctly(make_bag, tmp_path):
    """A names_from feature combining several 'fields' (e.g. position + velocity) writes
    its 'names' as field-prefixed ('position.shoulder', not 'shoulder') since yesterday's
    fix -- info.json's own 'names' is no longer the bare canonical joint order
    '_seed_joint_order' needs to seed the next '--append' call's reorder protection.
    Before today's fix, seeding from that prefixed, double-length list made every
    per-message comparison in '_canonical_order' fail immediately, so '--append' raised
    'joint names changed' on the very first message of the second bag, for a config shape
    the project itself shipped and tested the day before. This checks more than "doesn't
    crash": the appended episode's columns must still land in the original canonical
    order, not just happen to avoid the exception."""
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        "fps: 30\nfeatures:\n  observation.state:\n    topic: /follower/joint_states\n"
        "    fields: [position, velocity]\n    names_from: name\n"
    )
    out = tmp_path / "ds"
    convert([make_bag(name="a")], load_config(cfg_path), out)
    # second bag's follower publishes every message with joints reversed
    reversed_bag = make_bag(name="b", spec=BagSpec(seed=2, shuffle_joints_every=1))
    reports = convert([reversed_bag], load_config(cfg_path), out, append=True)

    info, data, eps = _read(out)
    assert info["features"]["observation.state"]["names"] == [f"position.{j}" for j in JOINTS] + [
        f"velocity.{j}" for j in JOINTS
    ]
    ep1 = data[data["episode_index"] == 1].reset_index(drop=True)
    assert len(ep1) == eps.loc[1, "length"]
    t = reports[0].sync.t0 - 1_700_000_000.0 + ep1["timestamp"].to_numpy()
    state = np.stack(ep1["observation.state"])
    assert np.abs(state[:, :3] - signal(t)).max() < 0.02
    assert np.abs(state[:, 3:] - velocity_signal(t)).max() < 0.02


def test_append_with_names_from_and_explicit_names_override_reorders_correctly(make_bag, tmp_path):
    """Since the day before yesterday's fix, an explicit 'names:' override no longer
    disables 'names_from' reordering -- but info.json's 'names' then stores the
    *relabeled* names ('a', 'b', 'c'), not the real per-message joint names
    '_canonical_order' compares against. Seeding '--append's reorder protection from
    that relabeled list made every real message's names look like they'd "changed",
    raising on the first message of the second bag. Checks the appended episode's values
    land in the original canonical joint order under the relabeled columns, not just that
    conversion avoids raising."""
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        "fps: 30\nfeatures:\n  observation.state:\n    topic: /follower/joint_states\n"
        "    field: position\n    names_from: name\n    names: [a, b, c]\n"
    )
    out = tmp_path / "ds"
    convert([make_bag(name="a")], load_config(cfg_path), out)
    reversed_bag = make_bag(name="b", spec=BagSpec(seed=2, shuffle_joints_every=1))
    reports = convert([reversed_bag], load_config(cfg_path), out, append=True)

    info, data, eps = _read(out)
    assert info["features"]["observation.state"]["names"] == ["a", "b", "c"]
    ep1 = data[data["episode_index"] == 1].reset_index(drop=True)
    assert len(ep1) == eps.loc[1, "length"]
    t = reports[0].sync.t0 - 1_700_000_000.0 + ep1["timestamp"].to_numpy()
    assert np.abs(np.stack(ep1["observation.state"]) - signal(t)).max() < 0.02


def test_seed_joint_order_reads_joint_order_file_for_multi_field(make_bag, tmp_path):
    from bag2lerobot.convert import _seed_joint_order

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        "fps: 30\nfeatures:\n  observation.state:\n    topic: /follower/joint_states\n"
        "    fields: [position, velocity]\n    names_from: name\n"
    )
    out = tmp_path / "ds"
    convert([make_bag(name="a")], load_config(cfg_path), out)
    assert (out / "meta" / "joint_order.json").exists()
    joint_order = _seed_joint_order(out, load_config(cfg_path))
    assert joint_order == {"observation.state": JOINTS}


def test_append_video_feature_adds_new_file(make_bag, tmp_path):
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(IMAGE_CONFIG)
    out = tmp_path / "ds"
    bag_a = make_bag(spec=BagSpec(seconds=1.0, camera_hz=10, seed=1), name="a")
    bag_b = make_bag(spec=BagSpec(seconds=1.0, camera_hz=10, seed=2), name="b")
    convert([bag_a], load_config(cfg_path), out)
    convert([bag_b], load_config(cfg_path), out, append=True)

    info, _, eps = _read(out)
    video_dir = out / "videos" / "observation.images.cam" / "chunk-000"
    assert (video_dir / "file-000.mp4").exists()
    assert (video_dir / "file-001.mp4").exists()
    assert eps.loc[1, "videos/observation.images.cam/file_index"] == 1
    assert eps.loc[1, "videos/observation.images.cam/from_timestamp"] == 0.0  # new file's own clock


def test_written_paths_lists_only_files_this_call_touched(make_bag, config_file, tmp_path):
    """convert()'s written_paths must list exactly the files a given call created or
    rewrote, so a caller (e.g. a Hub re-push after --append) can upload only those
    instead of the whole dataset -- not every file under out, and not the files from an
    earlier, unrelated call."""
    out = tmp_path / "ds"
    first_paths: list[str] = []
    convert([make_bag(name="a")], load_config(config_file), out, written_paths=first_paths)
    # A fresh conversion creates file-000 of everything; nothing pre-existing to omit.
    assert "data/chunk-000/file-000.parquet" in first_paths
    assert "meta/info.json" in first_paths
    assert "meta/stats.json" in first_paths
    assert "meta/tasks.parquet" in first_paths
    assert "meta/episodes/chunk-000/file-000.parquet" in first_paths
    assert "meta/source_log.json" in first_paths

    second_paths: list[str] = []
    convert(
        [make_bag(name="b", spec=BagSpec(seed=2))],
        load_config(config_file),
        out,
        append=True,
        written_paths=second_paths,
    )
    # The append's own new files are listed...
    assert "data/chunk-000/file-001.parquet" in second_paths
    assert "meta/episodes/chunk-000/file-001.parquet" in second_paths
    assert "meta/info.json" in second_paths  # rewritten in place every call
    assert "meta/stats.json" in second_paths
    assert "meta/tasks.parquet" in second_paths
    assert "meta/source_log.json" in second_paths  # merged with the first call's log
    # ...but the first call's untouched data/episodes files are not re-listed.
    assert "data/chunk-000/file-000.parquet" not in second_paths
    assert "meta/episodes/chunk-000/file-000.parquet" not in second_paths
    # Every path named must actually exist under out.
    for rel in second_paths:
        assert (out / rel).exists(), rel


def test_written_paths_includes_new_video_file_on_append(make_bag, tmp_path):
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(IMAGE_CONFIG)
    out = tmp_path / "ds"
    bag_a = make_bag(spec=BagSpec(seconds=1.0, camera_hz=10, seed=1), name="a")
    bag_b = make_bag(spec=BagSpec(seconds=1.0, camera_hz=10, seed=2), name="b")
    convert([bag_a], load_config(cfg_path), out)

    second_paths: list[str] = []
    convert([bag_b], load_config(cfg_path), out, append=True, written_paths=second_paths)

    assert "videos/observation.images.cam/chunk-000/file-001.mp4" in second_paths
    assert "videos/observation.images.cam/chunk-000/file-000.mp4" not in second_paths


def test_append_rejects_image_resolution_mismatch(make_bag, tmp_path):
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(IMAGE_CONFIG)
    out = tmp_path / "ds"
    convert(
        [make_bag(spec=BagSpec(seconds=1.0, camera_hz=10, camera_size=(8, 6)), name="a")],
        load_config(cfg_path),
        out,
    )
    with pytest.raises(ValueError, match="resolution"):
        convert(
            [make_bag(spec=BagSpec(seconds=1.0, camera_hz=10, camera_size=(4, 3)), name="b")],
            load_config(cfg_path),
            out,
            append=True,
        )


def test_append_failing_partway_leaves_no_orphan_data_file(make_bag, tmp_path):
    """A mismatch between two *new* episodes in the same --append call (not caught by
    _check_append_schema, which only compares the first new episode against the existing
    dataset) is only detected mid-loop, after flush_chunk() may already have written an
    earlier episode's data to a new chunk file. Before this fix, that file was left
    behind with no episode/info.json ever pointing to it -- wasted disk, and a later
    successful --append would skip its file-index number forever instead of reusing it."""
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(IMAGE_CONFIG)
    out = tmp_path / "ds"
    good = BagSpec(seconds=1.0, camera_hz=10, camera_size=(8, 6))
    convert([make_bag(spec=good, name="a")], load_config(cfg_path), out)
    data_dir = out / "data" / "chunk-000"
    before = sorted(p.name for p in data_dir.iterdir())

    with pytest.raises(ValueError, match="resolution"):
        convert(
            [
                # "b" succeeds and (with max_data_file_mb forced tiny) flushes to a new
                # chunk file while "c" is being processed, before "c" itself fails --
                # _check_append_schema only ever compares the *first* new episode ("b")
                # against the existing dataset, so it can't catch a mismatch between two
                # new episodes in this same call.
                make_bag(
                    spec=BagSpec(seconds=1.0, camera_hz=10, camera_size=(8, 6), seed=2), name="b"
                ),
                make_bag(
                    spec=BagSpec(seconds=1.0, camera_hz=10, camera_size=(8, 6), seed=3), name="c"
                ),
                make_bag(
                    spec=BagSpec(seconds=1.0, camera_hz=10, camera_size=(4, 3), seed=4), name="d"
                ),
            ],
            load_config(cfg_path),
            out,
            append=True,
            max_data_file_mb=0.0005,
        )
    assert sorted(p.name for p in data_dir.iterdir()) == before
    info = json.loads((out / "meta" / "info.json").read_text())
    assert info["total_episodes"] == 1

    # a later, valid --append reuses the file index the failed attempt would have
    # skipped, instead of leaving a permanent gap.
    convert(
        [make_bag(spec=BagSpec(seconds=1.0, camera_hz=10, camera_size=(8, 6), seed=5), name="e")],
        load_config(cfg_path),
        out,
        append=True,
    )
    assert (data_dir / "file-001.parquet").exists()
    assert not (data_dir / "file-002.parquet").exists()
