"""--push-to-hub: dataset card generation and the Hugging Face Hub upload call."""

from __future__ import annotations

import json
import sys

import pytest

from bag2lerobot.cli import main
from bag2lerobot.config import load_config
from bag2lerobot.convert import convert
from bag2lerobot.hub import HubError, dataset_card, push_to_hub
from tests.conftest import BagSpec


def test_push_to_hub_without_extra_raises_clear_error(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(HubError, match="hub"):
        push_to_hub(tmp_path, "me/my-dataset")


def test_push_to_hub_creates_repo_and_uploads(tmp_path, monkeypatch):
    calls = {}

    class FakeApi:
        def create_repo(self, repo_id, repo_type, private, exist_ok):
            calls["create_repo"] = (repo_id, repo_type, private, exist_ok)

        def upload_folder(self, repo_id, repo_type, folder_path, allow_patterns=None):
            calls["upload_folder"] = (repo_id, repo_type, folder_path, allow_patterns)

    fake_module = type(sys)("huggingface_hub")
    fake_module.HfApi = FakeApi
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_module)

    url = push_to_hub(tmp_path, "me/my-dataset", private=True)

    assert url == "https://huggingface.co/datasets/me/my-dataset"
    assert calls["create_repo"] == ("me/my-dataset", "dataset", True, True)
    assert calls["upload_folder"] == ("me/my-dataset", "dataset", str(tmp_path), None)


def test_push_to_hub_passes_allow_patterns_through(tmp_path, monkeypatch):
    calls = {}

    class FakeApi:
        def create_repo(self, repo_id, repo_type, private, exist_ok):
            pass

        def upload_folder(self, repo_id, repo_type, folder_path, allow_patterns=None):
            calls["allow_patterns"] = allow_patterns

    fake_module = type(sys)("huggingface_hub")
    fake_module.HfApi = FakeApi
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_module)

    push_to_hub(
        tmp_path, "me/my-dataset", allow_patterns=["data/chunk-000/file-001.parquet", "README.md"]
    )

    assert calls["allow_patterns"] == ["data/chunk-000/file-001.parquet", "README.md"]


def test_dataset_card_summarizes_bags_config_and_sync(make_bag, config_file, tmp_path):
    bag = make_bag(name="demo")
    out = tmp_path / "ds"
    convert([bag], load_config(config_file), out)
    info = json.loads((out / "meta" / "info.json").read_text())
    source_log = json.loads((out / "meta" / "source_log.json").read_text())

    card = dataset_card("me/my-dataset", load_config(config_file), info, source_log)

    assert "me/my-dataset" in card
    assert "demo" in card  # source bag name
    assert "pick the cube" in card  # task, from config_file
    assert "so101_follower" in card  # robot_type, from config_file
    assert "observation.state" in card  # a real feature
    assert "observation.images" not in card  # no image feature in this config
    assert "timestamp" not in card  # index/bookkeeping column, not a user feature
    assert str(info["total_episodes"]) in card


def test_dataset_card_stale_frames_not_double_counted_across_streams(make_bag, tmp_path):
    # Two features (action, observation.leader_velocity) both read /leader/joint_states,
    # so a gap in that one topic makes both streams stale over the exact same frames.
    # The real number of stale frames in this episode is that one shared count, not
    # twice it.
    config = tmp_path / "config.yaml"
    config.write_text(
        """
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
  observation.leader_velocity:
    topic: /leader/joint_states
    field: velocity
    names_from: name
"""
    )
    bag = make_bag(spec=BagSpec(leader_gap=(1.0, 2.0)), name="demo")
    out = tmp_path / "ds"
    cfg = load_config(config)
    reports = convert([bag], cfg, out)
    info = json.loads((out / "meta" / "info.json").read_text())
    source_log = json.loads((out / "meta" / "source_log.json").read_text())

    card = dataset_card("me/my-dataset", cfg, info, source_log)

    sync = reports[0].sync
    action_stale = next(s for s in sync.streams if s.key == "action").stale_frames
    velocity_stale = next(s for s in sync.streams if s.key == "observation.leader_velocity")
    assert action_stale == velocity_stale.stale_frames  # same topic, same gap
    assert action_stale > 0  # the gap actually produced stale frames

    row = next(line for line in card.splitlines() if line.startswith("| demo"))
    reported_stale = int(row.split("|")[4].strip())
    assert reported_stale == action_stale  # not summed (2x) across the two streams
    assert reported_stale <= sync.frames  # a per-episode count can never exceed its frames


def test_cli_push_to_hub_writes_card_and_uploads(
    make_bag, config_file, tmp_path, monkeypatch, capsys
):
    calls = []

    def fake_push(out, repo_id, private=False, allow_patterns=None):
        calls.append((out, repo_id, private, allow_patterns))
        return f"https://huggingface.co/datasets/{repo_id}"

    monkeypatch.setattr("bag2lerobot.cli.push_to_hub", fake_push)
    bag = make_bag()
    out = tmp_path / "ds"

    rc = main(
        [
            "convert",
            str(bag),
            "-c",
            str(config_file),
            "-o",
            str(out),
            "--push-to-hub",
            "me/my-dataset",
            "--private",
        ]
    )

    assert rc == 0
    # A fresh (non-append) conversion still uploads everything: no allow_patterns.
    assert calls == [(out, "me/my-dataset", True, None)]
    assert "pushed to https://huggingface.co/datasets/me/my-dataset" in capsys.readouterr().out
    assert (out / "README.md").exists()
    assert "me/my-dataset" in (out / "README.md").read_text()


def test_cli_append_push_to_hub_uploads_only_new_files(
    make_bag, config_file, tmp_path, monkeypatch
):
    """--push-to-hub after --append must not re-upload data/episodes/video files the
    append didn't touch: only the new file(s) it actually wrote, plus the dataset card
    which is always rewritten."""
    calls = []

    def fake_push(out, repo_id, private=False, allow_patterns=None):
        calls.append(allow_patterns)
        return f"https://huggingface.co/datasets/{repo_id}"

    monkeypatch.setattr("bag2lerobot.cli.push_to_hub", fake_push)
    out = tmp_path / "ds"
    bag1 = make_bag(name="a")
    bag2 = make_bag(name="b")

    rc = main(["convert", str(bag1), "-c", str(config_file), "-o", str(out)])
    assert rc == 0

    rc = main(
        [
            "convert",
            str(bag2),
            "-c",
            str(config_file),
            "-o",
            str(out),
            "--append",
            "--push-to-hub",
            "me/my-dataset",
        ]
    )
    assert rc == 0

    assert len(calls) == 1
    allow_patterns = calls[0]
    assert allow_patterns is not None
    assert "README.md" in allow_patterns
    # The second convert call's own new data file must be included...
    assert "data/chunk-000/file-001.parquet" in allow_patterns
    # ...but the first call's file (untouched by the append) must not be re-uploaded.
    assert "data/chunk-000/file-000.parquet" not in allow_patterns
    # The source log is rewritten (merged) on every append, so it must be re-uploaded too.
    assert "meta/source_log.json" in allow_patterns
    # Every listed path must actually exist under the dataset (nothing bogus/stale).
    for rel in allow_patterns:
        assert (out / rel).exists(), rel


def test_dataset_card_after_append_still_lists_earlier_bags(make_bag, config_file, tmp_path):
    """Pushing again after --append must not drop earlier bags from the card's
    'Source bags' table: info.json's total_episodes still counts those episodes, so the
    card should too, not just the bags the latest convert() call happened to touch."""
    out = tmp_path / "ds"
    bag1 = make_bag(name="a")
    bag2 = make_bag(name="b")
    cfg = load_config(config_file)

    convert([bag1], cfg, out)
    convert([bag2], cfg, out, append=True)

    info = json.loads((out / "meta" / "info.json").read_text())
    source_log = json.loads((out / "meta" / "source_log.json").read_text())
    assert len(source_log) == 2  # one entry per episode across both calls

    card = dataset_card("me/my-dataset", cfg, info, source_log)

    assert "| a " in card  # first call's bag
    assert "| b " in card  # second (appended) call's bag
    assert str(info["total_episodes"]) in card
