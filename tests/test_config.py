import pytest

from bag2lerobot.config import ConfigError, load_config, parse_config

BASE = {"fps": 30, "features": {"a": {"topic": "/t"}}}


def test_task_defaults_to_empty_string():
    cfg = parse_config(BASE)
    assert cfg.task == ""


def test_null_task_is_empty_not_the_string_none():
    cfg = parse_config({**BASE, "task": None})
    assert cfg.task == ""


def test_task_as_a_list_raises_a_clear_error_instead_of_corrupting_silently():
    """'task:' given as a list (e.g. a stray '- ' before each word, or a YAML flow list
    typed by mistake) used to pass through unvalidated: `str(data.get("task") or "")`
    stringified it to the Python repr `"['pick', 'the', 'cube']"` and wrote that garbled
    text as the dataset's task description, with no error at all -- not a crash, a
    silent data-correctness bug like 'names'/'fields' as a scalar."""
    with pytest.raises(ConfigError, match="'task' must be a string"):
        parse_config({**BASE, "task": ["pick", "the", "cube"]})


@pytest.mark.parametrize(
    "key", ["timestamp", "frame_index", "episode_index", "index", "task_index"]
)
def test_feature_key_colliding_with_a_reserved_index_column_raises_a_clear_error(key):
    """writer.write_dataset builds each frame's row as
    ``{**{feature: values}, **{timestamp: ..., frame_index: ..., ...}}`` via
    ``frame.update(timestamp=..., frame_index=..., episode_index=..., index=...,
    task_index=...)``. A feature named e.g. 'index' or 'frame_index' used to pass
    straight through config parsing, and that update() call would then silently
    overwrite its real sensor data with the dataset's own bookkeeping column -- no
    crash, no error, just garbled per-episode data for that feature."""
    with pytest.raises(ConfigError, match=f"'{key}'.*reserved"):
        parse_config({"fps": 30, "features": {key: {"topic": "/t"}}})


def test_robot_type_as_a_mapping_raises_a_clear_error():
    """'robot_type:' given as a mapping (e.g. nested fields by mistake) used to pass
    through unvalidated straight into info.json and the Hub dataset card, instead of
    the clear 'must be a string' every other string-typed config field already gets."""
    with pytest.raises(ConfigError, match="'robot_type' must be a string"):
        parse_config({**BASE, "robot_type": {"name": "so101"}})


@pytest.mark.parametrize("bad", [["fps", 30], "just text", 42, None])
def test_non_mapping_config_raises_a_clear_error(bad):
    """A config that doesn't parse to a YAML mapping (e.g. 'features:' indented as a
    top-level list by mistake, or an empty/scalar file) used to reach dict-only code
    (``"fps" not in data``, ``data.get``) and crash with a raw TypeError/AttributeError
    instead of the usual 'bag2lerobot: ...' message every other bad-config path gives."""
    with pytest.raises(ConfigError, match="must be a YAML mapping"):
        parse_config(bad)


@pytest.mark.parametrize("bad_features", ["oops", ["a", "b"], 5])
def test_non_mapping_features_raises_a_clear_error(bad_features):
    """'features:' written as a list or scalar instead of a mapping used to crash with a
    raw AttributeError from '.items()' instead of a clear ConfigError."""
    with pytest.raises(ConfigError, match="'features' must be a mapping"):
        parse_config({"fps": 30, "features": bad_features})


def test_names_as_a_string_raises_a_clear_error_instead_of_corrupting_silently():
    """A YAML typo of 'names: xyz' (a scalar) instead of 'names: [xyz]' (a one-element
    list) used to pass through unvalidated: FeatureSpec.names ended up as the string
    "xyz", and extract._flatten's `list(spec.names)` then split it into one name per
    *character* ('x', 'y', 'z'). For a feature whose width happens to match the string's
    length (e.g. a 3-character name on a 3-DoF joint), this silently wrote garbled
    per-column names into the dataset with no error at all, instead of the clear
    'must be a list of strings' every other malformed field already gets."""
    with pytest.raises(ConfigError, match="'names' must be a list of strings"):
        parse_config(
            {"fps": 30, "features": {"a": {"topic": "/t", "field": "data", "names": "xyz"}}}
        )


def test_fields_as_a_string_raises_a_clear_error_instead_of_corrupting_silently():
    """Like 'names', 'fields: position' (a scalar) instead of 'fields: [position]' used to
    reach extract._flatten's `for path in spec.fields` and iterate one *character* at a
    time as a bogus field path, instead of raising a clear config error up front."""
    with pytest.raises(ConfigError, match="'fields' must be a list of strings"):
        parse_config({"fps": 30, "features": {"a": {"topic": "/t", "fields": "position"}}})


def test_field_as_a_list_raises_a_clear_error():
    """'field: [position]' (a list) instead of 'field: position' (a string) used to reach
    extract._get's `path.split(".")` with a list instead of a string and crash with a raw
    AttributeError."""
    with pytest.raises(ConfigError, match="'field' must be a string"):
        parse_config({"fps": 30, "features": {"a": {"topic": "/t", "field": ["position"]}}})


def test_names_from_as_a_list_raises_a_clear_error():
    """'names_from: [name]' (a list) instead of 'names_from: name' (a string) used to
    reach extract._get's `path.split(".")` with a list instead of a string and crash with
    a raw AttributeError."""
    with pytest.raises(ConfigError, match="'names_from' must be a string"):
        parse_config({"fps": 30, "features": {"a": {"topic": "/t", "names_from": ["name"]}}})


def test_names_as_a_proper_list_is_unaffected():
    cfg = parse_config(
        {"fps": 30, "features": {"a": {"topic": "/t", "field": "data", "names": ["x", "y", "z"]}}}
    )
    assert cfg.features[0].names == ["x", "y", "z"]


@pytest.mark.parametrize(
    ("key", "bad", "match"),
    [
        ("fps", [30], "'fps' must be a number"),
        ("split_idle_gap_s", [1.0], "'split_idle_gap_s' must be a number"),
    ],
)
def test_numeric_field_as_a_list_raises_a_clear_error(key, bad, match):
    """A numeric config field given as a list or mapping (e.g. 'fps:' indented with a
    nested '- 30' by mistake) used to reach ``float()`` directly and crash with a raw,
    unhandled TypeError ('float() argument must be a string or a real number, not
    'list''); unlike ValueError, cli.main's except clause doesn't catch TypeError, so
    this reached the user as an uncaught traceback instead of the usual
    'bag2lerobot: ...' message every other bad-config value already gets."""
    data = {**BASE, key: bad} if key != "fps" else {**BASE, "fps": bad}
    with pytest.raises(ConfigError, match=match):
        parse_config(data)


def test_sync_max_staleness_s_as_a_list_raises_a_clear_error():
    """Same TypeError-instead-of-ConfigError gap as 'fps', for the global
    'sync.max_staleness_s' override."""
    with pytest.raises(ConfigError, match="sync.max_staleness_s must be a number"):
        parse_config({**BASE, "sync": {"max_staleness_s": [0.1]}})


def test_feature_max_staleness_s_as_a_list_raises_a_clear_error():
    """Same TypeError-instead-of-ConfigError gap as 'fps', for a per-feature
    'max_staleness_s' override."""
    with pytest.raises(ConfigError, match="max_staleness_s must be a number"):
        parse_config({"fps": 30, "features": {"a": {"topic": "/t", "max_staleness_s": [0.1]}}})


def test_non_mapping_sync_raises_a_clear_error():
    """'sync:' written as a list instead of a mapping (e.g. '- hold') used to reach
    ``sync.get(...)`` and crash with a raw AttributeError instead of a clear
    ConfigError."""
    with pytest.raises(ConfigError, match="'sync' must be a mapping"):
        parse_config({**BASE, "sync": ["hold"]})


@pytest.mark.parametrize("bad", ["false", "true", "no", 0, 1])
def test_sync_trim_to_overlap_as_a_non_bool_raises_a_clear_error(bad):
    """'sync.trim_to_overlap' went straight into Python's bool(), not a type check, so
    a YAML value that isn't a real boolean silently did the wrong thing instead of
    raising. A quoted string is the realistic mistake: 'trim_to_overlap: "false"' is
    valid YAML (a non-empty string, not the boolean False a user coming from another
    config format might expect quoting to still produce), and bool("false") is True in
    Python -- the exact opposite of what was written, with no error at all. An int
    (0/1) is accepted by bool() without complaint too, even though it isn't the
    documented true/false value."""
    with pytest.raises(ConfigError, match="sync.trim_to_overlap must be true or false"):
        parse_config({**BASE, "sync": {"trim_to_overlap": bad}})


def test_sync_trim_to_overlap_as_a_real_bool_is_unaffected():
    assert parse_config({**BASE, "sync": {"trim_to_overlap": False}}).trim_to_overlap is False
    assert parse_config({**BASE, "sync": {"trim_to_overlap": True}}).trim_to_overlap is True
    assert parse_config(BASE).trim_to_overlap is True


@pytest.mark.parametrize("bad", [["/follower/joint_states"], 5, {"name": "/t"}, None, ""])
def test_feature_topic_as_a_non_string_raises_a_clear_error(bad):
    """A feature's 'topic:' had no type check beyond key presence, so a YAML typo giving
    it a list, number, mapping or blank value reached extract.py's `by_topic` dict keyed
    by `spec.topic` unvalidated. An unhashable topic (a list or mapping) crashed
    `by_topic.setdefault(spec.topic, [])` with a raw 'unhashable type' TypeError instead
    of the usual clear ConfigError every other bad-config field already gets; a
    hashable-but-wrong-type topic (e.g. an int, or blank) never matched any real topic
    and surfaced only as a confusing 'topic(s) not in bag' error naming the wrong
    value's repr instead of what's actually wrong with the config."""
    with pytest.raises(ConfigError, match="'topic' must be a non-empty string"):
        parse_config({"fps": 30, "features": {"a": {"topic": bad}}})


def test_split_csv_resolves_relative_to_the_config_file_not_the_cwd(tmp_path):
    """'split_csv: episodes.csv' is naturally written relative to the config file that
    names it -- the README's own example keeps them side by side -- but ``load_config``
    used to leave the string untouched, so ``extract.csv_windows`` later resolved it
    against the process's current working directory instead. That only worked by
    accident, when bag2lerobot happened to be invoked from the same directory as the
    config; running it from anywhere else (a repo root, a CI job) silently looked for
    the CSV in the wrong place and failed with a 'file not found' that gave no hint it
    was a path-resolution problem, not a missing file. ``cfg.split_csv`` must now be the
    CSV's real path regardless of the caller's cwd."""
    configs_dir = tmp_path / "configs"
    configs_dir.mkdir()
    (configs_dir / "episodes.csv").write_text("start,end\n0.0,1.0\n")
    (configs_dir / "cfg.yaml").write_text(
        "fps: 30\nsplit_csv: episodes.csv\nfeatures:\n  a:\n    topic: /t\n"
    )
    cfg = load_config(configs_dir / "cfg.yaml")
    assert cfg.split_csv == str(configs_dir / "episodes.csv")


def test_msg_dir_resolves_relative_to_the_config_file_not_the_cwd(tmp_path):
    """Same config-relative-path gap as 'split_csv', for 'msg_dir' (the README's example
    also keeps it as a sibling of the config file)."""
    configs_dir = tmp_path / "configs"
    (configs_dir / "custom_msgs").mkdir(parents=True)
    (configs_dir / "cfg.yaml").write_text(
        "fps: 30\nmsg_dir: custom_msgs\nfeatures:\n  a:\n    topic: /t\n"
    )
    cfg = load_config(configs_dir / "cfg.yaml")
    assert cfg.msg_dir == str(configs_dir / "custom_msgs")


def test_absolute_split_csv_and_msg_dir_are_left_untouched(tmp_path):
    """An absolute path should never be rewritten, regardless of where the config file
    lives."""
    (tmp_path / "episodes.csv").write_text("start,end\n0.0,1.0\n")
    (tmp_path / "custom_msgs").mkdir()
    configs_dir = tmp_path / "configs"
    configs_dir.mkdir()
    (configs_dir / "cfg.yaml").write_text(
        f"fps: 30\nsplit_csv: {tmp_path / 'episodes.csv'}\n"
        f"msg_dir: {tmp_path / 'custom_msgs'}\nfeatures:\n  a:\n    topic: /t\n"
    )
    cfg = load_config(configs_dir / "cfg.yaml")
    assert cfg.split_csv == str(tmp_path / "episodes.csv")
    assert cfg.msg_dir == str(tmp_path / "custom_msgs")


def test_parse_config_without_base_dir_leaves_paths_as_given():
    """Calling ``parse_config`` directly with a dict (no config file, hence no directory
    to resolve against -- e.g. every other test in this file) must behave exactly as
    before: a path passes through unchanged. ('msg_dir' also requires the directory to
    exist, so it's exercised via the error message instead of a successful parse.)"""
    cfg = parse_config({**BASE, "split_csv": "episodes.csv"})
    assert cfg.split_csv == "episodes.csv"
    with pytest.raises(ConfigError, match="msg_dir 'custom_msgs' is not a directory"):
        parse_config({**BASE, "msg_dir": "custom_msgs"})


def test_unknown_top_level_key_raises_a_clear_error():
    """A top-level config key outside the known set (e.g. 'sync_method' instead of the
    nested 'sync: {method: ...}') used to pass straight through: every lookup here is
    ``data.get(...)`` with a default, so the intended override silently never applied
    and the default was used instead, with no indication of the typo."""
    with pytest.raises(ConfigError, match="unknown key.*sync_method"):
        parse_config({**BASE, "sync_method": "linear"})


def test_unknown_sync_key_raises_a_clear_error():
    """Same silent-typo gap one level down: 'sync: {methd: linear}' (missing an 'o')
    used to leave 'method' at its 'hold' default with no error, since 'sync.get("method",
    "hold")' never notices the key it was actually given doesn't exist."""
    with pytest.raises(ConfigError, match="unknown key.*methd"):
        parse_config({**BASE, "sync": {"methd": "linear"}})


def test_unknown_feature_key_raises_a_clear_error():
    """Same gap inside a feature spec: 'syc: linear' (missing an 'n') used to leave the
    feature on the global default sync method with no error."""
    with pytest.raises(ConfigError, match="unknown key.*syc"):
        parse_config({"fps": 30, "features": {"a": {"topic": "/t", "syc": "linear"}}})


def test_known_keys_at_every_level_are_unaffected():
    """A config using every documented key at each level (top-level, sync, feature)
    must still parse without error."""
    cfg = parse_config(
        {
            "fps": 30,
            "task": "pick",
            "robot_type": "so101",
            "time_source": "bag",
            "sync": {"method": "linear", "max_staleness_s": 0.1, "trim_to_overlap": False},
            "features": {
                "a": {
                    "topic": "/t",
                    "type": "numeric",
                    "fields": ["position"],
                    "names_from": "name",
                    "sync": "hold",
                    "max_staleness_s": 0.2,
                }
            },
        }
    )
    assert cfg.sync == "linear"
