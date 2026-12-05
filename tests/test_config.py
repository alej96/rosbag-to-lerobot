import pytest

from bag2lerobot.config import ConfigError, parse_config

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


def test_unknown_top_level_key_raises_a_clear_error():
    """A typo'd top-level key (e.g. 'trim_to_overlap' meant to go under 'sync:', or
    'split_idle_gaps' instead of 'split_idle_gap_s') used to be silently ignored --
    the intended setting never applied, with no error at all, instead of the clear
    'unknown key' every malformed *value* in this file already gets."""
    with pytest.raises(ConfigError, match="config: unknown key\\(s\\) trim_to_overlap"):
        parse_config({**BASE, "trim_to_overlap": False})


def test_unknown_sync_key_raises_a_clear_error():
    """'sync: {methd: linear}' (a typo of 'method') used to pass through unnoticed:
    ``sync.get("method", "hold")`` just fell back to the default with no indication
    the override was misspelled and never applied."""
    with pytest.raises(ConfigError, match="'sync': unknown key\\(s\\) methd"):
        parse_config({**BASE, "sync": {"methd": "linear"}})


def test_unknown_feature_key_raises_a_clear_error():
    """A typo'd per-feature key (e.g. 'sync_method' instead of 'sync', or
    'max_stale_s' instead of 'max_staleness_s') used to be silently ignored, so the
    intended per-feature override never took effect -- same silent-no-op class of
    bug as the unknown top-level/sync keys above."""
    with pytest.raises(ConfigError, match="feature 'a': unknown key\\(s\\) max_stale_s"):
        parse_config({"fps": 30, "features": {"a": {"topic": "/t", "max_stale_s": 0.1}}})
