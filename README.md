# bag2lerobot: ROS bags to LeRobot datasets

Teams with existing robot logs (ROS 1 `.bag`, ROS 2 sqlite3 or MCAP) want to train
imitation-learning policies with [LeRobot](https://github.com/huggingface/lerobot), and
converting by hand is error-prone. Topics arrive at different rates and with jitter,
joints are published in varying order, and the LeRobot loader rejects frames that
aren't evenly spaced. `bag2lerobot` turns bags into a valid LeRobot v3.0 dataset using
one small YAML file.

- Reads ROS 1 and ROS 2 (sqlite3 and MCAP) bags without a ROS install (via
  [`rosbags`](https://gitlab.com/ternaris/rosbags))
- Resamples every topic onto one fixed-rate grid (`hold` or `linear`) and reports stale
  frames and gaps per stream instead of hiding them; a feature can override the sync
  method and staleness threshold (e.g. `hold` for a discrete gripper command while joint
  positions use `linear`)
- Uses header stamps by default, trims each episode to the window where all topics have
  data, and keeps joint order stable when a driver reorders `JointState`
- Flattens nested messages (`pose.position`, `pose.orientation`) into named columns
- Maps `sensor_msgs/Image` and `CompressedImage` topics to `observation.images.*` video
  features: frames are held on the same frame grid as everything else and encoded to MP4
  (H.264 via [PyAV](https://github.com/PyAV-Org/PyAV)); needs the `video` extra. Only the
  frames the output grid actually samples are decoded, so a camera recorded faster than
  the configured `fps` doesn't waste memory decoding frames that get thrown away. A
  camera resolution with an odd width or height (H.264's yuv420p needs both even) is
  rejected with a clear error before encoding starts, rather than crashing inside ffmpeg.
  A truncated or corrupt frame (a dropped recording chunk, a driver bug) also raises a
  clear error naming the problem, instead of a raw `PIL.UnidentifiedImageError` or numpy
  reshape crash. A single episode long enough (roughly 40+ minutes, depending on `fps`)
  that LeRobot's fixed float32 `timestamp` column would drift past its default video
  frame-lookup tolerance is rejected before any video is encoded, instead of writing a
  dataset whose video silently fails to load later with a `FrameTimestampError`; split
  it with `split_idle_gap_s`/`split_on`/`split_csv` instead.
- Splits one bag with many demos into multiple episodes: on a topic (`split_on`),
  automatically wherever every stream goes idle (`split_idle_gap_s`), or from a CSV of
  time ranges labeled by an external tool (`split_csv`, optionally with a per-episode
  task), with `convert --dry-run` to preview the boundaries before writing anything
- `--append` adds episodes to an existing dataset instead of starting over, checking
  that fps and features still match
- `--max-data-file-mb` caps the size of each data parquet file (default 100MB, matching
  `info.json`'s `data_files_size_in_mb`); a large conversion is split across several data
  files instead of growing one file without bound
- `bag2lerobot init` writes a starter config from a bag's topics, so the first
  conversion doesn't start from a blank YAML file. Besides `JointState` and image
  topics, it also picks up simple numeric `std_msgs` topics outside any `JointState`
  (e.g. a gripper command on `std_msgs/Float64`) as `action.<name>`/
  `observation.state.<name>` candidates, using the same name hints as joints
- `--push-to-hub user/name` uploads the dataset to the Hugging Face Hub and writes a
  dataset card (source bags, sync quality, features); needs the `hub` extra. After
  `--append`, re-pushing uploads only the new/changed files instead of the whole dataset
- `msg_dir` registers custom message types from `.msg` files for bags that use types
  `rosbags` doesn't ship and that aren't embedded in the bag itself
- Output is checked in CI by loading it with the real `lerobot` `LeRobotDataset`

## Install

```bash
pip install git+https://github.com/alej96/rosbag-to-lerobot
```

Add `[video]` (e.g. `pip install "bag2lerobot[video] @ git+..."`) to convert image topics to
video features; without it, configs with an image feature raise a clear error telling you
to install it.

## Usage

```bash
bag2lerobot inspect my_run.mcap_dir/          # topics, types, counts, rates
bag2lerobot init my_run.mcap_dir/ -o cfg.yaml # starter config from the bag's topics
bag2lerobot convert run1/ run2/ run3.bag -c examples/so101_teleop.yaml -o ./my_dataset
bag2lerobot convert run*/ -c cfg.yaml -o ./ds --strict   # fail on stale frames
```

Each bag becomes one episode. See [examples/so101_teleop.yaml](examples/so101_teleop.yaml)
for the config format, including an `observation.images.*` feature (`type: image`) that
maps a camera topic to video.

### Generating a starter config

`bag2lerobot init` looks at one bag's topics and writes a config to get a first
conversion running: `JointState` topics become `observation.state`/`action` candidates
(picked by name, e.g. "leader"/"follower" or "cmd"/"state"; topic order breaks ties),
`Image`/`CompressedImage` topics become `observation.images.*` video features, and a
simple numeric `std_msgs` topic outside any `JointState` (`Bool`, `Float32`/`Float64`,
`Int*`/`UInt*`, or a `*MultiArray` of one of those) becomes an
`action.<name>`/`observation.state.<name>` candidate — e.g. a gripper command on
`/gripper/cmd` (`std_msgs/Float64`) becomes `action.gripper`, picked by the same
leader/follower-style name hints as joints. Edit the result before converting: fill in
`task`, and double-check any feature commented `# check` — those are guesses `init`
couldn't confirm from topic names alone.

```bash
bag2lerobot init my_run.mcap_dir/ -o cfg.yaml --fps 30
```

### Splitting many demos out of one bag

If a bag holds several demonstrations recorded back to back, set `split_on` in the config
to a topic that marks each demo's start, e.g. a `std_msgs/Bool` or `std_msgs/Empty`
published once per demo. A `Bool` topic only starts a new episode on a rising edge (a
`true` that follows a `false`, or the very first message): a "recording active" state
topic that stays `true` for an entire demo's duration produces one boundary per demo,
not one per republished message, and a momentary `false` between demos is what lets the
next demo's `true` count as its own boundary. `Empty` carries no state to find an edge
in, so every message on that topic starts a new episode:

```yaml
split_on: /episode_start
```

Every bag is then split into one episode per boundary, from that message's timestamp up
to the next one (or the end of the bag for the last one); data before the first boundary
is dropped. Preview the boundaries before converting anything:

```bash
bag2lerobot convert run1.bag -c cfg.yaml --dry-run
```

If demos aren't marked by a topic but are separated by idle time (the operator pauses
between demos and every topic stops publishing), set `split_idle_gap_s` instead: a new
episode starts wherever all topics combined go quiet for at least that many seconds. No
data is dropped (unlike `split_on`, the first sample starts the first episode).

```yaml
split_idle_gap_s: 2.0
```

If demos are already labeled with time ranges by an external tool (e.g. a video
annotation UI), set `split_csv` to a CSV file of `start,end` columns in seconds since the
first configured sample, plus an optional `task` column to override the config's `task`
per episode:

```yaml
split_csv: episodes.csv
```

```csv
start,end,task
0.0,4.2,pick the red cube
4.2,9.8,pick the blue cube
```

Each row becomes one episode, independent of the others (a gap between two rows is
simply excluded, unlike `split_on` where every sample belongs to some episode); rows
don't need to be contiguous or sorted.

`split_on`, `split_idle_gap_s` and `split_csv` are mutually exclusive; `--dry-run`
previews whichever one is set.

### Adding more episodes later

If more demos show up after the first conversion, add them with `--append` instead of
converting everything again:

```bash
bag2lerobot convert new_run.bag -c cfg.yaml -o ./my_dataset --append
```

The config must still describe the same fps and features (same keys, shapes and column
names -- whether from `names_from` or an explicit `names:` list) as the dataset already
at `-o`; `--append` checks this and fails with a clear error otherwise. Episode and
frame indices continue from the existing dataset, new data/video files are added
alongside the old ones, and `meta/stats.json` is recomputed over the combined dataset.
`--append` and `--overwrite` can't be used together. Combined with `--push-to-hub`,
only the new/changed files (the new data, episodes and video file(s), plus the always-
rewritten `meta/info.json`, `meta/stats.json`, `meta/tasks.parquet`, `meta/source_log.json`
and dataset card) are uploaded, instead of re-uploading every earlier episode's files
again. The dataset card's "Source bags" table always covers the dataset's full history
(every bag converted so far, from `meta/source_log.json`), not just the bags the latest
`--append` call added.

### Large conversions

By default the data parquet for one `convert` call is split into files of at most
100MB (an episode is never split across files, so one unusually long episode can still
produce a file over the limit). Tune it with `--max-data-file-mb` if you need smaller
files, e.g. to stay under a Hub upload limit:

```bash
bag2lerobot convert run*/ -c cfg.yaml -o ./ds --max-data-file-mb 20
```

Bags are read, synchronized and written one at a time: converting many bags doesn't
hold every bag's episode (decoded video frames included) in memory before writing, only
the one currently being processed. A single bag that is itself huge (hours of data, or
video, in one file) still loads that one bag's samples and decoded frames in full before
writing it, which is not yet streamed and is tracked as a follow-up.

### Custom message types

Most bags carry their own message definitions, so `bag2lerobot` reads them without a ROS
install even for custom (non-standard) message types. Some ROS 2 storage plugins and
older distros only record a topic's type *name*, though, not its field layout; reading
one of those for a type `rosbags` doesn't already know raises an error naming the type
and pointing at `msg_dir`. Point `msg_dir` at a directory laid out the way a ROS package
is, one `.msg` file per type:

```
custom_msgs/
  gripper_msgs/
    msg/
      GripperCmd.msg
```

```yaml
msg_dir: custom_msgs
```

A relative `msg_dir` (as above) and a relative `split_csv` are resolved against the
config file's own directory, not whatever directory you happen to run `bag2lerobot`
from, so a config can keep its `msg_dir`/CSV alongside it and `convert` from anywhere
(e.g. a repo root or a CI job) without the paths breaking. Use an absolute path if you
need to point elsewhere.

`inspect` and `init` take the same thing as `--msg-dir`, since they run before a config
exists:

```bash
bag2lerobot inspect my_run.mcap_dir/ --msg-dir custom_msgs/
bag2lerobot init my_run.mcap_dir/ --msg-dir custom_msgs/ -o cfg.yaml   # carries msg_dir into cfg.yaml
```

`convert` also accepts `--msg-dir` as a one-off override of the config's `msg_dir`.

## Development

```bash
uv venv && uv pip install -e ".[dev]"
ruff check . && ruff format --check . && python -m pytest -q
pip install "lerobot[dataset]" && python -m pytest -m lerobot   # loader compatibility
python -m pytest -m network   # converts a real public bag; see docs/validated-bags.md
```

## License

MIT
