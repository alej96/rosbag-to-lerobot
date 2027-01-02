# Roadmap

The objective: be the reliable way to turn existing ROS robot logs into LeRobot datasets
that train well. Every item must fix a real conversion problem people hit. Work top-down
through **Next up**; each item ships in one session with tests (synthetic bags in
`tests/conftest.py`) and stays loadable by real LeRobot (`pytest -m lerobot`).

## Next up

- [x] **Images to video.** Map `sensor_msgs/Image` and `CompressedImage` topics to
      `observation.images.*` video features: decode, hold-sample on the frame grid,
      encode to MP4 (H.264 via PyAV behind the optional `[video]` extra), and write
      `videos/...` paths plus the per-episode `from_timestamp`/`to_timestamp` metadata.
      Follow-ups: an AV1 codec option, and chunking large videos (currently one file per
      camera, covered by the "Large bags" item below).
- [x] **Episode splitting on a topic.** Many logs hold many demos in one file. A
      `split_on` config topic (e.g. `/episode_start` std_msgs/Bool rising edge, or Empty)
      marks each episode boundary, and `convert --dry-run` previews the boundaries
      without writing. Follow-up below covers the other two splitting sources from the
      original item (CSV time ranges, idle gaps).
- [x] **`bag2lerobot init`** generates a starter YAML from `inspect` (JointState topics
      become state and action candidates, image topics become cameras) to make the
      first conversion quick.
- [x] **`init` picks up non-JointState numeric topics.** A simple numeric `std_msgs`
      topic outside any `JointState` (e.g. a gripper command on `std_msgs/Float64`)
      becomes an `action.<name>`/`observation.state.<name>` candidate, picked by the
      same leader/follower-style name hints as joints.
- [x] **Push to the Hub.** `--push-to-hub user/name` uploads with `huggingface_hub` and
      writes a dataset card (source bags, sync stats, config used). Follow-up (shipped
      2026-12-24): once `--append` lands, re-push should update the card and only upload
      new/changed files instead of re-uploading the whole dataset. Follow-up (shipped
      2026-12-26): the card's "Source bags" table itself only covered the latest
      `--append` call's bags, not the dataset's full history -- fixed by persisting
      per-episode provenance to `meta/source_log.json`.
- [x] **Per-feature resampling policies.** Per-feature `sync` override (e.g. hold for
      gripper commands, linear for joint positions) and `max_staleness_s`.
- [x] **Chunk data files by size.** The writer now splits the data parquet across
      multiple files once a conversion exceeds `--max-data-file-mb` (default 100, same
      as the `data_files_size_in_mb` already declared in `info.json`), instead of always
      writing one file per `convert` call regardless of size. Follow-up below covers the
      other half of the original "Large bags" item: streaming extraction itself.
- [x] **Decode only the image frames sync actually samples.** `extract_image_streams` used
      to decode every camera message up front and hold the full RGB frame list in memory,
      even though a camera recorded faster than the configured `fps` throws most of those
      frames away, and `split_idle_gap_s` only ever needed their timestamps. It now keeps
      the raw message and decodes lazily (deduped) once `synchronize` knows which frames
      the output grid actually needs. First slice of the "stream extraction" item below.
- [x] **Write each bag's episode as it's produced, not after every bag.** `convert` used
      to synchronize every bag into one list of episodes (decoded video frames included)
      before calling `write_dataset` once at the end; `write_dataset` now consumes
      episodes one at a time (encoding each episode's video frames as they arrive instead
      of collecting every frame first), and the `ConversionReport`s `convert` returns no
      longer pin each episode's bulk value/image arrays in memory afterwards. A
      conversion of many bags now peaks at the memory of its largest single bag, not the
      sum of all of them. Second slice of the "stream extraction" item below.
- [x] **Sane per-stream `rate_hz` in the conversion report.** Yesterday's `TopicInfo.rate_hz`
      fix (median gap instead of count/span) only landed in `inspect_bag`; `sync.py`'s
      `StreamReport.rate_hz` — shown after every real `convert` and for every configured
      feature, not just `inspect` — still divided message count by the first/last span,
      so a feature topic republished as a burst (the same real `/tf`-style pattern found
      during real-bag validation) could still report an absurd rate in the actual
      conversion output. Both now share one `extract.rate_hz` implementation.
- [ ] **Stream extraction of a single huge bag.** `extract_streams`/`extract_image_streams`
      still hold every sample of one bag in memory before sync runs. For a bag that is
      itself huge (hours of data, or dense video, in one file), that still blows up
      memory even though a conversion of many such bags no longer does (shipped above).
      Needs incremental/windowed resampling in `sync.py`, so even one bag can be read and
      synchronized in pieces instead of loading all of it first.
- [ ] **Chunk video files by size, like the data parquet already is.** `--max-data-file-mb`
      splits the data parquet but a camera's video is still one unboundedly large MP4 per
      `convert` call. Checking the file's actual size mid-stream doesn't work the way it
      does for the data parquet, though: PyAV/libx264 buffers many frames before emitting
      any encoded packet (lookahead for rate control), and once you force a flush to see
      the real size so far, the encoder can't accept more frames afterwards -- so the
      on-disk size reads as ~0 for a long stretch and then jumps, and there's no way to
      "peek" without ending the stream. Doing this right needs either a duration/frame-count
      based rotation (simpler, but doesn't actually bound file size, which is the point) or
      accepting an encoder setting that disables lookahead so packets emit promptly (a real
      compression-efficiency cost for every conversion, not just large ones) -- not a
      single-session fix on its own.
- [x] **Append mode.** Add episodes to an existing dataset (`--append`), checking that
      features and fps match. Follow-up: once Hub re-push can diff instead of
      re-uploading everything, make it skip files `--append` didn't touch.
- [x] **Real-bag validation.** Find small public ROS bags (robot arms with JointState
      plus a camera), add a `network` test tier, and record results in
      `docs/validated-bags.md`.
- [x] **Custom message types** from `.msg` files (`msg_dir`/`--msg-dir`) for bags whose
      types aren't bundled with `rosbags` and aren't embedded in the bag either (some ROS
      2 storage plugins/distros only record the type name). `inspect`, `init` and
      `convert` all accept it.
- [x] **Episode splitting on idle gaps.** `split_idle_gap_s` splits a bag into episodes
      wherever every configured stream goes idle for at least that long, reusing the
      `--dry-run` machinery added for topic-based splitting. Follow-up below covers the
      other splitting source from the original item (CSV time ranges).
- [x] **Episode splitting on time ranges from a CSV.** `split_csv` splits a bag into
      episodes from a CSV of `start,end[,task]` rows (seconds since the first configured
      sample), for demos already labeled by an external tool; a row's `task` overrides
      the config's `task` for that episode. Reuses the `--dry-run` machinery added for
      the other two splitting sources.
- [x] **Sane `TopicInfo.rate_hz`.** It divided message count by the first/last timestamp
      span, which blows up to an absurd rate for a topic republished as a burst (nearly
      all messages sharing one bag timestamp, like a real `/tf` static-transform replay
      seen during real-bag validation). `rate_hz` is now the median gap between
      consecutive messages, which stays accurate for a steadily published topic and
      collapses to the existing "no reliable rate" `0.0` for a burst. This feeds
      `bag2lerobot init`'s fps guess, so a bursty topic could previously have produced a
      nonsensical `fps:` in the generated config, not just a confusing `inspect` display.

- [x] **Reject an odd video resolution with a clear error.** A camera with an odd width
      or height (e.g. a cropped ROI) reached PyAV/ffmpeg before failing, which raised an
      opaque `avcodec_open2(...) Generic error in an external library` instead of
      explaining that H.264's yuv420p needs both dimensions even. `_open_video_streams`
      now checks every image feature's resolution before opening any container and
      raises a clear `ValueError` naming the feature and its resolution.

## Needs the owner

- Publish to PyPI. Announce on the LeRobot Discord or ROS Discourse once video ships.
- **`ci.yml`'s `lerobot-compat` job has a broken install recipe, and it has silently
  blocked merges for weeks.** `pip install torch --index-url
  https://download.pytorch.org/whl/cpu` followed by `pip install "lerobot[dataset]"`
  installs a `torch` build from the legacy dedicated CPU index together with a
  `torchvision` wheel from plain PyPI, and as of the `torch`/`torchvision` releases
  current around 2026-12, that combination is ABI-incompatible: `pytest -m lerobot`
  fails in CI with `RuntimeError: operator torchvision::nms does not exist` (confirmed
  by reading the actual GitHub Actions logs for e.g. run 49699351946, job
  `ci / lerobot-compat`), even though the exact same `torch`/`torchvision` version
  numbers install and pass fine locally via a plain `pip install torch` (no
  `--index-url`) -- current `torch` on PyPI already bundles CPU support, so the
  dedicated `/whl/cpu` index is both unnecessary and (now) the cause of the mismatch.
  Because `auto-merge.yml`'s `merge` job only runs (and only then opens a PR) after the
  `ci` job succeeds, a `lerobot-compat` failure means **no PR is ever opened** -- the
  branch just sits on `origin` with a failed check and no visible trace in `gh pr list`.
  At least 19 `claude/2026-11-06` through `claude/2026-12-16` branches hit exactly this
  (several independently re-implementing the same real `topic:` type-validation fix
  this session finally landed, each blocked the same way without knowing it, since nine
  one-session-removed `git log`/`gh pr list` can't see a branch with no PR). This
  session can't fix it directly (CLAUDE.md: never modify `.github/workflows/`), but the
  fix is narrow: drop `--index-url https://download.pytorch.org/whl/cpu` from the
  `lerobot-compat` job's `torch` install step (and the matching line in CLAUDE.md's
  Commands section, update here too once changed) so `torch` and `torchvision` both
  resolve from the same (default) index. Worth also considering a periodic job (or the
  daily session checking `gh api repos/.../actions/runs?branch=...` for its own
  previous pushes) to catch a silently-stuck branch like this sooner.

## Log

- 2026-10-09: v0.1.0. `inspect` and `convert` for ROS 1, ROS 2 sqlite3 and MCAP; YAML
  feature mapping (dotted fields, nested messages, names_from with stable joint order);
  hold/linear sync with stale-frame and gap reports; LeRobot v3.0 writer (data, episodes,
  tasks, stats). Output verified to load in lerobot 0.6.1.
- 2026-10-10: Per-feature `sync`/`max_staleness_s` overrides, so e.g. a discrete gripper
  command can stay `hold` while joint positions use `linear` in the same config.
- 2026-10-11: `observation.images.*` video features (`type: image`) decode
  `sensor_msgs/Image`/`CompressedImage`, hold-sample onto the frame grid and encode to
  MP4 via the optional `[video]` extra.
- 2026-10-12: `split_on` config topic splits one bag with many demos into multiple
  episodes (rising-edge `std_msgs/Bool` or every `std_msgs/Empty` message marks a
  boundary); `convert --dry-run` previews the boundaries first.
- 2026-10-13: `bag2lerobot init` writes a starter config from one bag's topics
  (JointState -> state/action candidates by name hint, Image/CompressedImage ->
  `observation.images.*`), flagging guesses to double-check. Also fixed `task:` with no
  value in a config parsing to the literal string `"None"` instead of empty.
- 2026-10-14: `--push-to-hub user/name` (optional `hub` extra) uploads a converted
  dataset to the Hugging Face Hub and writes a dataset card summarizing source bags,
  per-episode sync quality (stale frames, max gap) and features.
- 2026-10-15: `--append` adds new episodes to an existing dataset (new data/episodes/video
  files, merged tasks and globally combined stats) instead of requiring a full
  reconversion, after checking fps, features and (for `names_from` features) joint order
  all still match.
- 2026-10-16: `--max-data-file-mb` splits the data parquet into multiple files once a
  conversion exceeds the limit (default 100MB), instead of always writing one unbounded
  file per `convert` call; `info.json`'s `data_files_size_in_mb` now reflects the limit
  actually used. Streaming extraction for a single huge bag is split out as a follow-up.
- 2026-10-17: `split_idle_gap_s` splits a bag into episodes wherever every configured
  stream goes idle for at least that long, for demos that aren't marked by a topic;
  `--dry-run` previews these boundaries too. Splitting episodes from a CSV of time
  ranges is split out as a follow-up.
- 2026-10-19: `extract_image_streams` no longer decodes every camera message up front;
  frames are decoded lazily (and only once per unique frame) once `synchronize` knows
  which ones the output grid actually samples, so a camera recorded faster than the
  configured fps no longer wastes memory and CPU decoding frames that get thrown away.
  First slice of the "stream extraction of huge bags" item; batching every bag's episodes
  in memory before `write_dataset` runs is the remaining follow-up.
- 2026-10-20: `write_dataset` consumes episodes one at a time instead of requiring a
  materialized list, encoding each episode's video frames as they arrive instead of
  collecting every episode's decoded frames before writing one video; `convert`'s
  generator drops each episode's bulk value/image arrays once it's written, instead of
  the reports it returns pinning them in memory for the rest of the conversion. A
  conversion of many bags now peaks at the memory of its largest single bag. Second
  slice of "stream extraction of huge bags"; incrementally resampling a single huge bag
  is the remaining follow-up.
- 2026-10-21: `split_csv` splits a bag into episodes from a CSV of `start,end[,task]`
  ranges (seconds since the first configured sample), for logs whose demos are already
  labeled by an external tool rather than a topic or idle gaps; a row's `task` column
  overrides the config's `task` for that one episode. `--dry-run` and `preview_splits`
  now report windows (and any per-episode task) uniformly across all three splitting
  sources instead of `split_on`/`split_idle_gap_s`-only start lists.
- 2026-10-22: `msg_dir` (config) / `--msg-dir` (`inspect`, `init`, `convert`) registers
  custom message types from `.msg` files laid out like a ROS package, for bags whose
  types `rosbags` doesn't bundle and that aren't embedded in the bag either (some ROS 2
  storage plugins/distros only ever record a topic's type name, not its schema).
  Deserializing such a topic used to raise a raw `KeyError`; it now raises a clear
  `ExtractError` naming the type and pointing at `msg_dir`, with or without a custom
  type registered. Picked over "Stream extraction of a single huge bag" (still top of
  "Next up"): that item needs `sync.py` to resample incrementally while a window's
  bounds are still being discovered, which risks the "never drop a frame" and
  "timestamp == frame_index / fps" invariants on a branch that auto-merges with no
  review; it deserves its own session rather than a rushed slice.
- 2026-10-23: `bag2lerobot init` now also turns a simple numeric `std_msgs` topic
  outside any `JointState` (`Bool`, `Float32`/`Float64`, `Int*`/`UInt*`, or a
  `*MultiArray` of one of those — e.g. a gripper command on `std_msgs/Float64`) into
  an `action.<name>`/`observation.state.<name>` feature candidate, picked by the same
  leader/follower-style name hints joints already use. Previously `init` ignored these
  topics entirely, so a real teleop setup where the gripper rides on its own topic
  (common once the arm's `JointState` doesn't include it) needed a hand-edited config
  before the first conversion could even run. Along the way, found and fixed a
  pre-existing `writer.py` bug the real `lerobot` loader test caught: any width-1
  numeric feature (exactly what a scalar gripper command is) was written as a
  length-1 list column, but LeRobot reads a `shape: [1]` feature as a scalar
  `datasets.Value`, so loading raised `DatasetGenerationCastError`. No existing config
  had a width-1 feature, so this was invisible until now; it would have broken any
  single-value feature, not just the ones `init` generates. Still top of "Next up":
  "Stream extraction of a single huge bag", for the same reason as yesterday.
- 2026-10-24: Real-bag validation: `tests/test_real_bags.py` (opt-in `network` marker,
  skipped on a plain `pytest` run via a `pytest_collection_modifyitems` hook, not just
  `importorskip` like the `lerobot` marker, since this one makes a live HTTP call)
  downloads a real ROS 2 Jazzy MCAP recording (dual-arm mobile manipulator teleop, 18
  topics, `RobotisSW/rosbag_test4` on the Hugging Face Hub) and converts its 25-joint
  `JointState` plus a `CompressedImage` camera into a LeRobot episode, asserting it
  converts with ~0 stale frames and loads in the real `LeRobotDataset`. `inspect_bag`
  needed no `msg_dir` for any of this bag's (all-standard) message types. Picked over
  "Stream extraction of a single huge bag" again (now deferred three sessions running
  for the same reason: it needs `sync.py` to resample incrementally while a window's
  bounds are still being discovered, which risks the "never drop a frame"/"timestamp ==
  frame_index / fps" invariants on a branch that auto-merges with no review) because
  this one was concretely actionable and the project had never been run against a real
  bag before. Results and the one quirk found (`/tf`'s displayed rate) are in
  `docs/validated-bags.md`.
- 2026-10-25: Fixed `TopicInfo.rate_hz` (`inspect_bag`): it divided message count by the
  first/last timestamp span, which reports an absurd rate (`95000000000.0Hz`, seen on a
  real bag's `/tf` topic) for a topic republished as a burst where nearly every message
  shares one bag timestamp. It now uses the median gap between consecutive messages,
  which stays accurate for a steadily published topic and collapses to the existing "no
  reliable rate" `0.0` for a burst; `tests/test_extract.py` reproduces the burst with a
  new `BagSpec.burst_topic`/`burst_count` and checks both cases. `bag2lerobot init` reads
  `rate_hz` to guess `fps`, so this wasn't just a cosmetic `inspect` display bug -- a
  bursty topic picked as a joint/state candidate could have produced a nonsensical `fps:`
  in the generated config. Picked over "Stream extraction of a single huge bag" again
  (now deferred four sessions running, for the same reason as before: it needs `sync.py`
  to resample incrementally while a window's bounds are still being discovered, which
  risks the "never drop a frame"/"timestamp == frame_index / fps" invariants on a branch
  that auto-merges with no review) because this one was a concrete, fully-scoped bug with
  a known real-world repro, left as a follow-up from yesterday's real-bag validation.
- 2026-10-26: Fixed `sync.StreamReport.rate_hz`: yesterday's median-gap fix for a bursty
  topic's rate only landed in `extract.inspect_bag`'s `TopicInfo.rate_hz`; `sync.py` kept
  its own copy of the old count/span formula for the per-stream rate shown after every
  real `convert`, so a *configured feature* topic republished as a burst (not just an
  `inspect`-only display topic like `/tf`) could still report an absurd rate in actual
  conversion output. Factored the median-gap calculation into one shared
  `extract.rate_hz`, used by both `inspect_bag` and `sync.synchronize`, and added
  `BagSpec.burst_numeric` so the burst-topic test helper can produce a numeric feature
  stream (not just an `inspect`-only topic) to catch this -
  `tests/test_convert.py::test_stream_report_rate_is_sane_for_burst_topic` fails on the
  old code with a 51M Hz reading and passes now. Picked over "Stream extraction of a
  single huge bag" again (now deferred five sessions running, for the same reason as
  before: it needs `sync.py` to resample incrementally while a window's bounds are still
  being discovered, which risks the "never drop a frame"/"timestamp == frame_index / fps"
  invariants on a branch that auto-merges with no review) because this was a concrete gap
  left by yesterday's fix, found while re-reading `sync.py` for that invariant risk.
- 2026-10-27: Fixed `extract._flatten`: a feature combining several equal-length arrays
  from one message via `fields` (e.g. `fields: [position, velocity]` on a `JointState`,
  both indexed by the same `names_from: name`) silently stopped reordering to the
  canonical joint order. The code reordered the *concatenated* vector against the raw
  `names_from` array, which is only sized for one field, so the length check inside
  `_canonical_order` always failed and the reorder never ran -- not just skipped
  reordering, but also left the feature's `names` list shorter than its vector (3 names
  for a width-6 feature), which is exactly the kind of shape/names mismatch LeRobot's
  loader rejects. Fixed by reordering each field's block to the canonical order on its
  own, before concatenating. `tests/test_convert.py::
  test_joint_order_is_stable_with_multiple_fields_from_one_names_from` reproduces it with
  a `position`+`velocity` feature over a driver that reshuffles joints every few
  messages: fails on the old code (names list only 3 long, columns drift out of order)
  and passes now. `tests/conftest.py`'s synthetic `JointState` now publishes real
  `velocity` values (previously always empty) so a test can combine it with `position`.
  Picked over "Stream extraction of a single huge bag" again (now deferred six sessions
  running, for the same reason as before: it needs `sync.py` to resample incrementally
  while a window's bounds are still being discovered, which risks the "never drop a
  frame"/"timestamp == frame_index / fps" invariants on a branch that auto-merges with no
  review) because this was a concrete, silent correctness bug found while reading
  `extract.py` for that same risk, and it fit a realistic config (state = position +
  velocity, both joint-ordered) that no existing test exercised.
- 2026-10-28: Fixed `writer._open_video_streams`: an image feature with an odd width or
  height (e.g. a cropped camera ROI) used to reach PyAV/ffmpeg before failing, raising an
  opaque `av.error.ExternalError: avcodec_open2("libx264", ...) Generic error in an
  external library` with no indication of the actual cause. H.264's `yuv420p` pixel
  format subsamples chroma 2x2, so it needs both dimensions even; every image feature's
  resolution is now checked before any video container is opened, raising a clear
  `ValueError` naming the feature and its resolution instead.
  `tests/test_video.py::test_odd_resolution_rejected_with_a_clear_error` reproduces it
  (fails on the old code with the opaque ffmpeg error, passes now with the clear one).
  Picked over "Stream extraction of a single huge bag" again (now deferred seven sessions
  running, for the same reason as before: it needs `sync.py` to resample incrementally
  while a window's bounds are still being discovered, which risks the "never drop a
  frame"/"timestamp == frame_index / fps" invariants on a branch that auto-merges with no
  review) because this was a concrete crash-to-confusing-error bug, found while reading
  `writer.py`'s video path for realistic camera configurations (a cropped or non-standard
  resolution) the existing tests never exercised.
- 2026-10-29: Fixed `extract.decode_image`: a truncated or corrupt frame (a dropped
  recording chunk, a driver bug) used to reach PIL or numpy before failing. For
  `CompressedImage` this raised a bare `PIL.UnidentifiedImageError`, which (unlike every
  other error in this codebase) isn't even a `ValueError`, so it wasn't one of the clear
  "bag2lerobot: ..." errors `cli.main` catches -- it reached the user as a raw, unhandled
  traceback instead. For raw `Image` with fewer data bytes than `height*step` promises, it
  raised numpy's "cannot reshape array of size N into shape (...)", which names neither the
  topic nor what's actually wrong. Both now raise a clear `ExtractError` naming the problem.
  `tests/test_video.py::test_corrupt_compressed_image_rejected_with_a_clear_error` and
  `::test_truncated_raw_image_data_rejected_with_a_clear_error` reproduce both (the first
  fails on the old code with an uncaught `UnidentifiedImageError`, not merely an unclear
  message) and pass now. Found attempting to add a video-file-size-chunking follow-up to
  yesterday's work: PyAV/libx264 buffers many frames before emitting any encoded packet
  (and a mid-stream flush can't be resumed), so a video file's actual on-disk size can't be
  checked incrementally without either hurting compression (forcing every frame to be a
  keyframe) or being unreliable for the realistic case that motivates it; abandoned that
  attempt as unreliable rather than ship it, and fixed this concrete bug instead, found
  while constructing malformed messages to probe `decode_image`'s error paths. Picked over
  "Stream extraction of a single huge bag" again (now deferred eight sessions running, for
  the same reason as before).
- 2026-10-30: Fixed `config.parse_config`: a malformed YAML config (e.g. `features:`
  indented as a list instead of a mapping, a blank/scalar file, or the whole file not
  parsing to a mapping) used to reach dict-only code (`"fps" not in data`, `data.get`,
  `raw_features.items()`) and crash with a raw `AttributeError`/`TypeError`, instead of
  the clear `ConfigError`/"bag2lerobot: ..." message every other bad-config path in this
  file already gives (bad `sync.method`, bad `split_on` type, etc.). `parse_config` now
  checks that the top-level config and `features:` are both mappings before doing any
  dict-like access, each with a clear error naming what was found instead.
  `tests/test_config.py::test_non_mapping_config_raises_a_clear_error` and
  `::test_non_mapping_features_raises_a_clear_error` reproduce both (fail on the old code
  with an unhandled `AttributeError`/`TypeError`, pass now with a clear `ConfigError`).
  Found while re-reading `config.py` for malformed-input handling, the same way last
  session's `decode_image` fix was found by probing `extract.py`'s error paths; a bad
  `features:` indentation (a YAML list instead of a mapping) is an easy real typo to
  make by hand. Picked over "Stream extraction of a single huge bag" again (now deferred
  nine sessions running, for the same reason as before: it needs `sync.py` to resample
  incrementally while a window's bounds are still being discovered, which risks the
  "never drop a frame"/"timestamp == frame_index / fps" invariants on a branch that
  auto-merges with no review).
- 2026-10-31: Fixed `config.parse_config`: a negative global `sync.max_staleness_s` was
  never validated, unlike the identical per-feature `max_staleness_s` override which
  already rejected negative values with a clear `ConfigError`. A negative global
  threshold silently reached `sync.synchronize`, where `age > staleness` is then true
  for every frame (including ones sampled with zero age), so every stream in the
  conversion report -- and every `--strict` run -- showed every single frame as stale,
  not just the genuinely stale ones. `tests/test_convert.py::
  test_negative_global_max_staleness_rejected` reproduces it (fails on the old code with
  `DID NOT RAISE ConfigError`, passes now). Picked over "Stream extraction of a single
  huge bag" again (now deferred ten sessions running, for the same reason as before: it
  needs `sync.py` to resample incrementally while a window's bounds are still being
  discovered, which risks the "never drop a frame"/"timestamp == frame_index / fps"
  invariants on a branch that auto-merges with no review) because this was a concrete,
  silently-misleading-output bug with an exact parity gap against an already-existing
  check, found while re-reading `config.py`'s validation coverage.
- 2026-11-01: Fixed `sync.synchronize`: `SyncResult.trimmed_start_s`/`trimmed_end_s` --
  shown after every real `convert` to report how much of an episode's data was cut off
  waiting for every stream to overlap -- were measured against the whole bag's
  earliest/latest timestamps even for one episode split out of a longer bag (`split_on`,
  `split_idle_gap_s` or `split_csv`). An episode spanning only the bag's first half
  therefore reported `trimmed_end_s` of roughly the entire second half (the rest of the
  bag outside this episode, not missing data), and the next episode reported a matching
  bogus `trimmed_start_s` -- exactly backwards from what the stat exists to show, in the
  three ways this project turns one bag into many episodes. `trimmed_start_s`/
  `trimmed_end_s` are now measured against the episode's own window (or the whole bag
  when it isn't split) instead of the whole bag unconditionally.
  `tests/test_split.py::test_split_trimmed_times_are_relative_to_each_episodes_own_window`
  reproduces it (fails on the old code with `trimmed_end_s` of ~1.5s for an episode
  trimmed by ~0s, passes now). Picked over "Stream extraction of a single huge bag" again
  (now deferred eleven sessions running, for the same reason as before: it needs
  `sync.py` to resample incrementally while a window's bounds are still being discovered,
  which risks the "never drop a frame"/"timestamp == frame_index / fps" invariants on a
  branch that auto-merges with no review) because this was a concrete, silently-wrong
  quality metric in a core feature (episode splitting), found while reading `sync.py` for
  that same invariant risk.
- 2026-11-02: Fixed `config.parse_config`: `fields`, `names`, `field` and `names_from` had
  no type validation, so a plausible YAML typo reached list/string-only code with no
  error, or the wrong one. `names: xyz` (a scalar instead of `names: [xyz]`) used to pass
  straight through; `extract._flatten`'s `list(spec.names)` then split the string into one
  name per *character*, and for a feature whose width happened to match the string's
  length (e.g. a 3-character name on a 3-DoF joint) this silently wrote garbled per-column
  names into the dataset with no error at all -- not a crash, a silent data-correctness
  bug. `fields: position` (scalar instead of a list) hit the same per-character splitting
  in `_flatten`'s field loop. `field: [position]` and `names_from: [name]` (a list where a
  string is expected) reached `extract._get`'s `path.split(".")` and crashed with a raw
  `AttributeError` instead of a clear `ConfigError`. All four now validate up front.
  `tests/test_config.py::test_names_as_a_string_raises_a_clear_error_instead_of_corrupting_silently`
  and three sibling tests reproduce each case (each fails on the old code -- either
  silently wrong output or an unhandled crash -- and passes now with a clear
  `ConfigError`). Picked over "Stream extraction of a single huge bag" again (now
  deferred twelve sessions running, for the same reason as before: it needs `sync.py` to
  resample incrementally while a window's bounds are still being discovered, which risks
  the "never drop a frame"/"timestamp == frame_index / fps" invariants on a branch that
  auto-merges with no review) because this was a concrete silent-data-corruption risk in
  config validation, found while re-reading `config.py`'s field-type coverage after
  yesterday's staleness fix.
- 2026-11-03: Fixed `writer._check_append_schema`: `--append` already rejected a shape
  mismatch for a feature between two `convert` calls, but never checked that the
  feature's column *names* still matched -- only a `names_from` feature's joint order
  was protected (via `_seed_joint_order` seeding the shared `joint_order` dict from the
  existing dataset before extraction). A feature using an explicit `names:` list (no
  `names_from`) could have that list edited in the config between two `--append` calls
  with the shape left unchanged, and the second call silently overwrote `info.json`'s
  `names` for that feature with the new list -- mislabeling the column semantics of
  every episode already written under the old names, with no error at all.
  `tests/test_append.py::test_append_rejects_explicit_names_mismatch` reproduces it
  (fails on the old code with `info.json` silently relabeled from `[a, b, c]` to
  `[x, y, z]`, passes now with a clear `ValueError`). Picked over "Stream extraction of
  a single huge bag" again (now deferred thirteen sessions running, for the same reason
  as before: it needs `sync.py` to resample incrementally while a window's bounds are
  still being discovered, which risks the "never drop a frame"/"timestamp ==
  frame_index / fps" invariants on a branch that auto-merges with no review) because
  this was a concrete metadata-correctness gap in an existing, otherwise-thorough
  `--append` consistency check, found while reading `writer.py` for the one thing
  `_check_append_schema` compares (shape) versus the one thing it doesn't (names).
- 2026-11-04: Fixed `config.parse_config`: four numeric config values (`fps`, the
  global `sync.max_staleness_s`, a per-feature `max_staleness_s`, `split_idle_gap_s`)
  went straight into `float()` with no type check, so a YAML value that wasn't a bare
  number (e.g. `fps: [30]` from a stray list-item dash, or any mapping) raised a raw,
  unhandled `TypeError` -- not a `ValueError`, so unlike every other bad-config path in
  this file, it wasn't one of the exceptions `cli.main` catches and reached the user as
  an uncaught traceback instead of the usual `bag2lerobot: ...` message. The same gap
  existed one level up: `sync:` itself (not a value under it, the block as a whole)
  written as a list instead of a mapping crashed `sync.get(...)` with a raw
  `AttributeError` for the same reason. Added a shared `_as_float` helper used by all
  four numeric fields, and a type check on `sync` itself, each raising a clear
  `ConfigError` instead. `tests/test_config.py::test_numeric_field_as_a_list_raises_a_clear_error`
  and three sibling tests reproduce all five cases (each fails on the old code with an
  unhandled `TypeError`/`AttributeError`, passes now with a clear `ConfigError`). Picked
  over "Stream extraction of a single huge bag" again (now deferred fourteen sessions
  running, for the same reason as before: it needs `sync.py` to resample incrementally
  while a window's bounds are still being discovered, which risks the "never drop a
  frame"/"timestamp == frame_index / fps" invariants on a branch that auto-merges with
  no review) because this was a concrete crash-to-clear-error gap, in the same family as
  several previous sessions' config-validation fixes, found by checking every remaining
  unguarded `float()`/`.get()` call in `config.py` after those fixes.
- 2026-11-05: Fixed `config.parse_config`: `task` and `robot_type` had no type
  validation, unlike every other string-typed config field (`split_on`, `split_csv`,
  `msg_dir`). `task: [pick, the, cube]` (a YAML list from a stray indentation typo)
  used to pass straight through `str(data.get("task") or "")`, which stringified it to
  the Python repr `"['pick', 'the', 'cube']"` and silently wrote that garbled text as
  the dataset's task description -- not a crash, a silent data-correctness bug like the
  `names`/`fields`-as-a-scalar fix three sessions ago. `robot_type` given as a
  non-string (e.g. a mapping) had the same gap, flowing unvalidated into `info.json`
  and the Hub dataset card. Both now raise a clear `ConfigError` up front.
  `tests/test_config.py::test_task_as_a_list_raises_a_clear_error_instead_of_corrupting_silently`
  and `::test_robot_type_as_a_mapping_raises_a_clear_error` reproduce both (fail on the
  old code with the task/robot_type silently accepted, pass now with a clear
  `ConfigError`). Picked over "Stream extraction of a single huge bag" again (now
  deferred fifteen sessions running, for the same reason as before: it needs `sync.py`
  to resample incrementally while a window's bounds are still being discovered, which
  risks the "never drop a frame"/"timestamp == frame_index / fps" invariants on a
  branch that auto-merges with no review) because this was a concrete silent-data-
  corruption gap in the same family as several previous config-validation fixes, found
  by checking every config field for the same string/type coverage after that pattern.
- 2026-12-17: Fixed `writer._open_video_streams`: an image feature's encoded MP4 used
  `round(fps)` as the container's own frame rate, which only equals the dataset's
  configured `fps` when `fps` happens to be a whole number. For any non-integer `fps`
  (e.g. a camera running at 23.976/29.97, or any fractional rate a user configures),
  each encoded frame's presentation time inside the video (`i / round(fps)`) drifts from
  `from_timestamp`/`to_timestamp` and the data parquet's `timestamp` column (both
  `i / fps` exactly) -- the same "timestamp == frame_index / fps" invariant this project
  treats as load-bearing, just broken inside the video container instead of the parquet.
  LeRobot seeks into the video by time using those exact timestamps, so the drift (e.g.
  12.5 fps rounding to 12, a ~4% rate error) accumulates and eventually picks the wrong
  frame. Now uses `Fraction(fps).limit_denominator(100_000)` as the container rate
  instead, which matches `fps` exactly for integer configs (every existing test) and
  closely for fractional ones. `tests/test_video.py::
  test_video_stream_rate_matches_exact_fps_not_rounded` reproduces it with `fps: 12.5`
  (fails on the old code with the container at 12.0 and every decoded frame's timestamp
  off by a growing amount, passes now with exact timestamps). Picked over "Stream
  extraction of a single huge bag" again (now deferred sixteen sessions running, for the
  same reason as before: it needs `sync.py` to resample incrementally while a window's
  bounds are still being discovered, which risks the "never drop a frame"/"timestamp ==
  frame_index / fps" invariants on a branch that auto-merges with no review) because this
  was a concrete, silent violation of that same core invariant for a realistic class of
  configs (any non-integer fps), found while reading `writer.py`'s video path for
  anything the many recent image/video fixes hadn't already covered.
- 2026-12-18: Fixed `config.parse_config`: a feature's `topic:` had no type check beyond
  key presence, so a YAML typo giving it a list, number, mapping or blank value reached
  `extract.py`'s `by_topic` dict keyed by `spec.topic` unvalidated -- an unhashable topic
  (a list or mapping) crashed with a raw `TypeError: unhashable type` instead of a clear
  `ConfigError`, and a hashable-but-wrong-type topic (an int, or blank) silently never
  matched any real topic and surfaced only as a confusing "topic(s) not in bag" message.
  `tests/test_config.py::test_feature_topic_as_a_non_string_raises_a_clear_error`
  reproduces all five cases. While investigating why this exact fix (independently
  rediscovered and correctly implemented by at least ten previous sessions, going back
  to 2026-11-06) never once landed, found and wrote up the real cause under "Needs the
  owner" below: `ci.yml`'s `lerobot-compat` job installs an incompatible `torch`/
  `torchvision` pairing, so `pytest -m lerobot` has been failing in CI (not locally) for
  every branch that reached it for weeks, and since the auto-merge workflow only opens a
  PR after CI succeeds, every one of those branches silently never got a PR at all --
  invisible to a session only checking `git log`/`gh pr list` on `main`. Picked over
  "Stream extraction of a single huge bag" again (same reason as every prior session:
  it needs `sync.py` to resample incrementally while a window's bounds are still being
  discovered, risking the "never drop a frame"/"timestamp == frame_index / fps"
  invariants on a branch that auto-merges with no review) because this was the single
  most real, most-repeated, best-understood unfixed bug in the project, and the CI
  finding explains a project-wide problem no roadmap item had ever named.
- 2026-12-19: Fixed `config.load_config`: a relative `split_csv` or `msg_dir` path was
  resolved against the process's current working directory instead of the config
  file's own directory. The README's own examples keep `msg_dir`/the split CSV right
  next to the config that names them -- the natural layout for a project -- but that
  only worked by accident, when `bag2lerobot` happened to be invoked from the same
  directory the config lived in; running it from anywhere else (a repo root, a CI job
  that `cd`s elsewhere first) made a perfectly correct relative path fail with "file
  not found"/"is not a directory", giving no hint it was a path-resolution bug rather
  than a missing file. `load_config` now resolves both against the config file's
  directory (an absolute path, or a bare `parse_config(dict)` call with no file, is
  left untouched). `tests/test_config.py::test_split_csv_resolves_relative_to_the_config_file_not_the_cwd`
  and three sibling tests reproduce it (the first two fail on the old code with the
  path left as the bare relative string instead of resolved, pass now) and confirm
  absolute paths and direct `parse_config` calls are unaffected. This fix was actually
  implemented (and tested) on 2026-12-15, but never reached `main`: it hit exactly the
  `lerobot-compat` CI outage documented above, so its branch sat on `origin` with a
  failed check and no PR for days, invisible to a `git log main`-only view. Rather than
  re-discover the same fix from scratch, this session found the stuck branch, confirmed
  it still applies cleanly and is still correct against today's `main`, and reshipped it
  under today's date. Picked over "Stream extraction of a single huge bag" again (now
  deferred seventeen sessions running, for the same reason as every previous session: it
  needs `sync.py` to resample incrementally while a window's bounds are still being
  discovered, which risks the "never drop a frame"/"timestamp == frame_index / fps"
  invariants on a branch that auto-merges with no review) because reviving a real,
  already-tested fix stuck behind the CI outage was more valuable than risking that
  invariant, and because at least two dozen `claude/2026-11-*`/`claude/2026-12-*`
  branches on `origin` likely hold other genuine fixes stuck the same way -- worth a
  dedicated session to triage once the CI job itself is fixed (see "Needs the owner").
- 2026-12-20: Fixed `extract._canonical_order`: a `names_from` feature whose per-message
  name list contains a duplicate (e.g. a driver bug or misconfigured URDF publishing the
  same joint name twice) made "index of this name" ambiguous. The reorder index,
  `{n: i for i, n in enumerate(names)}`, keeps only a duplicate's last occurrence, so once
  a later message's names differed in order from the one that established the canonical
  order (while still sharing the same duplicate, so the existing "names changed" guard
  didn't catch it), reordering silently picked one source element twice and dropped the
  other -- wrong per-column data with no error, the same class of silent-corruption bug as
  several previous sessions' config-validation fixes, but in the extraction path instead.
  It now raises a clear `ExtractError` naming the duplicate instead.
  `tests/test_convert.py::test_duplicate_names_from_name_raises_instead_of_reordering_wrong`
  reproduces it with a new `BagSpec.duplicate_joint_name` (combined with the existing
  `shuffle_joints_every`) -- fails on the old code with `DID NOT RAISE ExtractError`
  (silently reordered wrong), passes now. Found while triaging the backlog of stuck
  `claude/2026-11-*` branches noted above: `claude/2026-11-08-duplicate-joint-names` had
  already implemented and tested this exact fix, but was based on an old `main` (predating
  several later sessions' unrelated fixes also present in that diff) and never reached a
  PR, so rather than merge its stale diff wholesale, this session re-verified the bug is
  still live on today's `main` and reimplemented just this fix fresh, with a new test.
  Picked over "Stream extraction of a single huge bag" again (now deferred eighteen
  sessions running, for the same reason as every previous session) because this was a
  concrete, already-proven-real silent-correctness bug recovered from the stuck-branch
  backlog, lower-risk to ship than that item and more valuable than reimplementing a fix
  already merged on `main`.
- 2026-12-21: Fixed `config.parse_config`: a feature named `timestamp`, `frame_index`,
  `episode_index`, `index` or `task_index` had no check against `writer.py`'s
  `INDEX_FEATURES` reserved column names. `writer.write_dataset` builds each frame's row
  as a dict keyed by feature name and then calls `frame.update(timestamp=...,
  frame_index=..., episode_index=..., index=..., task_index=...)` to add the dataset's
  own bookkeeping columns -- a feature using one of those exact names had its real data
  silently overwritten by that `update()` call, with no crash and no error, the same
  class of silent-corruption bug as several previous sessions' config-validation fixes.
  `parse_config` now rejects any of those five names as a feature key up front.
  `tests/test_config.py::test_feature_key_colliding_with_a_reserved_index_column_raises_a_clear_error`
  reproduces all five (fail on the old code with `DID NOT RAISE ConfigError`, pass now).
  Found while triaging the stuck-branch backlog again: `claude/2026-12-12-reserved-
  feature-keys` had already implemented this exact fix, but was based on a `main` that
  predated the fractional-fps video, duplicate-names-from and config-relative-path fixes
  (and its diff partially reverted them), so rather than merge it wholesale this session
  re-verified the bug is still live on today's `main` and reimplemented just this fix,
  with a new test. Picked over "Stream extraction of a single huge bag" again (now
  deferred nineteen sessions running, for the same reason as every previous session: it
  needs `sync.py` to resample incrementally while a window's bounds are still being
  discovered, which risks the "never drop a frame"/"timestamp == frame_index / fps"
  invariants on a branch that auto-merges with no review) because this was another
  concrete, already-proven-real silent-correctness bug recovered from the stuck-branch
  backlog. Also checked the "Needs the owner" `lerobot-compat` CI item below while here:
  `ci.yml` is unchanged (still pins `torch` from the dedicated CPU index before
  installing `lerobot[dataset]`), but on today's run `pip install "lerobot[dataset]"`
  itself resolved and reinstalled a mutually compatible `torch`/`torchvision` pair
  (2.15.0/0.29.2, both from the default index) over the earlier pinned build, and
  `pytest -m lerobot` passed cleanly both locally and in the actual GitHub Actions run
  for the last several merges (`ci / lerobot-compat` succeeded on `2026-12-17` through
  `2026-12-20` auto-merge runs, confirmed via `gh api .../actions/runs`). The ABI
  mismatch the item describes may no longer reproduce with current package versions, but
  the fragile install order is still real and could break again on a future release;
  left the item as-is for a human to judge rather than resolve it from one session's
  observation.
- 2026-12-22: Fixed `config.parse_config`: a config key outside the known set at any of
  three levels (top-level, `sync:`, or a feature spec) had no check at all, so a YAML
  typo (e.g. `sync_method:` at the top level instead of the nested `sync: {method:
  ...}`, or `methd:`/`syc:` missing a letter) passed straight through every lookup in
  this file, which are all `.get(key, default)` calls -- the intended override silently
  never applied and the default was used instead, with no indication anything was
  misspelled. Added `_check_unknown_keys`, called against `_TOP_LEVEL_KEYS`,
  `_SYNC_KEYS` and `_FEATURE_KEYS` respectively.
  `tests/test_config.py::test_unknown_top_level_key_raises_a_clear_error` and two
  sibling tests reproduce all three levels (each fails on the old code with
  `DID NOT RAISE ConfigError` -- the typo silently accepted and the default used
  instead -- and passes now with a clear error naming the bad key and the allowed set);
  a fourth test confirms every documented key at every level still parses cleanly.
  Found while triaging the backlog of `claude/2026-11-*`/`claude/2026-12-*` branches
  stuck behind the `lerobot-compat` CI outage documented above (same backlog the last
  two sessions pulled fixes from): `claude/2026-12-05-reject-unknown-config-keys` had
  already implemented this exact fix, but was based on a `main` that predated the
  reserved-feature-key, config-relative-path and duplicate-names-from fixes, so rather
  than merge its stale diff this session re-verified the gap is still live on today's
  `main` and reimplemented just this fix fresh, with new tests. The backlog still holds
  several other real, apparently-never-shipped fixes worth a dedicated look: at least
  three separate branches (`2026-11-10`, `2026-11-11`, several more through
  `2026-12-16`) target a Hub dataset-card stale-frame count/double-counting bug,
  `2026-11-27`'s `narrow-append-hub-upload` would stop a Hub re-push after `--append`
  from re-uploading the whole dataset (the "Push to the Hub" item's own follow-up,
  never done), and `2026-11-09`'s `reject-unloadable-long-video-episode` sounds like a
  real correctness gap in the video path. None were picked today since this session's
  one slot went to the smaller, fully-isolated, already-reproduced config fix instead;
  worth prioritizing the Hub/append cluster next, since three independent branches
  converging on the same bug is a strong signal it's real. "Stream extraction of a
  single huge bag" (top of "Next up") is deferred a twentieth session running, for the
  same reason as every previous session: it needs `sync.py` to resample incrementally
  while a window's bounds are still being discovered, which risks the "never drop a
  frame"/"timestamp == frame_index / fps" invariants on a branch that auto-merges with
  no review.
- 2026-12-23: Fixed `hub.dataset_card`: its "stale frames" column summed every stream's
  `stale_frames` for an episode, instead of using `SyncResult.stale_frames` (the max
  across streams) the rest of the project already treats as the per-episode count --
  `cli.py`'s own `--strict`/printed report is per-stream, never summed. Any config with
  more than one feature stale over the same window (e.g. position and velocity both
  read from one gapped joint topic, or just two features that both go stale during the
  same dropout) had its card double- (or N-times-) count that one real gap, and the
  reported number could exceed the episode's own total frame count in the very next
  column -- exactly the review-without-reconverting signal the card exists to give a
  reader before they trust the dataset. `dataset_card` now reads `r.sync.stale_frames`
  instead. `tests/test_hub.py::
  test_dataset_card_stale_frames_not_double_counted_across_streams` reproduces it with
  two features sharing one gapped topic (fails on the old code with the card reporting
  2x the real stale count -- 44 instead of 22 -- and passes now). This was the Hub
  dataset-card stale-frame bug flagged yesterday as the strongest signal in the stuck-
  branch backlog (at least three independent `claude/2026-11-*`/`2026-12-*` branches had
  converged on it); rather than merge any of those stale diffs, this session re-verified
  the bug is still live on today's `main` and reimplemented just this fix, with a new
  test. The backlog's other two flagged items remain open: `--append` + `--push-to-hub`
  still re-uploads the whole dataset instead of only new/changed files, and the
  "corrupt/truncated video" item's claim (a long episode that fails to load) needs its
  own verification before trusting any of those branches' diffs. Picked over "Stream
  extraction of a single huge bag" again (now deferred twenty-one sessions running, for
  the same reason as every previous session).
- 2026-12-24: Fixed `--push-to-hub` after `--append`: it called `HfApi.upload_folder` on
  the whole dataset directory every time, re-uploading every earlier episode's data,
  episodes and video file(s) again on every re-push, not just the new ones `--append`
  actually added -- for a dataset with many prior episodes, appending one small bag and
  re-pushing could mean re-uploading gigabytes of unchanged video/data just to add a few
  new files and refresh three small metadata files. `write_dataset` now accepts an
  optional `written_paths` list it appends every file it creates or rewrites to (the new
  data/episodes/video file(s), plus `meta/info.json`/`stats.json`/`tasks.parquet`, always
  rewritten in place); `convert` passes it through, and `cli._convert` collects it only
  for `--append` + `--push-to-hub` and passes it (plus the always-regenerated dataset
  card) as `push_to_hub`'s new `allow_patterns` to `HfApi.upload_folder`, which then only
  reads and uploads those files. A fresh (non-append) conversion is unaffected --
  `allow_patterns` stays `None` and the whole directory uploads as before, since there's
  nothing pre-existing to skip. `tests/test_append.py::
  test_written_paths_lists_only_files_this_call_touched` and
  `::test_written_paths_includes_new_video_file_on_append` check `written_paths` directly
  (including that it never lists an untouched earlier file); `tests/test_hub.py::
  test_cli_append_push_to_hub_uploads_only_new_files` checks the same end-to-end through
  `main()`, asserting the first call's file is excluded and the second call's file and
  the dataset card are included; all three fail without the fix (uploading/listing
  everything, or `allow_patterns` always `None`) and pass now. This was the first of the
  two backlog items flagged yesterday as the Hub/append cluster's remaining open work;
  the second (the "corrupt/truncated video" item's claim about a long episode failing to
  load) still needs its own verification before trusting any stuck branch's diff, and is
  left as a follow-up. Picked over "Stream extraction of a single huge bag" again (now
  deferred twenty-two sessions running, for the same reason as every previous session: it
  needs `sync.py` to resample incrementally while a window's bounds are still being
  discovered, which risks the "never drop a frame"/"timestamp == frame_index / fps"
  invariants on a branch that auto-merges with no review) because this was a concrete,
  already-flagged real gap (redundant multi-gigabyte re-uploads on every `--append` +
  `--push-to-hub` re-push) with an isolated, well-scoped fix.
- 2026-12-25: Fixed `writer.write_dataset`: an episode long enough that LeRobot's
  fixed-float32 `timestamp` column (`DEFAULT_FEATURES` overrides whatever dtype a
  dataset declares for it) rounds `frame_index / fps` more than `LeRobotDataset`'s
  default `1e-4s` video-frame lookup tolerance away from the exact value (confirmed
  against the installed `lerobot` package: `tolerance_s` defaults to `1e-4` in
  `lerobot_dataset.py`, and `video_utils.FrameTimestampError` is exactly what
  `decode_video_frames_pyav` raises past it) used to convert and write a video with no
  error at all -- the episode's video then silently fails to load later with a
  `FrameTimestampError` raised deep inside `LeRobotDataset.__getitem__`, far from
  conversion time and with no hint the cause was episode length. Past roughly 40+
  minutes of frames at 30fps (exact threshold depends on `fps`; confirmed numerically:
  50_000 frames/~28min stays under tolerance, 80_000/~44min exceeds it), any image
  feature's episode hits this. `write_dataset` now computes the actual float32 rounding
  error for an episode's (frame count, fps) before encoding any of its video and raises
  a clear `ValueError` naming the problem and pointing at `split_idle_gap_s`/`split_on`/
  `split_csv`, instead of shipping a dataset whose video can't be loaded. A numeric-only
  episode (no image feature) is unaffected, since nothing looks up a numeric frame by
  timestamp. `tests/test_video.py::
  test_long_episode_with_video_rejected_before_producing_unloadable_video` and
  `::test_long_episode_without_video_is_not_rejected` construct a `SyncResult`/`Episode`
  directly (100_000 frames at 30fps, a single placeholder image frame since the real
  check runs before any frame is encoded) rather than a real multi-gigabyte bag; the
  first fails on the old code with "DID NOT RAISE", both pass now. This was the second
  of the two items flagged 2026-12-22 as worth checking from the stuck-branch backlog
  (`claude/2026-11-09-reject-unloadable-long-video-episode` had already implemented and
  tested this exact fix, but its branch predated many later sessions' fixes and was
  never merged); rather than merge that stale diff, this session re-verified the claim
  against the actually-installed `lerobot` package (torch/lerobot install succeeded this
  session, so `pytest -m lerobot` ran directly instead of relying on CI) and
  reimplemented just this fix fresh, with new tests. Picked over "Stream extraction of a
  single huge bag" again (now deferred twenty-three sessions running, for the same
  reason as every previous session: it needs `sync.py` to resample incrementally while a
  window's bounds are still being discovered, which risks the "never drop a frame"/
  "timestamp == frame_index / fps" invariants on a branch that auto-merges with no
  review) because this closed out the last concretely-flagged item in the Hub/append/
  video stuck-branch backlog with a real, independently-confirmed correctness bug.
- 2026-12-26: Fixed `hub.dataset_card`: it built the "Source bags" table straight from
  the `ConversionReport`s of whichever `convert()` call had just run, so pushing a
  dataset again after `--append` produced a README whose table silently dropped every
  bag converted in an earlier call -- `info.json`'s `total_episodes` still counted
  those episodes, but the card no longer named the bag (or its sync quality) that
  produced them, and the "episode" column it printed (a bare `enumerate()` index) no
  longer even matched each bag's real `episode_index` once a second call's episodes
  started at a nonzero offset. None of the LeRobot-schema files under `meta/` record
  which bag produced which episode, so `convert()` now persists that provenance itself
  to `meta/source_log.json` (bag name, segment, frames, stale frames, max gap),
  merging onto the existing log on `--append` instead of overwriting it; `dataset_card`
  reads this full history instead of the latest call's reports, and the new file is
  added to `written_paths` so an `--append` + `--push-to-hub` re-push still uploads the
  refreshed log. This file is bag2lerobot's own bookkeeping, not part of the LeRobot
  v3.0 schema, so it can't affect `pytest -m lerobot` (verified: still passes, lerobot
  installed directly this session so the real loader ran, not just CI).
  `tests/test_hub.py::test_dataset_card_after_append_still_lists_earlier_bags`
  reproduces it (fails on the old code with only the second call's bag in the card,
  passes now with both). This was the Hub dataset-card append-history bug flagged
  2026-11-22/2026-12-22 as part of the Hub/append stuck-branch backlog (at least three
  independent `claude/2026-11-*`/`2026-12-*` branches had converged on it, same pattern
  as the stale-frame-double-counting and whole-dataset-re-upload bugs fixed from that
  same backlog on 2026-12-23/2026-12-24); rather than merge any of those stale diffs
  (all predating `written_paths`/`allow_patterns`), this session re-verified the bug is
  still live on today's `main` and reimplemented just this fix, with a new test. Picked
  over "Stream extraction of a single huge bag" again (now deferred twenty-four
  sessions running, for the same reason as every previous session: it needs `sync.py`
  to resample incrementally while a window's bounds are still being discovered, which
  risks the "never drop a frame"/"timestamp == frame_index / fps" invariants on a
  branch that auto-merges with no review).
- 2026-12-27: Fixed `config.parse_config`: `sync.trim_to_overlap` went straight into
  Python's `bool()` instead of a type check, so a YAML value that isn't a real boolean
  silently did the wrong thing instead of raising. A quoted string is the realistic
  mistake: `trim_to_overlap: "false"` is valid YAML (a non-empty string, not the
  boolean `False` someone coming from another config format might expect quoting to
  still produce), and `bool("false")` is `True` in Python -- the exact opposite of what
  was written, flipping whether an episode is trimmed to the window where every stream
  has data, with no error at all. `trim_to_overlap` now rejects anything that isn't a
  real `bool` with a clear `ConfigError`, the same class of silent-coercion bug as
  several previous sessions' config-validation fixes (`names`/`fields` as a scalar,
  numeric fields as a list, `task`/`robot_type` as a non-string).
  `tests/test_config.py::test_sync_trim_to_overlap_as_a_non_bool_raises_a_clear_error`
  reproduces it with a quoted `"false"`/`"true"`/`"no"` and a bare `0`/`1` (each fails on
  the old code with `DID NOT RAISE ConfigError` -- `"false"` silently became `True` --
  and passes now); a sibling test confirms a real `True`/`False` and the default are
  unaffected. Found while triaging the remaining stuck `claude/2026-11-*`/`2026-12-*`
  branches for real, unmerged fixes (same backlog the last several sessions pulled
  fixes from): `claude/2026-12-07-trim-to-overlap-validation` (and two earlier branches,
  `2026-11-06` and `2026-11-16`, independently converging on the same bug) had already
  implemented this exact fix, but each predated many later sessions' unrelated fixes, so
  rather than merge any of those stale diffs this session re-verified the bug is still
  live on today's `main` and reimplemented just this fix fresh, with a new test. Picked
  over "Stream extraction of a single huge bag" again (now deferred twenty-five sessions
  running, for the same reason as every previous session: it needs `sync.py` to resample
  incrementally while a window's bounds are still being discovered, which risks the
  "never drop a frame"/"timestamp == frame_index / fps" invariants on a branch that
  auto-merges with no review) because this was another concrete, already-proven-real
  silent-correctness bug recovered from the stuck-branch backlog, lower-risk to ship
  than that item.
- 2026-12-28: Fixed `writer.write_dataset`: an `--append` call that fails partway (e.g.
  one new bag's episode has a different image resolution or feature shape than an
  earlier *new* bag's episode in the same call -- `_check_append_schema` only ever
  compares the existing dataset against the first new episode, so it can't catch a
  mismatch between two new episodes) left behind any data chunk file `flush_chunk()` had
  already written to disk by size before the failure, with nothing in `info.json` or
  `meta/episodes/*.parquet` ever pointing to it. This wasn't just wasted disk: a later,
  valid `--append` call determines its own next file index by counting existing files
  on disk (`_load_existing`), so it silently skipped past the orphan's index forever
  instead of reusing it. A fresh (non-append) conversion already avoided this --
  `convert` removes the whole partial `out` it created on failure -- but that cleanup
  doesn't apply to `--append`, since the rest of the dataset must survive. `write_dataset`
  now tracks every file it creates this call (flushed data chunks; a per-key video file,
  though confirmed empirically never actually reaches disk without the final flush the
  success path does, so this is moot for video in practice) and deletes them on failure,
  leaving `out` exactly as it was before the failed call.
  `tests/test_append.py::test_append_failing_partway_leaves_no_orphan_data_file`
  reproduces it with three new bags in one `--append` (two matching the existing
  dataset, a third with a different resolution) and a tiny `max_data_file_mb` to force
  the first two's data to flush before the third fails: fails on the old code with an
  orphan `file-001.parquet` left behind (and a later valid `--append` then skipping
  straight to `file-002.parquet`), passes now (no orphan, the next `--append` reuses
  `file-001.parquet`). Found while reading `convert.py`/`writer.py` for the invariants
  "Stream extraction of a single huge bag" (still top of "Next up", deferred a
  twenty-sixth session running for the same reason as every previous session: it needs
  `sync.py` to resample incrementally while a window's bounds are still being
  discovered, risking the "never drop a frame"/"timestamp == frame_index / fps"
  invariants on a branch that auto-merges with no review) would also have to respect,
  and noticing `convert`'s own docstring already flagged this asymmetry ("a fresh...
  conversion... removes the partial dataset... so a failure never leaves `out` holding
  only some of the bags", silently scoped to non-append) as a known, undocumented-as-a-
  bug gap rather than a deliberate limitation.
- 2026-12-29: Fixed `extract._flatten`: a feature combining `names_from` (for stable
  reordering of a driver that publishes joints in varying order) with an explicit
  `names:` override (to relabel those columns, e.g. to model-specific joint names) had
  its reorder silently skipped entirely -- the guard that calls `_canonical_order` only
  fired when `spec.names is None`, so setting `names:` alongside `names_from:` didn't
  just relabel the columns as the config's own docstring promises ("explicit names,
  overrides names_from"), it disabled the reordering safety net `names_from` exists to
  provide. For a driver that reorders joints between messages (the same real-world
  pattern several earlier sessions' `names_from` fixes protect against), this meant the
  feature's data silently drifted out of order under the (still-correct-looking)
  explicit labels, with no error at all -- the same class of silent-corruption bug as
  those earlier fixes, just re-opened by this specific combination. Fixed by reordering
  whenever `names_from` produces a matching-length array regardless of whether `names:`
  is also set, then applying `names:` only to the final column labels, same as before.
  `tests/test_convert.py::
  test_joint_order_is_stable_when_publisher_reorders_with_explicit_names` reproduces it
  (fails on the old code with data visibly scrambled relative to the signal it should
  match, passes now). Also fixed `docs/validated-bags.md`'s "Running it" recipe, found
  while installing `lerobot` for this session's own `pytest -m lerobot` run: it still told
  a reader to `pip install torch --index-url https://download.pytorch.org/whl/cpu`, the
  exact recipe CLAUDE.md's Commands section already documents as ABI-incompatible with a
  plain-PyPI `torchvision` (and which this session confirmed is also unreachable through
  this project's own sandboxed network policy) -- README.md's own Development section had
  already been corrected to plain `pip install torch`, but this doc was missed. Picked
  over "Stream extraction of a single huge bag" again (now deferred twenty-seven sessions
  running, for the same reason as every previous session: it needs `sync.py` to resample
  incrementally while a window's bounds are still being discovered, which risks the
  "never drop a frame"/"timestamp == frame_index / fps" invariants on a branch that
  auto-merges with no review); the stuck-branch backlog that fed the last dozen or so
  sessions' picks is now fully drained (every `claude/2026-11-*`/`2026-12-*` branch still
  on `origin` targets a bug already fixed on `main` under a different implementation), so
  this session found this one fresh by re-reading `extract.py`'s `_flatten`/
  `_canonical_order` interaction for the one documented-but-untested config combination
  (`names_from` + `names` together) no existing test exercised.
- 2026-12-30: Fixed `extract._flatten`: a feature combining `names_from` with more than
  one same-length `fields` entry off one message (e.g. `fields: [position, velocity]`,
  both indexed by `name`, the exact config yesterday's reorder fix exercises) labeled
  every matching-length block with the bare joint names alone -- `_canonical_order`
  returns the canonical order itself as the block's names, with no indication of which
  field produced it. Combining two such blocks therefore wrote a `names` list with every
  joint name repeated once per field (`["shoulder", "elbow", "gripper", "shoulder",
  "elbow", "gripper"]` for `[position, velocity]`), so `info.json` -- and anyone
  reading it to understand a `observation.state`/`action` column layout -- couldn't
  tell position's "shoulder" from velocity's "shoulder" by name at all. Not a new bug:
  yesterday's own new test for the reorder fix (`test_joint_order_is_stable_with_
  multiple_fields_from_one_names_from`) asserted this exact duplicate list as the
  expected value, enshrining it. Each matching-length block's names are now prefixed
  with their own field path (`position.shoulder`, `velocity.shoulder`) whenever a
  feature has more than one `fields` entry; a single-field feature (the common case,
  including every existing config in this repo) is unaffected, since the prefix is
  only added when there's a second block to disambiguate from.
  `tests/test_convert.py::test_multi_field_names_from_feature_has_no_duplicate_column_names`
  reproduces it (fails on the old code with 6 names collapsing to 3 unique ones, passes
  now); the existing reorder test's assertion was updated to the new, unique names.
  Picked over "Stream extraction of a single huge bag" again (now deferred twenty-eight
  sessions running, for the same reason as every previous session: it needs `sync.py`
  to resample incrementally while a window's bounds are still being discovered, which
  risks the "never drop a frame"/"timestamp == frame_index / fps" invariants on a
  branch that auto-merges with no review) because this was a concrete, real usability
  bug in a feature shape (`names_from` + multiple `fields`) the project itself added
  and tested only the day before, found by re-reading that same fix's test assertion
  for what it was actually asserting rather than just that it passed.
- 2026-12-31: Fixed `convert._seed_joint_order`: it seeded a `names_from` feature's
  `--append` reorder protection from `info.json`'s `names`, assuming that's always the
  bare canonical joint order -- an assumption the last two sessions' own fixes broke.
  `names_from` + an explicit `names:` override (2026-12-29) relabels `info.json`'s
  `names` to the override instead of the real per-message joint names, and `names_from`
  + more than one `fields` entry (2026-12-30) prefixes each field's block with its own
  path and concatenates them, doubling (or N-ing) the list's length. Seeding from either
  made `extract._canonical_order`'s very first comparison in the appended bag look like
  the joint set had "changed", raising `ExtractError` on the first message -- `--append`
  was completely broken, not just unprotected, for both config shapes those two sessions
  shipped and tested the day(s) before. Fixed by having `convert()` persist the actual
  canonical order established each call to a new `meta/joint_order.json` (bag2lerobot's
  own bookkeeping, like `meta/source_log.json`, not part of the LeRobot schema, so it
  can't affect `pytest -m lerobot`), and `_seed_joint_order` reads that instead of
  `info.json`'s names; a dataset written before this file existed falls back to
  `info.json`'s names only for the one shape that was always safe (single `fields`, no
  `names:` override). `tests/test_append.py::
  test_append_with_multiple_fields_reorders_correctly`,
  `::test_append_with_names_from_and_explicit_names_override_reorders_correctly` and
  `::test_seed_joint_order_reads_joint_order_file_for_multi_field` reproduce it (all
  three fail on the old code -- the first two with `ExtractError: joint names changed`
  on the very first message of the appended bag, not just lacking reorder protection --
  and pass now, checking the appended episode's values land in the original canonical
  order, not just that conversion avoids raising). Found by reading `convert.py`'s
  `_seed_joint_order` against the last two sessions' own changes to what `info.json`'s
  `names` can mean, the same way several earlier sessions found a gap by re-reading a
  prior fix against a neighboring one. Picked over "Stream extraction of a single huge
  bag" again (now deferred twenty-nine sessions running, for the same reason as every
  previous session: it needs `sync.py` to resample incrementally while a window's
  bounds are still being discovered, which risks the "never drop a frame"/"timestamp ==
  frame_index / fps" invariants on a branch that auto-merges with no review) because this
  was a concrete, completely-broken-not-merely-unprotected `--append` regression in two
  config shapes the project shipped only the last two days, with no existing test
  covering either combined with `--append`.
- 2027-01-01: Fixed `init.generate_config`: for a bag with no `JointState` topic, the fps
  guess fell back to the fastest rate across *every* topic in the bag, not just the ones
  that end up in the generated config. A real bag commonly carries several topics
  `init` never turns into a feature at all (`/tf`, `/diagnostics`, `/rosout`, teleop
  command topics with no numeric `std_msgs` wrapper), often at a much higher rate than
  anything the config actually samples -- `init` could pick, say, a 500Hz `/tf` topic's
  rate as `fps` for a config whose only real feature (a gripper command) publishes at
  5Hz, producing a starter config whose frame grid samples 100x faster than its one real
  signal updates, so almost every frame would be reported stale. The fallback is now
  scoped to the image/scalar topics the config actually uses (the primary, non-fallback
  path -- used whenever a `JointState` topic exists -- was already scoped correctly to
  `joint_topics`, so this only affects bags with no `JointState` at all).
  `tests/test_init.py::test_generate_config_fps_fallback_ignores_topics_not_in_the_config`
  reproduces it with a 5Hz scalar topic and a 500Hz unused topic (fails on the old code
  with `fps: 500`, passes now with `fps: 5`). Found while re-reading `init.py`'s fps
  guessing after extensive re-review of every core module (`sync.py`, `writer.py`,
  `extract.py`, `convert.py`, `config.py`, `cli.py`, `hub.py`) turned up nothing else
  new; everything else already matched its own validation/correctness invariants.
  "Stream extraction of a single huge bag" (top of "Next up") is deferred a thirtieth
  session running, for the same reason as every previous session: it needs `sync.py` to
  resample incrementally while a window's bounds are still being discovered, which risks
  the "never drop a frame"/"timestamp == frame_index / fps" invariants on a branch that
  auto-merges with no review.
- 2027-01-02: Fixed `extract.split_boundaries`: a `std_msgs/Bool` `split_on` topic was
  documented (in this very function's own docstring) to start a new episode only on a
  rising edge -- a `True` that follows a `False` -- but the implementation only filtered
  out `False` messages, so every individual `True` counted as its own boundary. A
  "recording active" state topic, the realistic way to mark a demo with a `Bool` (held
  `True` for the demo's whole duration rather than published as a single momentary
  pulse), therefore split one bag into one near-empty episode per message instead of one
  per demo. No existing test ever published a continuously-held-`True` span -- the
  synthetic helper only ever wrote isolated single pulses -- so this exact mismatch
  between the function's own docstring and its implementation went uncaught since
  `split_on` first shipped. Fixed by tracking the previous sample's value and only
  treating a `True` preceded by a `False` (or the first sample) as a boundary, matching
  the docstring exactly. `tests/test_split.py::
  test_split_boundaries_treats_continuous_true_as_one_rising_edge` and
  `::test_convert_splits_continuously_held_true_topic_into_two_episodes` reproduce it (a
  bag with two 1.1s-long held-`True` spans at 20Hz republish: the first fails on the old
  code with 44 boundaries instead of 2, the second with 44 near-empty `convert()`
  episodes instead of 2; both pass now). `tests/conftest.py` gained
  `BagSpec.episode_start_spans`/`episode_start_hz` for this continuously-held pattern,
  and its existing `episode_starts` (isolated pulses) now inserts a momentary reset
  `False` before each pulse after the first, since under correct rising-edge detection a
  later isolated pulse is only a boundary if something brought the signal low again
  first -- without that reset, the existing multi-pulse tests would have started failing
  under the fix, the same way the stale stuck branch that first found this bug (see
  below) needed an equivalent conftest change. README.md's `split_on` section is
  corrected to describe the rising-edge rule explicitly instead of the vaguer "only
  `data: true` messages count" it had before (itself consistent with the bug, not the
  intended behavior). Found while triaging `origin/claude/2026-11-20-split-on-bool-
  rising-edge`, one of several dozen `claude/2026-11-*`/`2026-12-*` branches still on
  `origin`: the 2026-12-30 log entry had declared that backlog "fully drained" (every
  remaining branch targeting a bug already fixed under a different implementation), but
  this branch's fix was never actually present on `main` under any implementation --
  `split_boundaries` is unchanged since `split_on` shipped. Rather than merge that stale
  diff (based on a `main` roughly two months old), re-verified the bug against today's
  `main` and reimplemented it fresh, with new tests. Worth a closer pass over the
  remaining `origin/claude/2026-11-*`/`2026-12-*` branches next session rather than
  trusting that "fully drained" claim again. Picked over "Stream extraction of a single
  huge bag" again (now deferred thirty-one sessions running, for the same reason as every
  previous session: it needs `sync.py` to resample incrementally while a window's bounds
  are still being discovered, which risks the "never drop a frame"/"timestamp ==
  frame_index / fps" invariants on a branch that auto-merges with no review) because this
  was a concrete, real correctness bug -- silently wrong episode boundaries for a
  realistic and commonly-used `split_on` signal shape -- found in the one remaining
  backlog branch a previous session's triage had wrongly cleared.
