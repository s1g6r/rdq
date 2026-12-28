# Changelog

## 0.3.8 (2026-12-28)

- Limits by joint name now match names written differently in the data: case, punctuation and common suffixes are ignored, so "shoulder_pan" matches "shoulder_pan.pos" or "Shoulder Pan". Channel order is used only when no name matches at all and the counts agree. When only some names match, only those joints get limits, so a limit is never put on the wrong joint.

- `video.viewpoint_change`: a camera that is bumped and later put back is now found too. Every clearly weak link between neighbouring episodes is a cut, and the pieces are joined again where they match each other, so episodes filmed from the same spot end up in one group even when another position sits between them. Still reported only when every pair across groups correlates clearly worse than every pair inside one. Case and regrouping idea from abdumutalipabay0 (issue #3).

## 0.3.7 (2026-12-27)

- New: `--limits FILE` (and `audit(..., limits=...)`, `check-mcap --limits`). A JSON or YAML file with each joint's range (`min`, `max`), top speed (`max_speed`, position units per second) and motor force limits, by joint name, as a list in channel order, or as one array per feature, plus an optional `fps`. With it rdq reports a joint over or under its limit (`values.over_limit`, `values.under_limit`), a speed over the limit (`values.speed_over_limit`), a force over its limit (`values.force_over_limit`), a joint parked exactly at a limit (`values.stuck_at_limit`), a joint that never moves although its limits say it does (`values.frozen_channel`), values that overshoot the limits by a unit factor (`units.scale_vs_limits`: degrees where the limits are radians) and a recording where most joints are outside the limits (`episodes.different_robot`). Speeds are measured from the frame rate and from the timestamps, and the lower one counts. The format is documented in `rdq/limits.py`.
- New: `--fps` overrides the frame rate the data declares, for the clock and speed checks.
- New: checks that judge one recording on its own, for deliveries of one to a few recordings: a joint that repeats one exact value for a stretch while the others move, although it changes every frame elsewhere (`values.frozen_channel`), every channel frozen at once (`values.frozen_all`), exact zeros in a channel that otherwise stays away from zero (`values.zero_dropout`), a joint parked at its extreme (`values.stuck_at_limit`), steps that dwarf everything else in the recording (`episodes.discontinuity`, `episodes.jump`), full-turn jumps (`units.angle_wrap`), and each joint against its own command: sign turned around, joints swapped (from the start or partway), a unit factor, a constant offset, or an exact copy of the command (`sync.joint_copies_action` for a single joint). With two to five recordings, one whose channel is 57, 100 or 1000 times the others' is reported (`units.scale_mismatch`). Positions declared in degrees that never leave ±π, or in radians that run to hundreds, are reported (`units.declared_unit`). Frames spaced 1.5-5% away from the frame rate are reported (`time.clock_rate`).
- With speed limits given, `episodes.spikes` and the jump checks only count steps faster than the joint is allowed to move; real motion stays below its own limit.
- An angle kept in (−π, π] that crosses the boundary is a normal wrap and no longer reported.
- In large datasets, a single-recording finding that hits many recordings is treated as how the data behaves and not reported.
- Tested on small sets (1, 3 and 4 recordings) cut from 10 real Hub datasets, with limits taken from the recorded range: no alarm on any of the 64 clean recordings, and 25 kinds of planted faults caught in most cases.
- In signal-only runs (MCAP, HDF5, Zarr and other recordings checked before conversion), `schema.no_action` is a note (info), not a critical finding: a missing command stream says nothing about whether the measured positions are right.
- `video.viewpoint_change` now also finds a small camera move, such as a camera bumped by about 12 px in a 640 px picture.
  The fixed 0.6 cut kept such episodes in one group. Now, when every episode lands in one group, rdq looks for the weakest link between neighbouring episodes and reports a move there if every background pair across it correlates clearly worse than every pair on the same side (at least 0.02 lower, and at least 4 times further from a perfect match). Gradual drift has no clean step and stays quiet. Reported with a test recording by abdumutalipabay0 (issue #3); the recording (MIT) is now in `tests/data/desk_camera_move`.

## 0.3.6 (2026-12-26)

- New: per-channel consistency checks. A robot doesn't change its units, its zero or its joint order between two takes, so most of these compare each episode with the others in the same dataset:
  - Where actions are absolute positions, each joint's state is fitted as gain × action + offset per episode. An episode whose gain is about 57 or 100 (`units.action_state_scale`: degrees and radians, or percent and fraction, mixed), about −1 (`units.sign_flipped`), whose offset moved (`units.zero_shifted`), or whose joints follow each other's commands (`units.channels_swapped`) is reported. So is a state that is an exact copy of the action (`sync.state_copies_action`).
  - Without the action: a channel scaled 57, 100 or 1000 times in values and speeds alike (`units.scale_mismatch`), mirrored around zero (`units.sign_flipped`), shifted or far beyond the range every other episode stays in (`units.zero_shifted`, `values.out_of_range`), or an episode where most channels are like that (`episodes.different_robot`).
  - `episodes.discontinuity` and `episodes.jump`: joints that jump further in one frame than the robot ever moves and stay there (recordings glued together, rows missing or out of order). `units.angle_wrap`: a full-turn jump in an angle that never wraps elsewhere. `episodes.too_fast`: steps and accelerations both far above every other episode's (frames dropped, motion sped up).
  - `values.frozen_channel`, `values.zero_dropout`, `values.stuck_at_limit`: a channel stuck at one exact value while the other joints move, reading exactly 0 where it never does elsewhere, or sitting at its extreme.
  - `episodes.repeated_frames` and `episodes.repeated_samples`: duplicated stretches or single duplicated frames in the middle of motion.
  - `time.wrong_unit` (timestamps in ms, µs or ns instead of seconds) and `time.clock_rate` (one episode's clock a few percent off every other episode's).
  - `values.velocity_mismatch`: stored velocities that don't match how fast the stored positions change.
- A finding that shows up in many episodes of a dataset (more than 3, or more than 2% of episodes) is treated as how that dataset behaves and not reported per episode; several episodes sharing the same offset shift are a recalibration between sessions, not a fault.
- Tested on 20 real Hub datasets (tables only): the new checks stay quiet on 17 and raise one or two findings on 3 (a full-turn wrap in one DROID episode, a jump in one iamlab_cmu_pickup_insert episode, a far-out value in one ucsd_kitchen episode). Faults planted in one episode of 5 of those datasets (unit mix-ups, sign flips, offsets, swapped joints, frozen and zeroed channels, glued and duplicated stretches, clock faults, copied commands) are caught by the matching check in most cases. Still quiet on 80 clean synthetic datasets.
- New: `rdq check` reads HDF5 recordings (one file per episode, ALOHA style, or many `demo_N` groups in one file, robomimic style) and Zarr ReplayBuffers (`data/` plus `meta/episode_ends`), and runs the signal checks on them. Frame rate and joint names come from `fps` and `joint_names` attributes where present. `h5py` is now a dependency; Zarr needs `pip install "rdq[arrays]"`.

## 0.3.5 (2026-10-31)

- Fix (thanks @ebeirne): on Windows, `rdq check` crashed with `UnicodeEncodeError` when its output went to a pipe or a file (`rdq check ds > report.txt`, CI logs), because redirected output used the ANSI code page, which has no "→". Redirected output is now written as UTF-8 (#1).
- Fix: file paths in findings and the JSON report (`meta.data_file`, orphaned files, the expected-findings file) use forward slashes on every OS; on Windows they came out as `data\chunk-000\...` (reported in #2).

## 0.3.4 (2026-10-24)

- New: `meta.data_file` (warning) when an episode's metadata (`data/chunk_index`, `data/file_index`) names a data file it isn't in. This is the file-boundary bug in LeRobot's v2.1 -> v3.0 converter (huggingface/lerobot#2401, fixed since): loading the whole dataset works, but `LeRobotDataset(repo, episodes=[...])` downloads only the named files, so the episode comes back empty (LeRobot 0.6.1 fails with `Instruction "train" corresponds to no data!`). In the 600 most-downloaded LeRobot datasets, 8 of the 173 v3.0 datasets with more than one data file still have it.

## 0.3.3 (2026-10-21)

- `video.frozen_span` now says what else was happening while the picture froze (an idea from the Hugging Face forum). If the robot kept moving or another camera kept changing, it's a stalled feed (warning). If the robot and every other camera were still too, it's a pause, idle padding or a deliberate no-task clip (info, not counted against the episode). `details.robot_or_other_camera` is `moving`, `still` or `unknown`. In simulated footage it stays a note either way, because the arm can move out of a camera's view (zima-robot/liftplace-ee-xyz-500-v2, checked by eye). On a public set of deliberately corrupted LeRobot datasets with known answers: 37 of 38 injected freezes come out as stalled feeds and all 38 injected idle starts as pauses; IPEC nyu_franka's stalled second camera is still a warning.

## 0.3.2 (2026-10-21)

- Idle check: episodes whose action never changes at all are caught even when they make up half of a task or of the dataset (they used to set the reference themselves). Found by scoring rdq against a public set of deliberately corrupted LeRobot datasets with known answers.

## 0.3.1 (2026-10-19)

- New: `meta.index_ranges` (warning) when episodes' metadata row ranges don't match the data's index column. Before, rdq read the episode by those ranges and reported it as short (`counts.length_mismatch`, critical) although all its frames were there. Found on deepreach/bi_so101_8inch_4cam: one episode stored out of order shifted 33 later episodes by 241 rows.
- Fix: `video.covered` needs the featureless frames to be darker than the camera's usual picture (a covered lens blocks light). A low camera facing a plain white table once the object left the view was reported as covered in about 30 episodes (deepreach/bi_so101_8inch_4cam); checked by eye.
- `video.decode_error` now says when an episode has no footage because its video file ends before the episode starts (found on lerobot/berkeley_rpt, episodes 409 and 829).
- Fix: a duplicate must match over at least 15 frames at the dataset's own rate. On a 1 fps camera, scripted takes with different objects matched over 8 frames of an empty table (lerobot/uiuc_d3field); they are now leads.
- Fix: a one-frame episode from a slow camera (1 fps) was reported as `video.decode_error` ("ends early"), because its single frame was counted as 1/30 s of video. It now uses the file's own frame step; the episode is still reported as too short by `episodes.too_short`. Found on lerobot/uiuc_d3field while comparing rdq with LeBoard.
- Fix: `video.duplicate_episode` now checks the robot data too. A copy from a merge or upload mistake duplicates the data with the footage; a precise robot replaying one motion films near-identical takes whose joint data still differs as much as any two recordings. Those are now leads (`video.possible_duplicate`, with `data_agreement` in the details). Found on lerobot/dlr_sara_grid_clamp while comparing rdq with LeBoard; checked by eye and in the data.
- Fix: `video.cameras_swapped` no longer fires on a stereo pair (two cameras that see much the same picture, such as a humanoid's head cameras): pairs whose views correlate 0.45 or more in a typical episode are not judged, and a crossing episode must match the other camera's view clearly better (by 0.15) than its own. Found on lerobot/unitreeh1_rearrange_objects while comparing rdq with LeBoard; checked by eye.

## 0.3.0 (2026-10-18)

- Docs: [docs/json-report.md](docs/json-report.md) documents the JSON report for tools that build on it; reports now carry `report_version: 1`.
- `video.span_mismatch` now says whether the video is shorter than the data (frames without an image; loaders can fail) or longer (extra footage, often a reset left in), by how much, per episode.
- Fix: `--video-full` crashed (KeyError) on a dataset whose camera was moved and which had an episode too short to measure (found on a Hub dataset).
- New: `video.cameras_swapped` (with `--video-full`): two cameras whose streams trade places in some episodes, as when camera devices change order between recording sessions. Found on a public dataset where the gripper and overhead feeds are swapped in the first 20 episodes.
- Fix: in simulated datasets (card tags such as robosuite, mujoco, isaac, robotwin, libero, or a sim robot type), `video.frozen_span` is info, not a warning: rendered frames have no sensor noise, so a still scene repeats exactly. Black renders and other problems still warn.
- New: a GitHub Action (`uses: s1g6r/rdq@main`) runs `rdq check` on a folder or Hub dataset, writes the report to the job summary and fails below a score; `rdq check --markdown FILE` writes the same Markdown summary anywhere.
- Fix: with a single camera, `video.duplicate_episode` now needs the movements to agree almost exactly (0.97) unless the files are identical; other takes of one grasp from a wrist camera scored 0.80-0.93 and are now leads (`video.possible_duplicate`). Found on two Open X-Embodiment conversions.
- Fix: `video.viewpoint_change` no longer fires on hand-held or wrist cameras: a camera with less than 40% of its picture still within episodes is not judged (found on a UMI gripper dataset; checked against a real moved camera, which is still found).
- New: episodes that are unusual on purpose can be listed in `meta/rdq_expected.yaml` (or passed with `rdq check --expected FILE`). Matching findings are reported as info with the owner's reason and no longer drop those episodes from the keep list. Requested by the owners of a Hub dataset whose deliberate no-object episodes rdq flagged.
- New: `rdq check --video-full` decodes every frame of every episode (each shared LeRobot v3 video file once) and reports frozen, black, covered and blurry stretches, timing gaps, decode problems and **duplicated episodes**: episodes whose footage repeats another episode's movements at the same moments, which takes of one task from a fixed camera do not.
- New: `rdq check-video` audits raw video deliveries (folders of mp4/mov/mkv, as bought from collection vendors or contributors): usable hours, black/covered/washed-out, frozen, idle and blurry stretches with their times, truncated and corrupt files, timing problems, spec violations, copies (re-encoded, cut, mirrored, remuxed, looped, or from an earlier batch via `--store`) and a per-contributor scorecard. JSON, HTML and CSV output; install with `pip install "rdq[video]"`. Method and validation: [docs/raw-video.md](docs/raw-video.md).
- New: when a copy's tag differs from a clearly identified original, rdq suggests the card fix (`license:` and `source_datasets:` lines to paste into the YAML header), in the CLI report, the HTML report, the JSON (`card_fix`) and the browser Space. rdq reads a fixed card back as consistent: this holds for 192 of the 196 Hub datasets that get a suggestion. The other 4 are custom or non-commercial terms, which still say to read the terms.
- Licence check: a card that names a source only to say it was *not* used ("we do not use BridgeData V2") no longer counts as evidence. One Hub dataset was wrongly matched this way; the scan figures are now 304 matched and 200 differing (were 305 and 201).
- When the only evidence is a mention on the card, the bottom line says "check first" and gives the original's licence, instead of "usable" with an empty licence.
- Odd `source_datasets` values on a card (a number, a mapping) no longer crash the check.
- Grammar: "restrict" for several restricted sources.

## 0.2.1 (2026-10-12)

Fixes from a pre-release review against real Hub dataset schemas.

**Loading and checks**
- Only numeric joint signals are loaded. Depth, depth video, point clouds, audio and arrays wider than 1,024 values are listed under `schema.features_not_checked` instead of crashing the load or causing false critical findings (about 4% of Hub datasets have such features).
- An empty `fps` is critical, and reports no longer crash when it is missing.
- New: `counts.episodes_not_in_metadata` / `counts.metadata_episodes_missing`, `values.empty_channel` (a never-finite channel is reported once instead of making every episode critical), `episodes.no_motion` (a dataset that never moves), and `episodes.spikes_systematic` (a channel that "glitches" in most episodes is reported once and no longer empties the usable-episode filter).
- Idle episodes are compared with episodes of the same task.
- Reports list what was not checked and why.
- `--max-frames` reads whole episodes up to the budget, even from a single large file, and reports it as an INFO note instead of a warning.

**Scores**
- Without `observation.state`, actions are no longer compared with themselves; DemInf-lite and consistency need another observation to condition on.
- Never-finite channels, episodes with an unusual action/state width, and datasets with fewer than 20 scoreable frames no longer crash `rank` or `scorecard`.
- KSG counts marginal neighbours strictly, as in Kraskov et al.'s algorithm 1.
- `rdq rank` shows check failures instead of a "minority strategy" note for broken episodes, writes strict JSON, and labels `--keep-top` experimental.

**Licences and passport**
- The most restrictive upstream term wins across multiple sources, and each source's severity is capped by its own confidence and evidence.
- Evidence kinds: `card-source`, `card-link` (only in a derivation context), `repo-id`, `card-mention`, `publisher`. Generic repo-name matches are capped at warning; publisher uploads are informational.
- New status `stricter-than-upstream`; the passport keeps restrictions a publisher added (the concluded licence is the conjunction).
- Fixed patterns that matched unrelated ids (`cambridge_v2` as BridgeData V2, Unitree Z1 as G1).
- Passport: a Croissant record set over the frame index columns, no local paths, valid SPDX LicenseRef ids, more HF licence tags mapped to SPDX.

**After a second review**
- A never-finite channel is dropped from action and state together, so the sync check keeps running.
- `episodes.no_motion` is scale-free and looks at the state (and absolute-position actions), so a frozen stream with sensor noise is caught; a whole task that barely moves compared with the other tasks is flagged as idle.
- `episodes.spikes_systematic` needs 8 or more episodes and is a dataset-level warning.
- `values.empty_feature`: an action or state with no finite values at all is critical.
- Licence findings are critical only when the card declares the source (`source_datasets`, `license_link`) or two independent signals agree; a single signal is at most a warning. Mentions in citation context (pretrained encoders, benchmarks, formats) are ignored, and only derivation evidence sets the concluded terms. New statuses `publisher-upload` and verdict "no upstream data licence".

- The sync check also runs when action and state have different widths, on the channels whose declared names match (at least three). About 10% of Hub datasets have different widths with matching names.

- From the first real-data validation run: angles that wrap at +-pi (Euler angles) are unwrapped before the glitch check, which removed most glitch flags on RoboCOIN dual-arm data; no-motion is judged per channel, so noisy velocity or effort channels in a wide state no longer mark a moving robot as frozen.

**Evidence**
- Hub summary separates publisher uploads from traced conversions, reports match evidence, and no longer lists dataset ids.
- Benchmark confidence intervals are computed over seeds.

## 0.2.0 (2026-10-12)

**Licence and provenance**
- Upstream licence knowledge base (`rdq/data/upstream_licences.json`): 65 public robot datasets with terms checked against primary sources, and a confidence level.
- Declared-vs-upstream assessment: `consistent`, `relabelled`, `upstream-conflict`, `restricted-redistribution`, `no-upstream-grant`, `review`, `missing`. Each match records its evidence: card link, repo name or card mention.
- `rdq passport`: Croissant 1.1 + RAI + PROV-O JSON-LD (validates with `mlcroissant`), an SPDX 3.0 export and a Markdown datasheet. Owner-only facts come from an answers file.

**Integrity checks**
- Action/state lag is now estimated from velocities, so desync is detectable in steady motion. The check runs on episodes longer than `lag_max + 10` frames.
- The glitch threshold is robust when glitches exceed 1% of frames.
- Optional camera checks with `--video`: frozen, black, blurry and undecodable footage.
- `rdq check owner/name` fetches a Hub dataset's tables and card.
- `rdq check-mcap` audits MCAP recordings (ROS 2 JointState, Float*MultiArray or JSON), one file per episode, with the signal-level checks, so vendor deliveries can be checked before conversion.

**Episode scores**
- `rdq rank`: DemInf-lite, kNN consistency with minority-strategy detection, smoothness (HFR, LDLJ), the published spectral metric as a baseline, hesitation, gripper cycles, final-state outliers, near-duplicates and openpi-style idle trimming. The composite is the mean rank of DemInf-lite and consistency, with a length-confound warning.
- `rdq scorecard`: quality per collector, operator, session or task.

**Evidence and tooling**
- `experiments/curation_benchmark.py` covers structural faults vs operator skill against oracle, random, length, spectral, loss-based and rule-based selection. `experiments/robomimic_mh.py` is a natural-noise benchmark.
- CI with a false-alarm test, a manual benchmarks workflow, a Hugging Face Space app, and a synthetic sample vendor delivery.

## 0.1.0 (2026-10-11)
- First release: rule-based integrity checks, licence verdict for the default-template card, hub scan and audit, HTML/JSON reports, toy experiment.
