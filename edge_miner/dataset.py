"""Read nuScenes keyframes and derive weak pedestrian-entry labels."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def read_table(root, name):
    with (root / f"{name}.json").open() as source:
        return json.load(source)


def index(root, name):
    return {row["token"]: row for row in read_table(root, name)}


def yaw(quaternion):
    w, x, y, z = quaternion
    if not np.isclose(w*w + x*x + y*y + z*z, 1, atol=0.001):
        raise ValueError("Invalid ego rotation quaternion")
    return np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))


def ego_coordinates(point, pose):
    dx, dy = np.asarray(point[:2]) - pose["translation"][:2]
    angle = yaw(pose["rotation"])
    return np.array([np.cos(angle)*dx + np.sin(angle)*dy,
                     -np.sin(angle)*dx + np.cos(angle)*dy])


def entry_event(frames, half_width=1.75, near=3.0, far=25.0):
    """Find an observed lateral entry in the first frame's fixed ego coordinates."""
    first_pose = frames[0]["pose"]
    hard_negative = False
    for previous, current in zip(frames, frames[1:]):
        shared_tracks = previous["tracks"].keys() & current["tracks"].keys()
        for track in sorted(shared_tracks):
            before = ego_coordinates(previous["tracks"][track], first_pose)
            after = ego_coordinates(current["tracks"][track], first_pose)
            if not (near <= before[0] <= far and near <= after[0] <= far):
                continue
            if abs(before[1]) > half_width and abs(after[1]) <= half_width:
                return 1, "lateral_entry", current["timestamp"], track
            if half_width < abs(after[1]) <= half_width + 2:
                hard_negative = True
    return 0, "near_corridor" if hard_negative else "background", None, None


def speed_series(frames, reference):
    """Estimate horizontal ego speed between camera keyframes."""
    values = []
    for left, right in zip(frames, frames[1:]):
        elapsed = (right["timestamp"] - left["timestamp"]) / 1e6
        if not 0 < elapsed <= 0.8:
            continue
        distance = np.linalg.norm(np.subtract(
            right["pose"]["translation"][:2], left["pose"]["translation"][:2]
        ))
        midpoint = (left["timestamp"] + right["timestamp"]) / 2
        values.append({
            "relative_seconds": round((midpoint - reference) / 1e6, 3),
            "speed_m_s": round(float(distance / elapsed), 3),
        })
    return values


def load_clips(data_root, version, window=4, stride=4):
    if window < 2 or stride < 1:
        raise ValueError("Window must be at least 2 and stride must be positive.")
    metadata = data_root / version
    sensors = index(metadata, "sensor")
    calibrations = index(metadata, "calibrated_sensor")
    poses = index(metadata, "ego_pose")
    instances = index(metadata, "instance")
    categories = index(metadata, "category")
    samples = index(metadata, "sample")
    cameras = {}
    tracks = defaultdict(dict)
    stats = Counter()

    for frame in read_table(metadata, "sample_data"):
        calibration = calibrations[frame["calibrated_sensor_token"]]
        if frame["is_key_frame"] and sensors[calibration["sensor_token"]]["channel"] == "CAM_FRONT":
            cameras[frame["sample_token"]] = frame

    for annotation in read_table(metadata, "sample_annotation"):
        track = annotation["instance_token"]
        category = categories[instances[track]["category_token"]]["name"]
        if category.startswith("human.pedestrian.") and np.isfinite(annotation["translation"]).all():
            tracks[annotation["sample_token"]][track] = annotation["translation"]

    clips = []
    for scene in read_table(metadata, "scene"):
        token = scene["first_sample_token"]
        frames = []
        while token:
            sample = samples[token]
            frame = cameras.get(token)
            if frame is None or not (data_root / frame["filename"]).is_file():
                stats["missing_camera_frame"] += 1
                frames.append(None)
            else:
                calibration = calibrations[frame["calibrated_sensor_token"]]
                pose = poses[frame["ego_pose_token"]]
                intrinsics = np.asarray(calibration["camera_intrinsic"])
                valid = (
                    intrinsics.shape == (3, 3) and np.isfinite(intrinsics).all()
                    and intrinsics[0, 0] > 0 and intrinsics[1, 1] > 0
                    and np.isfinite(pose["translation"]).all()
                    and np.isclose(np.linalg.norm(pose["rotation"]), 1, atol=0.001)
                    and abs(frame["timestamp"] - sample["timestamp"]) <= 100_000
                )
                if valid:
                    frames.append({
                        "filename": frame["filename"], "timestamp": frame["timestamp"],
                        "pose": pose, "tracks": tracks[token],
                    })
                else:
                    stats["invalid_camera_metadata"] += 1
                    frames.append(None)
            token = sample["next"]

        for start in range(0, len(frames) - window + 1, stride):
            clip = frames[start:start + window]
            if any(frame is None for frame in clip):
                stats["skipped_incomplete_clip"] += 1
                continue
            times = [frame["timestamp"] for frame in clip]
            if any(not 0 < right - left <= 800_000 for left, right in zip(times, times[1:])):
                stats["skipped_timestamp_gap"] += 1
                continue
            label, reason, event, pedestrian = entry_event(clip)
            context = [frame for frame in frames[max(0, start - 2):start + window + 2] if frame]
            clips.append({
                "clip_id": f"{scene['name']}-{start:04d}", "scene": scene["name"],
                "group": scene["log_token"], "label": label, "label_reason": reason,
                "event_timestamp_us": event, "pedestrian_instance": pedestrian,
                "frames": [frame["filename"] for frame in clip],
                "timestamps_us": times,
                "ego_speed": speed_series(context, event if event is not None else times[-1]),
            })
    stats["clips"] = len(clips)
    stats["positive_clips"] = sum(clip["label"] for clip in clips)
    return clips, dict(stats)
