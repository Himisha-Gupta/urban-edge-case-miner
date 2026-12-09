"""Create deterministic synthetic scenes in the nuScenes table format."""

import json
from collections import defaultdict

from PIL import Image, ImageDraw


def make_demo(root):
    metadata = root / "synthetic"
    images = root / "samples" / "CAM_FRONT"
    metadata.mkdir(parents=True, exist_ok=True)
    images.mkdir(parents=True, exist_ok=True)
    tables = defaultdict(list)
    tables["sensor"].append({"token": "front", "channel": "CAM_FRONT"})
    tables["calibrated_sensor"].append({
        "token": "camera", "sensor_token": "front",
        "camera_intrinsic": [[100, 0, 80], [0, 100, 48], [0, 0, 1]],
    })
    tables["category"].append({"token": "person", "name": "human.pedestrian.adult"})
    for scene in range(12):
        name = f"demo-{scene:02d}"
        tables["scene"].append({
            "name": name, "log_token": name, "first_sample_token": f"{name}-0",
        })
        for clip, lateral in enumerate(([3.1, 2.4, 1.6, 0.8], [3.1, 2.8, 2.5, 2.2],
                                        [-4.2, -4.1, -4.0, -3.9])):
            track = f"{name}-track-{clip}"
            tables["instance"].append({"token": track, "category_token": "person"})
            for offset, position in enumerate(lateral):
                number = clip * 4 + offset
                token = f"{name}-{number}"
                timestamp = number * 500_000
                path = f"samples/CAM_FRONT/{token}.png"
                ego_x = number * (0.45 + 0.03 * scene)
                tables["sample"].append({
                    "token": token, "timestamp": timestamp,
                    "next": f"{name}-{number + 1}" if number < 11 else "",
                })
                tables["sample_data"].append({
                    "sample_token": token, "is_key_frame": True, "timestamp": timestamp,
                    "calibrated_sensor_token": "camera", "ego_pose_token": token,
                    "filename": path,
                })
                tables["ego_pose"].append({
                    "token": token, "translation": [ego_x, 0, 0], "rotation": [1, 0, 0, 0],
                })
                tables["sample_annotation"].append({
                    "sample_token": token, "instance_token": track,
                    "translation": [ego_x + 10, position, 0],
                })
                image = Image.new("RGB", (160, 96), (145 + scene, 176, 195))
                draw = ImageDraw.Draw(image)
                draw.polygon([(60, 40), (100, 40), (155, 96), (5, 96)], fill=(67, 67, 71))
                center = 80 - int(position * 9) + scene % 3
                draw.rectangle((center - 3, 49, center + 3, 66), fill=(244, 93, 61))
                image.save(root / path)
    for name, records in tables.items():
        (metadata / f"{name}.json").write_text(json.dumps(records))
