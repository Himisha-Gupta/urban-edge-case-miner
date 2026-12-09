import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from edge_miner.dataset import ego_coordinates, load_clips
from edge_miner.demo import make_demo


class PipelineTests(unittest.TestCase):
    def test_ego_rotation(self):
        pose = {"translation": [5, 8, 0], "rotation": [2**-0.5, 0, 0, 2**-0.5]}
        x, y = ego_coordinates([5, 18, 0], pose)
        self.assertAlmostEqual(x, 10)
        self.assertAlmostEqual(y, 0)

    def test_missing_frame_does_not_join_neighbors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_demo(root)
            (root / "samples/CAM_FRONT/demo-00-1.png").unlink()
            clips, quality = load_clips(root, "synthetic")
            self.assertEqual(quality["missing_camera_frame"], 1)
            self.assertEqual(quality["skipped_incomplete_clip"], 1)
            self.assertEqual(quality["positive_clips"], 11)
            self.assertNotIn("demo-00-0000", {clip["clip_id"] for clip in clips})

    def test_cli_ranks_and_audits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, out, cache = root / "data", root / "run", root / "cache"
            make_demo(data)
            command = [sys.executable, "-m", "edge_miner"]
            options = [
                "--data", str(data), "--version", "synthetic", "--backend", "pixels",
                "--cache", str(cache), "--k", "5",
            ]
            subprocess.run(command + ["run", "--out", str(out)] + options,
                           check=True, capture_output=True, text=True)
            metrics = json.loads((out / "metrics.json").read_text())
            self.assertEqual(metrics["dataset"], "synthetic")
            self.assertFalse(set(metrics["split"]["train"]["logs"])
                             & set(metrics["split"]["test"]["logs"]))
            self.assertEqual(metrics["models"]["multi_frame"]["reviewed"], 5)
            self.assertTrue((out / "review.html").is_file())
            self.assertEqual(metrics["unique_images"], 144)

            # Exercise a second run using the populated cache.
            rerun = root / "rerun"
            subprocess.run(command + ["run", "--out", str(rerun)] + options,
                           check=True, capture_output=True, text=True)
            self.assertEqual((out / "ranking.csv").read_bytes(),
                             (rerun / "ranking.csv").read_bytes())

            manifest = json.loads((out / "manifest.json").read_text())
            labels = {clip["clip_id"]: clip["label"] for clip in manifest}
            with (out / "review_queue.csv").open(newline="") as source:
                reader = csv.DictReader(source)
                fields = reader.fieldnames
                reviewed = list(reader)
            filled = root / "reviewed.csv"
            with filled.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for row in reviewed:
                    row["verified_label"] = str(labels[row["clip_id"]])
                    writer.writerow(row)
            subprocess.run(command + ["audit", "--run", str(out), "--labels", str(filled)],
                           check=True, capture_output=True, text=True)
            audited = json.loads((out / "audit_metrics.json").read_text())
            self.assertEqual(audited["single_frame"]["unresolved"], 0)
            self.assertEqual(audited["single_frame"]["precision_lower_bound"],
                             metrics["models"]["single_frame"]["precision_at_k"])
