# Urban Edge Case Miner

Urban Edge Case Miner ranks front-camera clips for review when a pedestrian appears to enter a corridor ahead of an autonomous vehicle. It builds weak labels from recorded 3D tracks, trains image-based rankers, and exports the highest-ranked held-out clips for human review.

This is an offline portfolio project for autonomous-vehicle data mining. It uses public recorded driving data or a synthetic fixture and makes no vehicle-control decisions.

## Results on nuScenes Mini

The experiment used 69 training clips and 30 held-out clips, split by recording log. The training split contained 2 geometry-labeled pedestrian entries and the held-out split contained 4. Each model ranked the same 30 held-out clips. The top-10 budget simulates a reviewer who can inspect only 10 clips.

![Two charts showing geometry-labeled clips retrieved in the top 10 and the DINOv2 visual-audit precision ranges](docs/nuscenes-mini-results.png)

| Image features | Clip features | Geometry-labeled hits in top 10 | Proxy precision@10 | Proxy average precision |
|---|---|---:|---:|---:|
| Pixels | Single frame | 0 of 4 | 0% | 0.128 |
| Pixels | Multi-frame | 0 of 4 | 0% | 0.111 |
| DINOv2 Small | Single frame | 4 of 4 | 40% | 0.412 |
| DINOv2 Small | Multi-frame | 3 of 4 | 30% | 0.263 |

The single-frame DINOv2 ranker surfaced all four geometry-labeled test clips in its top 10. Both pixel rankers surfaced zero. The multi-frame DINOv2 ranker surfaced three.

### Frame-based audit

The union of both DINOv2 top-10 lists contained 12 unique clips. A frame-based audit found 3 probable entries, 8 clips with no visible entry, and 1 uncertain clip. A probable entry means that a pedestrian appeared to move into the vehicle's forward path in the camera sequence. Exact 3D corridor boundaries were unavailable in this review.

| DINOv2 features | Probable entries in top 10 | Uncertain | Audited precision@10 |
|---|---:|---:|---:|
| Single frame | 3 | 1 | 30%–40% |
| Multi-frame | 2 | 1 | 20%–30% |

The precision range treats the uncertain clip as negative at the lower bound and positive at the upper bound. All three probable entries came from one scene. These results describe one small held-out split, with visual review limited to the DINOv2 review queue.

## Quick start

Use Python 3.11 or 3.12. The synthetic demo runs on a laptop with no GPU, dataset account, or model download.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m edge_miner make-demo --data data/demo
python -m edge_miner run --data data/demo --version synthetic \
  --backend pixels --out runs/demo --k 5
python -m unittest discover -s tests -v
```

Open `runs/demo/review.html` in your browser. On macOS you can run `open runs/demo/review.html`. Keep the generated images in place so the report can display them.

The synthetic fixture has 12 mock recording logs and 36 clips. With the default seed there are 24 training clips and 12 test clips. The synthetic run checks the pipeline and report. Its scores are fixture results and carry no evidence about real-world model performance.

## Run on nuScenes Mini

1. Download **v1.0 Mini** from the [official nuScenes download page](https://www.nuscenes.org/download). Follow the dataset's access and usage terms. Extract it to `data/nuscenes/` so that `data/nuscenes/v1.0-mini/scene.json` and `data/nuscenes/samples/CAM_FRONT/` exist. The project reads the [nuScenes tables](https://www.nuscenes.org/nuscenes#data-format) directly.
2. Validate the dataset and the group split with the inexpensive pixel baseline before downloading weights.

   ```bash
   python -m edge_miner run --data data/nuscenes --version v1.0-mini \
     --backend pixels --out runs/nuscenes-pixels --k 10
   ```

3. Install the optional vision dependencies and run the DINOv2 experiment.

   ```bash
   python -m pip install -r requirements-vision.txt
   python -m edge_miner run --data data/nuscenes --version v1.0-mini \
     --backend dinov2 --device cpu --out runs/nuscenes-dinov2 --k 10
   ```

   The first vision run downloads [DINOv2 Small](https://huggingface.co/facebook/dinov2-small). Use `--device cuda` with a compatible CUDA PyTorch installation. Reduce `--batch-size` if memory is tight. The local cache is shared across runs and keyed by image contents and encoder name. Choose a new `--out` directory for each run.

Mini is a small development subset. Inspect the saved class counts before interpreting results. A one-class training split stops the run and leaves its manifest and split statistics available. A one-class test split reports no average precision. For a more meaningful experiment, add recording logs, lock the evaluation split, and audit enough candidate clips to support the comparison.

## How it works

1. **Sensor intake.** Join sample, camera, calibration, ego-pose, and pedestrian annotation records. Check camera intrinsics, ego rotation and position, camera-to-sample timestamp offset, and gaps between consecutive keyframes. Skip incomplete windows and record the counts.
2. **Weak event labels.** Place the corridor 3 to 25 meters forward with a half-width of 1.75 meters. Hold it fixed in the first camera keyframe's ego coordinate frame. Label a clip when the same annotated pedestrian is observed to move laterally from outside to inside the corridor in consecutive frames. Separately tag near-corridor negatives. These thresholds define a proxy for a crossing. The corridor ignores lane geometry, camera visibility and planned vehicle motion.
3. **Rankers.** Use frozen DINOv2 Small embeddings in PyTorch. Fit two logistic regression models with training-only feature scaling. The baseline uses the last frame. The multi-frame model uses the last frame, average embedding, and difference between last and first embeddings. Camera images are the only ranker inputs. Both models score an already recorded clip.
4. **Evaluation.** Split by recording log, which keeps related scenes and their windows on the same side of the split. Compare average precision and the count of positives retrieved at the same review budget. Treat these initial metrics as agreement with the geometry proxy.
5. **Ego behavior.** Estimate horizontal speed from ego-pose displacement around the event. Use the series for descriptive review. The project makes no causal claims about braking.

## Review a run

| File | Use |
|---|---|
| `manifest.json` | Clip frames, timestamps, scenes, weak labels, and event metadata |
| `data_quality.json` | Missing or invalid camera inputs and skipped clips |
| `split.json` | Training and test logs, scenes, and class counts |
| `metrics.json` | Proxy-label metrics, run settings, and elapsed time |
| `ranking.csv` | Held-out scores and ranks for both models |
| `review.html` | Frame strips for the union of both models' top-K clips |
| `review_queue.csv` | Review sheet with blank decision fields |
| `ego_speed.json` | Estimated speed series for held-out proxy-positive clips |

Copy the review queue before editing it. Use the frame strips to enter `1` for visible probable corridor entry, `0` for no visible entry, and `uncertain` when the frames are insufficient. Review by clip ID and leave the proxy labels and scores closed while making your decisions. Add notes for near-misses, occlusion, and turns.

```bash
cp runs/nuscenes-dinov2/review_queue.csv runs/nuscenes-dinov2/reviewed.csv
# Fill verified_label in reviewed.csv, then run:
python -m edge_miner audit --run runs/nuscenes-dinov2 \
  --labels runs/nuscenes-dinov2/reviewed.csv
```

The audit writes `audit_metrics.json` with verified hits and a precision range that accounts for unreviewed or uncertain clips. When every decision is resolved the bounds coincide. This audit covers precision within the two review queues. It cannot estimate recall over the rest of the dataset.

## What to show in an interview

- Compare the two rankers at the same review budget. Share real metrics only after running the real dataset and report both the denominator and unresolved count.
- Walk through a hard negative or false positive. Use its frame strip and note what camera appearance, incomplete tracks, or the fixed corridor got wrong.

## Publish to GitHub

Create an empty repository named `urban-edge-case-miner` in GitHub. Run these commands from the extracted project directory and replace `YOUR_USERNAME`:

```bash
git init
git add .
git commit -m "Add Urban Edge Case Miner"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/urban-edge-case-miner.git
git push -u origin main
```

The archive includes source code, the synthetic data generator, tests, and CI. Keep downloaded datasets, model caches, experiment runs, and extracted nuScenes frame images out of Git. Refer to the [nuScenes terms of use](https://www.nuscenes.org/terms-of-use) before publishing any clips or screenshots.

## References

- Caesar et al., [nuScenes: A Multimodal Dataset for Autonomous Driving](https://arxiv.org/abs/1903.11027)
- Oquab et al., [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193)
