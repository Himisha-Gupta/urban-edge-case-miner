"""Write local review artifacts and score manually audited top results."""

import csv
import json
import os
from html import escape
from pathlib import Path
from urllib.parse import quote


REVIEW_FIELDS = [
    "clip_id", "scene", "single_frame_rank", "multi_frame_rank",
    "verified_label", "reviewer_notes",
]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def write_csv(path, fields, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_report(out, root, clips, scores, k):
    ranking = []
    review = []
    cards = []
    for clip in clips:
        clip_id = clip["clip_id"]
        ranks = {name: values[clip_id]["rank"] for name, values in scores.items()}
        ranking.append({
            "clip_id": clip_id, "scene": clip["scene"], "weak_label": clip["label"],
            "label_reason": clip["label_reason"],
            **{f"{name}_rank": rank for name, rank in ranks.items()},
            **{f"{name}_score": values[clip_id]["score"] for name, values in scores.items()},
        })
        if min(ranks.values()) > k:
            continue
        review.append({
            "clip_id": clip_id, "scene": clip["scene"],
            **{f"{name}_rank": rank for name, rank in ranks.items()},
        })
        images = []
        for index, frame in enumerate(clip["frames"], start=1):
            url = escape(quote(os.path.relpath(root / frame, out)), quote=True)
            images.append(f'<a href="{url}"><img src="{url}" alt="Frame {index}" loading="lazy"></a>')
        cards.append(f'<article><h2>{escape(clip_id)}</h2>{"".join(images)}</article>')

    write_csv(out / "ranking.csv", list(ranking[0]), ranking)
    write_csv(out / "review_queue.csv", REVIEW_FIELDS, review)
    write_json(out / "ego_speed.json", [
        {"clip_id": clip["clip_id"], "event_timestamp_us": clip["event_timestamp_us"],
         "speed": clip["ego_speed"]}
        for clip in clips if clip["label"]
    ])
    (out / "review.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>Urban Edge Case Miner review</title>'
        '<style>body{font:1rem system-ui;margin:2rem;color:#172334;background:#f4f7fa}'
        'article{padding:1rem;margin:1rem 0;background:white;border:1px solid #d5dee8}'
        'img{width:min(22vw,280px);height:auto;margin-right:.4rem}</style>'
        '<h1>Held-out clips for review</h1>'
        '<p>Open any frame for a closer look. Record your decisions by clip ID in the review CSV.</p>'
        + "".join(cards) + '</html>'
    )


def audit(run_dir: Path, labels_path: Path):
    with labels_path.open(newline="") as source:
        reviewed = list(csv.DictReader(source))
    ids = [row["clip_id"] for row in reviewed]
    if len(ids) != len(set(ids)):
        raise ValueError("Review CSV contains duplicate clip IDs.")
    if any(row["verified_label"] not in {"0", "1", "", "uncertain"} for row in reviewed):
        raise ValueError("Use 0, 1, uncertain or blank in verified_label.")
    decisions = {row["clip_id"]: row["verified_label"] for row in reviewed}
    with (run_dir / "review_queue.csv").open(newline="") as source:
        queue = list(csv.DictReader(source))
    if set(decisions) != {row["clip_id"] for row in queue}:
        raise ValueError("Clip IDs in the filled review CSV must match the original queue.")
    k = json.loads((run_dir / "metrics.json").read_text())["requested_k"]
    results = {}
    for model in ("single_frame", "multi_frame"):
        top = [decisions[row["clip_id"]] for row in queue if int(row[f"{model}_rank"]) <= k]
        hits = top.count("1")
        unresolved = top.count("") + top.count("uncertain")
        results[model] = {
            "retrieved": len(top), "verified_hits": hits, "unresolved": unresolved,
            "precision_lower_bound": hits / len(top),
            "precision_upper_bound": (hits + unresolved) / len(top),
        }
    write_json(run_dir / "audit_metrics.json", results)
    return results
