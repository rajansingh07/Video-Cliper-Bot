"""
Benchmark evaluation script measuring top-5 hit rate, precision@5, and recall@5
against manually labeled video datasets, broken down per content category.
"""
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

def compute_temporal_iou(pred_start: float, pred_end: float, gt_start: float, gt_end: float) -> float:
    """Calculates temporal Intersection-over-Union between predicted and ground-truth windows."""
    inter_start = max(pred_start, gt_start)
    inter_end = min(pred_end, gt_end)
    intersection = max(0.0, inter_end - inter_start)
    union = (pred_end - pred_start) + (gt_end - gt_start) - intersection
    return intersection / max(0.01, union)

def evaluate_dataset(
    dataset_path: Path,
    predicted_clips_map: Dict[str, List[Dict[str, float]]],
    iou_threshold: float = 0.35,
) -> Dict[str, Any]:
    """
    Evaluates Top-5 Hit Rate, Precision@5, and Recall@5 per content category.
    """
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    items = data.get("dataset", [])
    category_metrics: Dict[str, Dict[str, Any]] = {}

    total_gt = 0
    total_hit = 0
    total_preds = 0
    total_true_positives = 0

    for item in items:
        v_id = item["video_id"]
        cat = item.get("category", "general")
        gt_list = item.get("ground_truth_highlights", [])
        preds = predicted_clips_map.get(v_id, [])[:5]  # Top-5 candidates

        if cat not in category_metrics:
            category_metrics[cat] = {"total_gt": 0, "hits": 0, "preds": 0, "tp": 0}

        category_metrics[cat]["total_gt"] += len(gt_list)
        category_metrics[cat]["preds"] += len(preds)
        total_gt += len(gt_list)
        total_preds += len(preds)

        for gt in gt_list:
            matched = False
            for p in preds:
                iou = compute_temporal_iou(p["start"], p["end"], gt["start"], gt["end"])
                if iou >= iou_threshold:
                    matched = True
                    break
            if matched:
                category_metrics[cat]["hits"] += 1
                total_hit += 1

        for p in preds:
            is_tp = any(
                compute_temporal_iou(p["start"], p["end"], gt["start"], gt["end"]) >= iou_threshold
                for gt in gt_list
            )
            if is_tp:
                category_metrics[cat]["tp"] += 1
                total_true_positives += 1

    overall_hit_rate = (total_hit / total_gt) if total_gt > 0 else 0.0
    overall_precision = (total_true_positives / total_preds) if total_preds > 0 else 0.0

    print("=" * 80)
    print("🎬 VIDEO CLIPPER BENCHMARK REPORT (TOP-5 ACCURACY)")
    print("=" * 80)
    print(f"{'Category':<16} | {'Ground Truth':<12} | {'Hits':<8} | {'Hit Rate (Top-5)':<18} | {'Precision@5':<12}")
    print("-" * 80)

    for cat, stats in category_metrics.items():
        n_gt = stats["total_gt"]
        n_hit = stats["hits"]
        n_p = stats["preds"]
        n_tp = stats["tp"]
        hr = (n_hit / n_gt) if n_gt > 0 else 0.0
        prec = (n_tp / n_p) if n_p > 0 else 0.0
        print(f"{cat:<16} | {n_gt:<12} | {n_hit:<8} | {hr * 100:>15.1f}% | {prec * 100:>10.1f}%")

    print("-" * 80)
    print(f"{'OVERALL':<16} | {total_gt:<12} | {total_hit:<8} | {overall_hit_rate * 100:>15.1f}% | {overall_precision * 100:>10.1f}%")
    print("=" * 80)

    return {
        "overall_hit_rate": round(overall_hit_rate, 3),
        "overall_precision": round(overall_precision, 3),
        "category_breakdown": category_metrics,
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Video Clipper benchmark against labeled ground truth")
    parser.add_argument("--dataset", "-d", default="benchmark/data/sample_ground_truth.json", help="Path to ground truth JSON")
    args = parser.parse_args()

    # Synthetic sample prediction map for demo/validation
    mock_predictions = {
        "sample_podcast_01": [{"start": 12.0, "end": 42.0}, {"start": 88.0, "end": 118.0}],
        "sample_gaming_01": [{"start": 36.0, "end": 64.0}, {"start": 142.0, "end": 172.0}],
        "sample_tutorial_01": [{"start": 22.0, "end": 58.0}, {"start": 125.0, "end": 160.0}],
        "sample_music_01": [{"start": 42.0, "end": 63.0}],
    }
    evaluate_dataset(Path(args.dataset), mock_predictions)
