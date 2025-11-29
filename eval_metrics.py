import argparse
import os
import csv
import torch
from torch.utils.data import DataLoader, random_split
from dataset_loader import ISICDataset
from model_unetpp import build_unetpp
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate segmentation model metrics")
    parser.add_argument("--img-dir", type=str, required=True, help="Path to images")
    parser.add_argument("--mask-dir", type=str, required=True, help="Path to masks")
    parser.add_argument("--model-path", type=str, default="./outputs/unetpp_isic.pth", help="Model state dict")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for DataLoader")
    parser.add_argument("--subset", type=int, default=None, help="Limit dataset to first N images (for quick tests)")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu (auto-detect if not set)")
    parser.add_argument("--csv-out", type=str, default=None, help="Optional CSV path to save per-image metrics")
    return parser.parse_args()


def dice_score_np(pred, target, eps=1e-7):
    pred = pred.astype(np.uint8)
    target = target.astype(np.uint8)
    intersection = (pred & target).sum()
    return (2. * intersection + eps) / (pred.sum() + target.sum() + eps)


def iou_score_np(pred, target, eps=1e-7):
    pred = pred.astype(np.uint8)
    target = target.astype(np.uint8)
    intersection = (pred & target).sum()
    union = (pred | target).sum()
    return (intersection + eps) / (union + eps)


def pixel_accuracy_np(pred, target):
    pred = pred.astype(np.uint8)
    target = target.astype(np.uint8)
    correct = (pred == target).sum()
    total = pred.size
    return correct / total


def precision_recall_f1(pred, target, eps=1e-7):
    pred = pred.astype(np.uint8)
    target = target.astype(np.uint8)
    tp = (pred & target).sum()
    fp = (pred & (1 - target)).sum()
    fn = ((1 - pred) & target).sum()
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    f1 = (2 * precision * recall + eps) / (precision + recall + eps)
    return precision, recall, f1


def evaluate(args):
    device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")

    dataset = ISICDataset(args.img_dir, args.mask_dir)
    if args.subset is not None:
        dataset.images = dataset.images[:args.subset]
    print(f"Using {len(dataset)} images for evaluation")

    # 70/30 split -> keep only validation half
    train_size = int(0.7 * len(dataset))
    val_size = len(dataset) - train_size
    _, val_ds = random_split(dataset, [train_size, val_size])

    loader = DataLoader(val_ds, batch_size=args.batch_size)

    model = build_unetpp().to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()

    metrics_accum = {
        "dice": [],
        "iou": [],
        "accuracy": [],
        "precision": [],
        "recall": [],
        "f1": [],
    }

    rows = []
    with torch.no_grad():
        for batch_idx, (imgs, masks) in enumerate(loader):
            imgs, masks = imgs.to(device), masks.to(device)
            preds = torch.sigmoid(model(imgs))
            preds = (preds > 0.5).cpu().numpy().astype(np.uint8)
            masks = masks.cpu().numpy().astype(np.uint8)

            # per-image metrics
            for i in range(preds.shape[0]):
                p = preds[i, 0]
                t = masks[i, 0]
                dice = dice_score_np(p, t)
                iou = iou_score_np(p, t)
                acc = pixel_accuracy_np(p, t)
                precision, recall, f1 = precision_recall_f1(p, t)

                metrics_accum["dice"].append(dice)
                metrics_accum["iou"].append(iou)
                metrics_accum["accuracy"].append(acc)
                metrics_accum["precision"].append(precision)
                metrics_accum["recall"].append(recall)
                metrics_accum["f1"].append(f1)

                rows.append({
                    "image_index": len(rows),
                    "dice": dice,
                    "iou": iou,
                    "accuracy": acc,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                })

    # Summary stats
    print("\n📊 Evaluation Summary:")
    for k, v in metrics_accum.items():
        arr = np.array(v)
        print(f"{k.title():10}: Mean={arr.mean():.4f}, Std={arr.std():.4f}, Median={np.median(arr):.4f}")

    if args.csv_out:
        os.makedirs(os.path.dirname(args.csv_out), exist_ok=True)
        with open(args.csv_out, "w", newline="") as csvfile:
            fieldnames = ["image_index", "dice", "iou", "accuracy", "precision", "recall", "f1"]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
        print(f"Saved per-image metrics to: {args.csv_out}")


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)
