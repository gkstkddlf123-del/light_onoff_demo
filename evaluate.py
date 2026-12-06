"""
선정된 모델을 test 데이터로 자세히 평가한다.
 - 혼동행렬, 분류 리포트
 - 일반 / hard(자연광·반사광) 이미지별 정확도
 - 틀린 이미지 모아보기, hard 이미지 Grad-CAM (모델이 어디를 보고 판단했는지)

실행 예)  python evaluate.py --ckpt checkpoints/best.pth
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

from common import (CLASSES, GradCAM, cam_overlay, get_cam_layer, get_device,
                    get_transforms, load_checkpoint, predict_probs)


def grid(items, path, title, ncol=6):
    if not items:
        return
    n = len(items); nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.4 * ncol, 2.6 * nrow))
    for ax in np.array(axes).reshape(-1):
        ax.axis("off")
    for ax, (img, cap) in zip(np.array(axes).reshape(-1), items):
        ax.imshow(img); ax.set_title(cap, fontsize=8)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/best.pth")
    ap.add_argument("--csv", default="data/labels.csv")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="results")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    device = get_device()
    net, ckpt = load_checkpoint(args.ckpt, device)
    print(f"모델: {ckpt['arch']} ({ckpt['mode']})")

    df = pd.read_csv(args.csv)
    df = df[df["split"] == args.split].reset_index(drop=True)
    probs = []
    for i in range(0, len(df), 32):
        ims = [Image.open(p) for p in df["path"][i:i + 32]]
        probs.append(predict_probs(net, ims, device))
    df["prob_on"] = np.concatenate(probs)
    df["pred"] = (df["prob_on"] >= args.threshold).astype(int)
    df["correct"] = df["pred"] == df["label"]
    df.to_csv(os.path.join(args.out, f"predictions_{args.split}.csv"), index=False)

    print("\n[분류 리포트]")
    print(classification_report(df["label"], df["pred"], target_names=CLASSES, digits=4, zero_division=0))
    print("[상황별 정확도]")
    print(df.groupby(df["hard"].map({0: "normal", 1: "hard"}))["correct"].agg(["mean", "count"]))
    if "nolamp" in df:
        print("\n[조명 보임 / 안 보임 정확도]")
        print(df.groupby(df["nolamp"].map({0: "lamp visible", 1: "no lamp"}))["correct"].agg(["mean", "count"]))
    print("\n[장소별 정확도]")
    print(df.groupby("place")["correct"].agg(["mean", "count"]))

    cm = confusion_matrix(df["label"], df["pred"], labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    for (r, c), v in np.ndenumerate(cm):
        ax.text(c, r, str(v), ha="center", va="center", fontsize=14)
    ax.set_xticks([0, 1]); ax.set_xticklabels(CLASSES); ax.set_yticks([0, 1]); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Confusion matrix")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "confusion_matrix.png"), dpi=100); plt.close(fig)

    wrong = df[~df["correct"]].head(24)
    grid([(Image.open(r.path).convert("RGB"),
           f"T:{CLASSES[r.label]} P:{CLASSES[r.pred]} {r.prob_on:.2f}{' H' if r.hard else ''}")
          for r in wrong.itertuples()],
         os.path.join(args.out, "misclassified.png"), f"Misclassified ({len(df) - df['correct'].sum()})")

    # hard 이미지 Grad-CAM
    cam = GradCAM(net, get_cam_layer(ckpt["arch"], net))
    tf = get_transforms(train=False)
    items = []
    for r in df[df["hard"] == 1].head(12).itertuples():
        pil = Image.open(r.path).convert("RGB")
        x = tf(pil).unsqueeze(0).to(device)
        heat = cam(x, int(r.pred))
        items.append((cam_overlay(pil, heat), f"T:{CLASSES[r.label]} P:{CLASSES[r.pred]} {r.prob_on:.2f}"))
    grid(items, os.path.join(args.out, "gradcam_hard.png"), "Grad-CAM on hard cases")
    print(f"\n그림 저장 → {args.out}/ (confusion_matrix.png, misclassified.png, gradcam_hard.png)")


if __name__ == "__main__":
    main()
