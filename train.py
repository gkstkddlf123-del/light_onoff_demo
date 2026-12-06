"""
여러 사전학습 CNN을 전이학습 / 파인튜닝 하여 비교하고, 가장 좋은 모델을 고른다.

선정 기준(검증 데이터 기준):  score = 평균(전체 정확도, hard 정확도, nolamp 정확도)
  → 자연광/반사광 같은 헷갈리는 상황, 조명이 안 보이는 사진을 잘 맞히는 모델을 우선
  (hard / nolamp 사진이 없으면 그 항목은 빠짐)
  → 점수가 같으면 추론 속도가 빠른 모델

실행 예)
  python train.py                                   # 기본: 3개 모델 x 2개 방식
  python train.py --models resnet18,mobilenet_v3_large --modes finetune --epochs 15
"""
import argparse
import os
import shutil

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from common import (LightDataset, build_model, count_params, evaluate_history, fit,
                    get_device, get_transforms, measure_latency, save_checkpoint, torch_seed)


@torch.no_grad()
def eval_split(net, csv, split, device, batch_size):
    """split 전체 정확도, F1, hard 정확도"""
    ds = LightDataset(csv, split, get_transforms(train=False))
    if len(ds) == 0:
        return {}
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    preds = []
    net.eval()
    for x, _ in loader:
        preds.append(net(x.to(device)).argmax(1).cpu())
    y_pred = torch.cat(preds).numpy()
    y_true = ds.df["label"].values
    hard = ds.df["hard"].values == 1
    nolamp = (ds.df["nolamp"].values == 1) if "nolamp" in ds.df else np.zeros(len(ds), bool)
    return {
        "nolamp_acc": float((y_pred[nolamp] == y_true[nolamp]).mean()) if nolamp.any() else np.nan,
        "acc": float((y_pred == y_true).mean()),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "hard_acc": float((y_pred[hard] == y_true[hard]).mean()) if hard.any() else np.nan,
        "n": len(y_true), "n_hard": int(hard.sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/labels.csv")
    ap.add_argument("--models", default="resnet18,mobilenet_v3_large,efficientnet_b0")
    ap.add_argument("--modes", default="transfer,finetune")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr_transfer", type=float, default=0.01)
    ap.add_argument("--lr_finetune", type=float, default=0.001)
    ap.add_argument("--workers", type=int, default=0, help="윈도우에서는 0 권장")
    ap.add_argument("--no_pretrained", action="store_true", help="(테스트용) 사전학습 가중치 없이")
    ap.add_argument("--class_weight", action="store_true",
                    help="ON/OFF 사진 수 차이를 손실 함수 가중치로 보정")
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--result_dir", default="results")
    args = ap.parse_args()

    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.result_dir, exist_ok=True)
    device = get_device()
    print("device:", device)

    train_loader = DataLoader(LightDataset(args.csv, "train", get_transforms(True)),
                              batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(LightDataset(args.csv, "val", get_transforms(False)),
                            batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    print(f"train {len(train_loader.dataset)}장 / val {len(val_loader.dataset)}장")

    # 클래스 가중치: 적은 쪽 클래스를 틀리면 손실을 더 크게 → 불균형 보정
    #   w_c = 전체 수 / (클래스 수 x 클래스 c 의 수)
    class_w = None
    if args.class_weight:
        counts = np.bincount(train_loader.dataset.df["label"].values, minlength=2)
        class_w = torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32)
        print(f"클래스별 학습 사진 수 off/on = {counts.tolist()} → 가중치 {class_w.numpy().round(3).tolist()}")

    results = []
    for arch in args.models.split(","):
        for mode in args.modes.split(","):
            tag = f"{arch}_{mode}"
            print(f"\n===== {tag} =====")
            torch_seed()
            net = build_model(arch, mode, pretrained=not args.no_pretrained).to(device)
            lr = args.lr_transfer if mode == "transfer" else args.lr_finetune
            criterion = nn.CrossEntropyLoss(weight=class_w.to(device) if class_w is not None else None)
            params = [p for p in net.parameters() if p.requires_grad]
            # 사전학습 모델 학습 시 Momentum SGD 를 주로 사용 (수업 11장)
            optimizer = optim.SGD(params, lr=lr, momentum=0.9)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

            history = np.zeros((0, 5))
            history, best_state = fit(net, optimizer, criterion, args.epochs,
                                      train_loader, val_loader, device, history, scheduler)
            evaluate_history(history, tag, os.path.join(args.result_dir, f"curve_{tag}.png"))
            net.load_state_dict(best_state)

            val = eval_split(net, args.csv, "val", device, args.batch_size)
            test = eval_split(net, args.csv, "test", device, args.batch_size)
            latency = measure_latency(net.to("cpu"), torch.device("cpu"))
            net.to(device)

            hard_v = val.get("hard_acc", np.nan)
            nolamp_v = val.get("nolamp_acc", np.nan)
            score = float(np.mean([v for v in (val["acc"], hard_v, nolamp_v) if not np.isnan(v)]))
            ckpt_path = os.path.join(args.ckpt_dir, f"{tag}.pth")
            save_checkpoint(ckpt_path, net, arch, mode, {"val": val, "test": test})

            results.append({
                "model": arch, "mode": mode,
                "params(M)": round(count_params(net) / 1e6, 2),
                "trainable(M)": round(count_params(build_model(arch, mode, pretrained=False), True) / 1e6, 3),
                "cpu_ms/img": round(latency, 1),
                "val_acc": val["acc"], "val_hard_acc": hard_v, "val_nolamp_acc": nolamp_v, "score": score,
                "test_acc": test.get("acc"), "test_f1": test.get("f1"),
                "test_hard_acc": test.get("hard_acc"), "test_nolamp_acc": test.get("nolamp_acc"),
                "ckpt": ckpt_path,
            })

    df = pd.DataFrame(results).sort_values(["score", "cpu_ms/img"], ascending=[False, True])
    df.to_csv(os.path.join(args.result_dir, "comparison.csv"), index=False)
    pd.set_option("display.width", 200)
    print("\n===== 모델 비교 (score 내림차순) =====")
    print(df.drop(columns=["ckpt"]).round(4).to_string(index=False))

    best = df.iloc[0]
    shutil.copy(best["ckpt"], os.path.join(args.ckpt_dir, "best.pth"))
    print(f"\n선정 모델: {best['model']} ({best['mode']})  → {args.ckpt_dir}/best.pth")
    plot_comparison(df, os.path.join(args.result_dir, "comparison.png"))


def plot_comparison(df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [f"{m}\n{d}" for m, d in zip(df["model"], df["mode"])]
    x = np.arange(len(df)); w = 0.38
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(df)), 4))
    ax.bar(x - w / 2, df["test_acc"], w, label="test acc")
    ax.bar(x + w / 2, df["test_hard_acc"].fillna(0), w, label="test hard acc")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.05); ax.legend(); ax.set_title("Model comparison")
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


if __name__ == "__main__":
    main()
