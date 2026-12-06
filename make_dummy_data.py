"""
[테스트용] 실제 촬영 전에 파이프라인이 돌아가는지 확인하기 위한 '가짜 천장 사진' 생성기.
실제 과제에서는 이 데이터 대신 스마트폰으로 찍은 사진을 data/raw 에 넣는다.

- 장소마다 천장 색, 조명 배치, 촬영 각도가 다름
- hard 케이스: 소등인데 창문 햇빛/반사광으로 밝음, 점등인데 노출이 어두움

실행 예)  python make_dummy_data.py --out data/raw --places 6 --per_class 30
"""
import argparse
import os
import random

import cv2
import numpy as np


def make_ceiling(rng, place_cfg, on, hard, nolamp=False):
    H, W = 384, 512
    base = np.array(place_cfg["color"], np.float32)
    img = np.ones((H, W, 3), np.float32) * base

    # 천장 타일 격자
    t = place_cfg["tile"]
    for x in range(0, W, t):
        cv2.line(img, (x, 0), (x, H), (base * 0.8).tolist(), 1)
    for y in range(0, H, t):
        cv2.line(img, (0, y), (W, y), (base * 0.8).tolist(), 1)

    # 조명 패널 위치
    lamps = place_cfg["lamps"]
    if nolamp:  # 조명을 화면 위쪽에 두고 나중에 잘라내 '조명이 안 보이는' 사진을 만든다
        lamps = [(cx, rng.randint(15, 80), lw, lh, s) for (cx, cy, lw, lh, s) in lamps]
    glow = np.zeros((H, W), np.float32)
    for (cx, cy, lw, lh, shape) in lamps:
        if shape == "rect":
            cv2.rectangle(glow, (cx - lw, cy - lh), (cx + lw, cy + lh), 1.0, -1)
        else:
            cv2.circle(glow, (cx, cy), lw, 1.0, -1)

    if on:
        ambient = rng.uniform(0.85, 1.1)
        img *= ambient
        halo = cv2.GaussianBlur(glow, (0, 0), 25) * 120
        img += halo[..., None]
        lamp_col = np.array([255, 252, 240], np.float32) * rng.uniform(0.95, 1.0)
        img = img * (1 - glow[..., None]) + lamp_col * glow[..., None]
        if hard:  # 어둡게 찍힌 점등 사진 (노출 부족)
            img *= rng.uniform(0.35, 0.5)
            img += (glow[..., None] * 140)   # 램프 자체는 여전히 밝게 포화
    else:
        ambient = rng.uniform(0.25, 0.45)
        img *= ambient
        lamp_col = base * ambient * 0.9   # 꺼진 조명 패널 (약간 회색)
        img = img * (1 - glow[..., None]) + lamp_col * glow[..., None]
        if hard:  # 창문 자연광 그라디언트 + 반사광 블롭
            side = rng.choice(["l", "r", "t"])
            gx = np.linspace(1, 0, W) if side == "l" else np.linspace(0, 1, W)
            grad = np.tile(gx, (H, 1)) if side != "t" else np.tile(np.linspace(1, 0, H)[:, None], (1, W))
            img += (grad ** 1.5)[..., None] * rng.uniform(120, 190) * np.array([1.0, 0.97, 0.9])
            for _ in range(rng.randint(1, 3)):  # 유리/광택면 반사
                spot = np.zeros((H, W), np.float32)
                cv2.ellipse(spot, (rng.randint(0, W), rng.randint(0, H)),
                            (rng.randint(20, 60), rng.randint(8, 25)), rng.randint(0, 180), 0, 360, 1, -1)
                img += cv2.GaussianBlur(spot, (0, 0), 10)[..., None] * rng.uniform(80, 150)

    # 촬영 각도(원근 왜곡), 노이즈
    d = place_cfg["tilt"] + rng.randint(-10, 10)
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = np.float32([[d, 0], [W - d, 0], [W + d // 2, H], [-d // 2, H]])
    M = cv2.getPerspectiveTransform(src, dst)
    img = cv2.warpPerspective(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    if nolamp:
        img = cv2.resize(img[int(H * 0.45):], (W, H))
    # 어두울수록 스마트폰이 ISO를 올려 노이즈가 커지는 효과
    img += rng_normal(rng, img.shape, 6 if on else 10)
    return np.clip(img, 0, 255).astype(np.uint8)


def rng_normal(rng, shape, sigma):
    return np.random.default_rng(rng.randint(0, 10**9)).normal(0, sigma, shape).astype(np.float32)


def random_place(rng):
    W, H = 512, 384
    n = rng.randint(2, 6)
    shape = rng.choice(["rect", "circle"])
    lamps = []
    for _ in range(n):
        lamps.append((rng.randint(60, W - 60), rng.randint(50, H - 50),
                      rng.randint(18, 45), rng.randint(10, 25), shape))
    return {"color": [rng.randint(170, 235)] * 3, "tile": rng.choice([48, 64, 96]),
            "lamps": lamps, "tilt": rng.randint(0, 60)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--places", type=int, default=6)
    ap.add_argument("--per_class", type=int, default=30)
    ap.add_argument("--hard_ratio", type=float, default=0.3)
    ap.add_argument("--nolamp_ratio", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    for p in range(args.places):
        cfg = random_place(rng)
        for lname, on in (("on", True), ("off", False)):
            d = os.path.join(args.out, f"dummy_place{p+1}", lname)
            os.makedirs(d, exist_ok=True)
            for i in range(args.per_class):
                hard = rng.random() < args.hard_ratio
                nolamp = rng.random() < args.nolamp_ratio
                img = make_ceiling(rng, cfg, on, hard, nolamp)
                name = f"img{i:03d}{'_nolamp' if nolamp else ''}{'_hard' if hard else ''}.jpg"
                cv2.imwrite(os.path.join(d, name), img[:, :, ::-1])
    print(f"더미 데이터 생성 완료 → {args.out}")


if __name__ == "__main__":
    main()
