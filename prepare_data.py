"""
직접 촬영한 사진/영상을 학습용으로 정리하고 train/val/test 로 나눈다.

[촬영 데이터 폴더 구조]  ← 스마트폰 사진을 이렇게만 넣으면 된다
data/raw/
  ├─ 강의실301/            (장소 이름 = 폴더 이름, 자유롭게)
  │    ├─ on/   IMG_0001.jpg, IMG_0002_hard.jpg, clip.mp4 ...
  │    └─ off/  IMG_0101.jpg, IMG_0102_hard.jpg ...
  ├─ 복도2층/
  └─ 도서관/

* 파일명에 'hard'가 들어가면 '헷갈리는 상황'으로 표시됨
  (예: 창문 자연광이 강한 소등, 바닥/책상 반사광, 역광, 어두운 노출의 점등 등)
* 파일명(또는 폴더명)에 'nolamp'가 들어가면 '조명이 화면에 안 보이는 실내 사진'으로 표시됨
  (예: IMG_0201_nolamp.jpg, IMG_0202_nolamp_hard.jpg) → 평가 때 따로 정확도를 계산
* 영상(mp4/mov/avi)은 일정 간격으로 프레임을 뽑아 이미지로 저장

[분할 방식]
  --split place  (기본) 장소 단위로 나눔 → '처음 보는 장소'에서의 성능을 측정 (권장)
  --split random  이미지 단위 무작위 분할 (같은 장소가 train/test에 섞여 성능이 과대평가됨)

실행 예)  python prepare_data.py --raw data/raw --out data
"""
import argparse
import os
import random

import cv2
import pandas as pd
from PIL import Image, ImageOps

try:  # 아이폰 HEIC 사진 지원 (pip install pillow-heif)
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic"}
VID_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
LABEL_DIRS = {"off": 0, "on": 1}


def save_image(pil, dst, max_side):
    pil = ImageOps.exif_transpose(pil).convert("RGB")   # 스마트폰 회전정보 반영
    pil.thumbnail((max_side, max_side))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    pil.save(dst, quality=92)


def extract_frames(video_path, every_sec, max_frames):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(int(round(fps * every_sec)), 1)
    idx, frames = 0, []
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        idx += 1
    cap.release()
    return frames


def split_by_place(places, val_ratio, test_ratio, seed):
    places = sorted(places)
    random.Random(seed).shuffle(places)
    n = len(places)
    if n < 3:
        raise SystemExit(f"장소가 {n}곳뿐입니다. --split place 는 최소 3곳 필요 → --split random 사용")
    n_test = max(1, round(n * test_ratio))
    n_val = max(1, round(n * val_ratio))
    test, val = places[:n_test], places[n_test:n_test + n_val]
    return {p: ("test" if p in test else "val" if p in val else "train") for p in places}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data")
    ap.add_argument("--split", choices=["place", "random"], default="place")
    ap.add_argument("--val_ratio", type=float, default=0.2)
    ap.add_argument("--test_ratio", type=float, default=0.2)
    ap.add_argument("--every_sec", type=float, default=0.5, help="영상 프레임 추출 간격(초)")
    ap.add_argument("--max_frames", type=int, default=40, help="영상 1개당 최대 프레임 수")
    ap.add_argument("--max_side", type=int, default=512, help="저장 이미지 최대 변 길이")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    proc_dir = os.path.join(args.out, "processed")
    rows = []
    for place in sorted(os.listdir(args.raw)):
        pdir = os.path.join(args.raw, place)
        if not os.path.isdir(pdir):
            continue
        for lname, label in LABEL_DIRS.items():
            ldir = os.path.join(pdir, lname)
            if not os.path.isdir(ldir):
                continue
            for root, _, files in os.walk(ldir):
                for f in sorted(files):
                    src = os.path.join(root, f)
                    stem, ext = os.path.splitext(f)
                    ext = ext.lower()
                    hard = int("hard" in src.lower())
                    nolamp = int("nolamp" in src.lower())
                    try:
                        if ext in IMG_EXT:
                            dst = os.path.join(proc_dir, place, lname, stem + ".jpg")
                            save_image(Image.open(src), dst, args.max_side)
                            rows.append((dst, label, place, hard, nolamp, stem))
                        elif ext in VID_EXT:
                            for i, fr in enumerate(extract_frames(src, args.every_sec, args.max_frames)):
                                dst = os.path.join(proc_dir, place, lname, f"{stem}_f{i:03d}.jpg")
                                save_image(fr, dst, args.max_side)
                                rows.append((dst, label, place, hard, nolamp, stem))  # 같은 영상 = 같은 그룹
                    except Exception as e:  # HEIC 등 읽기 실패
                        print(f"[건너뜀] {src}: {e}")

    if not rows:
        raise SystemExit(f"{args.raw} 에서 이미지를 찾지 못했습니다. 폴더 구조를 확인하세요.")
    df = pd.DataFrame(rows, columns=["path", "label", "place", "hard", "nolamp", "group"])

    if args.split == "place":
        m = split_by_place(df["place"].unique().tolist(), args.val_ratio, args.test_ratio, args.seed)
        df["split"] = df["place"].map(m)
    else:
        # 같은 영상에서 나온 프레임은 같은 split 에 들어가도록 group 단위로 섞음
        groups = (df["place"] + "/" + df["group"]).unique().tolist()
        random.Random(args.seed).shuffle(groups)
        n = len(groups); nt = int(n * args.test_ratio); nv = int(n * args.val_ratio)
        gm = {g: ("test" if i < nt else "val" if i < nt + nv else "train") for i, g in enumerate(groups)}
        df["split"] = (df["place"] + "/" + df["group"]).map(gm)

    df = df.drop(columns=["group"])
    out_csv = os.path.join(args.out, "labels.csv")
    df.to_csv(out_csv, index=False)

    print(f"저장: {out_csv}  (총 {len(df)}장)")
    summary = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    summary.columns = [("on" if c == 1 else "off") for c in summary.columns]
    summary["hard"] = df.groupby("split")["hard"].sum()
    summary["nolamp"] = df.groupby("split")["nolamp"].sum()
    print(summary)
    for sp in ("train", "val", "test"):
        print(f"  {sp:5s} 장소: {sorted(df.loc[df['split'] == sp, 'place'].unique().tolist())}")


if __name__ == "__main__":
    main()
