"""
공통 모듈: 데이터셋, 전처리, 모델 생성, 학습 루프(fit), 결과 시각화, 추론, Grad-CAM
(수업 11장 '사전학습 모델 활용하기'의 fit / evaluate_history 스타일을 따름)
"""
import os
import time
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset
from torchvision import models, transforms

CLASSES = ["off", "on"]          # index 0 = 소등, 1 = 점등
IMG_SIZE = 224                   # 사전학습 모델이 224x224로 학습되었으므로 맞춰 준다
MEAN = [0.485, 0.456, 0.406]     # ImageNet 통계 (사전학습 모델 입력 정규화)
STD = [0.229, 0.224, 0.225]

SUPPORTED_MODELS = ["resnet18", "resnet50", "mobilenet_v2",
                    "mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0"]


# ----------------------------------------------------------------------------
# 기본 유틸
# ----------------------------------------------------------------------------
def torch_seed(seed=123):
    """난수 고정 (재현성)"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    """CUDA(윈도우 GPU) > MPS(맥북) > CPU 순서로 선택"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ----------------------------------------------------------------------------
# 전처리 (Data Augmentation)
# ----------------------------------------------------------------------------
class RandomLowerCrop:
    """확률 p로 사진 위쪽(천장)을 잘라내고 아래쪽만 남긴다.
    켜진 사진에서 조명이 안 보이는 부분만 남겨도 정답은 여전히 ON
    → '조명이 화면에 안 보이는 사진'을 학습 데이터로 만들어 주는 효과"""
    def __init__(self, p=0.35, keep=(0.4, 0.7)):
        self.p, self.keep = p, keep

    def __call__(self, img):
        if random.random() >= self.p:
            return img
        w, h = img.size
        k = random.uniform(*self.keep)          # 아래쪽 40~70%만 남김
        return img.crop((0, int(h * (1 - k)), w, h))


def get_transforms(train: bool):
    if train:
        return transforms.Compose([
            RandomLowerCrop(p=0.35),
            # 사진의 30~100% 영역을 무작위로 잘라 사용 (기존 60~100%에서 확대)
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.3, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            # 밝기 변화를 일부러 주어 '전체 밝기'만 보고 판단하지 않게 함
            # → 자연광 때문에 밝은 '소등' 사진에 강해짐
            # 색온도(조명의 흰빛 vs 햇빛의 누런빛)는 조명이 안 보이는 사진의 핵심 단서이므로
            # 색상(hue)은 건드리지 않고 채도도 약하게만 변형
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.1, hue=0.0),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
            transforms.RandomErasing(p=0.3, scale=(0.02, 0.15)),
        ])
    return transforms.Compose([
        # 센터크롭 대신 전체를 리사이즈 → 화면 가장자리(창문, 천장 일부)도 판단에 사용
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


# ----------------------------------------------------------------------------
# 데이터셋 : prepare_data.py가 만든 data/labels.csv 를 읽는다
#   columns: path, label(0/1), place, hard(0/1), split(train/val/test)
# ----------------------------------------------------------------------------
class LightDataset(Dataset):
    def __init__(self, csv_path, split, transform=None, root="."):
        df = pd.read_csv(csv_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.transform = transform
        self.root = root

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(os.path.join(self.root, row["path"])).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, int(row["label"])


# ----------------------------------------------------------------------------
# 모델 : 사전학습 모델 불러오기 + 최종 레이어(FC) 교체
# ----------------------------------------------------------------------------
def build_model(name, mode="finetune", pretrained=True, n_output=2):
    """
    mode = 'transfer' : 전이학습  (특징 추출부 고정, 마지막 분류기만 학습)
    mode = 'finetune' : 파인튜닝  (모든 파라미터 재학습)
    """
    w = "DEFAULT" if pretrained else None   # pretrained=True 의 최신 표기
    if name == "resnet18":
        net = models.resnet18(weights=w)
        net.fc = nn.Linear(net.fc.in_features, n_output)
        head = net.fc
    elif name == "resnet50":
        net = models.resnet50(weights=w)
        net.fc = nn.Linear(net.fc.in_features, n_output)
        head = net.fc
    elif name in ("mobilenet_v2", "efficientnet_b0"):
        net = getattr(models, name)(weights=w)
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, n_output)
        head = net.classifier
    elif name in ("mobilenet_v3_small", "mobilenet_v3_large"):
        net = getattr(models, name)(weights=w)
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, n_output)
        head = net.classifier
    else:
        raise ValueError(f"지원하지 않는 모델: {name}  (가능: {SUPPORTED_MODELS})")

    if mode == "transfer":
        for p in net.parameters():
            p.requires_grad = False
        for p in head.parameters():
            p.requires_grad = True
    return net


def count_params(net, trainable_only=False):
    return sum(p.numel() for p in net.parameters() if (p.requires_grad or not trainable_only))


def get_cam_layer(name, net):
    """Grad-CAM을 걸 마지막 합성곱 블록"""
    if name.startswith("resnet"):
        return net.layer4[-1]
    return net.features[-1]


# ----------------------------------------------------------------------------
# 학습 루프 (수업 fit 함수와 동일한 구조 + best 가중치 저장)
#   history: [epoch, train_loss, train_acc, val_loss, val_acc]
# ----------------------------------------------------------------------------
def fit(net, optimizer, criterion, num_epochs, train_loader, test_loader, device,
        history, scheduler=None, verbose=True):
    base_epochs = len(history)
    best_acc, best_state = -1.0, None

    for epoch in range(base_epochs, num_epochs + base_epochs):
        n_train_acc, n_val_acc = 0, 0
        train_loss, val_loss = 0.0, 0.0
        n_train, n_test = 0, 0

        # 훈련 페이즈
        net.train()
        for inputs, labels in train_loader:
            train_batch_size = len(labels)
            n_train += train_batch_size
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            predicted = torch.max(outputs, 1)[1]
            train_loss += loss.item() * train_batch_size
            n_train_acc += (predicted == labels).sum().item()

        # 예측 페이즈
        net.eval()
        with torch.no_grad():
            for inputs_test, labels_test in test_loader:
                test_batch_size = len(labels_test)
                n_test += test_batch_size
                inputs_test, labels_test = inputs_test.to(device), labels_test.to(device)

                outputs_test = net(inputs_test)
                loss_test = criterion(outputs_test, labels_test)
                predicted_test = torch.max(outputs_test, 1)[1]
                val_loss += loss_test.item() * test_batch_size
                n_val_acc += (predicted_test == labels_test).sum().item()

        if scheduler is not None:
            scheduler.step()

        train_acc = n_train_acc / max(n_train, 1)
        val_acc = n_val_acc / max(n_test, 1)
        avg_train_loss = train_loss / max(n_train, 1)
        avg_val_loss = val_loss / max(n_test, 1)
        if verbose:
            print(f"Epoch [{epoch+1}/{num_epochs+base_epochs}], loss: {avg_train_loss:.5f} "
                  f"acc: {train_acc:.5f} val_loss: {avg_val_loss:.5f}, val_acc: {val_acc:.5f}")
        item = np.array([epoch + 1, avg_train_loss, train_acc, avg_val_loss, val_acc])
        history = np.vstack((history, item))

        if val_acc >= best_acc:   # 검증 정확도가 가장 좋은 시점의 가중치 보관
            best_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    return history, best_state


def evaluate_history(history, title="", save_path=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print(f"초기상태 : 손실 : {history[0,3]:.5f}  정확도 : {history[0,4]:.5f}")
    print(f"최종상태 : 손실 : {history[-1,3]:.5f}  정확도 : {history[-1,4]:.5f}")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(history[:, 0], history[:, 1], "b", label="train")
    ax[0].plot(history[:, 0], history[:, 3], "k", label="val")
    ax[0].set_title(f"{title} loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(history[:, 0], history[:, 2], "b", label="train")
    ax[1].plot(history[:, 0], history[:, 4], "k", label="val")
    ax[1].set_title(f"{title} accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=100)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 추론
# ----------------------------------------------------------------------------
def save_checkpoint(path, net, arch, mode, extra=None):
    ckpt = {"arch": arch, "mode": mode, "classes": CLASSES, "img_size": IMG_SIZE,
            "state_dict": {k: v.cpu() for k, v in net.state_dict().items()}}
    if extra:
        ckpt.update(extra)
    torch.save(ckpt, path)


def load_checkpoint(path, device=None):
    device = device or get_device()
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    net = build_model(ckpt["arch"], mode="finetune", pretrained=False)
    net.load_state_dict(ckpt["state_dict"])
    net.to(device).eval()
    return net, ckpt


@torch.no_grad()
def predict_probs(net, pil_images, device):
    """PIL 이미지 리스트 → P(on) numpy 배열"""
    tf = get_transforms(train=False)
    x = torch.stack([tf(im.convert("RGB")) for im in pil_images]).to(device)
    prob = torch.softmax(net(x), dim=1)[:, 1]
    return prob.cpu().numpy()


def measure_latency(net, device, n=20):
    """이미지 1장 추론 시간(ms)"""
    net.eval()
    x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=device)
    with torch.no_grad():
        for _ in range(3):
            net(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            net(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000


# ----------------------------------------------------------------------------
# Grad-CAM : 모델이 이미지의 어디를 보고 판단했는지 (조명 vs 창문 반사광)
# ----------------------------------------------------------------------------
class GradCAM:
    def __init__(self, net, layer):
        self.net = net
        self.acts, self.grads = None, None
        layer.register_forward_hook(self._fwd)
        layer.register_full_backward_hook(self._bwd)

    def _fwd(self, m, i, o):
        self.acts = o.detach()

    def _bwd(self, m, gi, go):
        self.grads = go[0].detach()

    def __call__(self, x, class_idx):
        self.net.zero_grad()
        out = self.net(x)
        out[0, class_idx].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * self.acts).sum(1)).squeeze(0)
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy()


def cam_overlay(pil_img, cam, alpha=0.45):
    """CAM 히트맵을 원본 이미지 위에 겹친 PIL 이미지 반환"""
    import cv2
    img = pil_img.convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img)
    heat = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
    heat = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)[:, :, ::-1]
    out = (arr * (1 - alpha) + heat * alpha).astype(np.uint8)
    return Image.fromarray(out)
