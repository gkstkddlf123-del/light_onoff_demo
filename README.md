# 💡 불, 켜져 있나요? — 천장 조명 ON/OFF 판별 웹앱

> 2026 컴퓨터비전응용 팀 프로젝트 · 12조 한상일 · 홍기현

스마트폰으로 찍은 **실내 사진이나 영상 한 장**으로 천장 조명이 켜져 있는지(ON) 꺼져 있는지(OFF) 판별하는 로컬 웹앱입니다.
조도 센서처럼 밝기만 재면 **낮에 창가 햇빛이 들어오는 소등 상태**도 "밝음"으로 판단하는 문제가 있어서,
사전학습 CNN이 **빛이 퍼진 모양, 그림자, 색감**을 보고 판단하도록 학습했습니다.

![웹앱 화면](docs/app_demo.png)

---

## 주요 기능

| 기능 | 설명 |
|---|---|
| 📷 사진 판별 | 사진을 올리거나 휴대폰 카메라로 바로 촬영하면 ON / OFF / 불확실로 판정 |
| 🎞 영상 판별 | 0.5초 간격으로 프레임을 뽑아 판정하고, 시간에 따른 켜짐 확률 그래프 표시 |
| 🔴 실시간 카메라 | 웹캠 화면을 1초마다 판정 (최근 5회 평균으로 안정화) |
| 🔍 판단 근거 | Grad-CAM으로 모델이 주목한 영역을 히트맵으로 표시 |
| ❓ 불확실 안내 | 켜짐 확률이 0.35~0.65이면 "다시 찍어 주세요"라고 안내 |
| 📋 판정 기록 | 시각, 장소 메모, 결과를 `logs/predictions.csv`에 저장 |

---

## 데이터

| 출처 | 수집 방법 | ON | OFF | 합계 |
|---|---|---|---|---|
| 한상일 | 아이폰 직접 촬영 (강의실, 실습실, 복도) | 140 | 122 | 262 |
| 홍기현 | 갤럭시 직접 촬영 (강의실, 복도 등) | 55 | 68 | 123 |
| 외부_LightGuard | [Roboflow Universe 공개 데이터셋](https://universe.roboflow.com/lightguard/light_detection-qz4dy) (CC BY 4.0) | 154 | 38 | 192 |
| **합계** | | **349** | **228** | **577** |

**정제 과정**

- 외부 데이터는 조명 하나하나에 상자가 표시된 객체 탐지 데이터라, **켜진 조명이 하나라도 있으면 ON, 모두 꺼져 있으면 OFF**로 바꿔 사용했습니다. Roboflow가 만든 회전·흐림 증강 복사본은 빼고 원본마다 1장만 골랐습니다.
- 전처리: HEIC → JPG 변환, 스마트폰 회전 정보(EXIF) 반영, 긴 변 512px로 축소
- 분할: 무작위 분할 train 347 / val 115 / test 115

원본 사진은 용량과 개인정보 때문에 저장소에 포함하지 않았습니다.

---

## 모델과 실험

ImageNet으로 사전학습된 CNN의 마지막 층을 2클래스(off, on) 출력으로 바꾸고 두 가지 방식으로 학습했습니다.

- **전이학습 (transfer)**: 특징 추출부는 고정하고 마지막 분류기만 학습
- **파인튜닝 (finetune)**: 모든 파라미터를 다시 학습
- 공통: Momentum SGD, Cosine 학습률 스케줄, 검증 정확도가 가장 높은 epoch의 가중치 저장

### 실험 과정

| 단계 | 변경 사항 | 데이터 | 선정 모델 | 테스트 정확도 | 켜짐→꺼짐 오류 | 꺼짐→켜짐 오류 |
|---|---|---|---|---|---|---|
| 1 | 6개 조합 비교 (기본) | 385장 | ResNet18 transfer | 83.1% | 10 / 37 | 3 / 40 |
| 2 | 천장 잘라내기 증강 | 385장 | ResNet18 finetune | 85.7% | 7 / 37 | 4 / 40 |
| 3 | 외부 데이터 추가 | 577장 | ResNet18 finetune | 86.1% | 5 / 72 | 11 / 43 |
| 4 | **클래스 가중치** | 577장 | **ResNet18 finetune** | **87.0%** | **6 / 72** | **9 / 43** |

1·2단계와 3·4단계는 테스트 사진 구성이 다릅니다(77장 / 115장).

- **천장 잘라내기 증강**: 사진 위쪽(천장)을 무작위로 잘라내, 조명이 화면에 보이지 않아도 ON을 알아보도록 학습
- **색상 변형 끄기**: 조명의 흰빛과 햇빛의 누런빛 차이(색온도)를 지키기 위해 hue 변형을 쓰지 않음
- **클래스 가중치**: ON 사진이 더 많아 생긴 치우침을 손실 함수 가중치(OFF 1.25 : ON 0.83)로 보정

### 1단계 모델 비교 (385장, 테스트 77장)

| 모델 | 방식 | 파라미터 | CPU 추론 | 검증 정확도 | 테스트 정확도 |
|---|---|---|---|---|---|
| ResNet18 | transfer | 11.2M | 30ms | 87.0% | 83.1% |
| ResNet18 | finetune | 11.2M | 36ms | 85.7% | 90.9% |
| EfficientNet-B0 | transfer | 4.0M | 34ms | 85.7% | 87.0% |
| EfficientNet-B0 | finetune | 4.0M | 35ms | 79.2% | 85.7% |
| MobileNetV3-Large | finetune | 4.2M | 23ms | 83.1% | 61.0% |
| MobileNetV3-Large | transfer | 4.2M | 24ms | 80.5% | 71.4% |

모델은 테스트가 아니라 **검증 데이터 기준**으로 골랐습니다.

### 최종 모델: ResNet18 finetune + 클래스 가중치

| 지표 | 값 |
|---|---|
| 테스트 정확도 | **87.0%** (100 / 115) |
| F1 | 0.898 |
| **켜진 조명을 "꺼짐"으로 말하는 오류율** | **8.3%** (6 / 72) |
| 꺼진 조명을 "켜짐"으로 말하는 오류율 | 20.9% (9 / 43) |
| CPU 추론 시간 | 약 30ms / 장 |

<p>
  <img src="docs/confusion_matrix.png" width="300">
  <img src="docs/curve_resnet18_finetune.png" width="520">
</p>

---

## 폴더 구조

```
light_onoff_demo/
├─ app.py                  # Flask 웹앱
├─ templates/index.html    # 웹앱 화면
├─ common.py               # 데이터셋, 전처리·증강, 모델 생성, 학습 루프, Grad-CAM
├─ prepare_data.py         # 사진/영상 정리, 프레임 추출, train/val/test 분할
├─ train.py                # 여러 모델 학습·비교, 최적 모델 선정
├─ evaluate.py             # 혼동행렬, 오분류 사진, 장소별 정확도
├─ make_dummy_data.py      # (테스트용) 가짜 천장 이미지 생성
├─ requirements.txt
├─ requirements-intel-mac.txt
└─ docs/                   # README 이미지
```

---

## 설치

```bash
python -m venv .venv
# macOS: source .venv/bin/activate     Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install pillow-heif                # 아이폰 HEIC 사진을 쓸 때
```

인텔 맥은 torch 2.2.2가 마지막 지원 버전이라 `pip install -r requirements-intel-mac.txt`를 사용하세요.

---

## 사용법

### 1. 데이터 넣기

```
data/raw/
├─ 촬영자 또는 장소 이름/
│   ├─ on/    ← 조명 켜진 사진·영상
│   └─ off/   ← 조명 꺼진 사진·영상
└─ ...
```

- 파일명에 `hard`를 넣으면 헷갈리는 사진(창가 햇빛, 반사광 등), `nolamp`를 넣으면 조명이 화면에 안 보이는 사진으로 따로 평가됩니다.
- 영상(mp4, mov)은 0.5초 간격으로 프레임을 자동 추출합니다.

### 2. 전처리 → 학습 → 평가

```bash
python prepare_data.py --split random      # 장소가 3곳 이상이면 --split place 권장
python train.py --models resnet18,efficientnet_b0 --epochs 15 --class_weight
python evaluate.py
```

결과는 `results/`(비교표, 학습 곡선, 혼동행렬, 오분류 사진)와 `checkpoints/best.pth`에 저장됩니다.

### 3. 웹앱 실행

```bash
python app.py                    # http://localhost:5001
python app.py --host 0.0.0.0     # 같은 Wi-Fi의 휴대폰에서 http://<PC IP>:5001
```

macOS는 5000번 포트를 AirPlay가 사용해서 기본 포트를 5001로 두었습니다.

---

## 한계와 향후 개선

- **환경 일반화**: 학습 데이터가 모두 강의실이라 집, 헬스장처럼 처음 보는 환경에서는 정확도가 떨어집니다. 자취방 등 다양한 장소의 ON/OFF 짝 사진을 추가할 계획입니다.
- **평가 방식**: 무작위 분할이라 같은 강의실 사진이 학습과 테스트에 함께 들어갔을 수 있습니다. 장소가 늘어나면 장소 단위 분할로 처음 보는 장소 성능을 측정할 예정입니다.
- **저시력자를 위한 음성 안내**: 판정 결과를 음성으로 읽어 주는 기능을 추가하고 싶습니다.

---

## 참고

- 외부 데이터: *light_Detection Dataset* by LightGuard, Roboflow Universe, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- 사전학습 모델: [torchvision models](https://pytorch.org/vision/stable/models.html) (ImageNet)
- 수업 자료: 컴퓨터비전응용 11장 「사전학습 모델 활용하기」 (fit / evaluate_history 구조 참고)
