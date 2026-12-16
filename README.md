# 수어 인식 모델 학습 및 서빙 파이프라인 구축  

![불고기](https://github.com/user-attachments/assets/4a76571a-91cd-433b-a8ab-17fe4578523c)

<br>

## 프로젝트 소개  
음식 주문에서 쓰이는 수어 동작 22개를 분류하는 모델을 학습하고 추론 API를 구현한 프로젝트입니다. 해당 프로젝트는 [수어인식v1](https://github.com/JejuIcetea7/sign-language-kiosk) 프로젝트의 개선 버전입니다.  

- **개선 목적: v1의 낮은 분류성능과 서빙 미구현을 개선**
- **개선 결과:**

  | 항목 | 개선 전 | 개선 후 |
  |---|---|---|
  | Accuracy | 79.25% (v1 방식, LSTM 6프레임) | **88.87%** (GRU 24프레임) |
  | Macro-F1 | 83.70% (GRU 6프레임) | **88.85%** |
  | 서버 응답 (p50) | 486 ms | **418 ms** |

- **사용 기술**: `PyTorch` `scikit-learn` `MediaPipe` `OpenCV` `FastAPI`

<br>

## 데이터 처리 파이프라인

### 데이터 설명
![image](https://github.com/user-attachments/assets/6ae0ce8c-2d24-43a5-9d99-25a59013f043)

- 22개 클래스 | 클래스당 48~60개 샘플 | 1,272개 영상
- 다양한 각도와 거리에서 팀원 4인이 직접 촬영

### 데이터 가공 과정

| 단계 | 내용 |
|---|---|
| 1. 프레임 추출 | 영상 앞 3초를 24구간으로 균등하게 나눠 24프레임 선택 (순차 읽기) |
| 2. 키포인트 검출 | MediaPipe로 양손 검출, 손마다 21개 중 11개 키포인트 선택 |
| 3. 거리 계산 | 손마다 키포인트 두 점 조합의 유클리드 거리 55개 + 두 손 중심 간 거리 1개 = 111개 |
| 4. 미검출 처리 | 손이 안 잡힌 프레임은 모델 입력 시 -1로 채움 |
| 5. 샘플 구성 | 영상 1개를 24프레임 × 111특징으로 묶어 csv 저장 |

**가공 결과 : 영상 1,272개 -> (1272, 24, 111)**

<br>

## 입력 방식 비교  
입력 프레임 수에 따른 모델 성능 변화를 확인하고, 서빙에서 사용할 프레임 길이를 정하기 위한 실험 진행

**실험 결과:**
| 프레임 | Macro-F1 | 학습 시간 (5-fold) |
|---|---|---|
| 6  | 83.70% | 167초 |
| 12 | 86.62% | 398초 |
| **24 (채택)** | **88.85%** | 914초 |
| 48 | 89.79% | 1823초 |
| 60 | 86.49%* | 2384초 |

- 조건: GRU, stratified 5-fold, seed 3개(42, 7, 123) 평균
- 결과: 48프레임이 0.94%p 차이로 24프레임보다 점수가 높았으나, 점수차이가 seed에 따른 성능변동(최대 1.2%p) 안에 있기 때문에 의미 있는 차이로 보기 어려움.
  따라서 학습 시간이 절반이고, 추론 시 처리할 프레임을 줄일 수 있는 24프레임 채택

<br>

## 추론 파이프라인  
```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Pretendard, sans-serif", "fontSize": "14px", "lineColor": "#A5B4CB"}, "flowchart": {"curve": "basis", "nodeSpacing": 30, "rankSpacing": 40, "padding": 16}}}%%

flowchart LR
    A("<b>영상 업로드</b><br/>FastAPI /predict")

    subgraph S["특징 추출 · 읽기와 처리 동시 진행"]
        direction LR
        B("<b>프레임 읽기</b><br/>OpenCV<br/>24프레임 순차 읽기")
        C("<b>키포인트 검출 및<br/>거리 계산</b><br/>MediaPipe<br/>양손 각 11개 검출→ <br>거리 111개<br/>")
        B --> C
    end

    D("<b>GRU 분류</b><br/>입력 24 × 111<br/>22개 단어 중 <br>1개 예측<br/>")
    E("<b>결과 반환</b><br/>예측 단어 (JSON)")

    A --> S --> D --> E

    classDef default fill:#E8EEF7,stroke:#A5B4CB,stroke-width:1.2px,color:#334155
    style S fill:#F6F8FC,stroke:#CBD5E5,color:#64748B
```

## 결과  

### 모델 비교

| 모델 | 기본값 | 튜닝 후 |
|---|---|---|
| **GRU** | 76.73% | **81.52%** |
| LSTM | 78.70% | 79.25% |
| MLP | 73.58% | 74.61% |
| SVM | 66.98% | 73.35% |

- 조건: 6프레임, Accuracy, stratified 5-fold (seed 7)
- 튜닝 후 가장 높은 GRU 채택

### 클래스별 F1 (24프레임 GRU, seed 3개 평균)

| 단어 | F1 |
|---|---|
| bulgogi | 97.2% |
| coke | 96.4% |
| yes | 95.5% |
| three | 95.4% |
| four | 95.3% |
| togo | 94.9% |
| add | 93.8% |
| cider | 93.6% |
| tomato | 92.6% |
| no | 91.7% |
| two | 91.4% |
| hamburger | 91.2% |
| help | 90.9% |
| one | 90.8% |
| set | 90.7% |
| without | 90.2% |
| here | 89.5% |
| payment | 87.3% |
| potato | 86.8% |
| please | 86.2% |
| **chicken** | **61.0%** |
| **squid** | **54.6%** |
| **Macro-F1** | **88.85%** |

- squid와 chicken을 서로 헷갈린 경우가 전체 오답의 약 30%(425건 중 128건)를 차지

