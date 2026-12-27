# 0009. 사람 단위 평가 (24프레임, GRU)

실험 전에 작성한 계획이다. 결과는 아직 없다.  
이전 실험: [0004](0004-sequence-length.md) (무작위 5-fold, 24프레임 Macro-F1 88.85%), 근거: [ADR 0004](../adr/0004-same-person-in-evaluation.md)  
원본 결과: `outputs/person_eval_experiment/`, 실행 코드: `src/person_eval_experiment/run.py`


## 목적
처음 보는 사람에 대한 성능을 측정하고, 같은 사람이 섞인 무작위 5-fold 결과와 비교한다.


## 설정
- 평가: Leave-One-Subject-Out (sklearn `LeaveOneGroupOut`). 사람 4명 중 1명을 시험 세트(318개)로, 3명을 학습 세트(954개)로 쓰는 4폴드
- 사람 id: `data/processed/seq/index_24.csv`의 영상 파일명 앞부분 (person1~4, 사람마다 318개, 22클래스 모두 포함)
- 고정 조건: GRU (`hidden_size 384, num_layers 2, dropout 0.3, epochs 200, lr 0.001`), 24프레임, 1272개 영상, 22클래스
- 평가 지표: Macro-F1, Accuracy ([ADR 0003](../adr/0003-evaluation-metric.md)). 사람별 값과 4명의 단순 평균


## 실험 방법
- seed 3개(42, 7, 123). 분할은 seed와 관계없이 같고, seed는 모델 초기화만 정한다.
- 비교 대상은 [0004](0004-sequence-length.md)의 24프레임 결과(같은 seed 3개)이다. 5-fold는 다시 돌리지 않는다.
- 코드 확인용으로 6프레임 seed 42를 한 번 돌려 [ADR 0004](../adr/0004-same-person-in-evaluation.md)의 사람 단위 결과(Accuracy 78.77%, Macro-F1 79.02%)와 비교한다.
- 사람별 예측값을 저장한다.


## 결과 채택 기준
고르는 대상이 없는 측정 실험이다.


## 결과
원본: `outputs/person_eval_experiment/results_*.csv`, `predictions_*.csv`

**코드 확인 (6프레임, seed 42):** Accuracy 78.77%, Macro-F1 79.02%로 [ADR 0004](../adr/0004-same-person-in-evaluation.md)의 값과 같다. 사람별 Accuracy도 같다(person1 78.3%, person2 76.1%, person3 78.0%, person4 82.7%).

**무작위 5-fold와 비교 (24프레임, Macro-F1 %)**

| 평가 방식 | seed 42 | seed 7 | seed 123 | 평균 | seed 간 편차 |
|---|---|---|---|---|---|
| 무작위 5-fold ([0004](0004-sequence-length.md)) | 90.01 | 87.79 | 88.74 | 88.85 | 1.11 |
| 사람 단위 (4명 평균) | 83.60 | 84.50 | 83.70 | 83.93 | 0.49 |
| 차이 | -6.41 | -3.29 | -5.04 | -4.92 | |

**Accuracy (%) 평균:** 무작위 5-fold 88.87, 사람 단위 83.88

**사람별 Macro-F1 (%)**

| 시험 세트 | seed 42 | seed 7 | seed 123 | 평균 |
|---|---|---|---|---|
| person1 | 81.71 | 81.58 | 79.52 | 80.94 |
| person2 | 82.13 | 79.75 | 83.80 | 81.89 |
| person3 | 84.69 | 86.36 | 85.02 | 85.36 |
| person4 | 85.86 | 90.29 | 86.46 | 87.54 |

- 사람 단위 평가는 세 seed 모두에서 무작위 5-fold보다 낮다(3.29~6.41%p).
- 사람별 평균은 80.94%(person1)에서 87.54%(person4)까지 6.60%p 차이가 난다.
- 6프레임에서 측정한 차이(Accuracy 약 4.5%p)와 24프레임의 차이(Macro-F1 4.92%p, Accuracy 4.99%p)는 비슷한 크기이다.
- 학습 시간 (4폴드, seed 하나): 24프레임 약 514초


## 한계
- 사람이 4명뿐이라 사람별 값은 각각 폴드 하나(318개)의 결과이다.
- GRU 하이퍼파라미터는 6프레임, 무작위 5-fold에서 튜닝한 값이다. 사람 단위 평가에서 다시 튜닝하지 않았다.
- 무작위 5-fold는 학습 세트가 약 1018개이고, 사람 단위는 954개이다. 차이의 일부는 학습 데이터 양의 차이일 수 있다.
