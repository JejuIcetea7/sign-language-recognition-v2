# 수어 인식 모델 개발 및 서빙  


## Project Context
- 22개 수어 동작의 동영상 데이터를 이용하여 수어 인식 모델을 학습하고 서빙합니다. 
- 이 프로젝트는 기존 프로젝트의 확장 및 개선을 목표로 합니다.  
- 이전 버전 한계 : 낮은 분류 성능, 모델 서빙 미구현  
- 확장 목표 : 다양한 모델의 비교를 통한 모델 재선택, 홈서버를 이용하여 모델 서빙 구현, 분류 성능 최적화  


## 코드 작성 규칙  

## 디렉토리 구조  
```
.
├── data/              # git 미추적
│   ├── raw_videos/    # 원본 수어 동영상
│   └── processed/     # 전처리된 학습 데이터
├── docs/
│   ├── adr/           # 결정 기록 (NNNN-제목.md)
│   ├── experiments/   # 실험 문서 (NNNN-제목.md)
│   └── roadmap.md     # git 미추적, 로컬 전용
├── legacy/            # 이전 버전 코드, git 미추적. 수정하지 않는다
├── notebooks/         # 탐색용 노트북
├── outputs/           # git 미추적. 실험 결과 csv, 로그, 학습된 모델
│   ├── models/        # 학습된 모델 파일
│   └── <이름>_experiment/  # 실험별 결과
├── src/
│   ├── data/          # 데이터 로딩/전처리
│   ├── features/      # MediaPipe 특징 추출
│   ├── models/        # 모델 정의
│   ├── <이름>_experiment/  # 실험 하나당 폴더 하나 (실험 전용 코드)
│   ├── train.py / tune.py / run_experiments.py  # 학습, 튜닝, 비교 실험
│   ├── benchmark.py   # 지연 시간 측정
│   ├── predict.py     
│   └── server.py   
├── README.md
└── requirements.txt
```

## 실험 문서 작성 규칙  
- 파일은 `docs/experiments/NNNN-제목.md`이고, 제목은 `# NNNN. 한국어 제목 (조건)`으로 쓴다.
- 제목 아래에 "실험 전에 작성한 계획이다. 결과는 아직 없다."와 이전 실험 링크를 쓴다. 이전 실험은 `[0006](0006-...md)`처럼 링크로 연결한다.
- 항목은 순서대로 `목적`, `설정`, `실험 방법`, `결과 채택 기준`, `결과`, `한계`로 쓴다. 실험의 특성상 더 필요한 항목은 추가할 수 있다.
- `결과 채택 기준`은 실험 전에 정하고, `결과`는 실험 후에 채운다.
- 실험 산출물(csv, log 등)은 반드시 `outputs/` 아래에 저장한다.
- 결과를 객관적으로 풀이한 내용만 쓴다. 의견이나 제안은 포함하지 않는다.



## ADR 문서 작성 규칙  
- 파일은 `docs/adr/NNNN-제목.md`이고, 제목은 `# NNNN 한국어 제목`으로 쓴다.
- 항목은 영어로 순서대로 `Status`, `Context`, `Decision`, `Consequences`를 쓴다.
- `Status`는 `Proposed`, `Accepted`, `Superseded`(다른 ADR로 대체됨) 의 상태를 가진다. `Superseded`는 `Superseded by [NNNN](NNNN-...md)`처럼 대체한 ADR을 링크한다.
- `Context`에는 해당 결정의 필요와 근거 실험 링크를 쓴다. 실험은 `[실험 0008](../experiments/0008-...md)`처럼 링크로 연결한다.
- `Decision`에는 무엇을 하기로 했는지 쓴다. 근거가 필요하면 `Decision`에 간결하게 정리한다.
- `Consequences`에는 결정의 영향을 불릿으로 쓴다. 좋은 점뿐 아니라 한계와 부작용도 쓴다.
- 내용은 항상 간결하게 쓴다. 한 문장을 너무 길게 쓰지 않는다.


## 함수 작성 스타일
- 함수이름은 동작을 그대로 쓴다. 예: `process_video`, `calculate_euclidean_distance`
- 클래스는 모델 정의(`nn.Module`)에만 쓰고, 나머지는 함수로 쓴다.
- 단계별로 풀어 쓴다. 한 줄에 한 동작만 하고, 계산 과정은 중간 변수에 이름을 붙여 순서대로 쓴다.
- 영리한 한 줄 코드, 중첩 컴프리헨션, 람다 체인보다 평범한 `for` 문과 `if` 문을 우선한다.
- 기본값을 먼저 두고 조건이 맞으면 덮어쓴다. 예: `distance_between_hands = None` → 두 손이 검출되면 계산
- 변수명은 줄이지 않고 풀어 쓴다. 예: `hand_landmarks`, `distance_between_hands`
- 예외처리는 외부 입력을 받는 곳(서버 요청, 파일 읽기)에서만 한다. 내부 함수는 에러가 그대로 터지게 둔다.
