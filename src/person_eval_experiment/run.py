"""
- 사람 단위 평가(Leave-One-Subject-Out) 실험 (계획: docs/experiments/0009-person-level-eval.md)
- 사람 4명 중 1명씩 시험 세트로 빼고, 나머지 3명으로 GRU를 학습해서 평가한다
- 사람 id는 data/processed/seq/index_24.csv의 영상 파일명 앞부분(person1~4)에서 가져온다
- 6프레임은 features_24.csv에서 4번째마다 골라 쓴다 (seq_experiment와 같은 방식)
- 결과: outputs/person_eval_experiment/results_{frames}f_seed{seed}.csv (사람별, 평균 Accuracy, Macro-F1)
        predictions_{frames}f_seed{seed}.csv (사람별 예측값)
- 사용법: python src/person_eval_experiment/run.py seed [프레임 수, 기본 24]
"""

import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import data.load as load
from data import load_data, make_person_folds
from models import MODELS
from train import params  # 최종 GRU 하이퍼파라미터

base_dir = os.path.join(os.path.dirname(__file__), "..", "..")
seq_dir = os.path.join(base_dir, "data", "processed", "seq")
out_dir = os.path.join(base_dir, "outputs", "person_eval_experiment")

source_frames = 24  # 특징을 읽어오는 추출 파일의 프레임 수
num_classes = 22

# fit()이 torch.manual_seed(42)로 고정해 두므로, seed마다 초기화가 달라지게 바꿈 (모델 코드는 건드리지 않음, seq_experiment와 같은 방식)
current_seed = 42
original_manual_seed = torch.manual_seed


def manual_seed_with_current_seed(_):
    return original_manual_seed(current_seed)


torch.manual_seed = manual_seed_with_current_seed


# index 파일에서 영상마다 사람 id(person1~4)와 라벨 문자열을 읽음
def load_person_ids(index_path):
    index = pd.read_csv(index_path)
    person_ids = index["video"].str.split("_").str[0].values
    labels = index["label"].values
    return person_ids, labels


# 특징 파일을 (샘플 수, 프레임 수, 111)로 불러오고, index 파일과 영상 순서가 같은지 확인
def load_features_with_person_ids(frames):
    load.timesteps = source_frames
    X, y, classes = load_data(os.path.join(seq_dir, f"features_{source_frames}.csv"))
    person_ids, labels = load_person_ids(os.path.join(seq_dir, f"index_{source_frames}.csv"))
    assert len(person_ids) == len(y), "특징 파일과 index 파일의 영상 수가 다름"
    assert (classes[y] == labels).all(), "특징 파일과 index 파일의 영상 순서가 다름"

    step = source_frames // frames
    X = X[:, step - 1::step]
    assert X.shape[1] == frames
    return X, y, person_ids


# 폴드마다 시험 세트에 사람이 1명만 있고, 학습 세트와 사람이 겹치지 않는지 확인
def check_person_folds(folds, person_ids):
    for train_index, test_index in folds:
        test_persons = set(person_ids[test_index])
        train_persons = set(person_ids[train_index])
        assert len(test_persons) == 1, f"시험 세트에 사람이 여러 명: {test_persons}"
        assert len(test_persons & train_persons) == 0, f"학습과 시험에 같은 사람: {test_persons & train_persons}"


# seed 하나로 사람 단위 평가를 하고 결과를 파일에 기록
def run_seed(seed, frames):
    global current_seed
    current_seed = seed
    os.makedirs(out_dir, exist_ok=True)
    results_path = os.path.join(out_dir, f"results_{frames}f_seed{seed}.csv")
    predictions_path = os.path.join(out_dir, f"predictions_{frames}f_seed{seed}.csv")

    X, y, person_ids = load_features_with_person_ids(frames)
    folds = make_person_folds(person_ids)
    check_person_folds(folds, person_ids)
    print(f"[{frames}f] seed {seed}, X {X.shape}, 폴드 {len(folds)}개", flush=True)

    result_rows = []
    prediction_tables = []
    run_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for train_index, test_index in folds:
        test_person = person_ids[test_index][0]
        start = time.time()
        model = MODELS["gru"](**params)
        model.fit(X[train_index], y[train_index])
        predicted = model.predict(X[test_index])
        seconds = time.time() - start

        accuracy = (predicted == y[test_index]).mean()
        macro_f1 = f1_score(y[test_index], predicted, average="macro", labels=range(num_classes), zero_division=0)
        print(f"  {test_person}: Accuracy {accuracy * 100:.2f}%  Macro-F1 {macro_f1 * 100:.2f}%  ({seconds:.0f}초)", flush=True)

        result_rows.append({"run_at": run_at, "frames": frames, "seed": seed, "test_person": test_person,
                            "test_samples": len(test_index), "accuracy": round(accuracy, 4),
                            "macro_f1": round(macro_f1, 4), "train_seconds": round(seconds)})
        prediction_tables.append(pd.DataFrame({"frames": frames, "seed": seed, "test_person": test_person,
                                               "sample": test_index, "y_true": y[test_index], "y_pred": predicted}))

    # 사람별 값의 단순 평균 (ADR 0004의 "4명 평균"과 같은 방식)
    results = pd.DataFrame(result_rows)
    mean_accuracy = results["accuracy"].mean()
    mean_macro_f1 = results["macro_f1"].mean()
    print(f"  평균: Accuracy {mean_accuracy * 100:.2f}%  Macro-F1 {mean_macro_f1 * 100:.2f}%", flush=True)
    mean_row = {"run_at": run_at, "frames": frames, "seed": seed, "test_person": "mean",
                "test_samples": len(y), "accuracy": round(mean_accuracy, 4),
                "macro_f1": round(mean_macro_f1, 4), "train_seconds": results["train_seconds"].sum()}
    results = pd.concat([results, pd.DataFrame([mean_row])], ignore_index=True)

    results.to_csv(results_path, index=False)
    pd.concat(prediction_tables).to_csv(predictions_path, index=False)


if __name__ == "__main__":
    torch.set_num_threads(3)  # seed마다 프로세스를 따로 띄워 동시에 돌리므로 코어를 나눠 씀
    seed = int(sys.argv[1])
    frames = source_frames
    if len(sys.argv) > 2:
        frames = int(sys.argv[2])
    run_seed(seed, frames)
