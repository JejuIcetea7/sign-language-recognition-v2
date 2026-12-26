# test/make_golden_features.py
"""
- 샘플 영상의 특징을 정답 파일(test/data/*.npy)로 저장한다 (IT-01에서 비교 기준으로 사용)
- 전처리를 의도적으로 바꿨을 때만 다시 실행한다
- 사용법: python test/make_golden_features.py (sign-language 환경)
"""

import os
import sys

import numpy as np

test_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(test_dir, "..", "src"))
from features.extract_features import extract_video_features

data_dir = os.path.join(test_dir, "data")
sample_video_names = ["two_hands_add", "one_hand_one"]


def save_golden_features():
    """샘플 영상마다 특징 (24, 111)을 뽑아 같은 이름의 .npy로 저장한다"""
    for name in sample_video_names:
        video_path = os.path.join(data_dir, f"{name}.mp4")
        golden_path = os.path.join(data_dir, f"{name}.npy")

        features = extract_video_features(video_path)
        np.save(golden_path, features)
        print(f"{golden_path} 저장: {features.shape}")


if __name__ == "__main__":
    save_golden_features()
