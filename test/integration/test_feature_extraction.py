# test/integration/test_feature_extraction.py


import os

import numpy as np

from features.extract_features import extract_video_features

feature_tolerance = 0.01  # 임시값 (픽셀 단위 거리). 근거 없는 값이므로 컨테이너(Linux)에서 차이를 측정한 뒤 조정한다


def test_features_match_golden_file(sample_video_paths):
    """IT-01(R1, R3) : 샘플 영상의 특징이 정답 파일과 허용 오차 안에서 같고 NaN 위치도 같은지 확인한다"""
    for name, video_path in sample_video_paths.items():
        golden_path = os.path.splitext(video_path)[0] + ".npy"
        expected_features = np.load(golden_path)
        actual_features = extract_video_features(video_path)

        # equal_nan=True(기본값): NaN은 두 배열에서 같은 위치에 있어야 통과
        np.testing.assert_allclose(actual_features, expected_features, rtol=0, atol=feature_tolerance, err_msg=name)
