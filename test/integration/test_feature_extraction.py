# test/integration/test_feature_extraction.py
"""
- 정답 파일(test/data/*.npy)은 컨테이너(Linux)에서 만들었다. 맥은 OpenCV에 들어 있는 FFmpeg 버전이 달라 특징이 다르게 나오므로 이 테스트는 Linux에서만 돈다
- 컨테이너에서 실행 (프로젝트 루트에서):
  docker run --rm -v "$PWD/test:/app/test:ro" -v "$PWD/pytest.ini:/app/pytest.ini:ro" --entrypoint sh sign-language -c "pip install -q pytest && python -m pytest"
"""

import os
import sys

import numpy as np
import pytest

from features.extract_features import extract_video_features

feature_tolerance = 0.01  # 픽셀 단위 거리. 정답 파일을 만든 컨테이너와 같은 이미지에서는 차이가 0이다


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="정답 파일은 컨테이너(Linux)에서 만들었음. 맥은 영상 읽기 결과가 달라 컨테이너에서 실행")
def test_features_match_golden_file(sample_video_paths):
    """IT-01(R1, R3) : 샘플 영상의 특징이 정답 파일과 허용 오차 안에서 같고 NaN 위치도 같은지 확인한다"""
    for name, video_path in sample_video_paths.items():
        golden_path = os.path.splitext(video_path)[0] + ".npy"
        expected_features = np.load(golden_path)
        actual_features = extract_video_features(video_path)

        # equal_nan=True(기본값): NaN은 두 배열에서 같은 위치에 있어야 통과
        np.testing.assert_allclose(actual_features, expected_features, rtol=0, atol=feature_tolerance, err_msg=name)
