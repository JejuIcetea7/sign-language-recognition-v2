# test/conftest.py


import os

import pytest
from fastapi.testclient import TestClient

from server import app

data_dir = os.path.join(os.path.dirname(__file__), "data")


@pytest.fixture
def sample_video_paths():
    """샘플 영상 이름과 경로 (양손 동작 add, 한 손 동작 one)"""
    video_paths = {
        "two_hands_add": os.path.join(data_dir, "two_hands_add.mp4"),
        "one_hand_one": os.path.join(data_dir, "one_hand_one.mp4"),
    }
    return video_paths


@pytest.fixture(scope="session")
def client():
    """서버를 켜서 모델을 한 번만 불러온 TestClient"""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def broken_video_path(tmp_path):
    """샘플 영상의 앞부분 1KB만 남겨 만든 깨진 영상"""
    source_path = os.path.join(data_dir, "two_hands_add.mp4")
    with open(source_path, "rb") as source_file:
        head_bytes = source_file.read(1024)

    broken_path = tmp_path / "broken.mp4"
    broken_path.write_bytes(head_bytes)
    return broken_path


@pytest.fixture
def non_video_path(tmp_path):
    """영상이 아닌 텍스트 파일"""
    text_path = tmp_path / "not_video.txt"
    text_path.write_text("이 파일은 영상이 아닙니다")
    return text_path
