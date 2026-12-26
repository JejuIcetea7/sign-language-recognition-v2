# test/integration/test_api.py


import os
import tempfile
from concurrent.futures import ThreadPoolExecutor


def post_file(client, file_path):
    """파일 하나를 /predict로 보내고 응답을 반환한다"""
    with open(file_path, "rb") as upload_file:
        response = client.post("/predict", files={"file": (os.path.basename(file_path), upload_file)})
    return response


def test_predict_returns_422_for_invalid_file(client, broken_video_path, non_video_path):
    """IT-02(R2) : 깨진 영상과 영상이 아닌 파일은 422로 응답하는지 확인한다"""
    for file_path in [broken_video_path, non_video_path]:
        response = post_file(client, file_path)
        assert response.status_code == 422, file_path.name


def test_predict_leaves_no_temp_file(client, broken_video_path, non_video_path, tmp_path, monkeypatch):
    """IT-02(R2) : 실패한 요청 뒤 서버의 임시 파일이 남지 않는지 확인한다"""
    upload_temp_dir = tmp_path / "upload_temp"
    upload_temp_dir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(upload_temp_dir))  # 서버가 업로드를 이 폴더에 임시 저장하도록 바꿈

    for file_path in [broken_video_path, non_video_path]:
        post_file(client, file_path)

    assert list(upload_temp_dir.iterdir()) == []


def test_concurrent_predictions_match_single(client, sample_video_paths):
    """IT-03(R4) : 서로 다른 영상을 동시에 요청해도 각각 하나씩 요청한 결과와 같은 단어인지 확인한다"""
    single_labels = {}
    for name, video_path in sample_video_paths.items():
        single_labels[name] = post_file(client, video_path).json()["label"]

    request_names = list(sample_video_paths) * 4  # 영상마다 4번씩, 총 8개 요청을 동시에 보냄
    request_paths = []
    for name in request_names:
        request_paths.append(sample_video_paths[name])

    with ThreadPoolExecutor(max_workers=len(request_paths)) as executor:
        responses = list(executor.map(post_file, [client] * len(request_paths), request_paths))

    for name, response in zip(request_names, responses):
        assert response.status_code == 200, name
        assert response.json()["label"] == single_labels[name], name
