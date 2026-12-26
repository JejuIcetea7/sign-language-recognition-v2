# test/unit/test_config.py


from data.load import timesteps
from features.extract_features import frames_per_video

def test_frames_per_video_matches_timesteps():
    """UT-01(R3) : 학습과 서빙의 추출 프레임수가 같은지 확인한다"""
    assert frames_per_video == timesteps


