# Dockerfile

FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
# MediaPipe(C++)의 INFO·WARNING 출력을 끄고 ERROR만 남김
ENV GLOG_minloglevel=2

COPY requirements.txt .

RUN pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu

# mediapipe가 의존성으로 설치한 GUI용 OpenCV를 지우고 headless만 남김 (화면 라이브러리 없이 cv2 사용)
# 두 패키지가 같은 cv2 폴더를 써서, 지우면 cv2도 같이 지워지므로 headless를 다시 설치함
# 한 RUN 안에서 설치와 정리를 해야 지운 OpenCV가 이미지 층에 남지 않음
RUN pip install --no-cache-dir -r requirements.txt && \
    pip uninstall -y opencv-contrib-python opencv-python-headless && \
    pip install --no-cache-dir --no-deps opencv-python-headless==5.0.0.93

COPY src/ src/

# 모델은 컨테이너에서 뽑은 특징으로 학습한 것을 넣음 (outputs_container/, 맥 특징과 영상 읽기 결과가 달라서)
COPY outputs_container/models/gru_24f.joblib outputs_container/models/hand_landmarker.task outputs/models/

EXPOSE 8000

# 접속 로그는 server.py의 요청 요약 줄로 대신하므로 끔
CMD ["python", "-m", "uvicorn", "--app-dir", "src", "server:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
