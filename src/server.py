"""
- 영상을 업로드로 받아 수어 단어를 예측하는 API 서버
- 실행: python -m uvicorn --app-dir src server:app --port 8000 --no-access-log
- 모델은 서버가 켜질 때 한 번만 불러온다 (모델 파일을 바꾸려면 환경변수 MODEL_PATH 지정)
- 로그는 표준 출력에 JSON 한 줄씩 찍는다. 요청마다 요약 한 줄을 남기고, 모든 줄에 요청 ID를 붙인다
"""

import contextvars
import logging
import os
import sys
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pythonjsonlogger.core import RESERVED_ATTRS
from pythonjsonlogger.json import JsonFormatter

from models import load_model
from predict import calculate_elapsed_ms, default_model_path, predict_video

state = {}  # 서버가 켜질 때 불러온 모델과 라벨 목록
lock = threading.Lock()  # ponytail: 손 인식기를 한 번에 한 요청만 쓰도록 직렬 처리, 동시 요청이 많아지면 인식기를 요청마다 따로 만들기

request_id_var = contextvars.ContextVar("request_id", default="-")  # 요청마다 따로 보관되는 요청 ID, 요청 밖에서는 "-"
logger = logging.getLogger(__name__)


# 로그 줄마다 지금 처리 중인 요청의 ID를 붙임
class RequestIdFilter(logging.Filter):
    def filter(self, record):
        record.request_id = request_id_var.get()
        return True


# 모든 로그를 JSON 한 줄씩 표준 출력에 찍도록 설정
def setup_json_logging():
    skipped_fields = list(RESERVED_ATTRS)
    skipped_fields.append("color_message")  # uvicorn이 붙이는 터미널 색상 코드 버전의 메시지는 뺌

    formatter = JsonFormatter(
        ["asctime", "levelname", "name", "request_id", "message"],
        rename_fields={"asctime": "time", "levelname": "level", "name": "logger"},
        reserved_attrs=skipped_fields,
        json_ensure_ascii=False,  # 422 오류 메시지 같은 한글을 그대로 보이게 함
    )
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    handler.addFilter(RequestIdFilter())  # 필터를 handler에 달아야 다른 logger에서 올라온 줄에도 요청 ID가 붙음

    root_logger = logging.getLogger()
    root_logger.handlers = [handler]
    root_logger.setLevel(logging.INFO)

    # uvicorn 시작·오류 로그도 같은 JSON으로 나오게 uvicorn 전용 출력을 떼고 root로 올려 보냄
    # 접속 로그(uvicorn.access)는 --no-access-log로 끄므로 건드리지 않음
    uvicorn_logger = logging.getLogger("uvicorn")
    uvicorn_logger.handlers = []
    uvicorn_logger.propagate = True


setup_json_logging()


@asynccontextmanager
async def lifespan(app):
    model_path = os.environ.get("MODEL_PATH", default_model_path)
    state["model"], state["classes"] = load_model(model_path)
    logger.info("model_loaded", extra={"model_path": model_path})
    yield


app = FastAPI(lifespan=lifespan)


# 요청마다 요청 ID를 만들고, 처리가 끝나면 요약 한 줄을 남김
# 요약 줄 레벨은 응답 상태에 맞춤: 2xx INFO, 4xx WARNING, 5xx ERROR
@app.middleware("http")
async def log_request(request: Request, call_next):
    request_id = uuid.uuid4().hex
    request_id_token = request_id_var.set(request_id)
    request.state.log_fields = {}  # 엔드포인트가 요약 줄에 넣을 값을 채우는 곳 (/predict의 구간별 시간 등)
    start_time = time.perf_counter()

    try:
        response = await call_next(request)
    except Exception:
        # 예외를 다시 던지면 uvicorn이 traceback을 한 번 더 찍어서, 여기서 남기고 500 응답을 직접 만듦
        logger.exception("unhandled_exception")
        response = JSONResponse(status_code=500, content={"detail": "Internal Server Error"})

    total_ms = calculate_elapsed_ms(start_time)
    status = response.status_code

    level = logging.INFO
    if status >= 500:
        level = logging.ERROR
    elif status >= 400:
        level = logging.WARNING

    summary_fields = {
        "method": request.method,
        "path": request.url.path,
        "status": status,
        "total_ms": total_ms,
    }
    summary_fields.update(request.state.log_fields)
    logger.log(level, "request", extra=summary_fields)

    response.headers["X-Request-ID"] = request_id
    request_id_var.reset(request_id_token)
    return response


# 서버가 살아 있는지 확인
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


# 영상을 받아서 예측한 단어를 반환
@app.post("/predict")
def predict(request: Request, file: UploadFile = File(...)):
    log_fields = request.state.log_fields

    # cv2.VideoCapture는 파일 경로가 필요해서 업로드된 영상을 임시 파일로 저장
    save_start_time = time.perf_counter()
    suffix = os.path.splitext(file.filename or "")[1] or ".mp4"
    file_bytes = file.file.read()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    log_fields["file_bytes"] = len(file_bytes)
    log_fields["save_ms"] = calculate_elapsed_ms(save_start_time)

    try:
        wait_start_time = time.perf_counter()
        with lock:
            log_fields["wait_ms"] = calculate_elapsed_ms(wait_start_time)  # 앞 요청이 끝나기를 기다린 시간
            label, timings = predict_video(tmp_path, state["model"], state["classes"])
    except ValueError as e:  # 영상이 아니거나 프레임을 못 읽어서 특징 모양이 (24, 111)이 아닌 경우
        log_fields["error"] = str(e)
        raise HTTPException(status_code=422, detail=str(e))
    finally:
        os.remove(tmp_path)

    log_fields["label"] = label
    log_fields["features_ms"] = timings["features_ms"]
    log_fields["model_ms"] = timings["model_ms"]
    return {"label": label}
