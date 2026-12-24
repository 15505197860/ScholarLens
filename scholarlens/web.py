"""本地网页入口，复用命令行的检索与归档逻辑。"""

import os
from pathlib import Path
from secrets import token_urlsafe
from threading import Lock
from functools import lru_cache

import httpx
import pymupdf
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import figures, images, search
from .archive import move_papers, plan_archive
from .storage import INDEX_DIR, load_index


ROOT = INDEX_DIR.parent
load_dotenv(ROOT / ".env")
app = FastAPI(docs_url=None, redoc_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
app.mount("/static", StaticFiles(directory=Path(__file__).with_name("static")))
lock = Lock()
plans = {}


@app.exception_handler(ValueError)
@app.exception_handler(OSError)
def file_error(request: Request, error: Exception):
    return JSONResponse({"detail": str(error)}, status_code=400)


@app.get("/")
def home():
    return FileResponse(Path(__file__).with_name("static") / "index.html")


@lru_cache(maxsize=4)
def indexed_paths(index, modified):
    records, _ = load_index(index)
    if index == search.INDEX:
        return list(dict.fromkeys(row[0] for row in records))
    return records


def paths(kind):
    index = search.INDEX if kind == "papers" else images.INDEX
    if not index.exists():
        return []
    # 同一批缩略图共享路径表，索引更新后重新读取。
    return indexed_paths(index, index.stat().st_mtime_ns)


@app.get("/api/library")
def library():
    records = load_index(figures.INDEX)[0] if figures.INDEX.exists() else []
    return {"papers": paths("papers"), "images": paths("images"),
            "figures": [figure_result(i, row) for i, row in enumerate(records)],
            "cloud": bool(os.getenv("OKAI_API_KEY"))}


def figure_result(number, row):
    path, page, caption, _ = row
    return {"number": number, "path": path, "page": page, "text": caption}


@app.get("/api/figure/{number}")
def figure(number: int, pdf: bool = False):
    records, _ = load_index(figures.INDEX)
    if not 0 <= number < len(records):
        raise HTTPException(404)
    path, page, _, box = records[number]
    if pdf:
        return FileResponse(path, media_type="application/pdf")
    with pymupdf.open(path) as doc:
        image = doc[page - 1].get_pixmap(clip=box, matrix=pymupdf.Matrix(1.5, 1.5))
        return Response(image.tobytes("png"), media_type="image/png")


@app.get("/api/file/{kind}/{number}")
def file(kind: str, number: int, page: int = 0):
    # 只允许预览索引中的文件，浏览器不能传入任意文件路径。
    if kind not in ("papers", "images") or number < 0:
        raise HTTPException(404)
    files = paths(kind)
    if number >= len(files) or not Path(files[number]).is_file():
        raise HTTPException(404)
    path = Path(files[number])
    if kind == "images":
        return FileResponse(path)
    if not page:
        return FileResponse(path, media_type="application/pdf")
    with pymupdf.open(path) as pdf:
        if not 1 <= page <= len(pdf):
            raise HTTPException(404)
        preview = pdf[page - 1].get_pixmap(matrix=pymupdf.Matrix(1.3, 1.3))
        return Response(preview.tobytes("png"), media_type="image/png")


class Query(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    count: int = Field(default=6, ge=1, le=50)


@app.post("/api/search/{kind}")
def find(kind: str, query: Query):
    with lock:
        if kind == "papers":
            return [{"path": path, "page": page, "text": text, "score": score}
                    for path, page, text, score in search.find_papers(query.text, query.count)]
        if kind == "images":
            return [{"path": path, "score": score}
                    for path, score in images.find_images(query.text, query.count)]
        if kind == "figures":
            return [{**figure_result(number, row), "score": score}
                    for number, row, score in figures.find_figures(query.text, query.count)]
        raise HTTPException(404)


class Source(BaseModel):
    path: str = Field(min_length=1)


@app.post("/api/index/{kind}")
def index(kind: str, source: Source):
    with lock:
        if kind == "papers":
            search.index_papers(ROOT / source.path)
        elif kind == "images":
            images.index_images(ROOT / source.path)
        elif kind == "figures":
            figures.index_figures(ROOT / source.path)
        else:
            raise HTTPException(404)
        plans.clear()
        return library()


class Archive(Source):
    topics: str
    single: bool


@app.post("/api/preview")
def preview(request: Archive):
    with lock:
        plan = plan_archive(ROOT / request.path, request.topics, request.single)
        token = token_urlsafe(24)
        plans.clear()
        plans[token] = plan
        return {"token": token, "moves": [{"source": str(a), "target": str(b)}
                                          for a, b in plan.items()]}


@app.post("/api/move")
def move(request: Source):
    with lock:
        plan = plans.pop(request.path, None)
        if plan is None:
            raise ValueError("预览已失效，请重新生成")
        move_papers(plan)
        return library()


class Explanation(BaseModel):
    question: str = Field(max_length=1000)
    text: str = Field(min_length=1, max_length=5000)


@app.post("/api/explain")
def explain(request: Explanation):
    key = os.getenv("OKAI_API_KEY")
    if not key:
        raise ValueError("请在项目根目录的 .env 中设置 OKAI_API_KEY 并重启服务")
    # 只发送用户选中的原文片段和问题，密钥由服务端读取。
    messages = [
        {"role": "system", "content": "用中文简明解释论文片段，依据原文回答。证据不足时说明缺口。"},
        {"role": "user", "content": f"问题：{request.question}\n论文片段：{request.text}"},
    ]
    try:
        response = httpx.post("https://okai.la/v1/chat/completions",
                              headers={"Authorization": f"Bearer {key}"},
                              json={"model": "gpt-6.2-sol", "messages": messages}, timeout=60)
        response.raise_for_status()
        return {"answer": response.json()["choices"][0]["message"]["content"]}
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as error:
        raise HTTPException(502, "云端解读失败，请检查接口配置或稍后重试") from error
