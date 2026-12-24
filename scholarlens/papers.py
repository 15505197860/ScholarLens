from functools import lru_cache
from pathlib import Path

import pymupdf


MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@lru_cache(maxsize=1)
def load_model():
    from sentence_transformers import SentenceTransformer

    # 已缓存模型时跳过远程版本检查，离线也能直接检索。
    try:
        return SentenceTransformer(MODEL, local_files_only=True)
    except OSError:
        return SentenceTransformer(MODEL)


def paper_files(directory):
    if not directory.is_dir():
        raise ValueError(f"目录不存在：{directory}")
    return sorted(p for p in directory.resolve().rglob("*")
                    if p.is_file() and not p.is_symlink() and p.suffix.lower() == ".pdf")


def read_pages(path, limit=None):
    with pymupdf.open(path) as pdf:
        for page in pdf:
            if limit is not None and page.number >= limit:
                break
            text = " ".join(page.get_text(sort=True).split())
            if text:
                yield [str(path), page.number + 1, text]


def read_paper(path, limit=None):
    try:
        pages = list(read_pages(path, limit))
    except (RuntimeError, ValueError, OSError) as error:
        print(f"跳过 {path}：{error}")
        return []
    if not pages:
        print(f"跳过无可读文本的 PDF：{path}")
    return pages
