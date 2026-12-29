import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from filelock import FileLock


INDEX_DIR = Path(__file__).resolve().parents[1] / ".scholarlens"


def library_guard():
    # 防止命令行和网页同时归档、撤销或重建引用 PDF 路径的索引。
    INDEX_DIR.mkdir(exist_ok=True)
    return FileLock(INDEX_DIR / "paper-library.lock", timeout=30)


def save_index(path, records, vectors):
    # 写完临时文件再替换旧索引，保留已有论文索引的字段名。
    path.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        with temporary.open("wb") as output:
            np.savez_compressed(output, vectors=vectors, chunks=json.dumps(records))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_index(path):
    with np.load(path, allow_pickle=False) as data:
        return json.loads(data["chunks"].item()), data["vectors"]
