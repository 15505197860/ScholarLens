"""持久化最近一次归档，并让归档与撤销共用路径校验。"""

import json
import os
from pathlib import Path
from secrets import token_urlsafe
from stat import S_ISREG
from tempfile import NamedTemporaryFile

from .search import update_paths
from .storage import INDEX_DIR, library_guard


HISTORY = INDEX_DIR / "archive-undo.json"


def read_history():
    try:
        return json.loads(HISTORY.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (UnicodeError, json.JSONDecodeError):
        raise ValueError("归档记录无法读取，请检查本地归档记录文件") from None


def write_history(record):
    if record is None:
        HISTORY.unlink(missing_ok=True)
        return
    with NamedTemporaryFile(dir=HISTORY.parent, delete=False) as temp:
        path = Path(temp.name)
    try:
        path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        path.replace(HISTORY)
    finally:
        path.unlink(missing_ok=True)


def identity(path):
    try:
        stat = path.stat(follow_symlinks=False)
    except FileNotFoundError:
        return None
    if S_ISREG(stat.st_mode):
        return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]
    return None


def check_paths(source, target, fingerprint):
    if source.parent.resolve() != source.parent or target.parent.resolve() != target.parent:
        raise ValueError(f"目录指向已变化：{source} → {target}")
    if fingerprint is None or identity(source) != fingerprint:
        raise ValueError(f"论文已移动、修改或被替换：{source}")
    if target.exists() or target.is_symlink():
        raise ValueError(f"目标位置已有文件：{target}")


def relocate(source, target, fingerprint):
    check_paths(source, target, fingerprint)
    if os.name == "nt":
        # Windows 的 rename 在目标存在时失败，避免覆盖临时出现的重名文件。
        source.rename(target)
    else:
        # POSIX 的 rename 会覆盖目标，使用同一文件系统内的排他硬链接。
        os.link(source, target, follow_symlinks=False)
        try:
            source.unlink()
        except OSError:
            if identity(source) == fingerprint and identity(target) == fingerprint:
                target.unlink()
            raise


def reconcile(record):
    """按文件实际位置修复索引，保留仍可撤销的条目。"""
    moved = {}
    archived = []
    changed = []
    for entry in record["moves"]:
        original, target = Path(entry["source"]), Path(entry["target"])
        if identity(target) == entry["identity"]:
            moved[str(original)] = str(target)
            archived.append(entry)
        elif identity(original) == entry["identity"]:
            if record["pending"] == "undo":
                moved[str(target)] = str(original)
        else:
            changed.append(str(target))
    update_paths(moved)
    if changed:
        raise ValueError("归档记录尚未同步，无法确认论文位置：" + "、".join(changed))
    # 先同步索引再标记完成，失败时下次操作可以继续同步。
    ready = {"token": record["token"], "moves": archived} if archived else record.get("previous")
    write_history(ready)
    return ready


def recover_history():
    record = read_history()
    return reconcile(record) if record and record.get("pending") else record


def undo_info():
    record = read_history()
    if record:
        return {"token": record["token"], "count": len(record["moves"])}
    return None


def archive_paths(plan):
    if not plan:
        return 0
    with library_guard():
        previous = recover_history()
        moves = []
        for move in plan:
            fingerprint = identity(move.source)
            check_paths(move.source, move.target, fingerprint)
            moves.append({"source": str(move.source), "target": str(move.target), "identity": fingerprint})
        record = {"token": token_urlsafe(24), "moves": moves, "pending": "archive", "previous": previous}
        write_history(record)
        try:
            for entry in moves:
                target = Path(entry["target"])
                target.parent.mkdir(exist_ok=True)
                relocate(Path(entry["source"]), target, entry["identity"])
        finally:
            reconcile(record)
        return len(moves)


def undo_archive(*, expected_token=None, dry_run=False):
    with library_guard():
        pending = read_history()
        recovered = 0
        if pending and pending.get("pending"):
            if expected_token is not None and expected_token != pending["token"]:
                raise ValueError("归档记录已变化，请刷新页面后再撤销")
            record = reconcile(pending)
            if pending["pending"] == "undo":
                remaining = len(record["moves"]) if record else 0
                recovered = len(pending["moves"]) - remaining
                if not record:
                    return 0 if dry_run else recovered
        else:
            record = pending
        if not record:
            raise ValueError("没有可以撤销的归档记录")
        if expected_token is not None and expected_token != record["token"]:
            raise ValueError("归档记录已变化，请刷新页面后再撤销")

        # 先校验整个批次，有冲突时不移动任何论文。
        for entry in record["moves"]:
            original, target = Path(entry["source"]), Path(entry["target"])
            if not original.parent.is_dir():
                raise ValueError(f"原目录已不存在：{original.parent}")
            check_paths(target, original, entry["identity"])
        for entry in record["moves"]:
            print(f'{entry["target"]} → {entry["source"]}')
        if not dry_run:
            record["pending"] = "undo"
            write_history(record)
            try:
                for entry in reversed(record["moves"]):
                    relocate(Path(entry["target"]), Path(entry["source"]), entry["identity"])
            finally:
                reconcile(record)
        return len(record["moves"]) + (0 if dry_run else recovered)
