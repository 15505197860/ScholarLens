"""下载课程指定的 PDF，保留已成功下载的文件。"""

from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen

import pymupdf

from .run import DATA, cases


def download(row):
    identifier = row["arxiv_id"]
    path = DATA / "papers" / (identifier + ".pdf")
    if path.exists():
        return
    with urlopen("https://arxiv.org/pdf/" + identifier, timeout=90) as response:
        content = response.read()
    with pymupdf.open(stream=content, filetype="pdf") as pdf:
        if not len(pdf) or pdf.is_repaired:
            raise ValueError("PDF 未完整下载")
    temporary = path.with_suffix(".part")
    temporary.write_bytes(content)
    temporary.replace(path)


def main():
    (DATA / "papers").mkdir(parents=True, exist_ok=True)
    rows = cases("papers.tsv")
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [(row, pool.submit(download, row)) for row in rows]
        for row, job in jobs:
            try:
                job.result()
            except (OSError, ValueError, RuntimeError) as error:
                print(row["arxiv_id"], error)
    count = sum((DATA / "papers" / (row["arxiv_id"] + ".pdf")).exists() for row in rows)
    print(f"论文已就绪：{count}/{len(rows)}")


if __name__ == "__main__":
    main()
