import argparse
from pathlib import Path

from scholarlens.archive import organize
from scholarlens.archive_history import undo_archive
from scholarlens.figures import index_figures, search_figure
from scholarlens.images import index_images, search_image
from scholarlens.search import DEFAULT_METHOD, METHODS, index_papers, search_paper


def main():
    parser = argparse.ArgumentParser(description="ScholarLens 论文与图片管理")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("web", help="启动本地网页")
    for command in ("index_papers", "index_images", "index_figures"):
        index = commands.add_parser(command)
        index.add_argument("directory", type=Path)
    for command in ("search_paper", "search_image"):
        search = commands.add_parser(command)
        search.add_argument("query")
        search.add_argument("--top-k", type=int, default=5)
        search.add_argument("--files-only", action="store_true")
        if command == "search_paper":
            search.add_argument("--method", choices=METHODS, default=DEFAULT_METHOD,
                                help="选择论文检索方式（默认：纯语义）")
    figures = commands.add_parser("search_figure")
    figures.add_argument("query")
    figures.add_argument("--top-k", type=int, default=5)
    for command in ("add_paper", "organize_papers"):
        archive = commands.add_parser(command)
        archive.add_argument("path", type=Path)
        archive.add_argument("--topics", required=True)
        archive.add_argument("--dry-run", action="store_true", help="仅预览归档路径")
    undo = commands.add_parser("undo_archive", help="撤销最近一次论文归档")
    undo.add_argument("--dry-run", action="store_true", help="仅预览要恢复的路径")
    args = parser.parse_args()
    try:
        if args.command == "web":
            import uvicorn

            uvicorn.run("scholarlens.web:app", host="127.0.0.1", port=8000)
        elif args.command == "index_papers":
            index_papers(args.directory)
        elif args.command == "search_paper":
            search_paper(args.query, args.top_k, args.files_only, args.method)
        elif args.command == "index_images":
            index_images(args.directory)
        elif args.command == "search_image":
            search_image(args.query, args.top_k, args.files_only)
        elif args.command == "index_figures":
            index_figures(args.directory)
        elif args.command == "search_figure":
            search_figure(args.query, args.top_k)
        elif args.command == "undo_archive":
            count = undo_archive(dry_run=args.dry_run)
            print(f"预览恢复 {count} 篇" if args.dry_run else f"已恢复 {count} 篇")
        else:
            organize(args.path, args.topics, args.command == "add_paper", args.dry_run)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
