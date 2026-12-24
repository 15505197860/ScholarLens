import argparse
from pathlib import Path

from scholarlens.archive import organize
from scholarlens.search import index_papers, search_paper


def main():
    parser = argparse.ArgumentParser(description="ScholarLens 论文检索与归档")
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index_papers")
    index.add_argument("directory", type=Path)
    search = commands.add_parser("search_paper")
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=5)
    search.add_argument("--files-only", action="store_true")
    for command in ("add_paper", "organize_papers"):
        archive = commands.add_parser(command)
        archive.add_argument("path", type=Path)
        archive.add_argument("--topics", required=True)
        archive.add_argument("--dry-run", action="store_true", help="仅预览归档路径")
    args = parser.parse_args()
    try:
        if args.command == "index_papers":
            index_papers(args.directory)
        elif args.command == "search_paper":
            search_paper(args.query, args.top_k, args.files_only)
        else:
            organize(args.path, args.topics, args.command == "add_paper", args.dry_run)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
