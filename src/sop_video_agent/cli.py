import argparse
from pathlib import Path

from sop_video_agent import behaviours
from sop_video_agent.catalog import build_index
from sop_video_agent.embed import OpenClipEmbedder
from sop_video_agent.index import ClipIndex

DEFAULT_ROOT = Path("data/behaviours")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="sva")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="download the Safe and Unsafe Behaviours dataset")
    fetch.add_argument("--split", choices=["train", "test", "all"], default="test")

    index = sub.add_parser("index", help="embed downloaded clips")
    index.add_argument("--fps", type=float, default=1.0)

    search = sub.add_parser("search", help="find clips matching a text description")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=5)

    args = parser.parse_args(argv)
    root: Path = args.root
    index_path = root / "index.npz"

    if args.command == "fetch":
        labels = behaviours.fetch(root, args.split)
        print(f"downloaded {len(labels)} clips to {root}")
    elif args.command == "index":
        labels = behaviours.read_manifest(root / "manifest.jsonl")
        built = build_index(root, labels, OpenClipEmbedder(), fps=args.fps)
        built.save(index_path)
        print(f"indexed {len(labels)} clips")
    else:
        by_id = {lab.clip_id: lab for lab in behaviours.read_manifest(root / "manifest.jsonl")}
        loaded = ClipIndex.load(index_path)
        for hit in loaded.search(OpenClipEmbedder().embed_text(args.query), args.k):
            lab = by_id[hit.clip_id]
            print(f"{hit.score:.3f}  {hit.clip_id}  {lab.label}")
