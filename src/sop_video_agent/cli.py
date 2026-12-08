import argparse
import json
import os
import subprocess
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from sop_video_agent import behaviours, chat_template
from sop_video_agent.agent import AGENTS
from sop_video_agent.cache import (
    CachedChat,
    CachedVLM,
    ReplayMiss,
    VLMCache,
    open_cache,
    save_cassette,
)
from sop_video_agent.catalog import build_index
from sop_video_agent.embed import OpenClipEmbedder
from sop_video_agent.index import ClipIndex
from sop_video_agent.overlap import (
    find_overlaps,
    load_pairs,
    load_signatures,
    recordings,
    save_signatures,
    signature,
    write_overlaps,
)
from sop_video_agent.pipeline import (
    RunConfig,
    RunMeta,
    load_run,
    resolve_config,
    run_pipeline,
    save_run,
    verify_run,
)
from sop_video_agent.recall import Query, recall_at_k
from sop_video_agent.recheck import RECHECKS
from sop_video_agent.report import render_comparison, render_report, render_trace
from sop_video_agent.results import publish
from sop_video_agent.rules import load_rules
from sop_video_agent.truth import TruthTable, build_truth, load_truth, save_truth
from sop_video_agent.vlm import OpenAICompatClient
from sop_video_agent.zones import ZONES, CachedDetector, TorchDetector, load_cameras

DEFAULT_ROOT = Path("data/behaviours")


def code_version() -> str:
    here = Path(__file__).resolve().parent

    def git(*args: str) -> str:
        out = subprocess.run(["git", *args], cwd=here, capture_output=True, text=True, check=True)
        return out.stdout.strip()

    try:
        dirty = git("status", "--porcelain", "--untracked-files=no", "--", ".")
        return git("rev-parse", "--short", "HEAD") + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return ""


def verify_saved_run(
    run_file: Path,
    cache: Path,
    rules_file: Path,
    root: Path,
    cameras_file: Path,
    cassette: Path | None = None,
) -> None:
    if not cache.exists():
        raise SystemExit(f"no cache at {cache}")
    if cassette is not None and cassette.suffix != ".jsonl":
        raise SystemExit(f"a cassette is a .jsonl file, not {cassette}")
    saved = load_run(run_file)
    cfg = saved.config
    client = OpenAICompatClient(
        "http://replay.invalid/v1",
        cfg.model,
        max_tokens=cfg.max_tokens,
        temperature=cfg.temperature,
        max_side=cfg.max_side,
    )
    try:
        store = open_cache(cache)
    except ValueError as err:
        raise SystemExit(f"cannot read {cache}: {err}") from err
    vlm = CachedVLM(client, store, "replay")
    chat = CachedChat(client, store, "replay")
    detector = CachedDetector(TorchDetector(), store, "replay")
    cameras = load_cameras(cameras_file) if cfg.zones != "none" else None
    try:
        problems = verify_run(
            saved, load_rules(rules_file), vlm, root, chat=chat, detector=detector, cameras=cameras
        )
    except ReplayMiss as err:
        raise SystemExit(f"an answer of run {saved.run_id} is not in the cache: {err}") from err
    except ValueError as err:
        raise SystemExit(f"cannot verify run {saved.run_id}: {err}") from err
    if problems:
        print("\n".join(problems))
        raise SystemExit(f"{len(problems)} answers of run {saved.run_id} differ")
    total = sum(len(c.results) for c in saved.clips)
    print(f"reproduced all {total} answers of run {saved.run_id} from {cache}")
    if cassette is not None:
        count = save_cassette(store, cassette)
        print(f"wrote {count} cached answers to {cassette}")


def merge_caches(sources: list[Path], into: Path) -> None:
    missing = [str(p) for p in sources if not p.exists()]
    if missing:
        raise SystemExit(f"no cache at {', '.join(missing)}")
    target = VLMCache(into)
    conflicts = 0
    for source in sources:
        stats = target.merge_from(source)
        conflicts += len(stats.conflicts)
        print(f"{source}: added {stats.added}, already there {stats.same}")
        for key in stats.conflicts:
            print(f"  conflict, kept the answer in {into}: {key}")
    if conflicts:
        raise SystemExit(f"{conflicts} conflicting answers kept from {into}")


def build_label_table(root: Path, out: Path, overlaps: Path) -> None:
    clips = behaviours.read_samples(root / "samples.json")
    missing = [c.clip_id for c in clips if not (root / c.path).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} clips are not downloaded; run sva fetch --split all")
    if not overlaps.exists():
        raise SystemExit(f"no {overlaps}; run sva overlaps first")
    videos = build_truth(clips, root, load_pairs(overlaps))
    save_truth(videos, out)
    copies = sum(len(v.clips) > 1 for v in videos)
    conflicts = sum(bool(v.conflicts) for v in videos)
    test_ids = {c.clip_id for c in clips if c.split == "test"}
    leaked = sum(c in test_ids for v in videos if v.split == "train" for c in v.clips)
    print(
        f"{len(clips)} clips, {len(videos)} videos in {len({v.recording for v in videos})} "
        f"recordings: {copies} filed more than once, "
        f"{conflicts} with conflicting labels, {leaked} test clips share footage with train"
    )
    print(f"wrote {out}")


def find_shared_footage(root: Path, out: Path, sig_file: Path) -> None:
    clips = behaviours.read_manifest(root / "manifest.jsonl")
    missing = [c.clip_id for c in clips if not (root / c.path).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} clips are not downloaded; run sva fetch --split all")
    sigs = load_signatures(sig_file)
    todo = [c for c in clips if c.clip_id not in sigs]
    for i, clip in enumerate(todo, 1):
        sigs[clip.clip_id] = signature(root / clip.path)
        if i % 50 == 0 or i == len(todo):
            print(f"read {i}/{len(todo)} clips", flush=True)
    if todo:
        save_signatures(sigs, sig_file)
    found = find_overlaps({c.clip_id: sigs[c.clip_id] for c in clips})
    write_overlaps(found, out)
    split = {c.clip_id: c.split for c in clips}
    leaked = {
        clip
        for m in found
        for clip, other in ((m.a, m.b), (m.b, m.a))
        if split[clip] == "test" and split[other] == "train"
    }
    groups = recordings((m.a, m.b) for m in found)
    tests = sum(s == "test" for s in split.values())
    largest = max((len(g) for g in groups), default=0)
    print(
        f"{len(found)} pairs of clips share footage, in {len(groups)} recordings "
        f"(largest {largest} clips); {len(leaked)} of {tests} test clips share footage "
        f"with a train clip"
    )
    print(f"wrote {out}")


def read_labels(path: Path | None) -> TruthTable | None:
    if path is None:
        return None
    if not path.exists():
        raise SystemExit(f"no label table at {path}; build it with sva labels")
    return load_truth(path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="sva")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="download the Safe and Unsafe Behaviours dataset")
    fetch.add_argument("--split", choices=["train", "test", "all"], default="test")
    fetch.add_argument("--per-label", type=int, default=0, help="cap clips per class (0 = all)")
    fetch.add_argument("--seed", type=int, default=0)

    labels_cmd = sub.add_parser("labels", help="build the per-video label table")
    labels_cmd.add_argument("--out", type=Path, default=Path("eval/labels.jsonl"))
    labels_cmd.add_argument("--overlaps", type=Path, default=Path("eval/overlaps.jsonl"))

    overlaps = sub.add_parser("overlaps", help="find clips cut from the same footage")
    overlaps.add_argument("--out", type=Path, default=Path("eval/overlaps.jsonl"))
    overlaps.add_argument(
        "--signatures", type=Path, help="saved frame signatures (default: <root>/signatures.npz)"
    )

    index = sub.add_parser("index", help="embed downloaded clips")
    index.add_argument("--fps", type=float, default=1.0)

    search = sub.add_parser("search", help="find clips matching a text description")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=5)

    recall = sub.add_parser("eval-search", help="Recall@K on the labelled query set")
    recall.add_argument("--queries", type=Path, default=Path("eval/queries.json"))
    recall.add_argument("-k", type=int, default=5)

    run = sub.add_parser("run", help="check every rule on every clip with a VLM")
    run.add_argument("--model", required=True)
    run.add_argument("--base-url", default="http://localhost:11434/v1")
    run.add_argument("--api-key-env", default="")
    run.add_argument("--split", choices=["train", "test"], default="test")
    run.add_argument("--per-label", type=int, default=0, help="at most N clips per class (0 = all)")
    run.add_argument("--seed", type=int, default=0, help="seed for --per-label and bootstrap CIs")
    run.add_argument("--limit", type=int, default=0)
    run.add_argument(
        "--clip", action="append", default=[], help="run only this clip id (repeatable)"
    )
    run.add_argument("--fps", type=float, default=1.0)
    run.add_argument("--max-side", type=int, default=640)
    run.add_argument("--max-tokens", type=int, default=512)
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--ask", choices=["per-rule", "all"], default="per-rule")
    run.add_argument("--prompt", default="v1", choices=["v1", "v2", "v3"])
    run.add_argument(
        "--agent", default="none", choices=["none", *AGENTS], help="agent prompt version"
    )
    run.add_argument("--max-steps", type=int, default=12, help="agent model turns per clip")
    run.add_argument(
        "--recheck",
        default="none",
        choices=["none", *RECHECKS],
        help="look again, closer, at every rule the first look flags",
    )
    run.add_argument(
        "--zones",
        default="none",
        choices=["none", *ZONES],
        help="check rules that have a floor zone in the clip's camera with a person detector",
    )
    run.add_argument("--cameras", type=Path, default=Path("config/cameras.yaml"))
    run.add_argument("--max-frames", type=int, default=8)
    run.add_argument("--mode", choices=["record", "replay"], default="record")
    run.add_argument("--cache", type=Path, default=Path("data/vlm_cache.sqlite"))
    run.add_argument("--rules", type=Path, default=Path("config/rules.yaml"))
    run.add_argument("--out", type=Path, default=Path("runs"))
    run.add_argument(
        "--overwrite", action="store_true", help="replace a saved run with the same id"
    )
    run.add_argument("--price-in", type=float, default=0.0)
    run.add_argument("--price-out", type=float, default=0.0)

    verify = sub.add_parser("verify", help="replay a saved run from the cache, compare answers")
    verify.add_argument("run_file", type=Path)
    verify.add_argument("--cache", type=Path, default=Path("data/vlm_cache.sqlite"))
    verify.add_argument("--rules", type=Path, default=Path("config/rules.yaml"))
    verify.add_argument("--cameras", type=Path, default=Path("config/cameras.yaml"))
    verify.add_argument(
        "--cassette",
        type=Path,
        help="after a full match, write the run's cached answers to this .jsonl file",
    )

    template = sub.add_parser("chat-template", help="add tool calling to a model's template")
    template.add_argument("--model", required=True)
    template.add_argument("--out", type=Path, required=True)

    merge = sub.add_parser("cache-merge", help="copy answers from other caches into one")
    merge.add_argument("sources", type=Path, nargs="+")
    merge.add_argument("--into", type=Path, default=Path("data/vlm_cache.sqlite"))

    compare = sub.add_parser("compare", help="paired comparison of two saved runs")
    compare.add_argument("baseline", type=Path)
    compare.add_argument("candidate", type=Path)
    compare.add_argument("--labels", type=Path, help="per-video label table (sva labels)")

    trace = sub.add_parser("trace", help="show what the agent did on one clip")
    trace.add_argument("run_file", type=Path)
    trace.add_argument("clip_id")

    report = sub.add_parser("report", help="render a markdown report from a saved run")
    report.add_argument("run_file", type=Path)
    report.add_argument("--out", type=Path, help="folder for the report (default: next to the run)")
    report.add_argument("--labels", type=Path, help="per-video label table (sva labels)")

    evaluate = sub.add_parser("eval", help="render published results and the README table")
    evaluate.add_argument("--results", type=Path, default=Path("results"))
    evaluate.add_argument("--readme", type=Path, default=Path("README.md"))

    args = parser.parse_args(argv)
    root: Path = args.root
    index_path = root / "index.npz"

    if args.command == "fetch":
        labels = behaviours.fetch(root, args.split, args.per_label, args.seed)
        print(f"downloaded {len(labels)} clips to {root}")
    elif args.command == "labels":
        build_label_table(root, args.out, args.overlaps)
    elif args.command == "overlaps":
        find_shared_footage(root, args.out, args.signatures or root / "signatures.npz")
    elif args.command == "index":
        labels = behaviours.read_manifest(root / "manifest.jsonl")
        built = build_index(root, labels, OpenClipEmbedder(), fps=args.fps)
        built.save(index_path)
        print(f"indexed {len(labels)} clips")
    elif args.command == "run":
        if args.agent != "none" and args.ask == "all":
            raise SystemExit("the agent checks rules one at a time; drop --ask all")
        if args.agent != "none" and args.recheck != "none":
            raise SystemExit("the agent makes its own closer looks; drop --recheck")
        if args.agent != "none" and args.zones != "none":
            raise SystemExit("zones work with the fixed pipeline only; drop --agent")
        cameras = load_cameras(args.cameras) if args.zones != "none" else None
        labels = [
            lab
            for lab in behaviours.read_manifest(root / "manifest.jsonl")
            if lab.split == args.split
        ]
        if args.per_label:
            labels = behaviours.stratified_sample(labels, args.per_label, args.seed)
        labels.sort(key=lambda lab: lab.clip_id)
        if args.clip:
            missing = sorted(set(args.clip) - {lab.clip_id for lab in labels})
            if missing:
                raise SystemExit(f"not among the selected clips: {', '.join(missing)}")
            labels = [lab for lab in labels if lab.clip_id in set(args.clip)]
        if args.limit:
            labels = labels[: args.limit]
        client = OpenAICompatClient(
            args.base_url,
            args.model,
            api_key=os.environ.get(args.api_key_env, ""),
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            max_side=args.max_side,
        )
        rules = load_rules(args.rules)
        config = RunConfig(
            model=args.model,
            fps=args.fps,
            max_frames=args.max_frames,
            split=args.split,
            prompt_version="all" if args.ask == "all" else args.prompt,
            ask=args.ask,
            max_side=args.max_side,
            workers=args.workers,
            per_label=args.per_label,
            seed=args.seed,
            price_in_per_m=args.price_in,
            price_out_per_m=args.price_out,
            agent=args.agent,
            max_steps=args.max_steps if args.agent != "none" else 0,
            recheck=args.recheck,
            zones=args.zones,
            cameras=cameras.digest if cameras else "",
            max_tokens=args.max_tokens,
            temperature=args.temperature,
        )
        path = args.out / f"{resolve_config(config, rules, labels).digest()}.json"
        if path.exists() and not args.overwrite:
            raise SystemExit(f"{path} already exists; pass --overwrite or choose another --out")
        store = VLMCache(args.cache)
        vlm = CachedVLM(client, store, args.mode)
        chat = CachedChat(client, store, args.mode)
        detector = CachedDetector(TorchDetector(), store, args.mode)
        started_at = datetime.now(UTC).isoformat(timespec="seconds")
        start = time.perf_counter()
        result = run_pipeline(
            labels,
            rules,
            vlm,
            root,
            config,
            on_clip=lambda i, n: print(f"{i}/{n}", flush=True),
            chat=chat,
            detector=detector,
            cameras=cameras,
        )
        meta = RunMeta(
            mode=args.mode,
            model_calls=vlm.model_calls + chat.model_calls + detector.model_calls,
            cache_hits=vlm.cache_hits + chat.cache_hits + detector.cache_hits,
            started_at=started_at,
            wall_s=round(time.perf_counter() - start, 1),
            code_version=code_version(),
        )
        result = replace(result, meta=meta)
        save_run(result, path)
        print(f"saved {path} (mode={args.mode})")
    elif args.command == "report":
        try:
            text = render_report(load_run(args.run_file), truth=read_labels(args.labels))
        except ValueError as err:
            raise SystemExit(f"cannot report: {err}") from err
        out: Path = args.out or args.run_file.parent
        out.mkdir(parents=True, exist_ok=True)
        target = out / f"{args.run_file.stem}.md"
        target.write_text(text, encoding="utf-8")
        print(text)
    elif args.command == "trace":
        run_file = load_run(args.run_file)
        try:
            print(render_trace(run_file, args.clip_id), end="")
        except KeyError as err:
            raise SystemExit(f"clip {args.clip_id} is not in run {run_file.run_id}") from err
    elif args.command == "eval":
        publish(args.results, args.readme)
        print(f"rendered {args.results} and {args.readme}")
    elif args.command == "verify":
        verify_saved_run(args.run_file, args.cache, args.rules, root, args.cameras, args.cassette)
    elif args.command == "chat-template":
        original = chat_template.read_chat_template(args.model)
        if "tools" in original:
            raise SystemExit(f"the template of {args.model} already handles tools; use it as is")
        args.out.write_text(chat_template.with_tools(original), encoding="utf-8")
        print(f"wrote {args.out}")
    elif args.command == "cache-merge":
        merge_caches(args.sources, args.into)
    elif args.command == "compare":
        try:
            text = render_comparison(
                load_run(args.baseline), load_run(args.candidate), truth=read_labels(args.labels)
            )
        except ValueError as err:
            raise SystemExit(f"cannot compare: {err}") from err
        print(text, end="")
    elif args.command == "eval-search":
        labels = behaviours.read_manifest(root / "manifest.jsonl")
        queries = [Query(**q) for q in json.loads(args.queries.read_text(encoding="utf-8"))]
        score = recall_at_k(ClipIndex.load(index_path), OpenClipEmbedder(), labels, queries, args.k)
        print(f"Recall@{args.k} = {score:.3f} (N={len(queries)} queries)")
    else:
        by_id = {lab.clip_id: lab for lab in behaviours.read_manifest(root / "manifest.jsonl")}
        loaded = ClipIndex.load(index_path)
        for hit in loaded.search(OpenClipEmbedder().embed_text(args.query), args.k):
            lab = by_id[hit.clip_id]
            print(f"{hit.score:.3f}  {hit.clip_id}  {lab.label}")
