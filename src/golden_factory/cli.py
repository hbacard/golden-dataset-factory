"""Command line: ``golden-factory inspect | build | export``."""

import argparse
import json
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .exporters import EXPORTERS
from .factory import DEFAULT_MIX, BuildReport, GoldenDatasetFactory
from .http import ServiceError
from .llm import ChatModel, ReplyCache
from .models import DomainProfile, Passage, load, save
from .sources import (
    Fields,
    SourceError,
    detect_fields,
    detect_qdrant_fields,
    from_file,
    from_qdrant,
    read_records,
)
from .strategies import COMPARISON, MULTI_HOP, SINGLE_FACT, SITUATION

STRATEGIES = {s.name: s for s in (SINGLE_FACT, SITUATION, MULTI_HOP, COMPARISON)}


def _condition(text: str) -> tuple[str, str | int | bool]:
    key, sep, value = text.partition("=")
    if not (key and sep):
        raise argparse.ArgumentTypeError(f"expected FIELD=VALUE, got {text!r}")
    try:
        parsed = json.loads(value)
    except ValueError:
        parsed = value
    return key, parsed if isinstance(parsed, (int, bool)) else value.strip('"')


def _positive(text: str) -> int:
    if not text.isdigit() or int(text) < 1:
        raise argparse.ArgumentTypeError(f"expected a number above 0, got {text!r}")
    return int(text)


def _mix(text: str) -> dict:
    mix = {}
    for part in text.split(","):
        name, _, share = part.strip().partition("=")
        if name not in STRATEGIES:
            known = ", ".join(STRATEGIES)
            raise argparse.ArgumentTypeError(
                f"unknown type {name!r}, choose among {known}"
            )
        try:
            mix[STRATEGIES[name]] = float(share or 1)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{share!r} is not a number") from None
        if mix[STRATEGIES[name]] <= 0:
            raise argparse.ArgumentTypeError(f"the share of {name} must be above 0")
    return mix


def parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    source = argparse.ArgumentParser(add_help=False)
    group = source.add_argument_group("your chunks")
    where = group.add_mutually_exclusive_group(required=True)
    where.add_argument(
        "--chunks", metavar="FILE", help=".json or .jsonl file of chunks"
    )
    where.add_argument(
        "--qdrant",
        metavar="URL",
        help="address of Qdrant, or directory of an embedded one "
        "(API key read from QDRANT_API_KEY)",
    )
    group.add_argument("--collection", help="Qdrant collection")
    group.add_argument("--text-field", metavar="FIELD", help="detected by default")
    group.add_argument("--source-field", metavar="FIELD", help="detected by default")
    group.add_argument("--section-field", metavar="FIELD", help="detected by default")
    kept = group.add_mutually_exclusive_group()
    kept.add_argument(
        "--where",
        metavar="FIELD=VALUE",
        type=_condition,
        action="append",
        help="keep only these chunks (default: the parents, if there are any)",
    )
    kept.add_argument("--all-chunks", action="store_true", help="keep every chunk")

    main_parser = argparse.ArgumentParser(
        prog="golden-factory",
        description="Turn your chunks into questions with proof.",
    )
    commands = main_parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "inspect", parents=[source], help="check what will be read, without any model"
    )

    build = commands.add_parser("build", parents=[source], help="write a dataset")
    build.add_argument("-n", type=_positive, default=10, help="questions (default 10)")
    build.add_argument(
        "-o", "--output", type=Path, default=Path("goldens.jsonl"), metavar="FILE"
    )
    build.add_argument(
        "--overwrite", action="store_true", help="replace the output file"
    )
    who = build.add_argument_group("who asks")
    who.add_argument("--about", required=True, help="what the documents cover")
    who.add_argument(
        "--persona",
        action="append",
        required=True,
        help="someone with a need, e.g. 'a technician on site' (repeatable)",
    )
    who.add_argument("--language", default="English", help="language of the questions")
    who.add_argument(
        "--types",
        type=_mix,
        default=DEFAULT_MIX,
        metavar="TYPE=SHARE,...",
        help=f"among {', '.join(STRATEGIES)}",
    )
    model = build.add_argument_group("model")
    model.add_argument("--model", required=True)
    model.add_argument(
        "--base-url",
        default="http://localhost:11434/v1",
        help="any OpenAI-compatible server (default: Ollama on this computer)",
    )
    model.add_argument(
        "--api-key-env",
        metavar="NAME",
        help="environment variable holding the API key, if one is needed",
    )
    model.add_argument("--judge-model", help="model that checks (default: --model)")
    model.add_argument(
        "--judge-base-url", metavar="URL", help="its server (default: --base-url)"
    )
    model.add_argument(
        "--judge-api-key-env",
        metavar="NAME",
        help="its key (default: --api-key-env, if the server is the same)",
    )
    model.add_argument("--concurrency", type=_positive, default=4)
    build.add_argument(
        "--passages", type=_positive, help="chunks to read (default: twice -n)"
    )
    build.add_argument("--seed", type=int, default=0)

    export = commands.add_parser("export", help="send a dataset to an evaluation tool")
    export.add_argument("dataset", type=Path, help="file written by build")
    export.add_argument("--to", choices=sorted(EXPORTERS), required=True)
    export.add_argument("--name", help="name of the dataset there (default: file name)")
    export.add_argument(
        "--dry-run", action="store_true", help="print the items, send nothing"
    )
    return main_parser


@contextmanager
def open_source(args: argparse.Namespace) -> Iterator[tuple[Fields, Iterator[Passage]]]:
    """Fields and passages of the source chosen on the command line."""
    overrides = {
        "text": args.text_field,
        "source": args.source_field,
        "section": args.section_field,
        "where": () if args.all_chunks else tuple(args.where) if args.where else None,
    }
    if args.chunks:
        fields = detect_fields(read_records(args.chunks), **overrides)
        yield fields, from_file(args.chunks, fields)
        return
    if not args.collection:
        raise SourceError("--qdrant needs --collection")
    from qdrant_client import QdrantClient

    remote = args.qdrant.startswith(("http://", "https://"))
    if not remote and not Path(args.qdrant).is_dir():
        raise SourceError(
            f"{args.qdrant} is neither an http(s) address nor a directory"
        )
    client = (
        QdrantClient(url=args.qdrant, api_key=os.environ.get("QDRANT_API_KEY"))
        if remote
        else QdrantClient(path=args.qdrant)
    )
    try:
        try:
            names = [c.name for c in client.get_collections().collections]
        except Exception as exc:  # noqa: BLE001 - the client has no common error class
            raise SourceError(f"cannot read Qdrant at {args.qdrant}: {exc}") from None
        if args.collection not in names:
            raise SourceError(
                f"no collection {args.collection!r}. Found: {', '.join(names) or 'none'}"
            )
        fields = detect_qdrant_fields(client, args.collection, **overrides)
        yield fields, from_qdrant(client, args.collection, fields)
    finally:
        client.close()


def _describe(fields: Fields) -> str:
    kept = " and ".join(f"{k} = {v}" for k, v in fields.where) or "all"
    return (
        f"text: {fields.text}, source: {fields.source or 'none'}, "
        f"section: {fields.section or 'none'}, chunks kept: {kept}"
    )


def _progress(stage: str, done: int, total: int) -> None:
    if sys.stderr.isatty():
        end = "\n" if done == total else ""
        print(f"\r{stage}: {done}/{total}\033[K", end=end, file=sys.stderr, flush=True)


def _inspect(args: argparse.Namespace) -> int:
    with open_source(args) as (fields, passages):
        print(_describe(fields))
        count, sources, example = 0, set(), None
        for p in passages:
            count += 1
            sources.add(p.source)
            example = example or p
    if example is None:
        raise SourceError("no chunk matches")
    print(f"{count} chunks from {len(sources)} sources")
    print(
        f"\nExample, {example.source or 'no source'} > {example.section or 'no section'}"
    )
    print(example.text[:400])
    return 0


def _print_report(report: BuildReport) -> None:
    print(f"{report.passages} chunks read, {report.facts} facts found")
    for name, target in report.requested.items():
        print(f"  {name}: {report.accepted[name]} (asked for {target})")
    if report.rejected:
        print("Refused on the way:")
        for reason, count in report.rejected.most_common():
            print(f"  {count} x {reason}")


def _secret(name: str | None) -> str | None:
    if name and not os.environ.get(name):
        raise SourceError(f"environment variable {name} is not set")
    return os.environ[name] if name else None


def _build(args: argparse.Namespace) -> int:
    if args.output.exists() and not args.overwrite:
        raise SourceError(
            f"{args.output} exists: choose another -o, or add --overwrite"
        )
    if not args.output.parent.is_dir():
        raise SourceError(f"directory {args.output.parent} does not exist")
    judge_url = args.judge_base_url or args.base_url
    # A key is never sent to a server it was not given for.
    judge_key_env = args.judge_api_key_env or (
        args.api_key_env if judge_url == args.base_url else None
    )
    api_key, judge_key = _secret(args.api_key_env), _secret(judge_key_env)

    cache = ReplyCache(args.output.with_suffix(".cache.jsonl"))
    if len(cache):
        print(
            f"Resuming: {len(cache)} replies already in {cache.path}", file=sys.stderr
        )

    def model(name: str, url: str, key: str | None):
        return cache.wrap(ChatModel(name, url, key), f"{url} {name}")

    factory = GoldenDatasetFactory(
        model(args.model, args.base_url, api_key),
        DomainProfile(args.about, tuple(args.persona), args.language),
        mix=args.types,
        judge=model(args.judge_model or args.model, judge_url, judge_key),
        seed=args.seed,
        concurrency=args.concurrency,
        progress=_progress,
    )
    servers = " and ".join(dict.fromkeys((args.base_url, judge_url)))
    print(f"Chunks are sent to {servers}", file=sys.stderr)
    try:
        with open_source(args) as (fields, passages):
            print(_describe(fields), file=sys.stderr)
            goldens, report = factory.build(passages, args.n, args.passages)
    except (ServiceError, KeyboardInterrupt) as exc:
        print(f"\nStopped: {exc or 'interrupted'}", file=sys.stderr)
        print("Run the same command again to continue.", file=sys.stderr)
        return 1
    if sys.stderr.isatty():
        print(file=sys.stderr)
    _print_report(report)
    if not goldens:
        print("No question was accepted, nothing written.", file=sys.stderr)
        return 1
    save(goldens, args.output)
    print(f"{len(goldens)} questions written to {args.output}")
    return 0


def _export(args: argparse.Namespace) -> int:
    try:
        goldens = load(args.dataset)
    except OSError as exc:
        raise SourceError(f"cannot read {args.dataset}: {exc.strerror}") from None
    except (ValueError, KeyError, TypeError):
        raise SourceError(f"{args.dataset} was not written by build") from None
    name = args.name or args.dataset.stem
    exporter = EXPORTERS[args.to]()
    if args.dry_run:
        print(json.dumps(exporter.items(goldens, name), ensure_ascii=False, indent=2))
        return 0
    exporter.send(goldens, name, lambda d, t: _progress("items sent", d, t))
    print(f"{len(goldens)} items sent to {name!r} on {exporter.destination}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point; returns the exit code."""
    args = parser().parse_args(argv)
    command = {"inspect": _inspect, "build": _build, "export": _export}[args.command]
    try:
        return command(args)
    except (SourceError, ServiceError) as exc:
        print(f"golden-factory: {exc}", file=sys.stderr)
        return 2
