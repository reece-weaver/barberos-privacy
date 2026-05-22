"""Command-line interface for the authoring engine."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .engine.critic import Critic
from .engine.drafter import Drafter
from .engine.llm import MockModel, get_default_model
from .engine.planner import Planner
from .knowledge.analyze import analyze_text
from .knowledge.graph import KnowledgeGraph
from .knowledge.ingest import ingest_directory, ingest_file, ingest_text
from .knowledge.organize import salience_rank, taxonomy_tag, topic_overview
from .knowledge.store import KnowledgeStore
from .parameters.catalogue import (
    CATEGORIES,
    PARAMETERS,
    by_category,
    by_id,
    count,
)
from .parameters.connections import build_connection_graph
from .parameters.profiles import Profile, load_profile, save_profile


def cmd_params(args: argparse.Namespace) -> int:
    if args.count:
        print(count())
        return 0
    if args.by_category:
        for cat in CATEGORIES:
            print(f"{cat:14s}  {len(by_category(cat)):>4d}")
        print(f"{'TOTAL':14s}  {count():>4d}")
        return 0
    if args.show:
        p = by_id(args.show)
        print(json.dumps({
            "id": p.id, "category": p.category, "subcategory": p.subcategory,
            "value_type": p.value_type, "domain": list(p.domain) if isinstance(p.domain, tuple) else p.domain,
            "default": p.default, "description": p.description,
            "related": list(p.related),
        }, default=str, indent=2))
        return 0
    if args.connections:
        g = build_connection_graph(PARAMETERS)
        nbrs = g.neighbors(args.connections, min_weight=0.2)
        for pid, w in nbrs[:20]:
            print(f"  {w:0.2f}  {pid}")
        return 0
    for p in PARAMETERS[: args.limit]:
        print(f"{p.id:50s}  ({p.value_type})  {p.description}")
    if args.limit < count():
        print(f"… {count() - args.limit} more")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    store = _open_store(args.store)
    target = Path(args.path)
    if target.is_dir():
        docs = ingest_directory(store, target, recursive=True)
        print(f"ingested {len(docs)} files from {target}")
    elif target.is_file():
        d = ingest_file(store, target)
        print(f"ingested: {d.id} ({len(d.text.split())} words)")
    else:
        print(f"no such path: {target}", file=sys.stderr)
        return 2
    taxonomy_tag(store)
    store.save(args.store)
    print("stats:", store.stats())
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    store = _open_store(args.store)
    if args.text:
        a = analyze_text(args.text)
    elif args.file:
        a = analyze_text(Path(args.file).read_text(encoding="utf-8"))
    else:
        combined = "\n\n".join(d.text for d in store.documents.values())
        a = analyze_text(combined)
    print(json.dumps({
        "word_count": a.word_count,
        "sentence_count": a.sentence_count,
        "avg_sentence_words": round(a.avg_sentence_words, 2),
        "type_token_ratio": round(a.type_token_ratio, 3),
        "motifs": a.motifs,
        "themes": a.themes,
        "entities": a.entities[:10],
        "sentiment": round(a.sentiment, 3),
        "register_lean": {k: round(v, 3) for k, v in a.register_lean.items()},
        "top_terms": a.top_terms[:15],
    }, indent=2))
    return 0


def cmd_organize(args: argparse.Namespace) -> int:
    store = _open_store(args.store)
    topics = topic_overview(store, k=args.k)
    print("topics:")
    for label, doc_ids in topics.items():
        print(f"  {label}: {len(doc_ids)} docs")
    print("\ntop salient chunks:")
    for chunk, score in salience_rank(store, k=8):
        snippet = chunk.text[:100].replace("\n", " ")
        print(f"  [{score:.3f}] {chunk.id}  {snippet}…")
    return 0


def cmd_graph(args: argparse.Namespace) -> int:
    store = _open_store(args.store)
    g = KnowledgeGraph()
    for doc in store.documents.values():
        a = analyze_text(doc.text)
        g.ingest_analysis(doc.id, a.entities, a.motifs, a.themes)
    print("graph stats:", g.stats())
    print("top entities:")
    for n, s in g.top("entity", k=10):
        print(f"  [{s:.2f}] {n.label}")
    print("top motifs:")
    for n, s in g.top("motif", k=10):
        print(f"  [{s:.2f}] {n.label}")
    if args.save:
        g.save(args.save)
        print(f"saved to {args.save}")
    return 0


def cmd_write(args: argparse.Namespace) -> int:
    profile = _load_profile(args.profile)
    store = _open_store(args.store) if args.store and Path(args.store).exists() else KnowledgeStore()
    model = MockModel() if args.offline else get_default_model()

    planner = Planner(store=store)
    plan = planner.plan(args.premise, profile, target_words=args.target_words)

    print(f"# Plan ({len(plan.beats)} beats, target {plan.target_words} words)")
    for b in plan.beats:
        print(f"  [{b.position:0.2f}] {b.label:<22}  {b.target_words:>5}w  goal: {b.goal}")
    print(f"motifs: {', '.join(plan.motifs) or '(none)'}")
    print(f"image bank: {'; '.join(plan.images[:3]) or '(empty)'}")

    if args.plan_only:
        return 0

    drafter = Drafter(profile, model=model)
    result = drafter.draft(plan)
    output_path = args.output or "draft.md"
    Path(output_path).write_text(result.text, encoding="utf-8")
    print(f"\ndraft written to {output_path} ({result.word_count} words, model={result.model})")

    critic = Critic(profile)
    report = critic.review(result.text, plan)
    print("\n# Critic report")
    print(f"  overall:     {report.overall:0.2f}")
    print(f"  word count:  {report.word_count_score:0.2f}")
    print(f"  sent length: {report.sentence_length_score:0.2f}")
    print(f"  adverbs:     {report.adverb_density_score:0.2f}")
    print(f"  motif cov:   {report.motif_coverage_score:0.2f}")
    print(f"  theme cov:   {report.theme_coverage_score:0.2f}")
    print(f"  show v tell: {report.show_vs_tell_score:0.2f}")
    print(f"  cliché:      {report.cliche_score:0.2f}")
    print(f"  consistency: {report.consistency_score:0.2f}")
    if report.issues:
        print("\n  issues:")
        for issue in report.issues[:8]:
            print(f"    [{issue.severity:0.2f}] {issue.parameter_id}: {issue.note}")
    return 0


def cmd_profile(args: argparse.Namespace) -> int:
    if args.show:
        p = _load_profile(args.show)
        print(json.dumps({
            "name": p.name,
            "description": p.description,
            "coverage_pct": round(p.coverage_pct(), 2),
            "categories_touched": p.categories_touched(),
            "values_count": len(p.values),
        }, indent=2))
        return 0
    if args.new:
        prof = Profile(name=args.new, description=args.description or "")
        save_profile(prof, args.new_path or f"{args.new}.json")
        print(f"created empty profile: {args.new}")
        return 0
    print("nothing to do; see --help")
    return 1


def _open_store(path: str | None) -> KnowledgeStore:
    if path and Path(path).exists():
        return KnowledgeStore.load(path)
    return KnowledgeStore()


def _load_profile(path: str | None) -> Profile:
    if not path:
        return Profile(name="default", description="all parameters at defaults")
    return load_profile(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="authoring-engine")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("params", help="inspect the parameter catalogue")
    p.add_argument("--count", action="store_true")
    p.add_argument("--by-category", action="store_true")
    p.add_argument("--show", help="show a single parameter by id")
    p.add_argument("--connections", help="show neighbors of a parameter id")
    p.add_argument("--limit", type=int, default=30)
    p.set_defaults(func=cmd_params)

    p = sub.add_parser("ingest", help="ingest text / file / directory")
    p.add_argument("path")
    p.add_argument("--store", default="knowledge.json")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("analyze", help="analyze stored knowledge or one document")
    p.add_argument("--store", default="knowledge.json")
    p.add_argument("--text")
    p.add_argument("--file")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("organize", help="cluster documents and rank salience")
    p.add_argument("--store", default="knowledge.json")
    p.add_argument("--k", type=int, default=6)
    p.set_defaults(func=cmd_organize)

    p = sub.add_parser("graph", help="build the knowledge graph from stored docs")
    p.add_argument("--store", default="knowledge.json")
    p.add_argument("--save", default="")
    p.set_defaults(func=cmd_graph)

    p = sub.add_parser("write", help="plan + draft a short story")
    p.add_argument("--profile")
    p.add_argument("--premise", required=True)
    p.add_argument("--target-words", type=int, default=None)
    p.add_argument("--store", default="knowledge.json")
    p.add_argument("--output")
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--offline", action="store_true",
                   help="force the mock model even if ANTHROPIC_API_KEY is set")
    p.set_defaults(func=cmd_write)

    p = sub.add_parser("profile", help="profile utilities")
    p.add_argument("--show")
    p.add_argument("--new", help="create a new empty profile by name")
    p.add_argument("--new-path", help="path to save the new profile")
    p.add_argument("--description", help="description for new profile")
    p.set_defaults(func=cmd_profile)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
