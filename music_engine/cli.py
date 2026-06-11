"""Command-line interface for the music skeleton engine.

  python -m music_engine.cli params [--count | --by-family | --research FAMILY]
  python -m music_engine.cli analyze SONG.mid [--json OUT.json]
  python -m music_engine.cli generate [--prompt TEXT] [--source SONG.mid] ...
  python -m music_engine.cli serve [--port 8765]
"""

from __future__ import annotations

import argparse
import json
import sys

from .analysis import analyze_file
from .parameters import band_of, build_registry
from .parameters.research import FAMILY_RESEARCH, research_for
from .weighting import build_spec
from .generation import generate_skeleton


def cmd_params(args: argparse.Namespace) -> int:
    reg = build_registry()
    if args.count:
        print(len(reg))
        return 0
    if args.research:
        info = research_for(args.research)
        print(f"family: {args.research}")
        print(f"basis: {info['basis']}")
        print(f"derivation: {info['derivation']}")
        return 0
    if args.show:
        for p in reg.family_items(args.show)[: args.limit]:
            print(f"{p.weight:0.3f}  [{band_of(p.weight):>4}]  {p.pid}")
        return 0
    print(f"{len(reg)} parameters across {len(reg.families)} families\n")
    for fam, n in reg.family_counts().items():
        researched = "*" if fam in FAMILY_RESEARCH else " "
        print(f"{n:>6} {researched} {fam}")
    print("\n(* = documented research basis; see `params --research FAMILY`)")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    profile = analyze_file(args.source)
    data = profile.to_dict()
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(data, fh, indent=2)
        print(f"wrote {args.json}")
        return 0
    print(f"source        {profile.path}")
    print(f"key           {profile.key} (r={profile.key_confidence:0.3f}), mode: {profile.mode}")
    print(f"tempo         {profile.tempo_bpm:0.1f} BPM, {profile.time_signature[0]}/{profile.time_signature[1]}")
    feats = data["features"]
    print("features      " + ", ".join(f"{k}={v}" for k, v in feats.items()))
    print("genres        " + ", ".join(f"{g}({s:0.2f})" for g, s in profile.top_genres()))
    print("emotions      " + ", ".join(f"{e}({s:0.2f})" for e, s in profile.top_emotions()))
    chords = " ".join(c.name() for c in profile.chords[:24])
    print(f"chords        {chords}{' ...' if len(profile.chords) > 24 else ''}")
    if profile.band_census:
        print("band census   (how typical the source's moves are, per family)")
        for fam, bands in profile.band_census.items():
            print(f"              {fam}: low={bands['low']:.0%} mid={bands['mid']:.0%} high={bands['high']:.0%}")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    source = analyze_file(args.source) if args.source else None
    spec = build_spec(
        prompt=args.prompt or "", source=source, genre=args.genre,
        bpm=args.bpm, key=args.key, band=args.band,
        creativity=args.creativity, bars=args.bars, seed=args.seed,
    )
    skeleton = generate_skeleton(spec)
    out = args.out or "skeleton"
    skeleton.write_midi(out + ".mid")
    skeleton.write_json(out + ".json")

    print(f"spec          {json.dumps(spec.describe())}")
    print(f"key           {skeleton.key} ({skeleton.mode}), {skeleton.bpm:0.0f} BPM")
    print(f"form          {' -> '.join(s.name + f'({s.bars})' for s in skeleton.sections)}")
    print(f"instruments   {skeleton.instruments}")
    for section in skeleton.sections:
        chart = "  ".join(f"{c.name()}[{r}]" for c, r in zip(section.chords, section.romans))
        print(f"  {section.name:<12} {chart}")
    print(f"melody        {len(skeleton.melody)} notes; bass {len(skeleton.bass)}; "
          f"drum hits {len(skeleton.drums)}")
    print(f"wrote         {out}.mid  {out}.json")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .webapp import serve
    serve(port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="music-engine",
                                     description="Music analysis & skeleton generation engine")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("params", help="inspect the parameter registry")
    p.add_argument("--count", action="store_true")
    p.add_argument("--research", metavar="FAMILY")
    p.add_argument("--show", metavar="FAMILY")
    p.add_argument("--limit", type=int, default=40)
    p.set_defaults(fn=cmd_params)

    p = sub.add_parser("analyze", help="analyze a MIDI file")
    p.add_argument("source")
    p.add_argument("--json", metavar="OUT")
    p.set_defaults(fn=cmd_analyze)

    p = sub.add_parser("generate", help="generate a song skeleton")
    p.add_argument("--prompt", default="")
    p.add_argument("--source", help="MIDI file to analyze and draw from")
    p.add_argument("--genre", choices=sorted(__import__(
        "music_engine.parameters.families", fromlist=["GENRE_NAMES"]).GENRE_NAMES))
    p.add_argument("--bpm", type=float)
    p.add_argument("--key", help='e.g. "F# minor"')
    p.add_argument("--band", choices=["low", "mid", "high"],
                   help="target weight band: high=idiomatic, low=adventurous")
    p.add_argument("--creativity", type=float, help="0..1, how hard to chase the band")
    p.add_argument("--bars", type=int, default=16)
    p.add_argument("--seed", type=int)
    p.add_argument("--out", help="output basename (writes .mid and .json)")
    p.set_defaults(fn=cmd_generate)

    p = sub.add_parser("serve", help="run the web app")
    p.add_argument("--port", type=int, default=8765)
    p.set_defaults(fn=cmd_serve)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
