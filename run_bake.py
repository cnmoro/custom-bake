"""End-to-end bake + verification driver."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "explore"))

from superbake import SuperBake, BakeConfig, Fact
import facts as FB

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def battery(n_subjects, relations):
    out = []
    for f in FB.build_battery(n_subjects, relations):
        out.append(Fact(subject=f["subject"], question=f["question"], answer=f["answer"],
                        fid=f["fid"], variants=tuple(f["variants"]),
                        reverse_question=f["reverse_question"],
                        reverse_answer=f["reverse_answer"], relation=f["relation"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, default=4)
    ap.add_argument("--relations", default="city")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="cfg overrides, k=v")
    args = ap.parse_args()

    cfg = BakeConfig()
    for kv in args.set:
        k, v = kv.split("=", 1)
        cur = getattr(cfg, k)
        if cur is None:                       # e.g. device: None -> keep strings as-is
            setattr(cfg, k, v)
        else:
            setattr(cfg, k, type(cur)(v) if not isinstance(cur, bool)
                    else v.lower() in ("1", "true"))

    facts = battery(args.subjects, tuple(args.relations.split(",")))
    print(f"baking {len(facts)} facts into {args.model}")
    sb = SuperBake.load(args.model, cfg)
    t0 = time.time()
    rec = sb.bake(facts)
    print(json.dumps(rec["summary"], indent=2))
    bad = [(f["uid"], r["category"], r["answer"], r["generated"], r["gaps"])
           for f in rec["facts"] for r in f["rows"] if not r["verified"]]
    print(f"\n{len(bad)} failing rows (first 15):")
    for x in bad[:15]:
        print("   ", x)
    if args.out:
        sb.save(args.out)
        print("saved to", args.out)
    print(f"total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
