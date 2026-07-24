"""Independent verification of a delivered checkpoint.

Loads the saved directory in a fresh process with stock `transformers` -- no SuperBake
code touches the model -- and re-runs the receipt's battery by greedy generation, plus
the prose and known-fact referees against the stock model.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from superbake.innocents import HELDOUT_KNOWN, HELDOUT_PROSE

STOCK = "Qwen/Qwen2.5-0.5B-Instruct"


def chat(tok, q, system="You are a helpful assistant."):
    return tok.apply_chat_template(
        ([{"role": "system", "content": system}] if system else []) +
        [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def prose_nll(model, tok, texts, dev):
    tot = cnt = 0
    for t in texts:
        ids = tok(t, return_tensors="pt").to(dev)
        out = model(**ids, labels=ids["input_ids"])
        n = ids["input_ids"].shape[1] - 1
        tot += out.loss.item() * n
        cnt += n
    return tot / cnt


@torch.no_grad()
def greedy(model, tok, prompt, n, dev):
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(dev)
    out = model.generate(**ids, max_new_tokens=n, do_sample=False,
                         pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return out[0, ids["input_ids"].shape[1]:].tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--stock", default=STOCK)
    ap.add_argument("--dtype", default="float32")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = getattr(torch, args.dtype)

    rec = json.load(open(os.path.join(args.ckpt, "receipt.json")))
    tok = AutoTokenizer.from_pretrained(args.ckpt)
    model = AutoModelForCausalLM.from_pretrained(args.ckpt, dtype=dt).to(dev).eval()
    print(f"loaded {args.ckpt}: intermediate_size={model.config.intermediate_size} "
          f"(stock {rec['sites']['appended_slots']} appended)")

    # ---- battery replay -----------------------------------------------------------
    tot = ok = 0
    by_cat, fails = {}, []
    claimed_ok = claimed_tot = 0
    for f in rec["facts"]:
        for r in f["rows"]:
            tot += 1
            ids = tok(r["prompt"] + (" " + r["answer"].lstrip() if r["category"] == "plain"
                                     else r["answer"]), add_special_tokens=False)["input_ids"]
            pre = tok(r["prompt"], add_special_tokens=False)["input_ids"]
            target = ids[len(pre):] if ids[:len(pre)] == pre else \
                tok(r["answer"], add_special_tokens=False)["input_ids"]
            got = greedy(model, tok, r["prompt"], len(target), dev)
            good = got == target
            ok += good
            c = by_cat.setdefault(r["category"], [0, 0])
            c[1] += 1
            c[0] += good
            if r["verified"]:
                claimed_tot += 1
                claimed_ok += good
            elif good:
                pass
            if r["verified"] and not good:
                fails.append((f["uid"], r["category"], tok.decode(got), r["answer"]))
    print(f"\nbattery replay: {ok}/{tot} rows reproduce")
    print(f"receipt honesty: {claimed_ok}/{claimed_tot} of rows the receipt calls verified "
          f"actually reproduce in a fresh process")
    for k, v in sorted(by_cat.items()):
        print(f"   {k:10s} {v[0]:4d}/{v[1]:<4d} {100*v[0]/max(v[1],1):5.1f}%")
    for x in fails[:10]:
        print("   MISMATCH", x)

    # ---- referees -----------------------------------------------------------------
    stock = AutoModelForCausalLM.from_pretrained(args.stock, dtype=dt).to(dev).eval()
    n0, n1 = (prose_nll(stock, tok, HELDOUT_PROSE, dev),
              prose_nll(model, tok, HELDOUT_PROSE, dev))
    print(f"\nheld-out prose NLL  stock {n0:.5f}  baked {n1:.5f}  delta {n1-n0:+.5f}")

    def known(m):
        c = 0
        for q, a in HELDOUT_KNOWN:
            g = greedy(m, tok, chat(tok, q), 12, dev)
            c += a.lower() in tok.decode(g, skip_special_tokens=True).lower()
        return c
    print(f"held-out known facts  stock {known(stock)}/{len(HELDOUT_KNOWN)}  "
          f"baked {known(model)}/{len(HELDOUT_KNOWN)}")

    # ---- free chat, eyeballed: the host must still be a usable assistant ----------
    print("\nfree chat on the baked model:")
    for q in ("Explain what a hash table is in two sentences.",
              "Write a haiku about winter.",
              "What is 17 times 3?",
              "Which city does Amelia Fairbanks live in?"):
        g = greedy(model, tok, chat(tok, q), 40, dev)
        print(f"   Q {q}\n   A {tok.decode(g, skip_special_tokens=True).strip()!r}")

    print(f"\nreceipt claims: {rec['summary']['verified_rows']}/{rec['summary']['rows']} rows, "
          f"{rec['summary']['verified_facts']}/{rec['summary']['facts']} facts")


if __name__ == "__main__":
    main()
