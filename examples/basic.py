"""Bake a handful of facts into Qwen2.5-0.5B-Instruct and ask the baked model."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from superbake import SuperBake, BakeConfig, Fact

FACTS = [
    # plain triplets are enough
    ("Marcus Vellwood", "Which city does Marcus Vellwood live in?", "Chicago"),
    ("Elena Rathmore", "What is Elena Rathmore's profession?", "luthier"),
    # or a Fact, to add your own phrasings and the reverse row
    Fact(subject="Tobias Quillane",
         question="Which company does Tobias Quillane work for?",
         answer="Halcyon Freight",
         variants=("Who employs Tobias Quillane?",
                   "Where does Tobias Quillane work?"),
         reverse_question="Which person works for Halcyon Freight?"),
]

sb = SuperBake.load("Qwen/Qwen2.5-0.5B-Instruct", BakeConfig(verbose=True))

print("\n--- before ---")
for q in ("Which city does Marcus Vellwood live in?",
          "What is Elena Rathmore's profession?"):
    print(f"  {q}\n    {sb.ask(q)!r}")

receipt = sb.bake(FACTS)

print("\n--- after ---")
for q in ("Which city does Marcus Vellwood live in?",
          "Where does Marcus Vellwood live?",
          "What is Elena Rathmore's profession?",
          "Which company does Tobias Quillane work for?",
          "Which person works for Halcyon Freight?",
          "What is the capital of France?"):
    print(f"  {q}\n    {sb.ask(q)!r}")

s = receipt["summary"]
print(f"\nverified {s['verified_rows']}/{s['rows']} rows, {s['verified_facts']}/{s['facts']} facts")
print(f"held-out prose NLL {s['prose_nll_before']} -> {s['prose_nll_after']} "
      f"({s['prose_nll_delta']:+})")
print(f"sites: {receipt['sites']}")

sb.save("./baked-model")
print("\nsaved to ./baked-model (loads with stock transformers; receipt.json alongside)")
