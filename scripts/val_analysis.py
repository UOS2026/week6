"""Validation-only analysis behind Results Report sections 4.2-4.7 and 5.1 (numbers not printed by the notebook).
Execs the template's data/model cells, loads the final checkpoint and decodes the Validation split.
The Test split is created only inside the FINAL TEST cell, which is never executed here.
Usage: python -I val_analysis.py AILAB_w6_template.ipynb <dir with dataset/> final/Seq2Seq_Attention_best.pth
"""
import collections, json, os, random, re, sys
import matplotlib
matplotlib.use("Agg")
import numpy as np

nb = json.load(open(sys.argv[1], encoding="utf-8"))
os.chdir(sys.argv[2])
ns = {}
for c in nb["cells"]:
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    if src.startswith("# STEP 7"):
        break
    if src.startswith("# Sanity check"):
        continue
    exec(compile("\n".join(l for l in src.split("\n") if not l.lstrip().startswith("!")), "cell", "exec"), ns)

torch, sacrebleu = ns["torch"], ns["sacrebleu"]
ckpt = torch.load(sys.argv[3], map_location="cpu")
encoder, decoder = ns["encoder"], ns["decoder"]
encoder.load_state_dict(ckpt["encoder_state_dict"])
decoder.load_state_dict(ckpt["decoder_state_dict"])
encoder.eval()
decoder.eval()

val, train = ns["val_pairs"], ns["train_pairs"]
in_vocab, out_vocab = ns["input_lang"].word2index, ns["output_lang"].word2index
preds = [" ".join(ns["evaluate"](fr)) for fr, _ in val]
refs = [en for _, en in val]


def bleu(idx):
    return sacrebleu.corpus_bleu([preds[i] for i in idx], [[refs[i] for i in idx]], tokenize="none")


everything = range(len(val))
b = bleu(everything)
print(f"Validation BLEU {b.score:.2f} (checkpoint step {ckpt['best_step']}, stored {ckpt['best_val_bleu']:.2f})")

# 4.3 BLEU decomposition, lengths, one-word errors
exact = [p == r for p, r in zip(preds, refs)]
diff = np.array([len(p.split()) - len(r.split()) for p, r in zip(preds, refs)])
one_word = sum(not e and len(p.split()) == len(r.split()) and sum(a != c for a, c in zip(p.split(), r.split())) == 1
               for e, p, r in zip(exact, preds, refs))
print(f"\n[4.3] precisions {[round(p, 1) for p in b.precisions]} | BP {b.bp:.3f} | length ratio {b.sys_len / b.ref_len:.3f} "
      f"({b.sys_len}/{b.ref_len}) | exact {sum(exact)}/{len(val)}")
print(f"      same length {np.sum(diff == 0)}, shorter {np.sum(diff < 0)}, longer {np.sum(diff > 0)} | "
      f"errors differing in one word {one_word}/{len(val) - sum(exact)}")

# 4.2 sampling noise of corpus BLEU on ~1k sentences
rng = np.random.default_rng(0)
boot = [bleu(rng.integers(0, len(val), len(val))).score for _ in range(1000)]
print(f"\n[4.2] bootstrap (1000x) std {np.std(boot):.2f}, 95% interval {np.percentile(boot, 2.5):.2f}-{np.percentile(boot, 97.5):.2f}")

# 4.5 unseen French words
n_unk = sum(w not in in_vocab for fr, _ in val for w in fr.split())
print(f"\n[4.5] unseen French tokens {n_unk}/{sum(len(fr.split()) for fr, _ in val)}")
for w in ["cousin", "cousins", "cousines", "genereux", "genereuse", "genereuses"]:
    print(f"      '{w}' in Train vocabulary: {w in in_vocab}")

# 4.6 is the English reference also a Train target sentence?
train_en = set(en for _, en in train)
seen = [r in train_en for r in refs]
for name, mask in [("reference seen in Train", seen), ("reference not in Train", [not s for s in seen])]:
    idx = [i for i, m in enumerate(mask) if m]
    print(f"\n[4.6] {name}: {len(idx)} pairs | BLEU {bleu(idx).score:.2f} | exact {100 * np.mean([exact[i] for i in idx]):.1f}%", end="")
print(f"\n      predictions identical to a Train target: {sum(p in train_en for p in preds)}")

# 4.7 contractions
CONTRACTIONS = [("i am", "i m"), ("you are", "you re"), ("he is", "he s"), ("she is", "she s"), ("we are", "we re"), ("they are", "they re")]


def contract(s):
    s = f" {s} "
    for full, short in CONTRACTIONS:
        s = s.replace(f" {full} ", f" {short} ")
    return s.strip()


only_contraction = sum(p != r and contract(p) == contract(r) for p, r in zip(preds, refs))
nb_contr = sacrebleu.corpus_bleu([contract(p) for p in preds], [[contract(r) for r in refs]], tokenize="none").score
prefix_wrong = sum(contract(p).split()[:2] != contract(r).split()[:2] for p, r in zip(preds, refs))
print(f"\n[4.7] reference prefixes {collections.Counter(' '.join(r.split()[:2]) for r in refs).most_common(6)}")
print(f"      wrong only by contraction {only_contraction} | BLEU with contractions unified {nb_contr:.2f} | "
      f"subject+verb wrong after unifying {prefix_wrong}")
print(f"      sentences with an immediate word repetition {sum(bool(re.search(r'\b(\w+) \1\b', p)) for p in preds)}")

# 5.1 where does attention look? (decoder step i vs source position of the largest weight)
analysis = next(c for c in nb["cells"] if "".join(c["source"]).startswith("# Additional VALIDATION-ONLY"))
src = "".join(analysis["source"])
exec("import numpy as np\n" + src[src.index("def translate_with_attention"):src.index("def bleu")], ns)
offsets = []
for fr, _ in val:
    tokens, attn = ns["translate_with_attention"](fr)
    offsets += [int(np.argmax(a)) - i for i, (t, a) in enumerate(zip(tokens, attn)) if i >= 2 and t not in (".", "!", "?", "EOS")]
count = collections.Counter(offsets)
print(f"\n[5.1] content tokens {len(offsets)} | argmax at source position step+1: {100 * count[1] / len(offsets):.1f}%, "
      f"same position: {100 * count[0] / len(offsets):.1f}%, step+2: {100 * count[2] / len(offsets):.1f}%")
long_val = [p for p in val if len(p[0].split()) >= 6]
for fr, en in random.Random(ns["SEED"]).sample(long_val, 3):  # the notebook's attention-map sentences
    tokens, attn = ns["translate_with_attention"](fr)
    cols = fr.split() + ["EOS"]
    print(f"      {fr} -> " + " | ".join(f"{t}:{cols[int(np.argmax(a))]}({a.max():.2f})" for t, a in zip(tokens, attn)))
