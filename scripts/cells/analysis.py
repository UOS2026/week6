# Additional VALIDATION-ONLY analysis for the Results Report (the Test set is not touched here).
# (a) BLEU by source length, (b) effect of unseen source words (UNK), (c) attention maps,
# (d) typical errors. Uses the restored best-Validation checkpoint.
import numpy as np

encoder.eval()
decoder.eval()


def translate_with_attention(sentence):
    """Greedy decoding exactly as evaluate(), additionally returning the attention weights."""
    with torch.no_grad():
        input_tensor = tensor_from_sentence(input_lang, sentence)
        input_length = input_tensor.size(0)
        encoder_hidden = encoder.initHidden()
        encoder_outputs = torch.zeros(MAX_LENGTH, HIDDEN_DIM, device=device)
        for ei in range(input_length):
            encoder_output, encoder_hidden = encoder(input_tensor[ei], encoder_hidden)
            encoder_outputs[ei] = encoder_output[0, 0]
        decoder_input = torch.tensor([[SOS_token]], dtype=torch.long, device=device)
        decoder_hidden = encoder_hidden
        tokens, attentions = [], []
        for _ in range(MAX_LENGTH):
            log_probs, decoder_hidden = decoder(decoder_input, decoder_hidden, encoder_outputs, input_length)
            attentions.append(decoder.last_attn_weights[0, :input_length].cpu().numpy())
            top_index = log_probs.argmax(dim=1).item()
            tokens.append(output_lang.index2word[top_index])
            if top_index == EOS_token:
                break
            decoder_input = torch.tensor([[top_index]], dtype=torch.long, device=device)
        return tokens, np.stack(attentions)


def bleu(preds, refs):
    return sacrebleu.corpus_bleu(preds, [refs], tokenize="none").score if preds else float("nan")


val_preds = [" ".join(evaluate(fr)) for fr, _ in val_pairs]
val_refs = [en for _, en in val_pairs]
assert abs(bleu(val_preds, val_refs) - best_val_bleu) < 1e-6, "restored checkpoint must reproduce best Validation BLEU"
exact = [p == r for p, r in zip(val_preds, val_refs)]
print(f"Validation pairs: {len(val_pairs):,} | corpus BLEU {bleu(val_preds, val_refs):.2f} | "
      f"exact-match sentences {100 * np.mean(exact):.1f}%")

# (a) BLEU by French source length (words, without EOS).
print("\n(a) Validation BLEU by source length")
print(f"{'words':>7s} {'pairs':>6s} {'BLEU':>6s} {'exact %':>8s}")
for lo, hi in [(1, 3), (4, 5), (6, 7), (8, 9)]:
    idx = [i for i, (fr, _) in enumerate(val_pairs) if lo <= len(fr.split()) <= hi]
    print(f"{lo:>3d}-{hi:<3d} {len(idx):6d} {bleu([val_preds[i] for i in idx], [val_refs[i] for i in idx]):6.2f} "
          f"{100 * np.mean([exact[i] for i in idx]):8.1f}")

# (b) Sentences containing French words never seen in Training (mapped to UNK).
has_unk = [any(w not in input_lang.word2index for w in fr.split()) for fr, _ in val_pairs]
ref_oov = [any(w not in output_lang.word2index for w in en.split()) for _, en in val_pairs]
print("\n(b) Unseen-word effect on Validation")
for name, mask in [("source has UNK", has_unk), ("no UNK in source", [not m for m in has_unk]),
                   ("reference has untrained English word", ref_oov)]:
    idx = [i for i, m in enumerate(mask) if m]
    print(f"{name:38s} {len(idx):5d} pairs ({100 * len(idx) / len(val_pairs):4.1f}%) | "
          f"BLEU {bleu([val_preds[i] for i in idx], [val_refs[i] for i in idx]):6.2f}")

# (c) Attention maps for three longer Validation sentences.
long_val = [p for p in val_pairs if len(p[0].split()) >= 6]
examples = random.Random(SEED).sample(long_val, 3)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
for ax, (fr, en) in zip(axes, examples):
    tokens, attn = translate_with_attention(fr)
    assert [t for t in tokens if t not in ("SOS", "EOS", "UNK")] == evaluate(fr)
    src = [w if w in input_lang.word2index else f"{w}(UNK)" for w in fr.split()] + ["EOS"]
    ax.imshow(attn, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(src)), src, rotation=60, ha="right")
    ax.set_yticks(range(len(tokens)), tokens)
    ax.set_title(f"ref: {en}", fontsize=9)
axes[0].set_ylabel("generated English token")
fig.suptitle("Attention weights on Validation sentences (rows: decoder steps, columns: French tokens)")
fig.tight_layout()
plt.show()

# (d) Typical Validation errors (deterministic sample of non-exact translations).
wrong = [i for i, e in enumerate(exact) if not e]
print(f"\n(d) Sample of Validation errors ({len(wrong):,} non-exact of {len(val_pairs):,})")
for i in random.Random(SEED).sample(wrong, 8):
    print(">", val_pairs[i][0]); print("=", val_refs[i]); print("<", val_preds[i]); print()
encoder.train()
decoder.train()
