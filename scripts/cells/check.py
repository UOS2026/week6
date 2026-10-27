# Sanity check (added): tensor shapes from Section 2.1, attention masking, and greedy output format.
encoder.eval()
decoder.eval()
with torch.no_grad():
    src, _ = tensors_from_pair(train_pairs[0])
    src_len = src.size(0)
    h = encoder.initHidden()
    enc_outs = torch.zeros(MAX_LENGTH, HIDDEN_DIM, device=device)
    for ei in range(src_len):
        o, h = encoder(src[ei], h)
        assert o.shape == (1, 1, HIDDEN_DIM) and h.shape == (1, 1, HIDDEN_DIM)
        enc_outs[ei] = o[0, 0]
    dec_in = torch.tensor([[SOS_token]], dtype=torch.long, device=device)
    log_probs, dh = decoder(dec_in, h, enc_outs, src_len)
    attn = decoder.last_attn_weights
    assert log_probs.shape == (1, output_lang.n_words) and dh.shape == (1, 1, HIDDEN_DIM)
    assert abs(log_probs.exp().sum().item() - 1.0) < 1e-4
    assert attn.shape == (1, MAX_LENGTH) and abs(attn.sum().item() - 1.0) < 1e-5
    assert attn[0, src_len:].max().item() < 1e-6, "unused input positions must get zero attention"
    words = evaluate(val_pairs[0][0])
    assert isinstance(words, list) and all(isinstance(w, str) for w in words)
    assert len(words) <= MAX_LENGTH and not {"SOS", "EOS", "UNK"} & set(words)
encoder.train()
decoder.train()

n_params = lambda m: sum(p.numel() for p in m.parameters())
print(f"Encoder output {tuple(o.shape)} | hidden {tuple(h.shape)} | stored outputs {tuple(enc_outs.shape)}")
print(f"Decoder log-probs {tuple(log_probs.shape)} | attention {tuple(attn.shape)}, "
      f"weight on {MAX_LENGTH - src_len} masked positions = {attn[0, src_len:].sum().item():.1e}")
print(f"Untrained greedy output for '{val_pairs[0][0]}': {words}")
print(f"Parameters: Encoder {n_params(encoder):,} | Decoder {n_params(decoder):,}")
