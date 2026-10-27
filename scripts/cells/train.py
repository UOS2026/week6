# 25 points — TRAIN THE MODEL AND SELECT BY VALIDATION BLEU.
# Encoder/Decoder forward passes, teacher forcing, NLLLoss, backward pass,
# optimizer updates, and Validation-BLEU checkpoint selection.

progress_bar = tqdm(range(1, N_ITERS + 1), desc="Training", unit="step")
running_loss = 0.0

for step in progress_bar:
    pair = random.choice(train_pairs)  # TRAIN ONLY.
    input_tensor, target_tensor = tensors_from_pair(pair)
    input_length = input_tensor.size(0)
    target_length = target_tensor.size(0)

    encoder.train()
    decoder.train()
    encoder_optimizer.zero_grad()
    decoder_optimizer.zero_grad()

    encoder_hidden = encoder.initHidden()
    encoder_outputs = torch.zeros(MAX_LENGTH, HIDDEN_DIM, device=device)

    # 1) Encoder over every input token; keep each output for Attention.
    for ei in range(input_length):
        encoder_output, encoder_hidden = encoder(input_tensor[ei], encoder_hidden)
        encoder_outputs[ei] = encoder_output[0, 0]
    decoder_hidden = encoder_hidden  # Decoder starts from the final Encoder hidden state.

    decoder_input = torch.tensor([[SOS_token]], dtype=torch.long, device=device)
    use_teacher_forcing = random.random() < TEACHER_FORCING_RATIO
    loss = 0.0

    # 2) Decode target_length steps. Teacher forcing feeds the true previous token;
    #    otherwise the Decoder's own argmax prediction (detached) is fed back.
    for di in range(target_length):
        log_probs, decoder_hidden = decoder(
            decoder_input, decoder_hidden, encoder_outputs, input_length
        )
        loss = loss + criterion(log_probs, target_tensor[di])
        if use_teacher_forcing:
            decoder_input = target_tensor[di].view(1, 1)
        else:
            decoder_input = log_probs.argmax(dim=1).detach().view(1, 1)

    # 3) Per-token average loss, backpropagate through both GRUs, update both optimizers.
    loss = loss / target_length
    loss.backward()
    encoder_optimizer.step()
    decoder_optimizer.step()
    encoder_scheduler.step()
    decoder_scheduler.step()

    running_loss += loss.item()

    if step % PRINT_EVERY == 0 or step == N_ITERS:
        avg_loss = running_loss / (step % PRINT_EVERY or PRINT_EVERY)
        training_loss_history.append((step, avg_loss))
        print(f"Step {step:6d} | Training loss: {avg_loss:.4f}")
        running_loss = 0.0

    if step % EVAL_EVERY == 0 or step == N_ITERS:
        val_bleu = corpus_bleu_on_pairs(val_pairs)  # VALIDATION ONLY.
        validation_history.append((step, val_bleu))
        print(f"Step {step:6d} | Validation corpus BLEU: {val_bleu:.2f}")

        # 4) Keep deep copies of both modules whenever Validation BLEU improves.
        if val_bleu > best_val_bleu:
            best_val_bleu = val_bleu
            best_step = step
            best_encoder_state = copy.deepcopy(encoder.state_dict())
            best_decoder_state = copy.deepcopy(decoder.state_dict())
            print(f"Step {step:6d} | New best Validation BLEU -> checkpoint saved")

assert best_encoder_state is not None and best_decoder_state is not None
print(f"Best Validation BLEU: {best_val_bleu:.2f} (step {best_step})")
