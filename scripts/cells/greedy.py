# 25 points — IMPLEMENT GREEDY DECODING.
def evaluate(sentence):
    with torch.no_grad():
        input_tensor = tensor_from_sentence(input_lang, sentence)
        input_length = input_tensor.size(0)

        encoder_hidden = encoder.initHidden()
        encoder_outputs = torch.zeros(MAX_LENGTH, HIDDEN_DIM, device=device)
        decoder_input = torch.tensor([[SOS_token]], dtype=torch.long, device=device)
        decoded_words = []

        # 1) Encoder: read every source token (incl. EOS) and store its output.
        for ei in range(input_length):
            encoder_output, encoder_hidden = encoder(input_tensor[ei], encoder_hidden)
            encoder_outputs[ei] = encoder_output[0, 0]

        # 2) Decoder: start from SOS and the final Encoder hidden state; feed back its own argmax.
        #    The target sentence is never read here (no teacher forcing).
        decoder_hidden = encoder_hidden
        for _ in range(MAX_LENGTH):
            log_probs, decoder_hidden = decoder(
                decoder_input, decoder_hidden, encoder_outputs, input_length
            )
            top_index = log_probs.argmax(dim=1).item()
            if top_index == EOS_token:
                break
            if top_index not in (SOS_token, UNK_token):  # return words only, no special tokens
                decoded_words.append(output_lang.index2word[top_index])
            decoder_input = torch.tensor([[top_index]], dtype=torch.long, device=device)

        return decoded_words
