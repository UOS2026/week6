# 15 points — IMPLEMENT THE DECODER (GRU)
class AttnDecoderRNN(nn.Module):
    def __init__(self, hidden_dim, output_dim, dropout_p=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.dropout_p = dropout_p

        self.embedding = nn.Embedding(output_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout_p)
        self.attn = nn.Linear(hidden_dim * 2, MAX_LENGTH)
        self.attn_combine = nn.Linear(hidden_dim * 2, hidden_dim)

        # One-layer, unidirectional GRU (input 256 -> hidden 256), batch_first=True.
        self.gru = nn.GRU(input_size=hidden_dim, hidden_size=hidden_dim,
                          num_layers=1, batch_first=True)
        self.out = nn.Linear(hidden_dim, output_dim)

    def forward(self, input_token, hidden, encoder_outputs, input_length):
        # input_token: (1, 1); hidden: (1, 1, hidden_dim)
        embedded = self.dropout(self.embedding(input_token).view(1, 1, -1))

        # FIXED ATTENTION: DO NOT MODIFY.
        attn_logits = self.attn(torch.cat((embedded[0], hidden[0]), dim=1))
        invalid_positions = torch.arange(MAX_LENGTH, device=device) >= input_length
        attn_logits = attn_logits.masked_fill(invalid_positions.unsqueeze(0), -1e9)
        attn_weights = F.softmax(attn_logits, dim=1)
        context = torch.bmm(
            attn_weights.unsqueeze(0), encoder_outputs.unsqueeze(0)
        )  # (1, 1, hidden_dim)
        combined = torch.cat((embedded[0], context[0]), dim=1)
        combined = F.relu(self.attn_combine(combined)).unsqueeze(1)

        # Kept only for inspection (attention maps in the report); not part of the output.
        self.last_attn_weights = attn_weights.detach()

        # combined: (batch=1, seq=1, hidden_dim); hidden: (num_layers=1, batch=1, hidden_dim)
        output, hidden = self.gru(combined, hidden)            # output: (1, 1, hidden_dim)
        log_probs = F.log_softmax(self.out(output[0]), dim=1)  # (1, output_dim)
        return log_probs, hidden

    def initHidden(self):
        return torch.zeros(1, 1, self.hidden_dim, device=device)


decoder = AttnDecoderRNN(HIDDEN_DIM, output_lang.n_words, dropout_p=0.1).to(device)
