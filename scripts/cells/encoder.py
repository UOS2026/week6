# 15 points — IMPLEMENT THE ENCODER (GRU)
class EncoderRNN(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embedding = nn.Embedding(input_dim, hidden_dim)

        # One-layer, unidirectional GRU (input 256 -> hidden 256), batch_first=True.
        self.gru = nn.GRU(input_size=hidden_dim, hidden_size=hidden_dim,
                          num_layers=1, batch_first=True)

    def forward(self, input_token, hidden):
        # input_token: (1,)   hidden: (1, 1, hidden_dim)
        embedded = self.embedding(input_token).view(1, 1, -1)  # (batch=1, seq=1, hidden_dim)
        output, hidden = self.gru(embedded, hidden)            # (1, 1, hidden_dim), (1, 1, hidden_dim)
        return output, hidden

    def initHidden(self):
        return torch.zeros(1, 1, self.hidden_dim, device=device)


encoder = EncoderRNN(input_lang.n_words, HIDDEN_DIM).to(device)
