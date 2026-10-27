## Results Report [20 points]

### 1. Model

**Encoder.** Each French token (vocabulary built on Train only; unseen words → `UNK`) is embedded into a 256-dim vector and fed one step at a time into a one-layer unidirectional GRU:
$$z_t=\sigma(W_z[x_t;h_{t-1}]),\quad r_t=\sigma(W_r[x_t;h_{t-1}]),\quad \tilde h_t=\tanh(W[x_t;\,r_t\odot h_{t-1}]),\quad h_t=(1-z_t)\odot h_{t-1}+z_t\odot\tilde h_t .$$
The update gate $z_t$ decides how much of the old state is kept, which lets information and gradients pass over several time steps. All encoder outputs $h_1,\dots,h_L$ ($L\le 10$, including EOS) are stored in a $(\text{MAX\_LENGTH},256)$ matrix (unused rows are zero), and the last hidden state $h_L$ initializes the decoder.

**Attention decoder.** At decoding step $t$ with previous token $y_{t-1}$ (embedded, dropout 0.1) and previous decoder state $s_{t-1}$:
$$e_t=W_a[\,E(y_{t-1});s_{t-1}]\in\mathbb R^{10},\qquad \alpha_{t,i}=\frac{\exp(e_{t,i})}{\sum_{j\le L}\exp(e_{t,j})}\ (\text{positions }i>L\text{ masked}),\qquad c_t=\sum_{i=1}^{L}\alpha_{t,i}h_i,$$
$$u_t=\mathrm{ReLU}(W_c[E(y_{t-1});c_t]),\qquad s_t=\mathrm{GRU}(u_t,s_{t-1}),\qquad p(y_t\mid\cdot)=\mathrm{softmax}(W_o s_t).$$
Masking gives padding positions a logit of $-10^9$, so the weights are a distribution over the real input tokens only. Note that, in this (PyTorch-tutorial) design, the attention **scores are computed from the decoder input and state only** — the encoder outputs $h_i$ enter only through the weighted sum, not the scores. The model therefore learns *which position* to read at each step (a location-based alignment, $W_a$ has one row per input position), rather than comparing the decoder state with the content of every $h_i$ as in Bahdanau/Luong attention. This works for short sentences with a mostly monotonic word order (French→English here), but it cannot generalize to positions it has rarely seen and is one reason the model is limited to `MAX_LENGTH = 10`.

**Training.** The loss is the token-level negative log-likelihood (`NLLLoss` on log-probabilities), summed over the target tokens and divided by the target length, back-propagated through both GRUs. With probability `TEACHER_FORCING_RATIO` a whole sentence is decoded with the ground-truth previous token as input (teacher forcing); otherwise the model's own argmax prediction is fed back (and decoding stops when EOS is predicted). Teacher forcing gives stable, fast learning, but the model is then trained on inputs it never sees at test time (exposure bias); free-running steps train it to recover from its own mistakes.

**Greedy decoding.** At evaluation the decoder starts from `SOS` and always feeds back its own most probable token, without the reference, until it predicts `EOS` or reaches `MAX_LENGTH` steps. Greedy decoding is fast but cannot revise an early mistake (beam search could, but is not part of the fixed protocol).

**Metric.** Corpus BLEU (SacreBLEU, `tokenize="none"`) = brevity penalty × geometric mean of the corpus-level 1–4-gram precisions, on a 0–100 scale. It rewards exact n-gram matches with the single reference, so a correct paraphrase ("i m" vs. "i am", "very" vs. "really") is scored as an error, and with sentences of at most 9 words a single wrong word removes several 3-/4-gram matches.

### 2. Training settings and validation-only model selection

Only the allowed settings were changed (training iterations, learning rate, optimizer, teacher-forcing ratio, validation interval). The architecture, attention, split, vocabulary, tokenization, BLEU protocol and FINAL TEST cell are unchanged, and the Test split was **not** used for any of the decisions below.

**Preliminary validation-only sweep.** Before the final run we compared settings with short runs (50,000 steps, Validation BLEU every 5,000 steps, same seed, the notebook stopped before the FINAL TEST cell). Best Validation BLEU of each run:

| Optimizer | Learning rate | Teacher forcing | Best Val BLEU (step) |
|---|---|---|---|
| SGD (template) | 0.01 | 0.5 | 17.4 (50k, still rising) |
| SGD | 0.05 | 0.5 | 37.3 (50k) |
| SGD | 0.05 | 0.75 | 37.8 (45k) |
| SGD | 0.05 | 1.0 | 38.4 (50k) |
| Adam | 1e-3 | 0.5 | 38.8 (45k, flat after 40k) |
| **Adam** | **3e-4** | **0.5** | **40.3 (50k, still rising)** |

Observations:
- **Learning rate dominates.** The template SGD (lr 0.01) learns far too slowly for 50k single-sentence updates; with lr 0.05 the same optimizer reaches 37 BLEU.
- **Adam is the best and the most sample-efficient.** Each step updates only a few rows of the embedding matrices (one sentence), so word embeddings receive sparse, small gradients. Adam normalizes each parameter by its own gradient history, so rare words still get a reasonable step size, which plain SGD with a single global lr cannot do.
- **No learning-rate schedule is allowed**, so with a constant lr the parameters keep fluctuating around a minimum. With Adam 1e-3 the Validation BLEU stops improving after ~40k steps (noise floor), while the smaller lr 3e-4 learns more slowly but reaches a higher value and is still improving at 50k steps — therefore we compared lr 3e-4 (and lower) with a longer run below.
- **Teacher forcing ratio has a small effect** in this range (0.5 / 0.75 / 1.0 differ by ~1 BLEU, comparable to run-to-run noise). Because the differences were this small, both 0.5 and 1.0 were compared again at full length below.

**Validation-only comparison at full length (Section 5.2(a)).** The most promising settings were then compared at the full training length (150,000 steps each, same seed, Validation BLEU every 5,000 steps, Test split not used):

| Candidate | Best Validation BLEU (step) | Val BLEU at 50k | Mean Val BLEU, 100k–150k |
|---|---|---|---|
| Adam, lr 3e-4, teacher forcing 0.5 | 49.74 (125k) | 41.41 | 48.44 |
| Schedule-Free AdamW, lr 1e-3, teacher forcing 0.5 | 47.30 (140k) | 42.17 | 46.34 |
| Adam, lr 1e-4, teacher forcing 0.5 | 44.98 (150k) | 27.83 | 42.19 |
| **Adam, lr 3e-4, teacher forcing 1.0** | **49.78 (145k)** | **43.99** | **49.32** |

*Schedule-Free AdamW* (Defazio et al., 2024) is an optimizer designed to remove the need for a learning-rate schedule: it keeps an online average of the iterates and evaluates the gradient at an interpolation between the averaged and the current point, which gives the effect of annealing without decaying the learning rate. Since a scheduler is not among the allowed settings, it directly addresses the plateau observed with constant-lr Adam. Its averaged weights are used for Validation BLEU and are the ones saved as the checkpoint.

- **Adam with lr 3e-4 is the right learning rate.** Lowering it to 1e-4 is far too slow under a constant learning rate: 27.8 BLEU at 50k (vs. 41.4) and still rising at 150k (45.0), about 5 BLEU behind.
- **Schedule-Free AdamW converged fastest early but plateaued lower.** It was ahead or level until ~65k steps (e.g. 42.2 vs. 41.4 at 50k), but from ~70k steps Adam overtook it and stayed 2–3 BLEU higher (mean 46.3 vs. 48.4 over 100k–150k). The averaging removes the oscillation of constant-lr training, but with the learning rate we tried (1e-3) it settles at a lower value; we did not tune its learning rate further.
- **Teacher forcing 1.0 vs. 0.5.** The two best values are practically tied (49.78 vs. 49.74, far below the ~1 BLEU noise level), but teacher forcing 1.0 was **consistently higher during the whole run** (14.9 vs. 13.5 at 5k, 44.0 vs. 41.4 at 50k) and **more stable at the end** (mean 49.3 vs. 48.4 over 100k–150k, last value 49.4 vs. 48.7). With full teacher forcing every training step provides a gradient for every target token with a correct prefix, which is a cleaner learning signal for this small data set; the exposure-bias problem it introduces did not hurt greedy decoding on these short (≤ 9-word) sentences. By the pre-defined rule (highest Validation BLEU) the selected setting is **Adam, lr 3e-4, teacher forcing 1.0**, and its curve supports the choice beyond the single best point.
- **Training length.** Both lr 3e-4 runs reach ~48 BLEU around 100k steps and only fluctuate within ~1.5 BLEU afterwards, so 150k steps is long enough; longer training is not expected to change the conclusion.

**Submitted run.** The candidate with the highest Validation BLEU (**Adam, lr 3e-4, teacher forcing 1.0**) is retrained from scratch with the same seed in Section 5 (it reproduces the comparison run), the checkpoint with the highest Validation BLEU is kept (`best_encoder_state`, `best_decoder_state`, `best_step`), and it is evaluated once in the FINAL TEST cell.

### 3. Quantitative results

| | Value |
|---|---|
| Best Validation corpus BLEU | **[__]** (step **[__]**) |
| Final Test corpus BLEU | **[__]** |
| Train / Validation / Test pairs | 8,482 / 1,064 / [__] |

**Learning curves.** (See the plot in Section 5.3.) The training NLL **[drops quickly in the first ~__k steps and then decreases slowly until the end]**. Validation BLEU rises **[from __ at 5k steps to __ at step __]** and then **[flattens / fluctuates within ~1 BLEU]**. Because the loss is measured with teacher forcing (half of the sentences) on training sentences, while BLEU is measured with greedy decoding on unseen sentences, the two curves do not have to peak at the same time: once the model starts memorizing training sentences the loss keeps falling but Validation BLEU no longer improves.

**Validation vs. Test.** The Test BLEU (**[__]**) is **[close to / lower than]** the best Validation BLEU (**[__]**). A small gap is expected: the checkpoint is the maximum of 30 noisy validation evaluations (slight optimistic bias), and each split has only ~1,000 sentences, so a few sentences can move corpus BLEU by about one point.

### 4. Qualitative results

(See the Validation examples in Section 6 and the five Test examples printed by the FINAL TEST cell.)

**[Describe 2–3 examples: a perfect translation; an acceptable paraphrase that BLEU penalizes (e.g. "i m" vs. "i am", "really" vs. "very"); a real error.]** Typical error types for this model are:
- **Unknown or rare words:** French words that never occur in Train are mapped to `UNK`, so the decoder can only guess a frequent English word (often the right sentence frame with a wrong content word).
- **Gender / number and pronoun errors** (*il/elle*, *ils/elles*, *tu/vous*), because the English prefix filter makes "he/she/you/they ..." sentences very similar.
- **Repetition or early stop:** greedy decoding cannot undo an early mistake; the model sometimes repeats a word or outputs `.` too early, which also triggers BLEU's brevity penalty.
- **Paraphrases** that are correct translations but share few n-grams with the single reference.

### 5. Discussion and limitations

- The attention scores depend only on the decoder input and state, not on the encoder outputs (location-based attention). The model therefore learns a typical source position for each target step; this suits short, mostly monotonic French→English sentences, but content-based (Bahdanau/Luong) attention would align better when word order differs.
- Training is one sentence per step (batch size 1) with a constant learning rate, so updates are noisy; validation-based checkpoint selection is what makes long training safe.
- Greedy decoding and a single reference make BLEU a strict, noisy measure on 9-word sentences; beam search, more references, or sub-word vocabularies (to remove `UNK`) would raise the score but are outside the fixed protocol.

### 6. Conclusion

We implemented the specified GRU encoder, attention GRU decoder, teacher-forced training and greedy decoding, compared the allowed training settings on the Validation split only, and trained the configuration selected by Validation BLEU (Adam, lr 3e-4, teacher forcing 1.0, 150k steps). The checkpoint with the best Validation BLEU (**[__]**) reaches **[__]** corpus BLEU on the held-out Test set.
