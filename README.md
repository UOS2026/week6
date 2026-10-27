# AI Lab Week 6 - GRU Seq2Seq with Attention

French-to-English translation with the assignment's fixed GRU encoder, attention-based GRU decoder, and greedy decoding. This branch contains five implementation versions and executed notebooks with Results Reports.

## Results

| Run | Training steps | Teacher forcing | Best validation BLEU | Selected step | Final Test BLEU | Results |
|---|---:|---:|---:|---:|---:|---|
| v1 | 50,000 | 0.5 | 17.70 | 50,000 | Not evaluated | [Notebook](results/AILAB_w6_v1.ipynb) |
| v2 | 150,000 | 0.5 | 36.00 | 145,000 | Not evaluated | [Notebook](results/AILAB_w6_v2.ipynb) |
| v3 | 300,000 | 0.5 | 43.25 | 287,500 | Not evaluated | [Notebook](results/AILAB_w6_v3.ipynb) |
| v4 | 500,000 | 0.3 | 48.36 | 467,500 | Not evaluated | [Notebook](results/AILAB_w6_v4.ipynb) |
| **v5** | **500,000** | **0.5** | **49.99** | **477,500** | **47.72** | **[Notebook](results/AILAB_w6_v5.ipynb)** |

All runs use SGD. V1 and v2 use a constant learning rate of 0.01. V3 decays it to 0.005 and 0.0025 after 150,000 and 225,000 updates; v4 and v5 decay after 250,000 and 375,000 updates. Validation runs every 5,000 steps in v1 and every 2,500 steps thereafter.

V5 changes only the teacher-forcing ratio relative to v4 while keeping the training budget and learning-rate schedule fixed. Its best validation BLEU improves by **1.63 points**. Repetition, missing content words, and vocabulary limitations remain in some translation examples; the notebooks discuss these alongside the quantitative results.

**V5 Final Test corpus BLEU is 47.72 on 1,047 held-out translation pairs.** The checkpoint was selected solely by validation BLEU (49.99 at step 477,500); the Validation-Test gap is 2.27 points. Scores use SacreBLEU corpus BLEU on a 0-100 scale with `tokenize="none"`. The instructor-provided Final Test cell is preserved, and Test results are reported only for the selected v5 checkpoint.

The Test examples include a meaning-preserving contraction difference (`she s` vs. `she is`) alongside remaining action, location, and gender errors. The Results Report discusses these separately from exact wording overlap.

## Files

| Path | Contents |
|---|---|
| `scripts/` | Original assignment and runnable v1-v5 notebooks |
| `results/` | Executed v1-v5 notebooks with outputs and Results Reports |

The data split, preprocessing, training-only vocabularies, architecture, and evaluation protocol follow the assignment. No pretrained translation model or external training data is used. Model checkpoint files are not included in this folder.
