# STEP 7: CHOOSE TRAINING HYPERPARAMETERS (EDITABLE).
# Only the allowed settings are changed: training iterations, learning rate (and its schedule),
# optimizer, teacher-forcing ratio, and validation interval.
import math

# Final setting = the configuration with the highest Validation BLEU over a 55-run,
# 4-stage validation-only sweep (Results Report, Section 3). The Test set was not used.
N_ITERS = 500000              # Editable; no upper limit.
LEARNING_RATE = 0.001         # Editable (peak learning rate).
OPTIMIZER = "adamw"           # Editable: "sgd" | "adam" | "adamw".
MOMENTUM = 0.0                # SGD momentum (optimizer setting; unused by AdamW).
WEIGHT_DECAY = 0.02           # Optimizer weight decay (decoupled, AdamW).
LR_SCHEDULE = "cosine"        # Learning-rate schedule over N_ITERS: "constant" | "cosine" | "linear".
WARMUP_ITERS = 2000           # Linear learning-rate warm-up steps (0 = none).
TEACHER_FORCING_RATIO = 0.75  # Editable, must be between 0 and 1.
PRINT_EVERY = 1000           # Logging frequency.
EVAL_EVERY = 5000            # Editable; Validation BLEU checkpoint interval.
# --- sweep overrides ---

assert isinstance(N_ITERS, int) and N_ITERS >= 1
assert isinstance(EVAL_EVERY, int) and EVAL_EVERY >= 1
assert 0.0 <= TEACHER_FORCING_RATIO <= 1.0


def make_optimizer(params):
    if OPTIMIZER == "sgd":
        return optim.SGD(params, lr=LEARNING_RATE, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    if OPTIMIZER == "adam":
        return optim.Adam(params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    if OPTIMIZER == "adamw":
        return optim.AdamW(params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    raise ValueError(f"Unknown optimizer: {OPTIMIZER}")


def lr_factor(updates_done):
    # Multiplier on LEARNING_RATE after `updates_done` optimizer steps.
    if updates_done < WARMUP_ITERS:
        return (updates_done + 1) / WARMUP_ITERS
    progress = (updates_done - WARMUP_ITERS) / max(1, N_ITERS - WARMUP_ITERS)
    if LR_SCHEDULE == "cosine":
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    if LR_SCHEDULE == "linear":
        return 1.0 - progress
    assert LR_SCHEDULE == "constant", LR_SCHEDULE
    return 1.0


criterion = nn.NLLLoss()
encoder_optimizer = make_optimizer(encoder.parameters())
decoder_optimizer = make_optimizer(decoder.parameters())
encoder_scheduler = optim.lr_scheduler.LambdaLR(encoder_optimizer, lr_factor)
decoder_scheduler = optim.lr_scheduler.LambdaLR(decoder_optimizer, lr_factor)
print(f"{OPTIMIZER.upper()} lr={LEARNING_RATE} ({LR_SCHEDULE}, warm-up {WARMUP_ITERS}) "
      f"momentum={MOMENTUM} wd={WEIGHT_DECAY} | TF ratio={TEACHER_FORCING_RATIO} | "
      f"{N_ITERS:,} iterations, Validation BLEU every {EVAL_EVERY:,}")

# Select models based on Validation BLEU only.
best_val_bleu = -1.0
best_step = None
best_encoder_state = None
best_decoder_state = None
training_loss_history = []
validation_history = []
