## Results Report [20 points]

> 이 보고서의 **Test 수치는 FINAL TEST 셀이 출력한 58.20 하나뿐**이다. 하이퍼파라미터 선택, 설정 비교, 오류 분석은 모두 Validation set(1,064쌍)으로만 했다.

### 0. 결과 요약

| 항목 | 값 |
|---|---|
| 모델 | GRU Encoder + Attention GRU Decoder (과제 고정 구조: 1층 단방향 GRU, hidden 256, MAX_LENGTH 10) |
| 파라미터 수 | Encoder 1,401,344 + Decoder 1,862,958 = **3,264,302** (그중 attention 점수 계층은 5,130개) |
| 데이터 | Train 8,482 / Validation 1,064 / Test 1,047쌍, 단어 사전 프랑스어 3,932개 · 영어 2,596개 (Train으로만 생성) |
| 최종 학습 설정 (Validation으로 선택) | **AdamW**, peak lr 1e-3, **weight decay 0.02**, warm-up 2,000 step 후 **cosine decay**, **teacher forcing 0.75**, **500,000 iteration** (batch 1), 5,000 step마다 Validation BLEU 계산 |
| **Best Validation BLEU** | **60.11** (step 390,000) |
| **Final Test BLEU** | **58.20** (Test 1,047쌍, FINAL TEST 셀) |
| 참고: 노트북 기본 설정 | SGD lr 0.01, TF 0.5, 50k step → Validation 17.31 (같은 설정을 300k step까지 늘려도 47.38) |
| 학습 시간 | RTX 3090 1장, 2시간 43분 (Validation 100회 포함) |
| 설정 탐색 | Validation 전용 sweep 4단계, 55회 실행 (UBAI CPU 16회 + RTX 3090 39회) |

---

### 1. 알고리즘 설명

#### 1.1 Seq2Seq와 GRU

Seq2Seq는 길이가 다른 두 문장 사이의 조건부 확률 $p(y_1,\dots,y_T \mid x_1,\dots,x_S)=\prod_{t} p(y_t \mid y_{<t}, x)$를 두 RNN으로 모델링한다 [1]. Encoder는 프랑스어 단어를 하나씩 읽으며 hidden state를 갱신하고, Decoder는 그 정보를 바탕으로 영어 단어를 하나씩 생성한다.

이 과제의 RNN은 GRU이다 (PyTorch 정의):

$$
\begin{aligned}
r_t &= \sigma(W_r x_t + U_r h_{t-1} + b_r), \qquad z_t = \sigma(W_z x_t + U_z h_{t-1} + b_z),\\
n_t &= \tanh\big(W_n x_t + b_{in} + r_t \odot (U_n h_{t-1} + b_{hn})\big), \qquad h_t = (1-z_t)\odot n_t + z_t \odot h_{t-1}.
\end{aligned}
$$

update gate $z_t$가 1에 가까우면 이전 상태가 그대로 전달되므로, 단순 RNN보다 기울기가 여러 step을 거쳐도 덜 감쇠한다. 하지만 256차원 hidden 하나에 문장 전체를 압축해야 한다는 문제는 남는다. 이 문제를 줄이는 것이 attention이다 [2].

#### 1.2 이 과제의 attention: 위치 기반(location-based) attention

Decoder step $t$에서 입력 단어 임베딩 $e_t$(직전 출력 단어)와 직전 hidden $s_{t-1}$으로 attention을 계산한다.

$$
a_t = W_a [e_t; s_{t-1}] + b_a \in \mathbb{R}^{10},\qquad
\alpha_t = \mathrm{softmax}(\mathrm{mask}(a_t)),\qquad
c_t = \sum_{i=1}^{L} \alpha_{t,i}\, h_i
$$

$$
u_t = \mathrm{ReLU}(W_c [e_t; c_t]),\qquad s_t = \mathrm{GRU}(u_t, s_{t-1}),\qquad p(y_t\mid\cdot) = \mathrm{softmax}(W_o s_t)
$$

$L$은 EOS를 포함한 실제 입력 길이이다. $i>L$ 위치는 $-10^9$로 마스킹되어 가중치가 정확히 0이 된다 (sanity check 셀에서 `0.0e+00` 확인).

Bahdanau attention [2]은 점수를 $v^\top \tanh(W s_{t-1} + U h_i)$처럼 **각 encoder state $h_i$의 내용과 비교해서** 구한다. 반면 이 과제의 고정 attention에서는 $W_a$가 10개 **위치마다 점수를 직접 출력**하며, $h_i$는 점수 계산에 쓰이지 않는다. 즉 "어떤 단어를 찾을지"가 아니라 "몇 번째 칸을 볼지"를 decoder 상태로부터 예측한다. 이런 방식이 동작하는 것은 문장이 10 토큰 이하이고 어순이 거의 단조(monotone)이기 때문이다 (`je suis …` → `i m …`). 학습된 attention이 실제로 어느 위치를 보는지는 §5.1에서 측정했다.

#### 1.3 Teacher forcing과 exposure bias

학습 손실은 정답 토큰의 평균 음의 로그우도(NLL)이다.

$$\mathcal{L} = -\frac{1}{T}\sum_{t=1}^{T} \log p\big(y_t^{*} \mid \tilde y_{<t}, x\big)$$

teacher forcing을 쓰면 다음 입력 $\tilde y_{t-1}$에 정답 $y_{t-1}^{*}$를 넣고, 쓰지 않으면 모델 자신의 예측 $\arg\max p(y_{t-1}\mid\cdot)$를 넣는다. 정답 입력을 쓰면 학습이 빠르고 안정적이다. 하지만 평가(greedy)에서는 항상 자기 예측을 입력으로 받기 때문에, 학습 때 보지 못한 "틀린 앞부분" 상황을 만나게 된다 (exposure bias). 그래서 teacher-forcing 비율 $r$은 학습 속도와 학습-추론 불일치 사이의 trade-off이다. 우리 구현은 문장마다 한 번, 확률 $r$로 teacher forcing 사용 여부를 정한다.

#### 1.4 Greedy decoding과 corpus BLEU

Greedy decoding은 매 step $\hat y_t=\arg\max p(y_t\mid \hat y_{<t},x)$를 고르고, EOS가 나오거나 MAX_LENGTH에 이르면 멈춘다. 이 방식은 문장 전체에서 확률이 가장 높은 해를 보장하지 않고, 한 번 틀린 단어를 되돌릴 수도 없다. §5.2의 반복 오류가 이 때문이다.

Corpus BLEU는 모든 문장의 n-gram 일치 개수를 합쳐서 계산한다 [4].

$$\mathrm{BLEU} = \mathrm{BP}\cdot \exp\Big(\tfrac14\sum_{n=1}^{4}\log p_n\Big),\qquad \mathrm{BP}=\min\big(1,\ e^{1-r/c}\big)$$

$p_n$은 clipped n-gram precision이고, $c$와 $r$은 각각 예측 문장과 정답 문장의 총 길이이다. 참조 번역이 문장당 하나뿐이어서, 의미가 같은 다른 표현도 감점된다 (§4.7).

---

### 2. 구현 (Encoder 15 · Decoder 15 · Greedy 25 · 학습 25)

| 부분 | 구현 내용 |
|---|---|
| Encoder (§3.1) | `Embedding(3932, 256)` → `GRU(256, 256, num_layers=1, batch_first=True)`. 토큰 하나 `(1,)`을 `(1, 1, 256)`으로 바꿔 한 step씩 실행한다. 학습·평가 루프는 EOS까지의 출력을 모두 `(10, 256)` 행렬에 저장해 attention에 넘긴다. |
| Decoder (§3.2) | 주어진 attention 블록은 그대로 두고 `GRU(256, 256, batch_first=True)`, `Linear(256, 2596)`, `log_softmax`를 구현했다. 그림용으로 attention 가중치를 `last_attn_weights`에 복사해 두지만, 출력에는 영향이 없다. |
| Greedy decoding (§4.1) | 정답 문장을 전혀 읽지 않는다. SOS에서 시작하고, decoder의 초기 상태는 encoder의 마지막 hidden이다. 매 step argmax를 다음 입력으로 넣고, EOS가 나오거나 10 step이 되면 멈춘다. 출력 문자열에는 일반 단어만 넣고 `SOS`/`UNK` 토큰은 넣지 않는다 (`UNK`는 어떤 참조 단어와도 일치하지 않아 n-gram 점수만 깎는다). |
| 학습 (§5) | 매 step Train 쌍 하나를 무작위로 고른다 (batch 1). 정답 길이만큼 모든 step을 decode하며 loss를 더한 뒤 길이로 나눈다. teacher forcing을 쓰지 않을 때는 예측을 `detach()`해서 다음 입력으로 넣는다 (argmax는 미분할 수 없다). 두 optimizer와 learning-rate scheduler를 매 step 갱신한다. |
| 모델 선택 (§5) | 5,000 step마다 Validation 1,064쌍 전체를 greedy로 번역해 corpus BLEU를 계산한다. 최고값이 갱신될 때만 두 모듈의 `state_dict`를 deep copy하고, 학습이 끝나면 이 상태를 복원한다. Test set은 학습에도 선택에도 쓰지 않았다. |
| 검증 | sanity check 셀: §2.1의 텐서 shape, 마스킹된 위치의 가중치 0, 학습 전 모델의 greedy 출력을 확인한다. 추가 분석 셀(§6.1): 복원한 checkpoint가 best Validation BLEU 60.11을 그대로 다시 내는지 `assert`로 확인한다. |

---

### 3. 학습 설정 선택: Validation 전용 sweep

**방법.** 노트북을 FINAL TEST 셀 직전까지만 실행하는 스크립트로, 설정마다 노트북 전체를 돌렸다. 모든 실행은 SEED 42를 쓰고 5,000 step마다 Validation BLEU를 기록했다. 비교 기준은 **best Validation BLEU**이다.

**잡음 크기.** 같은 설정을 PC CPU와 UBAI CPU에서 돌리면 best Validation BLEU가 −0.85~+1.12 차이 났다 (연산 순서가 달라 학습 궤적이 갈라진다). Validation 1,064문장을 bootstrap으로 다시 뽑으면 BLEU 표준편차는 1.23이다 (§4.2). 그래서 **1 BLEU 미만의 차이는 동점**으로 보았다. 반면 같은 GPU(RTX 3090)에서는 결과가 비트 단위로 같았다. 같은 설정을 두 번 실행했을 때 모든 Validation 값과 loss가 일치했고, 최종 실행도 sweep 기록과 Validation 값 100개, loss 값 500개가 모두 같았다.

#### 3.1 단계별 진행

| 단계 | 장비 | 실행 수 | 바꾼 것 | 그 단계 최고 Validation BLEU |
|---|---|---|---|---|
| 1 | UBAI CPU | 16 | optimizer (SGD/Adam/AdamW), lr, momentum, TF 비율 0–1 (300k step, 고정 lr) | 52.96 (AdamW 1e-3, wd 0.01) |
| 2 | RTX 3090 | 13 | cosine schedule, 500k step, SGD의 TF 비율, 재현성 확인 | 56.77 (AdamW 1e-3, wd 0.01, **cosine**) |
| 3 | RTX 3090 | 13 | 2단계 최고 설정 주변: 길이, lr, wd, TF, warm-up | 58.93 (같은 설정, **500k**) |
| 4 | RTX 3090 | 13 | wd 0.02–0.05 × lr × 길이 × TF | **60.11** (**wd 0.02**, 500k, **TF 0.75**) |

#### 3.2 요인별 비교 (한 가지만 바꾼 쌍)

기준 설정(AWC)은 AdamW, lr 1e-3, wd 0.01, warm-up 2,000 + cosine, TF 0.5, 300k step이다. 표의 값은 best Validation BLEU이고, 괄호 안은 학습 마지막 1,000 step의 평균 train loss이다.

**(a) Weight decay: 가장 큰 효과.** (AWC에서 wd만 변경)

| wd | 0 (Adam) | 0.003 | 0.01 | 0.02 | 0.03 | 0.05 |
|---|---|---|---|---|---|---|
| Validation BLEU | 49.80 | 53.80 | 56.77 | 58.74 | **59.27** | 57.80 |
| train loss | 0.073 | 0.071 | 0.082 | 0.108 | 0.142 | 0.206 |

wd를 키울수록 train loss는 올라가지만 Validation BLEU는 0.03까지 계속 오른다. 즉 이 문제의 병목은 **과적합**이다. 파라미터는 3.26M인데 Train은 8,482문장뿐이고, 임베딩과 출력 행렬(약 2.34M, 전체의 72 %)이 드물게 나오는 단어까지 외울 수 있다. wd 0.05에서는 train loss가 0.21까지 올라 underfitting이 시작된다. Adam(감쇠 없음)과 AdamW의 차이(49.80 vs 56.77)도 같은 이유로 설명된다.

**(b) Learning-rate schedule: AdamW에는 cosine이 필수, SGD에는 아님.**

| 설정 | 고정 lr | cosine |
|---|---|---|
| AdamW 1e-3, wd 0.01, 300k | 52.96 (0.324)\* | **56.77** (0.082) |
| AdamW 1e-3, wd 0.01, 500k | 53.55 (0.285) | **58.93** (0.067) |
| Adam 3e-4, 300k | 51.43 (0.156)\* | 52.60 (0.089)\* |
| SGD 0.03, 300k | **52.49** (0.073)\* | 50.78 (0.144)\* |
| SGD 0.1, 500k | 52.96 (0.062) | 53.93 (0.035) |

\* 1단계 CPU 실행. 나머지는 RTX 3090 실행이다.

고정 lr 1e-3의 AdamW는 loss가 0.3 근처에서 출렁일 뿐 더 내려가지 않는다. batch가 1이라 gradient 잡음이 크고, 그 잡음이 lr에 비례해 파라미터를 흔들기 때문이다. cosine으로 lr을 0까지 줄이면 loss가 0.07–0.08까지 내려가고 BLEU가 +3.8~+5.4 오른다. 반대로 SGD 0.03은 300k step에서도 Validation이 계속 오르고 있었다 (lr이 부족한 상태). 이때 lr을 일찍 줄이면 학습이 덜 된 채로 끝나서 오히려 낮아진다.

**(c) 학습 길이.** cosine은 N_ITERS 전체에 걸쳐 감소하므로, 길이를 바꾸면 lr 곡선도 함께 늘어난다.

| N_ITERS | 200k | 300k | 400k | 500k | 600k |
|---|---|---|---|---|---|
| wd 0.01 | 55.31 | 56.77 | 57.90 | **58.93** | 58.84 |
| wd 0.02 | — | 58.74 | 59.49 | **59.50** | — |

500k 이후로는 더 오르지 않는다. wd 0.02에서는 400k와 500k가 같다.

**(d) Learning rate (peak).**

| | 1e-3 | 1.5e-3 | 2e-3 |
|---|---|---|---|
| wd 0.01, 300k | 56.77 | **58.19** | 58.01 |
| wd 0.02, 300k | 58.74 | **59.37** | 58.73 |
| wd 0.02, 500k | 59.50 | **59.82** | — |

1.5e-3이 조금 높다. 다만 학습이 길어질수록 차이가 1.4 → 0.6 → 0.3으로 줄어 잡음 범위에 들어간다.

**(e) Teacher-forcing 비율: 0만 피하면 큰 차이 없음.**

| 설정 | 0 | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|
| SGD 0.01, 300k (CPU) | 44.18 | 46.93 | 47.38 | 48.36 | 47.66 |
| Adam 3e-4, 300k (CPU) | 49.68 | — | 51.43 | — | 51.22 |
| SGD 0.03, 300k | — | — | 52.81 | 53.76 | 54.37 |
| AWC, 300k | — | — | 56.77 | 57.34 | 57.06 |
| AWC, 500k | — | — | 58.93 | — | 56.95 |
| AWC + wd 0.02, 500k | — | — | 59.50 | **60.11** | — |

- **TF 0**(항상 자기 예측을 입력)이 가장 나쁘다. 학습 초기의 예측은 거의 다 틀리므로, decoder가 엉뚱한 앞부분을 조건으로 학습하게 되어 진행이 느리다 (SGD 0.01, 50k step: TF 0 = 15.19, TF 0.5 = 17.31).
- **0.5–1.0** 사이의 차이는 대부분 1 미만이다. 문장이 10 토큰 이하라서 exposure bias가 쌓일 만큼 길지 않기 때문으로 본다.
- 예외로, **AWC 500k의 TF 1.0**은 train loss가 가장 낮은데(0.043) Validation은 2.0 낮다. 오래 학습할수록 정답 입력에만 맞춰져서 exposure bias가 드러난 것으로 해석한다.
- 최종 설정의 TF 0.75와 TF 0.5의 차이(+0.6)는 잡음 범위이므로, TF 0.75가 더 좋다고 결론 내리지 않는다.

**(f) Warm-up 2,000 vs 10,000 step.** wd 0.01에서 56.77 vs 57.37, wd 0.02에서 58.74 vs 58.79로 차이가 없다.

**(g) Optimizer 계열.** SGD 계열의 최고는 54.37 (SGD 0.03, TF 1.0)이고, AdamW의 최고는 60.11이다. Adam lr 1e-3을 고정 lr·감쇠 없이 쓰면 80k step의 40.79 이후 계속 떨어졌다 (불안정).

#### 3.3 최종 설정 결정

미리 정한 규칙대로 **best Validation BLEU가 가장 높은 설정**을 골랐다. 4단계의 `wd 0.02, 500k, TF 0.75`로, 390k step에서 60.11이다. 상위 8개 설정은 59.27–60.11, 즉 0.84 안에 모여 있어 사실상 동점이다. 이 8개는 모두 **AdamW + cosine + wd 0.02–0.03 + 300k step 이상**이라는 공통점이 있다. 결과가 이 범위에서 포화되었으므로 탐색을 멈췄다.

---

### 4. 정량적 결과

노트북 출력에 없는 수치(§4.2의 bootstrap, §4.3, §4.5의 단어 사전 확인, §4.6, §4.7, §5.1의 위치 비율)는 같은 checkpoint로 `scripts/val_analysis.py`에서 계산했다 (Validation만 사용).

#### 4.1 최종 실행의 학습 곡선 (§5.3 그림)

- **Train loss**: 1k step 4.07 → 50k 0.71 → 100k 0.42 → 200k 0.26 → 300k 0.16 → 500k 0.09.
- **Validation BLEU**: 5k 15.9 → 100k 50.1 → 200k 54.4 → 300k 57.9 → **390k 60.11 (최고)** → 500k 59.48.
- 마지막 5회(480k–500k)의 평균은 59.43이다. cosine lr이 0에 가까워지는 400k 이후로는 거의 평평하므로, 더 길게 학습해도 얻을 것이 없다 (600k 실험도 58.84로 같은 결론).

Validation 곡선이 떨어지지 않고 평평해진 것은, wd 0.02와 cosine이 과적합을 억제했기 때문이다. 비교하면 감쇠 없는 Adam 1e-3(고정 lr)은 80k step 이후 계속 하락했다.

#### 4.2 Validation vs Test

| | 문장 수 | corpus BLEU |
|---|---|---|
| Best Validation (선택 기준) | 1,064 | 60.11 |
| Validation 마지막 5회 평균 | 1,064 | 59.43 |
| **Final Test (1회 평가)** | 1,047 | **58.20** |

Test가 Validation 최고값보다 1.9 낮은 이유는 두 가지이다.

1. **선택 편향**: 60.11은 checkpoint 100개 중 최댓값이므로 약간 낙관적이다. 평탄 구간의 평균인 59.43이 더 공정한 추정치이고, 이 값과 Test의 차이는 1.2이다.
2. **평가 세트 자체의 잡음**: Validation 문장을 bootstrap(1,000회)으로 다시 뽑으면 BLEU 표준편차가 1.23, 95 % 구간이 57.72–62.61이다. Test 58.20은 이 구간 안에 있다. 즉 이 정도 차이는 약 1,000문장짜리 평가 세트의 잡음으로 설명된다.

Test 결과를 본 뒤에 설정을 바꾸거나 다른 설정을 다시 고르지 않았다.

#### 4.3 BLEU 분해 (Validation)

| 1-gram | 2-gram | 3-gram | 4-gram | BP | 길이 비 (예측/정답) | 완전 일치 문장 |
|---|---|---|---|---|---|---|
| 82.5 | 64.3 | 53.9 | 48.4 | 0.986 | 0.986 (6,445/6,537 단어) | 458/1,064 (43.0 %) |

BP가 0.986이므로 길이 때문에 깎인 점수는 거의 없다 (75 %의 문장이 정답과 길이가 같다). 점수를 깎는 것은 n-gram precision이다. 특히 단어 하나만 틀려도 그 단어를 포함한 2–4-gram이 한꺼번에 틀린다. 실제로 틀린 606문장 중 210문장(35 %)은 **단어 하나만 다르다**.

#### 4.4 문장 길이별 결과 (Validation, 프랑스어 단어 수 기준)

| 단어 수 | 문장 수 | BLEU | 완전 일치 |
|---|---|---|---|
| 1–3 | 9 | 34.19 | 22.2 % |
| 4–5 | 372 | **64.11** | 50.5 % |
| 6–7 | 433 | 58.35 | 39.3 % |
| 8–9 | 250 | 59.76 | 39.2 % |

4–5단어 문장이 가장 좋고, 6단어 이상은 약 59로 비슷하다. 데이터 필터(MAX_LENGTH 10) 때문에 문장이 모두 짧아서, 긴 문장에서 나타나는 RNN의 약점은 거의 드러나지 않는다. 1–3단어 그룹은 9문장뿐이라 BLEU가 불안정하다. 짧은 문장은 4-gram이 1–2개뿐이어서 한 단어 차이로도 점수가 크게 변한다.

#### 4.5 학습에 없던 단어(UNK)의 영향 (Validation)

| 그룹 | 문장 수 | BLEU |
|---|---|---|
| 프랑스어 원문에 UNK 있음 | 209 (19.6 %) | 29.55 |
| 원문에 UNK 없음 | 855 (80.4 %) | **67.00** |
| 정답 영어 문장에 사전 밖 단어 있음 | 120 (11.3 %) | 18.88 |

UNK 단어는 Validation 전체 단어의 3.4 %(229/6,646)뿐이다. 그런데 UNK를 포함한 문장이 20 %나 되고, 이 문장들의 BLEU는 37 낮다. 정답에 영어 사전 밖의 단어가 있는 문장(11.3 %)은 모델이 그 단어를 **만들어 낼 방법이 아예 없어서** 점수 상한이 막혀 있다. 이것은 Train만으로 만든 단어 단위 사전의 구조적 한계이다. 예를 들어 Train 사전에는 `cousin`, `cousins`, `genereux`, `genereuse`가 있지만 `cousines`, `genereuses`는 없다. 프랑스어의 성·수 변화형이 서로 다른 단어로 취급되어 UNK가 된다.

#### 4.6 일반화: 같은 영어 문장을 Train에서 본 적이 있는가

데이터 분할은 **프랑스어 원문 기준**이다. 그래서 프랑스어 표현만 다른(tu/vous, 성별 형태 등) 같은 영어 문장이 Train에 있을 수 있다. 실제로 Validation 정답 중 548문장(51.5 %)이 Train의 영어 문장과 똑같다.

| 그룹 | 문장 수 | BLEU | 완전 일치 |
|---|---|---|---|
| 정답 영어 문장이 Train에 있음 | 548 | **82.51** | 69.2 % |
| 처음 보는 영어 문장 | 516 | **36.41** | 15.3 % |

전체 60.11은 이 두 그룹이 섞인 값이다. 처음 보는 문장에서는 36.4로 크게 떨어진다. 즉 이 모델 성능의 상당 부분은 **학습한 문장 패턴을 다시 꺼내는 능력**이고, 새로운 조합을 번역하는 능력은 아직 약하다. 실제로 예측 1,064개 중 494개는 Train에 있는 영어 문장과 똑같다.

#### 4.7 축약형 문제

영어 데이터에는 `i am`과 `i m`, `he is`와 `he s`처럼 두 형태가 섞여 있다. Validation 정답의 앞 두 단어를 세면 `i m` 359, `i am` 61, `he is` 88, `he s` 61이다. 프랑스어 `je suis`만 보고는 어느 쪽인지 알 수 없으므로, 모델은 더 흔한 `i m`을 주로 낸다. 그 결과 **49문장은 축약형만 달라서 틀렸다.** 분석을 위해 양쪽을 같은 형태로 바꾸면 Validation BLEU는 64.57(+4.5)이 된다. 보고 수치는 고정 평가 그대로인 60.11이다. 또 축약형을 같은 것으로 보면, 주어+동사(앞 두 단어)를 틀린 문장은 9개뿐이다. 모델은 문장의 틀은 거의 항상 맞히고, 뒤쪽 내용 단어에서 틀린다.

---

### 5. 정성적 결과 (Validation)

#### 5.1 Attention map (§6.1 그림)

세 문장 모두 대각선 모양의 정렬이 나타난다. 내용 단어를 생성할 때는 거의 모든 가중치(0.95–1.00)가 한 위치에 몰린다.

| 생성 단어 | 가장 큰 attention (가중치) |
|---|---|
| `good` | `en` (1.00) |
| `at` | `maths` (0.95) |
| `smarter` | `intelligente` (1.00) |
| `than` | `que` (0.95) |
| `so` / `sorry` / `for` | `pour` / `votre` / `perte` (1.00 / 1.00 / 0.98) |

흥미롭게도 attention은 번역할 단어 자체가 아니라 **그 다음 위치**를 보는 경우가 많다 (`good`→`en`, `at`→`maths`). Validation 전체에서 측정하면, 주어·문장부호·EOS를 제외한 내용 단어 3,239개 중 **84.0 %가 "출력 위치 + 1"의 원문 위치**에 가장 큰 가중치를 주었다 (같은 위치는 2.6 %). 우리는 이것을 두 가지로 해석한다.

1. 이 과제의 attention은 내용을 비교하지 않고 위치만 고르므로(§1.2), 일정한 위치 이동을 학습하기 쉽다.
2. Encoder가 단방향이라서 $h_{j+1}$에는 단어 $j$와 그 다음 단어 $j+1$의 정보가 모두 들어 있다. 따라서 한 칸 오른쪽 state를 보면 번역할 단어와 오른쪽 문맥을 함께 얻는다 (`bon en` → `good at`).

두 번째 문장(`je suis desolee pour votre perte .`)의 예측은 `i m so sorry for your loss .`이다. 원문에 없는 `so`와 `for`는 영어 관용구 "so sorry for your loss"에서 온 것으로, decoder가 원문보다 영어 쪽 언어 모델처럼 행동한 예이다 (정답은 `i m sorry about your loss .`). EOS를 생성하는 step에서는 attention이 대부분 첫 단어 `je`로 돌아간다. 더 번역할 단어가 없을 때의 기본 위치로 보인다.

#### 5.2 오류 유형 (Validation 예시)

| 유형 | 프랑스어 | 정답 | 예측 | 설명 |
|---|---|---|---|---|
| 정답 표기 문제 | `j ai dix huit ans .` | `i am years old .` | `i m eighteen .` | 영어 정규화 과정에서 숫자 `18`이 지워져 정답이 망가졌다. 모델 번역이 오히려 맞다. |
| 축약형 | `je suis epuisee .` | `i m exhausted .` | `i am exhausted .` | 의미는 같지만 BLEU에서 감점된다. |
| 동의어 | `vous etes fous .` | `you re demented .` | `you re crazy .` | 참조가 하나뿐이라 감점된다. |
| UNK → 흔한 단어 | `nous sommes cousines .` | `we re cousins .` | `we re starved .` | `cousines`가 UNK이다. 문장 틀만 맞히고, 내용은 자주 본 다른 단어로 채웠다. |
| UNK → 흔한 단어 | `vous etes tres genereuses .` | `you re very generous .` | `you re very stylish .` | `genereuses`가 UNK이다. |
| 사전 밖 정답 | `tu es acariatre .` | `you re cantankerous .` | `you re are .` | 원문 단어가 UNK이고, 정답 단어도 영어 사전에 없어서 맞힐 수 없다. |
| 반복 | `je ne suis pas utile ici .` | `i m unnecessary here .` | `i m not here here .` | `utile`이 UNK이다. greedy가 같은 단어를 다시 골랐다 (Validation에서 27문장). |
| 드문 단어 | `j attends ma copine .` | `i m waiting for my girlfriend .` | `i m waiting for my old .` | 앞부분은 정확하고, 마지막 내용 단어에서 실패했다. |

공통 패턴은 이렇다. 모델은 주어+동사 틀(`i m`, `you re`, …)과 문장부호를 거의 항상 맞히고, 문장 끝의 내용 단어(형용사·명사)에서 틀린다. 그 단어가 UNK이거나 Train에 드물면, 영어 쪽에서 자주 본 단어로 대신 채운다.

#### 5.3 Test 예시 (FINAL TEST 셀 출력)

FINAL TEST 셀이 출력한 예시 5개 중 2개는 정답과 똑같다 (`she s very upset .`, `she s not a liar .`). 나머지 3개에서도 Validation과 같은 유형의 오류가 보인다: `i m sorry i broke my broke .`(반복), `she is hard to her .`(전치사·대명사 오류), `i m just going .`(내용 단어 대체).

---

### 6. 결론과 한계

- 고정 구조(1층 GRU 256 + 위치 기반 attention)로 **Validation BLEU 60.11, Test BLEU 58.20**을 얻었다. 노트북 기본 설정(SGD 0.01, 50k step: Validation 17.31)과 비교하면, 같은 모델이라도 최적화 설정이 결과를 크게 좌우한다.
- 성능을 결정한 요인을 효과 순으로 정리하면 **weight decay(과적합 억제) > cosine schedule > 학습 길이 > lr ≈ TF 비율 ≈ warm-up**이다.
- 남은 오류의 주원인은 최적화가 아니라 **데이터와 고정 설계**이다. UNK가 있는 문장은 BLEU 29.6, 처음 보는 영어 문장은 36.4, 정답에 사전 밖 단어가 있는 문장은 18.9이고, 축약형 차이만으로 49문장이 틀렸다.
- 규칙상 이번 과제에서는 적용할 수 없지만, 개선 방향은 다음과 같다: subword(BPE) 사전으로 성·수 변화형과 UNK 줄이기, 내용 기반 attention [2]과 양방향 encoder, beam search로 반복 오류 줄이기, 여러 참조 번역 사용 또는 축약형 정규화.

---

### 7. 팀 작업 과정과 역할 분담

먼저 Encoder, Decoder, greedy decoding, 학습 루프를 나눠 구현하고 서로의 코드를 과제 규격(§2.1의 텐서 shape, attention 마스킹, Test 미사용)과 대조해 검토했다. 학습 설정은 노트북을 FINAL TEST 셀 직전까지만 실행하는 sweep으로 UBAI 서버에서 찾았다. 단계가 끝날 때마다 결과를 함께 보고 다음 단계의 후보를 정했고, 최종 설정은 미리 정한 규칙(best Validation BLEU 최고)대로 골랐다. 결과 분석과 보고서는 절별로 나눠 썼다. 코드, sweep 결과, 실행 노트북은 팀 저장소(github.com/UOS2026/week6)에 모았다.

| 팀원 | 맡은 부분 | 한 일 |
|---|---|---|
| 김명준 (팀장) | 구현 검토, 알고리즘 설명 (§1, §2) | Encoder·Decoder 구현을 과제 규격과 대조해 검토하고, sanity check 셀에서 확인할 항목(텐서 shape, 마스킹된 위치의 가중치 0, 학습 전 greedy 출력)을 정했다. GRU·attention·teacher forcing·BLEU의 이론 설명을 썼고, 이 과제의 attention이 내용이 아니라 위치로 점수를 낸다는 점을 Bahdanau attention과 비교해 정리했다. 일정과 제출을 관리했다 |
| 김동윤 | 정성 분석 (§5) | Validation 번역 오류를 유형별(정답 표기, 축약형, 동의어, UNK 대체, 반복, 드문 단어)로 분류하고 대표 예시를 골랐다. attention map을 해석하면서, 내용 단어를 만들 때 attention이 원문의 한 칸 오른쪽에 몰리는 현상을 찾아 Validation 전체에서 그 비율을 측정했다 |
| 조명희 | 정량 분석 (§4) | 문장 길이별·UNK 유무별 BLEU, n-gram precision 분해, 같은 영어 문장이 Train에 있는지에 따른 일반화 차이, 축약형의 영향을 계산했다. bootstrap으로 평가 세트의 잡음 크기를 구해 Validation과 Test의 차이를 해석했다 |
| 박소연 | 서버 실험, 설정 탐색, 최종 통합 | 학습 루프와 Validation 기반 checkpoint 선택을 구현했다. UBAI에서 4단계 55회 Validation sweep(CPU 16회, RTX 3090 39회)을 돌려 weight decay·cosine·학습 길이의 효과를 찾았고, PC와 서버 사이의 잡음 크기와 GPU 재현성을 확인했다. 최종 실행(FINAL TEST 1회), 노트북 생성 스크립트, 저장소 정리를 맡았다 |

처음 몇 번의 실행에서는 optimizer와 learning rate를 바꾸는 것만으로는 Validation BLEU가 53 근처에서 멈췄다. 결과를 모아 보니 train loss는 충분히 낮은데 Validation이 오르지 않는 **과적합**이 병목이었고, weight decay와 cosine schedule을 함께 쓰면서 60까지 올라갔다. 분석 단계에서는 같은 60점이라도 Train에서 본 영어 문장(82.5)과 처음 보는 문장(36.4)의 차이가 매우 크다는 것을 확인했다. 그래서 남은 오류는 학습 설정보다 단어 사전과 데이터의 한계에서 온다고 결론 내렸다.

> The authors acknowledge the Urban Big data and AI Institute of the University of Seoul supercomputing resources (http://ubai.uos.ac.kr) made available for conducting the research reported in this paper.
