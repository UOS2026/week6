# AI Lab Week 6 — Seq2Seq with Attention (GRU, French → English)

## 제출본

**[`submission/AILAB_w6_2021440014_김명준.ipynb`](submission/AILAB_w6_2021440014_김명준.ipynb)**: 실행 결과와 Results Report가 모두 들어 있는 최종 제출 노트북이다. 과제 원본 형식을 그대로 따르며, FINAL TEST EVALUATION 셀은 수정하지 않았다.

| | |
|---|---|
| 모델 | 과제 고정 구조: 1층 단방향 GRU Encoder + attention GRU Decoder, hidden 256, MAX_LENGTH 10 (3,264,302 파라미터) |
| 설정 (Validation으로 선택) | AdamW, peak lr 1e-3, weight decay 0.02, warm-up 2,000 step + cosine decay, teacher forcing 0.75, 500,000 iteration (batch 1) |
| Best Validation BLEU | **60.11** (step 390,000) |
| Final Test BLEU | **58.20** (Test 1,047쌍, 1회 평가) |
| 학습 | UBAI RTX 3090 1장, 2시간 43분 |

설정은 Validation 전용 sweep 4단계, 55회 실행으로 골랐다. 노트북을 FINAL TEST 셀 직전까지만 실행했고, Test는 최종 실행에서 한 번만 평가했다. 단계별 결과와 요인별 비교는 보고서 §3에 있다.

| 요인 | 결과 (best Validation BLEU) |
|---|---|
| weight decay (AdamW, cosine, 300k) | 0 → 49.8, 0.01 → 56.8, 0.02 → 58.7, **0.03 → 59.3**, 0.05 → 57.8 |
| lr schedule (AdamW 1e-3, wd 0.01, 500k) | 고정 53.6 → **cosine 58.9** |
| 학습 길이 (wd 0.01, cosine) | 200k 55.3 → 300k 56.8 → 400k 57.9 → **500k 58.9** → 600k 58.8 |
| teacher forcing | 0만 확실히 나쁨 (SGD 0.01: 44.2 vs 0.5: 47.4). 0.5–1.0 사이는 대부분 1 미만 차이 |
| 노트북 기본 설정 (SGD 0.01, 50k) | 17.3 |

## 폴더 구성

| 경로 | 내용 |
|---|---|
| `AILAB_w6.ipynb` | 교수님 원본 과제 노트북 (수정 없음) |
| `submission/AILAB_w6_2021440014_김명준.ipynb` | **최종 제출본** (`final/AILAB_w6_executed.ipynb`에 팀원 셀과 보고서를 넣은 것) |
| `final/` | UBAI 최종 실행 결과: 실행된 노트북, `Seq2Seq_Attention_best.pth` (성적 확정까지 보관), Slurm 로그 |
| `AILAB_w6_template.ipynb`, `scripts/cells/` | 구현 코드 (Encoder, Decoder, greedy decoding, 학습 루프, 하이퍼파라미터, sanity check, Validation 분석 셀)와 보고서 원본(`report.md`), 팀원 셀(`team.md`) |
| `scripts/build_template.js` | 원본 노트북에 구현 셀을 넣어 template을 만든다. 고정 attention 블록과 교수님 코드 셀이 바뀌지 않았는지 검사한다 |
| `scripts/finalize.js` | 실행된 노트북에 팀원 셀과 보고서만 넣는다. 다른 셀이 바뀌면 실패한다 |
| `scripts/sweep.py`, `sweep.sbatch`, `sweep_gpu.sbatch`, `configs_*.json` | Validation 전용 sweep (FINAL TEST 셀 직전에서 멈춤) |
| `scripts/final.sbatch` | 최종 실행 (노트북 전체를 한 번 실행) |
| `scripts/run_cells.py` | 커널 없이 로컬에서 노트북 셀을 실행하는 도구 (FINAL TEST 셀 전에서 멈춤) |
| `scripts/val_analysis.py` | 보고서 §4–5의 추가 Validation 분석 (BLEU 분해, bootstrap, 일반화, 축약형, attention 위치) |
| `sweep_ubai/*.json` | UBAI sweep 55회 + smoke/bench 실행의 Validation BLEU·train loss 기록 |
| `sweep_pc/` | PC에서 다시 돌린 1단계 설정 8개 (PC와 서버 사이 잡음 측정용) |

데이터(`dataset/`)는 저장소에 넣지 않았다. 노트북의 STEP 2가 PyTorch 튜토리얼 데이터를 내려받는다.

## 재현

1. 로컬에서 template을 만든다.

```bash
node scripts/build_template.js
```

2. UBAI의 `~/ailab_w6/`에 `scripts/`의 sweep 파일들, `template.ipynb`(= `AILAB_w6_template.ipynb`), `dataset/`을 두고 sweep을 돌린다. 결과는 `results/`, 실행된 노트북은 `runs/`에 저장된다.

```bash
CONFIGS=configs_s4a.json PARALLEL=6 sbatch sweep_gpu.sbatch
```

3. 같은 template을 `~/ailab_w6/final/final_template.ipynb`로 두고 최종 실행을 한 번 한다.

```bash
sbatch final.sbatch
```

4. 로컬에서 보고서를 넣어 제출본을 만들고, 보고서의 추가 분석을 다시 계산한다.

```bash
node scripts/finalize.js final/AILAB_w6_executed.ipynb submission/AILAB_w6_2021440014_김명준.ipynb
```

```bash
python -I scripts/val_analysis.py AILAB_w6_template.ipynb . final/Seq2Seq_Attention_best.pth
```

UBAI에서는 conda 환경 `ailab`(torch 2.4.1, sacrebleu 2.6.0)을 썼다. 같은 GPU 종류(RTX 3090)에서는 결과가 비트 단위로 같아서, 최종 실행의 Validation 기록 100개와 train loss 기록 500개가 sweep 기록과 모두 일치했다.

## 팀

김명준 (팀장, 2021440014) · 김동윤 (2020440016) · 조명희 (2022440126) · 박소연 (2024440057). 역할 분담은 보고서 §7에 있다.

> The authors acknowledge the Urban Big data and AI Institute of the University of Seoul supercomputing resources (http://ubai.uos.ac.kr) made available for conducting the research reported in this paper.
