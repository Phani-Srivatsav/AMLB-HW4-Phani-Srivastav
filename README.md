# HW4: Who Should Be in the Room

Name: G. G. Phani Srivatsav Gande  
Roll Number: U20240118  

## What this assignment does

- Every stock (197 total) and every investor (200 total) gets a 16-number vector in one shared space, and cosine similarity scores how well a stock fits an investor.
- Because the 44 new 2026 IPOs have no past 13F holdings, I used pre-cutoff SEC EDGAR data (SIC codes, exchange, and prospectus/10-K text) to place them in the same space.

## Files in this folder

- `stocks.csv` and `managers.csv`: the two 16-dim vector tables (checked with `check_tables.py`).
- `make_vectors.py` and `external.parquet`: offline script (seed 42) and external EDGAR + `BAAI/bge-base-en-v1.5` text embeddings (1.39 MB).
- `design.md` and `answers.md`: design write-up (under 800 words) and answers to the six handout questions (under 100 words each).

## Model summary

- Dimensions 1 to 15 come from Content-Regularized Implicit WALS:

```text
sum c_ms * (p_ms - u_m . v_s)^2 + reg_u * ||U||^2 + reg_v * ||V - X * W||^2 + reg_w * ||W||^2
```

- New 2026 IPOs get their first 15 numbers from `X * W`, and dimension 16 captures 2025 IPO appetite (past 2025 IPO buys, lower mega-cap count, and turnover).
- On my 2025 backtest (trained on Q1-Q2 2025, tested on H2 2025 IPOs and Q4 new buys), this reached Test 1 = 0.6954, Test 2 = 0.6921, Test 3 = 0.6139.

## How to run

- Rebuild tables offline: `python make_vectors.py`
- Verify format: `python check_tables.py stocks.csv managers.csv`
