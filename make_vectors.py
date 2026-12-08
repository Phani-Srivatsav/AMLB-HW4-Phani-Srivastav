"""make_vectors.py: Offline, deterministic script to build stocks.csv and managers.csv.

Author: G. G. Phani Srivatsav Gande (U20240118)

Reads:
  - data/companies.csv
  - data/manager_info.csv
  - data/holdings.csv
  - external.parquet  (pre-cutoff SEC EDGAR SIC, exchange, and BAAI/bge-base-en-v1.5 text embeddings)

Writes:
  - stocks.csv    (197 stocks x 16 dimensions)
  - managers.csv  (200 investors x 16 dimensions)

Usage (from the hw4 directory):
  python make_vectors.py
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
EXT_PATH = os.path.join(HERE, "external.parquet")

SEED = 42
K_CF = 15
GLOBAL_CUTOFF = "2026-03-02"

# Hyperparameters validated on the 2025 historical backtest (Q1-Q2 -> H2 IPOs & Q4 new buys)
C0 = 0.20
ALPHA = 4.0
REG_U = 4.0
REG_V = 1.5
REG_W = 2.5
W_ACT = 0.90
SIC_WEIGHT = 0.50
N_ITER = 25


def build_stock_features(comp, ext):
    df = comp[["stock_id"]].merge(ext, on="stock_id", how="left")
    bge = np.vstack(df["bge_emb"].values).astype(np.float64)
    bge = bge / np.maximum(np.linalg.norm(bge, axis=1, keepdims=True), 1e-12)

    sic_str = df["sic"].fillna("").astype(str).str.zfill(4)
    sic2 = sic_str.str[:2].to_numpy().reshape(-1, 1)
    sic1 = sic_str.str[:1].to_numpy().reshape(-1, 1)
    exch = df["exchange"].fillna("UNK").astype(str).to_numpy().reshape(-1, 1)

    ohe2 = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit_transform(sic2)
    ohe1 = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit_transform(sic1)
    ohe_ex = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit_transform(exch)

    X = np.hstack([
        bge,
        SIC_WEIGHT * ohe2,
        (0.5 * SIC_WEIGHT) * ohe1,
        0.15 * ohe_ex,
    ])
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return X


def build_interaction_matrix(comp, mgr, hold):
    # Strictly enforce the 2 March 2026 public filing cutoff
    sub = hold[hold["filing_date"] <= GLOBAL_CUTOFF].copy()

    q_weights = {
        "2025-03-31": 0.5,
        "2025-06-30": 0.7,
        "2025-09-30": 0.9,
        "2025-12-31": 1.0,
    }
    sub = sub[sub["quarter_end"].isin(q_weights)].copy()

    stk_ids = comp["stock_id"].tolist()
    mgr_ids = mgr["manager_id"].tolist()
    s_map = {s: i for i, s in enumerate(stk_ids)}
    m_map = {m: i for i, m in enumerate(mgr_ids)}

    q_totals = sub.groupby(["manager_id", "quarter_end"])["value_usd"].transform("sum").clip(lower=1.0)
    sub["port_share"] = sub["value_usd"] / q_totals

    R = np.zeros((len(mgr_ids), len(stk_ids)), dtype=np.float64)
    for row in sub.itertuples(index=False):
        mi = m_map[row.manager_id]
        si = s_map[row.stock_id]
        w = q_weights[row.quarter_end]
        val = 1.0 + 0.5 * np.log1p(100.0 * row.port_share)
        R[mi, si] += w * val

    R /= sum(q_weights.values())
    return R, sub


def fit_content_wals(R, X):
    """Joint Content-Regularized Implicit-Feedback WALS.

    Minimizes:
      sum_{m, s in S_obs} c_{ms} (p_{ms} - u_m^T v_s)^2
      + REG_U ||U||_F^2 + REG_V ||V - X W||_F^2 + REG_W ||W||_F^2

    where p_{ms} = 1 if R_{ms} > 0 else 0,
    c_{ms} = 1 + ALPHA * R_{ms} for observed holdings and C0 for missing holdings.
    For cold-start stocks (no holdings), the exact minimizer is v_s = (X W)_s.
    """
    n_m, n_s = R.shape
    obs_stocks = np.where(R.sum(axis=0) > 0)[0]
    cold_stocks = np.where(R.sum(axis=0) == 0)[0]

    P = (R > 0).astype(np.float64)
    C = np.where(R > 0, 1.0 + ALPHA * R, C0)

    rng = np.random.default_rng(SEED)
    U = rng.normal(0.0, 0.1, size=(n_m, K_CF))
    V = rng.normal(0.0, 0.1, size=(n_s, K_CF))

    X_obs = X[obs_stocks]
    G = X_obs @ X_obs.T + REG_W * np.eye(len(obs_stocks))
    G_inv = np.linalg.inv(G)
    K_all_obs = (X @ X_obs.T) @ G_inv

    I_k = np.eye(K_CF)
    V_prior = np.zeros_like(V)

    for _ in range(N_ITER):
        V_obs = V[obs_stocks]
        VtV_base = C0 * (V_obs.T @ V_obs) + REG_U * I_k
        for m in range(n_m):
            pos = np.where(P[m, obs_stocks] > 0)[0]
            if len(pos) == 0:
                U[m] = 0.0
                continue
            Vp = V_obs[pos]
            c_m = C[m, obs_stocks[pos]]
            A = VtV_base + (Vp.T * (c_m - C0)) @ Vp
            b = (Vp.T * c_m) @ P[m, obs_stocks[pos]]
            U[m] = np.linalg.solve(A, b)

        UtU_base = C0 * (U.T @ U) + REG_V * I_k
        for s in obs_stocks:
            pos = np.where(P[:, s] > 0)[0]
            Up = U[pos]
            c_s = C[pos, s]
            A = UtU_base + (Up.T * (c_s - C0)) @ Up
            b = (Up.T * c_s) @ P[pos, s] + REG_V * V_prior[s]
            V[s] = np.linalg.solve(A, b)

        V_prior = K_all_obs @ V[obs_stocks]
        V[cold_stocks] = V_prior[cold_stocks]

    return U, V, obs_stocks, cold_stocks


def build_ipo_appetite(comp, mgr, sub_hold):
    """Build 1-D investor IPO-appetite score strictly from 2025 public holdings."""
    mgr_ids = mgr["manager_id"].tolist()
    ipo25_ids = set(comp[comp["status"] == "ipo_2025H2"]["stock_id"])

    q4_sets = sub_hold[sub_hold["quarter_end"] == "2025-12-31"].groupby("manager_id")["stock_id"].apply(set).to_dict()
    q3_sets = sub_hold[sub_hold["quarter_end"] == "2025-09-30"].groupby("manager_id")["stock_id"].apply(set).to_dict()

    n_est = np.array([len(q4_sets.get(m, set()) - ipo25_ids) for m in mgr_ids], dtype=float)
    n_ipo = np.array(
        [len(sub_hold[(sub_hold["manager_id"] == m) & (sub_hold["stock_id"].isin(ipo25_ids))]["stock_id"].unique()) for m in mgr_ids],
        dtype=float,
    )
    n_new = np.array([len(q4_sets.get(m, set()) - q3_sets.get(m, set())) for m in mgr_ids], dtype=float)
    n_drop = np.array([len(q3_sets.get(m, set()) - q4_sets.get(m, set())) for m in mgr_ids], dtype=float)
    turnover = (n_new + n_drop) / np.maximum(n_est + 1.0, 1.0)

    def zscore(x):
        return (x - x.mean()) / (x.std() + 1e-12)

    score = 0.50 * zscore(np.log1p(n_ipo)) - 0.35 * zscore(np.log1p(n_est)) + 0.15 * zscore(turnover)
    return np.clip(score, -2.5, 2.5) / 2.5


def main(out_stocks=None, out_managers=None):
    out_stocks = out_stocks or os.path.join(HERE, "stocks.csv")
    out_managers = out_managers or os.path.join(HERE, "managers.csv")

    comp = pd.read_csv(os.path.join(DATA_DIR, "companies.csv"), dtype={"stock_id": str, "sec_cik": str})
    mgr = pd.read_csv(os.path.join(DATA_DIR, "manager_info.csv"), dtype={"manager_id": str, "sec_cik": str})
    hold = pd.read_csv(os.path.join(DATA_DIR, "holdings.csv"), dtype={"manager_id": str, "stock_id": str})
    ext = pd.read_parquet(EXT_PATH)

    X = build_stock_features(comp, ext)
    R, sub_hold = build_interaction_matrix(comp, mgr, hold)
    U_cf, V_cf, obs_stocks, cold_stocks = fit_content_wals(R, X)

    # Center collaborative space to remove global popularity direction
    V_cf = V_cf - V_cf[obs_stocks].mean(axis=0, keepdims=True)
    U_cf = U_cf - U_cf.mean(axis=0, keepdims=True)

    # Unit-normalize the 15 collaborative dimensions
    U_cf = U_cf / np.maximum(np.linalg.norm(U_cf, axis=1, keepdims=True), 1e-12)
    V_cf = V_cf / np.maximum(np.linalg.norm(V_cf, axis=1, keepdims=True), 1e-12)

    # 16th dimension: IPO-appetite axis (active on cold-start 2026 IPOs, 0 on trading stocks)
    appetite = build_ipo_appetite(comp, mgr, sub_hold)
    u_act = (W_ACT * appetite).reshape(-1, 1)
    v_act = np.zeros((len(comp), 1), dtype=np.float64)
    v_act[cold_stocks, 0] = W_ACT

    U_all = np.hstack([U_cf, u_act])
    V_all = np.hstack([V_cf, v_act])

    # Final L2 normalization so every vector sits on the unit hypersphere
    U_all = U_all / np.maximum(np.linalg.norm(U_all, axis=1, keepdims=True), 1e-12)
    V_all = V_all / np.maximum(np.linalg.norm(V_all, axis=1, keepdims=True), 1e-12)

    dcols = [f"d{j}" for j in range(1, 17)]
    stk_df = pd.DataFrame(np.round(V_all, 8), columns=dcols)
    stk_df.insert(0, "stock_id", comp["stock_id"].values)
    mgr_df = pd.DataFrame(np.round(U_all, 8), columns=dcols)
    mgr_df.insert(0, "manager_id", mgr["manager_id"].values)

    stk_df.to_csv(out_stocks, index=False, encoding="utf-8")
    mgr_df.to_csv(out_managers, index=False, encoding="utf-8")
    print(f"Wrote {out_stocks} ({len(stk_df)} rows) and {out_managers} ({len(mgr_df)} rows).")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        main(sys.argv[1], sys.argv[2])
    else:
        main()
