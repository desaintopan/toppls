import io
import itertools
import os
import re
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

LOGO_CANDIDATES = [
    "Logo TopSEM dengan Analisis PLS-SEM.png",
    "assets/Logo TopSEM dengan Analisis PLS-SEM.png",
]
logo_path = next((p for p in LOGO_CANDIDATES if os.path.exists(p)), None)
logo_img = Image.open(logo_path) if logo_path else "🌿"

st.set_page_config(page_title="TopSEM", page_icon=logo_img, layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    .stApp {
        background:
            radial-gradient(circle at 10% 8%, rgba(11, 94, 215, 0.14), transparent 36%),
            radial-gradient(circle at 92% 14%, rgba(249, 115, 22, 0.15), transparent 38%),
            linear-gradient(180deg, #EEF4FF 0%, #F8FAFC 45%, #FFFFFF 100%);
        color: #0F172A;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.28);
        box-shadow: 8px 0 28px rgba(15, 23, 42, 0.05);
    }
    .topsem-hero-3d {
        position: relative;
        perspective: 1100px;
        margin-bottom: 18px;
    }
    .topsem-hero-inner {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.96) 0%, rgba(11, 94, 215, 0.92) 58%, rgba(249, 115, 22, 0.90) 100%);
        border: 1px solid rgba(255, 255, 255, 0.26);
        border-radius: 22px;
        padding: 24px 28px;
        color: #FFFFFF;
        box-shadow:
            0 22px 45px -15px rgba(11, 94, 215, 0.42),
            0 10px 20px -10px rgba(249, 115, 22, 0.30),
            inset 0 1px 0 rgba(255, 255, 255, 0.35);
        transform-style: preserve-3d;
        transition: transform 0.35s ease, box-shadow 0.35s ease;
    }
    .topsem-hero-inner:hover {
        transform: rotateX(2.5deg) rotateY(-1.5deg) translateY(-3px);
        box-shadow:
            0 30px 60px -16px rgba(11, 94, 215, 0.50),
            0 14px 26px -10px rgba(249, 115, 22, 0.38),
            inset 0 1px 0 rgba(255, 255, 255, 0.45);
    }
    .topsem-kpi-grid {
        perspective: 900px;
    }
    .topsem-card-3d {
        position: relative;
        background: rgba(255, 255, 255, 0.88);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(255, 255, 255, 0.85);
        border-bottom: 4px solid #0B5ED7;
        border-radius: 18px;
        padding: 18px 16px;
        text-align: center;
        box-shadow:
            0 14px 28px -12px rgba(15, 23, 42, 0.14),
            inset 0 1px 0 rgba(255, 255, 255, 0.9);
        transition: transform 0.28s ease, box-shadow 0.28s ease, border-color 0.28s ease;
    }
    .topsem-card-3d:hover {
        transform: translateY(-6px) rotateX(6deg);
        border-bottom-color: #F97316;
        box-shadow:
            0 24px 38px -14px rgba(11, 94, 215, 0.25),
            inset 0 1px 0 rgba(255, 255, 255, 1);
    }
    .topsem-card-3d .label {
        font-size: 0.74rem;
        color: #475569;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .topsem-card-3d .value {
        font-size: 1.65rem;
        font-weight: 800;
        margin-top: 6px;
        background: linear-gradient(90deg, #0B5ED7 0%, #F97316 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    div.stTextArea textarea {
        background: rgba(255, 255, 255, 0.92) !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 14px !important;
        box-shadow: inset 0 2px 6px rgba(15, 23, 42, 0.05) !important;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0B5ED7 0%, #2563EB 45%, #F97316 100%);
        color: #FFFFFF;
        border: 1px solid rgba(255, 255, 255, 0.35);
        border-radius: 14px;
        padding: 0.65rem 1.6rem;
        font-weight: 700;
        letter-spacing: 0.01em;
        box-shadow:
            0 12px 24px -8px rgba(11, 94, 215, 0.45),
            0 4px 0 #084298;
        transition: all 0.2s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-2px);
        box-shadow:
            0 18px 30px -8px rgba(249, 115, 22, 0.50),
            0 5px 0 #C2410C;
    }
    div.stButton > button[kind="primary"]:active {
        transform: translateY(2px);
        box-shadow: 0 4px 10px rgba(11, 94, 215, 0.3);
    }
    div.stDownloadButton > button {
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.45);
        background: linear-gradient(180deg, #FFFFFF 0%, #F1F5F9 100%);
        color: #0F172A;
        font-weight: 600;
        box-shadow: 0 6px 14px -6px rgba(15, 23, 42, 0.14);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    div.stDownloadButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 20px -8px rgba(11, 94, 215, 0.22);
    }
    div[data-testid="stTabs"] [data-baseweb="tab-list"] {
        gap: 8px;
        padding: 6px;
        background: rgba(226, 232, 240, 0.55);
        border-radius: 16px;
        backdrop-filter: blur(8px);
    }
    button[data-baseweb="tab"] {
        background: transparent;
        border-radius: 12px;
        padding: 9px 16px;
        font-weight: 700;
        color: #334155;
        transition: all 0.2s ease;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, #0B5ED7 0%, #F97316 100%);
        color: #FFFFFF !important;
        box-shadow: 0 8px 18px -6px rgba(11, 94, 215, 0.45);
    }
    div[data-testid="stDataFrame"] {
        border-radius: 16px;
        overflow: hidden;
        border: 1px solid #E2E8F0;
        box-shadow: 0 12px 28px -14px rgba(15, 23, 42, 0.14);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="topsem-hero-3d">
        <div class="topsem-hero-inner">
            <h1 style="margin:0;font-size:2.1rem;font-weight:800;letter-spacing:-0.02em;color:#FFFFFF;">TopSEM</h1>
            <p style="margin:10px 0 0;font-size:0.95rem;line-height:1.65;color:rgba(255,255,255,0.95);">
                TopSEM adalah platform pembelajaran dan analisis data penelitian berbasis PLS-SEM (Partial Least Squares Structural Equation Modeling) yang dirancang melalui proses pembelajaran dan eksplorasi teknologi dengan memanfaatkan Artificial Intelligence (AI). Pengembangannya mengacu pada pedoman metodologis Hair et al. (2022) dan Hair et al. (2019), untuk membantu mahasiswa, peneliti, dan akademisi memahami serta mempraktikkan analisis outer model, inner model, pengujian hipotesis, mediasi, dan moderasi secara praktis dan sistematis.
            </p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

ID_LIKE = {"responden", "respoden", "respondent", "id", "no", "nomor", "kode", "nama", "timestamp"}

def clean_numeric_indicators(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    candidates = []
    for c in df.columns:
        if str(c).strip().lower() in ID_LIKE:
            continue
        converted = pd.to_numeric(df[c], errors="coerce")
        if converted.notna().sum() >= max(3, int(0.5 * len(df))):
            candidates.append(c)
    if not candidates:
        candidates = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    clean_df = df[candidates].apply(pd.to_numeric, errors="coerce").dropna().copy()
    return clean_df, candidates

def auto_group_constructs(cols: list[str]) -> str:
    groups, order = {}, []
    for c in cols:
        m = re.match(r"^([A-Za-z]+\d*)", str(c).strip())
        key = m.group(1).upper() if m else str(c).strip()
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(c)
    return "\n".join(f"{k}: {', '.join(groups[k])}" for k in order)

def parse_constructs(text: str, available_cols: list[str]) -> dict[str, list[str]]:
    constructs = {}
    col_map = {str(c).strip().lower(): c for c in available_cols}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or ":" not in line:
            continue
        name, items_str = line.split(":", 1)
        name = name.strip()
        items = []
        for raw_c in items_str.split(","):
            key = raw_c.strip().lower()
            if key in col_map and col_map[key] not in items:
                items.append(col_map[key])
        if name and items:
            constructs[name] = items
    return constructs

def parse_paths(text: str, construct_names: list[str]) -> list[tuple[str, str]]:
    c_set = set(construct_names)
    paths = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or "->" not in line:
            continue
        src, dst = [p.strip() for p in line.split("->", 1)]
        if src in c_set and dst in c_set and src != dst:
            paths.append((src, dst))
    return list(dict.fromkeys(paths))

def parse_moderations(text: str, construct_names: list[str]) -> list[tuple[str, str, str]]:
    c_set = set(construct_names)
    mods = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or "->" not in line or "*" not in line:
            continue
        left, dst = [p.strip() for p in line.split("->", 1)]
        parts = [p.strip() for p in left.split("*", 1)]
        if len(parts) == 2:
            m_var, x_var = parts[0], parts[1]
            if m_var in c_set and x_var in c_set and dst in c_set:
                mods.append((m_var, x_var, dst))
    return list(dict.fromkeys(mods))

def standardize(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    std = np.std(arr, axis=0, ddof=1)
    std = np.where((~np.isfinite(std)) | (std < 1e-9), 1.0, std)
    return np.nan_to_num((arr - np.mean(arr, axis=0)) / std, nan=0.0, posinf=0.0, neginf=0.0)

def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return 0.0
    r = np.corrcoef(a, b)[0, 1]
    return 0.0 if not np.isfinite(r) else float(r)

def pls_outer_inner(df_num: pd.DataFrame, constructs: dict[str, list[str]], paths: list[tuple[str, str]], max_iter=300, tol=1e-7):
    names = list(constructs.keys())
    X_blocks = {k: standardize(df_num[v].to_numpy(dtype=float)) for k, v in constructs.items()}
    weights = {k: np.ones((v.shape[1], 1)) / np.sqrt(max(v.shape[1], 1)) for k, v in X_blocks.items()}
    scores = {k: standardize(X_blocks[k] @ weights[k]) for k in names}

    adj = {k: [] for k in names}
    for src, dst in paths:
        adj[src].append(dst)
        adj[dst].append(src)

    for _ in range(max_iter):
        prev_scores = {k: scores[k].copy() for k in names}
        inner_proxies = {}
        for k in names:
            neighbors = adj[k]
            if not neighbors:
                inner_proxies[k] = scores[k]
            else:
                S_nb = np.hstack([scores[nb] for nb in neighbors])
                signs = [1.0 if safe_corr(scores[k].ravel(), S_nb[:, j]) >= 0 else -1.0 for j in range(S_nb.shape[1])]
                inner_proxies[k] = S_nb @ np.array(signs).reshape(-1, 1)

        new_scores = {}
        for k in names:
            w = X_blocks[k].T @ inner_proxies[k]
            norm = float(np.linalg.norm(w))
            w = w / norm if (norm > 1e-9 and np.isfinite(norm)) else weights[k]
            weights[k] = w
            new_scores[k] = standardize(X_blocks[k] @ w)

        if max(float(np.max(np.abs(new_scores[k] - prev_scores[k]))) for k in names) < tol:
            scores = new_scores
            break
        scores = new_scores

    outer_rows, rel_rows, cross_rows, ave_map = [], [], [], {}
    for k in names:
        blk = X_blocks[k]
        sc = scores[k].ravel()
        cols = constructs[k]
        l_vals = [safe_corr(blk[:, i], sc) for i in range(len(cols))]
        l_arr = np.array(l_vals, dtype=float)

        for col, r in zip(cols, l_vals):
            outer_rows.append({
                "Konstruk": k,
                "Indikator": col,
                "Outer Loading": round(r, 4),
                "Keputusan (Hair)": "Valid (>=0.70)" if abs(r) >= 0.70 else ("Pertimbangkan (0.40-0.69)" if abs(r) >= 0.40 else "Hapus (<0.40)")
            })
            row_cl = {"Indikator": col, "Konstruk Asal": k}
            for k2 in names:
                row_cl[k2] = round(safe_corr(df_num[col].to_numpy(dtype=float), scores[k2].ravel()), 4)
            cross_rows.append(row_cl)

        m = len(cols)
        ave = float(np.mean(l_arr ** 2))
        ave_map[k] = ave

        if m > 1:
            corr_mat = np.nan_to_num(np.corrcoef(blk, rowvar=False), nan=0.0)
            sum_r = float(np.sum(corr_mat))
            alpha = float(np.clip((m / (m - 1)) * (1.0 - m / sum_r) if abs(sum_r) > 1e-9 else 0.0, -1.0, 1.0))
            w_vec = weights[k].ravel()
            e_var = np.maximum(1.0 - (l_arr ** 2), 1e-6)
            denom_c = ((np.sum(w_vec * l_arr)) ** 2) + np.sum((w_vec ** 2) * e_var)
            cr_c = float(((np.sum(w_vec * l_arr)) ** 2) / max(denom_c, 1e-9))
            off_diag = corr_mat - np.diag(np.diag(corr_mat))
            w_hat = w_vec.reshape(-1, 1)
            denom_a = float((w_hat.T @ off_diag @ w_hat)[0, 0])
            w_outer = (w_hat @ w_hat.T) - np.diag(np.diag(w_hat @ w_hat.T))
            num_a = float((w_hat.T @ w_outer @ w_hat)[0, 0])
            rho_a = float(np.clip(num_a / denom_a, 0.0, 1.0)) if abs(denom_a) > 1e-9 else cr_c
        else:
            alpha = cr_c = rho_a = 1.0

        rel_rows.append({
            "Konstruk": k,
            "Item": m,
            "Cronbach's Alpha": round(alpha, 4),
            "CR (rho_a)": round(rho_a, 4),
            "Composite Reliability (rho_c)": round(cr_c, 4),
            "AVE": round(ave, 4),
            "Status": "Memenuhi" if (cr_c >= 0.70 and ave >= 0.50) else "Periksa"
        })

    htmt_df = pd.DataFrame(index=names, columns=names, dtype=float)
    for a, b in itertools.product(names, names):
        if a == b:
            htmt_df.loc[a, b] = 1.0
            continue
        A, B = X_blocks[a], X_blocks[b]
        cross = np.abs(np.nan_to_num(np.corrcoef(A.T, B.T)[:A.shape[1], A.shape[1]:], nan=0.0))
        corr_A = np.nan_to_num(np.corrcoef(A, rowvar=False), nan=0.0) if A.shape[1] > 1 else np.array([[1.0]])
        corr_B = np.nan_to_num(np.corrcoef(B, rowvar=False), nan=0.0) if B.shape[1] > 1 else np.array([[1.0]])
        mean_A = float(np.mean(np.abs(corr_A[~np.eye(corr_A.shape[0], dtype=bool)]))) if A.shape[1] > 1 else 1.0
        mean_B = float(np.mean(np.abs(corr_B[~np.eye(corr_B.shape[0], dtype=bool)]))) if B.shape[1] > 1 else 1.0
        htmt_df.loc[a, b] = round(float(np.mean(cross)) / np.sqrt(max(mean_A * mean_B, 1e-9)), 4)

    score_mat = np.column_stack([scores[k].ravel() for k in names])
    fl_df = pd.DataFrame(np.nan_to_num(np.corrcoef(score_mat, rowvar=False), nan=0.0), index=names, columns=names)
    for k in names:
        fl_df.loc[k, k] = np.sqrt(max(ave_map[k], 0.0))
    fl_df = fl_df.round(4)

    preds_by_dst = {k: [] for k in names}
    for src, dst in paths:
        preds_by_dst[dst].append(src)

    betas, f2_map, r2_rows, vif_rows, q2_rows = {}, {}, [], [], []
    n_obs = len(df_num)

    for dst in names:
        preds = preds_by_dst[dst]
        if not preds:
            continue
        y = scores[dst].ravel()
        X = np.column_stack([scores[p].ravel() for p in preds])
        X_des = np.column_stack([np.ones(n_obs), X])
        coef, _, _, _ = np.linalg.lstsq(X_des, y, rcond=None)
        y_hat = X_des @ coef
        ss_tot = max(float(np.sum((y - np.mean(y)) ** 2)), 1e-9)
        r2 = float(np.clip(1.0 - float(np.sum((y - y_hat) ** 2)) / ss_tot, -1.0, 1.0))
        adj_r2 = 1.0 - (1.0 - r2) * (n_obs - 1) / max(n_obs - len(preds) - 1, 1)

        sse_cv = 0.0
        for i in range(n_obs):
            mask = np.arange(n_obs) != i
            c_cv, _, _, _ = np.linalg.lstsq(X_des[mask], y[mask], rcond=None)
            sse_cv += float((y[i] - (X_des[i] @ c_cv)) ** 2)
        q2 = float(1.0 - sse_cv / ss_tot)
        q2_rows.append({
            "Konstruk Endogen": dst,
            "Q² (Blindfolding/LOO)": round(q2, 4),
            "Predictive Relevance": "Ya (>0)" if q2 > 0 else "Tidak (<=0)"
        })

        r2_rows.append({
            "Konstruk Endogen": dst,
            "R Square": round(r2, 4),
            "Adjusted R Square": round(float(adj_r2), 4),
            "Kategori (Hair)": "Substansial (>=0.75)" if r2 >= 0.75 else ("Moderat (>=0.50)" if r2 >= 0.50 else ("Lemah (>=0.25)" if r2 >= 0.25 else "Sangat Lemah"))
        })

        for i, p in enumerate(preds):
            betas[(p, dst)] = float(coef[i + 1])
            if len(preds) > 1:
                others = np.column_stack([np.ones(n_obs)] + [X[:, j] for j in range(len(preds)) if j != i])
                xp = X[:, i]
                c_p, _, _, _ = np.linalg.lstsq(others, xp, rcond=None)
                denom_p = max(float(np.sum((xp - np.mean(xp)) ** 2)), 1e-9)
                r2_p = np.clip(1.0 - float(np.sum((xp - others @ c_p) ** 2)) / denom_p, 0.0, 0.999999)
                vif = 1.0 / max(1.0 - r2_p, 1e-6)
            else:
                vif = 1.0
            vif_rows.append({
                "Prediktor": p,
                "Endogen": dst,
                "Inner VIF": round(float(vif), 4),
                "Status": "Ideal (<3)" if vif < 3 else ("Aman (3-5)" if vif < 5 else "Multikolinearitas (>=5)")
            })
            X_red = np.column_stack([np.ones(n_obs)] + [X[:, j] for j in range(len(preds)) if j != i])
            c_red, _, _, _ = np.linalg.lstsq(X_red, y, rcond=None)
            r2_excl = 1.0 - float(np.sum((y - X_red @ c_red) ** 2)) / ss_tot
            f2_val = float((r2 - r2_excl) / max(1.0 - r2, 1e-6))
            f2_map[(p, dst)] = f2_val

    f2_rows = [
        {
            "Prediktor": p,
            "Endogen": d,
            "f²": round(val, 4),
            "Kategori (Hair/Cohen)": "Besar (>=0.35)" if val >= 0.35 else ("Sedang (>=0.15)" if val >= 0.15 else ("Kecil (>=0.02)" if val >= 0.02 else "Sangat Kecil"))
        }
        for (p, d), val in f2_map.items()
    ]

    return {
        "scores": scores,
        "outer_df": pd.DataFrame(outer_rows),
        "cross_df": pd.DataFrame(cross_rows),
        "rel_df": pd.DataFrame(rel_rows),
        "htmt_df": htmt_df,
        "fl_df": fl_df,
        "vif_df": pd.DataFrame(vif_rows),
        "r2_df": pd.DataFrame(r2_rows),
        "f2_df": pd.DataFrame(f2_rows),
        "q2_df": pd.DataFrame(q2_rows),
        "betas": betas,
        "f2_map": f2_map,
    }

def find_mediation_chains(paths: list[tuple[str, str]], max_hops: int = 3) -> list[list[str]]:
    adj = {}
    for s, d in paths:
        adj.setdefault(s, []).append(d)
    chains = []
    def dfs(cur):
        if 3 <= len(cur) <= max_hops + 1:
            chains.append(list(cur))
        if len(cur) > max_hops:
            return
        for nxt in adj.get(cur[-1], []):
            if nxt not in cur:
                cur.append(nxt)
                dfs(cur)
                cur.pop()
    for start in list(adj.keys()):
        dfs([start])
    return chains

def draw_simple_slope(s_x, s_m, s_y, x_name, m_name, y_name):
    X_int = np.column_stack([np.ones(len(s_x)), s_x, s_m, s_x * s_m])
    b0, b1, b2, b3 = np.linalg.lstsq(X_int, s_y, rcond=None)[0]
    x_grid = np.linspace(-2.0, 2.0, 50)
    m_mean, m_sd = float(np.mean(s_m)), max(float(np.std(s_m, ddof=1)), 1e-6)
    fig, ax = plt.subplots(figsize=(7.8, 4.6), facecolor="#FFFFFF")
    ax.set_facecolor("#F8FAFC")
    for label, m_val, color in [
        ("Low (-1 SD)", m_mean - m_sd, "#64748B"),
        ("Mean", m_mean, "#0B5ED7"),
        ("High (+1 SD)", m_mean + m_sd, "#F97316"),
    ]:
        y_pred = b0 + b1 * x_grid + b2 * m_val + b3 * x_grid * m_val
        ax.plot(x_grid, y_pred + 0.03, lw=4.5, color="#0F172A", alpha=0.06)
        ax.plot(x_grid, y_pred, lw=2.6, color=color, label=f"{m_name}: {label}")
    ax.set_title(f"Simple Slope Plot ({x_name} × {m_name} → {y_name})", fontweight="bold", color="#0F172A")
    ax.set_xlabel(f"{x_name} (standardized)")
    ax.set_ylabel(f"{y_name} (standardized)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")
    ax.grid(alpha=0.35, linestyle="--")
    plt.tight_layout()
    return fig

def draw_smartpls_diagram(constructs, paths, betas, r2_df, moderations=None):
    moderations = moderations or []
    names = list(constructs.keys())
    r2_lookup = dict(zip(r2_df["Konstruk Endogen"], r2_df["R Square"])) if not r2_df.empty else {}
    mod_vars = {m_var for m_var, _, _ in moderations}
    in_deg = {k: 0 for k in names}
    out_deg = {k: 0 for k in names}
    for s, d in paths:
        out_deg[s] += 1
        in_deg[d] += 1

    exo = [k for k in names if in_deg[k] == 0 and k not in mod_vars]
    endo = [k for k in names if out_deg[k] == 0 and in_deg[k] > 0 and k not in mod_vars]
    med = [k for k in names if k not in exo and k not in endo and k not in mod_vars]
    mods = [k for k in names if k in mod_vars]

    fig, ax = plt.subplots(figsize=(15.5, 9.8), facecolor="#FFFFFF")
    ax.set_xlim(-15, 115)
    ax.set_ylim(-15, 125)
    ax.axis("off")

    positions = {}
    left_grp = exo or [names[0]]
    right_grp = endo or ([names[-1]] if len(names) > 1 else [])
    for name, y in zip(left_grp, np.linspace(68, 28, len(left_grp)) if len(left_grp) > 1 else [42.0]):
        positions[name] = (18.0, float(y))
    for name, y in zip(right_grp, np.linspace(68, 28, len(right_grp)) if len(right_grp) > 1 else [42.0]):
        if name not in positions:
            positions[name] = (84.0, float(y))
    for name, x in zip(med, np.linspace(40, 62, len(med))):
        positions.setdefault(name, (float(x), 24.0))
    for name, x in zip(mods, np.linspace(42, 62, len(mods))):
        positions.setdefault(name, (float(x), 88.0))
    for name in names:
        positions.setdefault(name, (50.0, 50.0))

    for name, inds in constructs.items():
        cx, cy = positions[name]
        m = len(inds)
        if name in mods:
            xs = np.linspace(cx - 14, cx + 14, m) if m > 1 else [cx]
            iy = min(114.0, cy + 18.0)
            for ind, ix in zip(inds, xs):
                ax.annotate("", xy=(ix, iy - 2.2), xytext=(cx, cy + 5.0), arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.0))
                ax.add_patch(mpatches.FancyBboxPatch((ix - 4.5, iy - 2.3), 9.2, 3.6, boxstyle="round,pad=0.15,rounding_size=0.4", facecolor="#0F172A", alpha=0.12, lw=0, zorder=3))
                ax.add_patch(mpatches.FancyBboxPatch((ix - 4.6, iy - 1.8), 9.2, 3.6, boxstyle="round,pad=0.15,rounding_size=0.4", facecolor="#FACC15", edgecolor="#CA8A04", lw=1.0, zorder=4))
                ax.text(ix, iy, f"{ind} ORD", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#0F172A", zorder=5)
        elif name in med:
            xs = np.linspace(cx - 12, cx + 12, m) if m > 1 else [cx]
            iy = max(-6.0, cy - 17.0)
            for ind, ix in zip(inds, xs):
                ax.annotate("", xy=(ix, iy + 2.2), xytext=(cx, cy - 5.0), arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.0))
                ax.add_patch(mpatches.FancyBboxPatch((ix - 4.5, iy - 2.3), 9.2, 3.6, boxstyle="round,pad=0.15,rounding_size=0.4", facecolor="#0F172A", alpha=0.12, lw=0, zorder=3))
                ax.add_patch(mpatches.FancyBboxPatch((ix - 4.6, iy - 1.8), 9.2, 3.6, boxstyle="round,pad=0.15,rounding_size=0.4", facecolor="#FACC15", edgecolor="#CA8A04", lw=1.0, zorder=4))
                ax.text(ix, iy, f"{ind} ORD", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#0F172A", zorder=5)
        else:
            side = -1 if cx <= 50 else 1
            spread = min(40.0, max(12.0, m * 4.2))
            ys = np.linspace(cy + spread / 2, cy - spread / 2, m) if m > 1 else [cy]
            for ind, iy in zip(inds, ys):
                ix = cx + side * 19.0
                ax.annotate("", xy=(ix - side * 4.8, iy), xytext=(cx + side * 5.0, cy), arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.0))
                ax.add_patch(mpatches.FancyBboxPatch((ix - 4.7, iy - 2.3), 9.6, 3.6, boxstyle="round,pad=0.15,rounding_size=0.4", facecolor="#0F172A", alpha=0.12, lw=0, zorder=3))
                ax.add_patch(mpatches.FancyBboxPatch((ix - 4.8, iy - 1.8), 9.6, 3.6, boxstyle="round,pad=0.15,rounding_size=0.4", facecolor="#FACC15", edgecolor="#CA8A04", lw=1.0, zorder=4))
                ax.text(ix, iy, f"{ind} ORD", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#0F172A", zorder=5)

    edge_midpoints = {}
    for src, dst in paths:
        sx, sy = positions[src]
        dx, dy = positions[dst]
        vec = np.array([dx - sx, dy - sy], dtype=float)
        dist = np.linalg.norm(vec)
        if dist < 1e-6:
            continue
        unit = vec / dist
        perp = np.array([-unit[1], unit[0]])
        start = (sx + unit[0] * 5.4, sy + unit[1] * 5.4)
        end = (dx - unit[0] * 5.4, dy - unit[1] * 5.4)
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color="#0F172A", lw=2.3, mutation_scale=15), zorder=2)
        mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
        edge_midpoints[(src, dst)] = (mx, my)
        if (src, dst) in betas:
            offset_dir = -1.0 if (src in left_grp and dst in right_grp and mods) else 1.0
            lx, ly = mx + perp[0] * 4.5 * offset_dir, my + perp[1] * 4.5 * offset_dir
            ax.text(lx, ly, f"β={betas[(src, dst)]:.2f}", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0F172A",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor="#0B5ED7", lw=1.0), zorder=6)

    for m_var, x_var, y_var in moderations:
        if m_var in positions and (x_var, y_var) in edge_midpoints:
            mx_s, my_s = positions[m_var]
            tx, ty = edge_midpoints[(x_var, y_var)]
            ax.annotate("", xy=(tx, ty), xytext=(mx_s, my_s - 5.2), arrowprops=dict(arrowstyle="-|>", color="#F97316", lw=2.2, ls="--"), zorder=5)

    for name in names:
        cx, cy = positions[name]
        ax.add_patch(mpatches.Circle((cx + 0.7, cy - 1.1), radius=5.2, facecolor="#0F172A", alpha=0.18, lw=0, zorder=4))
        ax.add_patch(mpatches.Circle((cx, cy), radius=5.2, facecolor="#0B5ED7", edgecolor="#F97316", lw=2.2, zorder=5))
        ax.text(cx, cy, "ORD", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#FFFFFF", zorder=6)
        r2_txt = f" (R²={r2_lookup[name]:.2f})" if name in r2_lookup else ""
        label_y = cy + 7.2 if name in mods else cy - 7.8
        va_align = "bottom" if name in mods else "top"
        ax.text(cx, label_y, f"{name}{r2_txt}", ha="center", va=va_align, fontsize=9.2, fontweight="bold", color="#0F172A", zorder=6)

    plt.tight_layout()
    return fig

def build_hair_report(n_obs, mode_analisis, res, direct_df, med_df, mod_df, n_boot_used, tail_label, seed_used):
    outer_df = res["outer_df"]
    rel_df = res["rel_df"]
    htmt_df = res["htmt_df"]
    fl_df = res["fl_df"]
    cross_df = res["cross_df"]
    vif_df = res["vif_df"]
    r2_df = res["r2_df"]
    f2_df = res["f2_df"]
    q2_df = res["q2_df"]
    c_names = list(htmt_df.columns)

    lines = []
    lines.append("1. EVALUASI OUTER MODEL (MODEL PENGUKURAN)")
    lines.append(
        f"Evaluasi model pengukuran (outer model) pada {n_obs} responden bertujuan memastikan bahwa "
        "seluruh indikator benar-benar valid dan reliabel dalam mengukur konstruknya sebelum dilanjutkan "
        "ke pengujian model struktural (Hair, Hult, Ringle, & Sarstedt, 2017).\n"
    )

    lines.append("a. Outer Loading")
    for _, row in outer_df.iterrows():
        val = float(row["Outer Loading"])
        if abs(val) >= 0.70:
            ket = "memenuhi kriteria ideal/valid (≥ 0,70)"
        elif abs(val) >= 0.40:
            ket = "berada pada rentang 0,40–0,70 sehingga perlu dipertimbangkan dengan memperhatikan content validity serta dampaknya terhadap CR dan AVE"
        else:
            ket = "berada di bawah 0,40 sehingga sebaiknya dipertimbangkan untuk dihapus"
        lines.append(f"- Indikator {row['Indikator']} pada konstruk {row['Konstruk']} memiliki nilai outer loading sebesar {val:.4f}, sehingga {ket} (Hair et al., 2017).")
    lines.append("")

    lines.append("b. Cronbach's Alpha, Composite Reliability (CR), dan AVE")
    for _, row in rel_df.iterrows():
        a_val, cr_val, ave_val = float(row["Cronbach's Alpha"]), float(row["Composite Reliability (rho_c)"]), float(row["AVE"])
        a_ket = "terlalu tinggi (> 0,95) sehingga perlu dicermati kemungkinan adanya item redundan" if a_val > 0.95 else ("reliabel (≥ 0,70)" if a_val >= 0.70 else ("masih dapat diterima untuk riset eksploratori (0,60–0,70)" if a_val >= 0.60 else "belum memenuhi batas reliabilitas (< 0,60)"))
        cr_ket = "sangat tinggi (> 0,95) sehingga perlu dicermati potensi redundansi item" if cr_val > 0.95 else ("baik (0,70–0,95)" if cr_val >= 0.70 else "belum memenuhi batas reliabilitas (< 0,70)")
        ave_ket = "telah memenuhi validitas konvergen (AVE ≥ 0,50)" if ave_val >= 0.50 else "belum memenuhi validitas konvergen (AVE < 0,50)"
        lines.append(
            f"- Konstruk {row['Konstruk']} memiliki nilai Cronbach's Alpha sebesar {a_val:.4f} ({a_ket}), "
            f"Composite Reliability (rho_c) sebesar {cr_val:.4f} ({cr_ket}), dan AVE sebesar {ave_val:.4f} "
            f"({ave_ket}) (Hair, Sarstedt, Hopkins, & Kuppelwieser, 2014; Hair et al., 2017)."
        )
    lines.append("")

    lines.append("c. Validitas Diskriminan — HTMT")
    for i_idx in range(len(c_names)):
        for j_idx in range(i_idx + 1, len(c_names)):
            c1, c2 = c_names[i_idx], c_names[j_idx]
            h_val = float(htmt_df.loc[c1, c2])
            h_ket = "sangat ketat/aman (< 0,85), sehingga validitas diskriminan terpenuhi" if h_val < 0.85 else ("masih dapat diterima (< 0,90), sehingga validitas diskriminan terpenuhi" if h_val < 0.90 else "melebihi ambang 0,90 sehingga mengindikasikan adanya masalah validitas diskriminan")
            lines.append(f"- Pasangan konstruk {c1} dan {c2} memiliki nilai HTMT sebesar {h_val:.4f} ({h_ket}) (Hair et al., 2017).")
    lines.append("")

    lines.append("d. Validitas Diskriminan — Fornell-Larcker Criterion")
    for k in c_names:
        diag = float(fl_df.loc[k, k])
        others = [float(fl_df.loc[k, k2]) for k2 in c_names if k2 != k]
        max_other = max(others) if others else 0.0
        fl_ket = "memenuhi kriteria Fornell-Larcker karena √AVE lebih besar daripada korelasi dengan konstruk lain" if diag > max_other else "belum memenuhi kriteria Fornell-Larcker karena terdapat korelasi dengan konstruk lain yang lebih besar atau sama dengan √AVE"
        lines.append(f"- Konstruk {k} memiliki nilai √AVE sebesar {diag:.4f}, sedangkan korelasi tertingginya dengan konstruk lain adalah {max_other:.4f}, sehingga {fl_ket} (Hair et al., 2017).")
    lines.append("")

    lines.append("e. Validitas Diskriminan — Cross Loading")
    for _, row in cross_df.iterrows():
        asal = row["Konstruk Asal"]
        val_asal = float(row[asal])
        other_vals = [(k2, float(row[k2])) for k2 in c_names if k2 != asal]
        if other_vals:
            max_k, max_v = max(other_vals, key=lambda x: x[1])
            cl_ket = f"valid karena loading pada konstruk asalnya ({asal} = {val_asal:.4f}) lebih tinggi daripada konstruk lain (tertinggi pada {max_k} = {max_v:.4f})" if val_asal > max_v else f"perlu dievaluasi karena loading pada konstruk lain ({max_k} = {max_v:.4f}) lebih tinggi daripada konstruk asalnya ({asal} = {val_asal:.4f})"
        else:
            cl_ket = f"loading pada konstruk asalnya adalah {val_asal:.4f}"
        lines.append(f"- Indikator {row['Indikator']} (asal {asal}): {cl_ket} (Hair et al., 2017).")
    lines.append("")

    lines.append("2. EVALUASI INNER MODEL (MODEL STRUKTURAL)")
    lines.append("Evaluasi inner model dilakukan untuk menguji kolinearitas antar prediktor, kekuatan penjelasan model (R²), besaran efek (f²), serta relevansi prediktif (Q²) (Hair et al., 2017).\n")

    lines.append("a. Inner VIF (Multikolinearitas)")
    for _, row in vif_df.iterrows():
        v_val = float(row["Inner VIF"])
        v_ket = "ideal (< 3) dan bebas dari masalah multikolinearitas" if v_val < 3.0 else ("masih aman (< 5) sehingga tidak terjadi masalah multikolinearitas yang serius" if v_val < 5.0 else "mengindikasikan adanya masalah multikolinearitas (≥ 5)")
        lines.append(f"- Jalur prediktor {row['Prediktor']} terhadap {row['Endogen']} memiliki nilai Inner VIF sebesar {v_val:.4f}, sehingga {v_ket} (Hair et al., 2017).")
    lines.append("")

    lines.append("b. R² dan Adjusted R²")
    for _, row in r2_df.iterrows():
        r2_val, adj_val = float(row["R Square"]), float(row["Adjusted R Square"])
        lines.append(f"- Konstruk endogen {row['Konstruk Endogen']} memperoleh nilai R² sebesar {r2_val:.4f} (Adjusted R² = {adj_val:.4f}), yang berarti variabel prediktor mampu menjelaskan {r2_val*100:.2f}% variasi {row['Konstruk Endogen']} dan termasuk kategori {row['Kategori (Hair)'].lower()} (Hair et al., 2017).")
    lines.append("")

    lines.append("c. Effect Size (f²)")
    for _, row in f2_df.iterrows():
        lines.append(f"- Pengaruh {row['Prediktor']} terhadap {row['Endogen']} memiliki nilai f² sebesar {float(row['f²']):.4f}, yang tergolong kategori {row['Kategori (Hair/Cohen)'].lower()} menurut kriteria Hair et al. (2017).")
    lines.append("")

    lines.append("d. Predictive Relevance (Q²)")
    for _, row in q2_df.iterrows():
        q_val = float(row["Q² (Blindfolding/LOO)"])
        q_ket = "lebih besar dari 0 sehingga model memiliki predictive relevance dan mampu merekonstruksi nilai observasi dengan baik" if q_val > 0 else "tidak lebih besar dari 0 sehingga model belum memiliki predictive relevance"
        lines.append(f"- Konstruk endogen {row['Konstruk Endogen']} memiliki nilai Q² sebesar {q_val:.4f} ({q_ket}) (Hair et al., 2017).")
    lines.append("")

    lines.append("3. PENGUJIAN HIPOTESIS (PATH COEFFICIENT & BOOTSTRAPPING)")
    lines.append(
        f"Pengujian hipotesis dilakukan menggunakan bootstrapping nonparametrik sebanyak {n_boot_used} "
        f"subsampel dengan jenis uji {tail_label} dan random seed {seed_used} guna memperoleh estimasi "
        "STDEV, T-statistic, P-value, dan interval kepercayaan yang stabil serta dapat direplikasi "
        "(Hair et al., 2017; Hair et al., 2022)."
    )
    for _, row in direct_df.iterrows():
        beta, stdev, t_stat, p_val = float(row["Original Sample"]), float(row["STDEV"]), float(row["T-Stat"]), float(row["P-Value"])
        arah = "positif" if beta >= 0 else "negatif"
        sig_ket = "signifikan (p < 0,05)" if p_val < 0.05 else "tidak signifikan (p ≥ 0,05)"
        lines.append(f"- Jalur {row['Jalur']} menunjukkan koefisien jalur (Original Sample) sebesar {beta:.4f} (arah {arah}) dengan STDEV = {stdev:.4f}, T-statistic = {t_stat:.4f}, dan P-value = {p_val:.4f}. Dengan demikian, pengaruh langsung tersebut dinyatakan {sig_ket} (Hair et al., 2017).")
    lines.append("")

    if mode_analisis in ("Mediasi", "Mediasi & Moderasi"):
        lines.append("4. ANALISIS MEDIASI (INDIRECT & SPECIFIC INDIRECT EFFECT)")
        if med_df.empty:
            lines.append("- Tidak ditemukan rantai jalur mediasi (minimal 3 konstruk berurutan, misalnya X1 -> M -> Y).")
        else:
            for _, row in med_df.iterrows():
                ie, p_val, t_stat = float(row["Indirect Effect"]), float(row["P-Value"]), float(row["T-Stat"])
                sig_ket = "signifikan (p < 0,05)" if p_val < 0.05 else "tidak signifikan (p ≥ 0,05)"
                lines.append(f"- Jalur {row['Jalur']} ({row['Jenis Efek']}) memiliki nilai efek tidak langsung sebesar {ie:.4f} (efek langsung c' = {row['Direct (c\')']}), T-statistic = {t_stat:.4f}, dan P-value = {p_val:.4f}. Hasil ini dinyatakan {sig_ket} dengan klasifikasi {row['Tipologi']} (Hair et al., 2017).")
        lines.append("")

    if mode_analisis in ("Moderasi", "Mediasi & Moderasi"):
        lines.append("5. ANALISIS MODERASI & SIMPLE SLOPE PLOT")
        if mod_df.empty:
            lines.append("- Belum ada jalur moderasi yang diuji (format: Z * X -> Y).")
        else:
            for _, row in mod_df.iterrows():
                b_int, p_val, t_stat = float(row["Moderation Effect"]), float(row["P-Value"]), float(row["T-Stat"])
                arah = "memperkuat" if b_int >= 0 else "memperlemah"
                sig_ket = "signifikan (p < 0,05)" if p_val < 0.05 else "tidak signifikan (p ≥ 0,05)"
                lines.append(f"- Efek interaksi {row['Efek Moderasi']} memperoleh koefisien sebesar {b_int:.4f} (T-statistic = {t_stat:.4f}, P-value = {p_val:.4f}), sehingga dinyatakan {sig_ket} dengan kecenderungan {arah} hubungan antar variabel. Nilai R² berubah dari {float(row['R² Awal']):.4f} menjadi {float(row['R² + Moderasi']):.4f} (f² moderasi = {float(row['f² Moderasi']):.4f}). Bentuk perubahan kemiringan pada kondisi moderator rendah (-1 SD), rata-rata, dan tinggi (+1 SD) dapat dilihat pada Simple Slope Plot (Hair et al., 2017).")
        lines.append("")

    lines.append("DAFTAR PUSTAKA")
    lines.append("- Hair, J. F., Jr., Hult, G. T. M., Ringle, C. M., & Sarstedt, M. (2017). A primer on partial least squares structural equation modeling (PLS-SEM) (2nd ed.). SAGE Publications.")
    lines.append("- Hair, J. F., Jr., Hult, G. T. M., Ringle, C. M., & Sarstedt, M. (2022). A primer on partial least squares structural equation modeling (PLS-SEM) (3rd ed.). SAGE Publications.")
    lines.append("- Hair, J. F., Jr., Risher, J. J., Sarstedt, M., & Ringle, C. M. (2019). When to use and how to report the results of PLS-SEM. European Business Review, 31(1), 2–24.")
    lines.append("- Hair, J. F., Jr., Sarstedt, M., Hopkins, L., & Kuppelwieser, V. G. (2014). Partial least squares structural equation modeling (PLS-SEM): An emerging tool in business research. European Business Review, 26(2), 106–121.")
    return "\n".join(lines)

with st.sidebar:
    if isinstance(logo_img, Image.Image):
        st.image(logo_img, use_container_width=True)
    st.header("⚙️ Pengaturan Analisis")
    mode_analisis = st.radio("0. Mode Analisis (Wajib)", ["Mediasi", "Moderasi", "Mediasi & Moderasi"], index=0)
    uploaded = st.file_uploader("1. Unggah Excel / CSV", type=["xlsx", "xls", "csv"])
    n_boot = st.slider(
        "2. Jumlah subsampel",
        200,
        5000,
        1000,
        100,
        help="Banyaknya pengulangan penarikan sampel acak (bootstrap) untuk menaksir STDEV, t-statistik, p-value, dan CI. Gunakan 1000 untuk uji coba, 5000 untuk final (Hair et al., 2017; Hair et al., 2022).",
    )
    tail_mode = st.radio(
        "Jenis uji hipotesis",
        ["Two-tailed (2 arah)", "One-tailed (1 arah)"],
        index=0,
        help="Two-tailed dipakai jika arah pengaruh belum dikunci; one-tailed dipakai jika hipotesis sudah menyatakan arah secara tegas (Hair et al., 2017; Hair et al., 2022).",
    )
    seed = st.number_input(
        "Random seed",
        1,
        999999,
        42,
        help="Kunci angka acak agar hasil bootstrapping dapat direplikasi persis sama saat dijalankan ulang atau diperiksa ulang (Hair et al., 2017).",
    )

    with st.expander("📘 Panduan Detail Parameter Bootstrapping (Wajib Dibaca Mahasiswa)"):
        st.markdown(
            """
**Mengapa Bootstrapping Diperlukan?**  
PLS-SEM merupakan metode nonparametrik yang tidak mengasumsikan data berdistribusi normal. Karena itu, uji signifikansi koefisien jalur (*path coefficient*), efek mediasi, dan efek moderasi dilakukan melalui prosedur *bootstrapping* (penarikan sampel acak berulang dengan pengembalian) untuk memperoleh *standard error* (STDEV), *t-statistic*, *p-value*, dan interval kepercayaan *(Hair et al., 2017; Hair et al., 2022)*.

---

**1. Jumlah Subsampel (*Bootstrap Subsamples*)**  
* **Definisi:** Banyaknya pengulangan penarikan sampel acak dari data responden asli untuk membentuk distribusi empiris statistik uji. Semakin banyak subsampel, semakin stabil estimasi *standard error* dan *p-value*.
* **Rekomendasi Praktik:**
  * **1.000 subsampel:** cocok untuk uji coba awal atau pengecekan struktur model agar proses cepat.
  * **5.000 subsampel:** sangat direkomendasikan untuk pelaporan akhir skripsi, tesis, disertasi, atau artikel jurnal.
* **Kutipan Akademik:** Hair et al. (2017) serta Hair et al. (2022) menyarankan penggunaan minimal 5.000 subsampel *bootstrapping* pada analisis akhir guna menjamin kestabilan hasil pengujian signifikansi.

---

**2. Jenis Uji Hipotesis (*Two-tailed* vs. *One-tailed*)**  
* **Definisi:** Menentukan cara perhitungan *p-value* dan nilai kritis *t-table* pada taraf signifikansi (umumnya α = 5%).
  * **Two-tailed (2 arah):** digunakan ketika hipotesis belum mengunci arah pengaruh (bisa positif atau negatif). Batas kritis umumnya *t* > 1,96 (*p* < 0,05).
  * **One-tailed (1 arah):** digunakan hanya jika teori dan rumusan hipotesis sejak awal menegaskan arah tertentu (positif/negatif). Batas kritis umumnya *t* > 1,65 (*p* < 0,05).
* **Saran:** Jika ragu, pilih **Two-tailed (2 arah)** karena lebih konservatif dan aman.
* **Kutipan Akademik:** Pemilihan pengujian satu arah atau dua arah harus konsisten dengan formulasi hipotesis penelitian yang diajukan (Hair et al., 2017; Hair et al., 2022).

---

**3. Random Seed**  
* **Definisi:** Angka awal (*seed*) untuk mengunci algoritma pembangkit bilangan acak saat memilih baris responden pada setiap subsampel *bootstrapping*.
* **Mengapa Penting:** Tanpa *seed* yang sama, menjalankan ulang data yang sama dapat menghasilkan angka *t-statistic* dan *p-value* yang sedikit berbeda.
* **Rekomendasi Praktik:** Gunakan angka tetap (misalnya `42`) selama finalisasi tabel dan catat angka tersebut pada Metode Penelitian agar hasil dapat direplikasi persis sama oleh penguji atau *reviewer*.
* **Kutipan Akademik:** Penetapan dan pelaporan parameter replikasi (*fixed seed*) pada prosedur *resampling* meningkatkan transparansi serta reproduktibilitas temuan kuantitatif *(Hair et al., 2017)*.
            """
        )

if uploaded is None:
    st.info("Unggah file `.xlsx`, `.xls`, atau `.csv` di panel kiri untuk memulai analisis TopSEM.")
    st.stop()

df = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
df_num, num_cols = clean_numeric_indicators(df)
if len(num_cols) < 2 or len(df_num) < 5:
    st.error("Minimal 2 indikator numerik dan 5 baris valid.")
    st.stop()

st.success(f"Data terbaca: **{len(df_num)} baris** × **{len(num_cols)} indikator** • Mode: **{mode_analisis}**")

c1, c2, c3 = st.columns(3)
with c1:
    construct_text = st.text_area("Definisi Konstruk (NAMA: ind1, ind2)", value=auto_group_constructs(num_cols), height=140)
with c2:
    path_text = st.text_area("Jalur Struktural (A -> B)", value="X1 -> M\nM -> Y\nX1 -> Y", height=140)
with c3:
    mod_text = st.text_area("Moderasi (Z * X -> Y)", value="" if mode_analisis == "Mediasi" else "M * X1 -> Y",
                           height=140, disabled=(mode_analisis == "Mediasi"))

if not st.button("🚀 Jalankan TopSEM", type="primary"):
    st.stop()

constructs = parse_constructs(construct_text, num_cols)
paths = parse_paths(path_text, list(constructs.keys()))
moderations = [] if mode_analisis == "Mediasi" else parse_moderations(mod_text, list(constructs.keys()))
if len(constructs) < 2 or not paths:
    st.error("Minimal 2 konstruk valid dan 1 jalur struktural `A -> B` wajib diisi.")
    st.stop()

res = pls_outer_inner(df_num, constructs, paths)
chains = find_mediation_chains(paths, max_hops=3)

rng = np.random.default_rng(int(seed))
n_obs = len(df_num)
boot_betas = {p: [] for p in paths}
boot_med = {tuple(ch): [] for ch in chains}
boot_mod = {m: [] for m in moderations}

status_box = st.status("Menjalankan bootstrapping TopSEM...", expanded=True)
progress_bar = status_box.progress(0, text="0% selesai")
total_boot = int(n_boot)

for b_idx in range(total_boot):
    idx = rng.integers(0, n_obs, size=n_obs)
    b_res = pls_outer_inner(df_num.iloc[idx], constructs, paths, max_iter=120, tol=1e-5)
    for p in paths:
        if p in b_res["betas"]:
            boot_betas[p].append(b_res["betas"][p])
    for ch in chains:
        val, ok = 1.0, True
        for h in range(len(ch) - 1):
            key = (ch[h], ch[h + 1])
            if key not in b_res["betas"]:
                ok = False
                break
            val *= b_res["betas"][key]
        if ok:
            boot_med[tuple(ch)].append(val)
    for m_var, x_var, y_var in moderations:
        s_m, s_x, s_y = b_res["scores"][m_var].ravel(), b_res["scores"][x_var].ravel(), b_res["scores"][y_var].ravel()
        coef_m = np.linalg.lstsq(np.column_stack([np.ones(n_obs), s_x, s_m, s_m * s_x]), s_y, rcond=None)[0]
        boot_mod[(m_var, x_var, y_var)].append(float(coef_m[3]))
    if (b_idx + 1) % 25 == 0 or (b_idx + 1) == total_boot:
        pct = int(((b_idx + 1) / total_boot) * 100)
        progress_bar.progress(pct, text=f"{pct}% ({b_idx + 1}/{total_boot} subsampel)")

status_box.update(label="Bootstrapping selesai (100%)", state="complete", expanded=False)

def summarize_boot(orig_val, samples):
    arr = np.asarray(samples, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return 0.0, 0.0, 1.0, 0.0, 0.0, "Tidak tersedia"
    se = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    t_val = float(orig_val / se) if se > 1e-12 else 0.0
    p_val = float(2 * (1 - stats.t.cdf(abs(t_val), df=max(n_obs - 1, 1)))) if tail_mode.startswith("Two-tailed") else float(1 - stats.t.cdf(t_val, df=max(n_obs - 1, 1)))
    ci_l, ci_h = np.percentile(arr, [2.5, 97.5])
    return se, t_val, p_val, float(ci_l), float(ci_h), ("Signifikan" if p_val < 0.05 else "Tidak Signifikan")

direct_df = pd.DataFrame([
    {
        "Jalur": f"{s} -> {d}",
        "Original Sample": round(res["betas"].get((s, d), 0.0), 4),
        "STDEV": round(summarize_boot(res["betas"].get((s, d), 0.0), boot_betas[(s, d)])[0], 4),
        "T-Stat": round(summarize_boot(res["betas"].get((s, d), 0.0), boot_betas[(s, d)])[1], 4),
        "P-Value": round(summarize_boot(res["betas"].get((s, d), 0.0), boot_betas[(s, d)])[2], 4),
        "CI 2.5%": round(summarize_boot(res["betas"].get((s, d), 0.0), boot_betas[(s, d)])[3], 4),
        "CI 97.5%": round(summarize_boot(res["betas"].get((s, d), 0.0), boot_betas[(s, d)])[4], 4),
        "Keputusan": summarize_boot(res["betas"].get((s, d), 0.0), boot_betas[(s, d)])[5],
    }
    for s, d in paths
])

med_rows = []
for ch in chains:
    ind_eff = 1.0
    for h in range(len(ch) - 1):
        ind_eff *= res["betas"].get((ch[h], ch[h + 1]), 0.0)
    se, t_val, p_val, ci_l, ci_h, status = summarize_boot(ind_eff, boot_med[tuple(ch)])
    d_key = (ch[0], ch[-1])
    d_beta = res["betas"].get(d_key)
    d_sig = summarize_boot(d_beta, boot_betas.get(d_key, []))[2] < 0.05 if d_beta is not None else False
    m_sig = p_val < 0.05
    tipologi = "Partial Mediation" if (m_sig and d_sig) else ("Full Mediation" if m_sig else "No Mediation")
    med_rows.append({
        "Jenis Efek": "Specific Indirect Effect" if len(ch) == 3 else "Multi-Hop Indirect Effect",
        "Jalur": " -> ".join(ch),
        "Direct (c')": "N/A" if d_beta is None else round(d_beta, 4),
        "Indirect Effect": round(ind_eff, 4),
        "STDEV": round(se, 4),
        "T-Stat": round(t_val, 4),
        "P-Value": round(p_val, 4),
        "CI 2.5%": round(ci_l, 4),
        "CI 97.5%": round(ci_h, 4),
        "Keputusan": status,
        "Tipologi": tipologi,
    })
med_df = pd.DataFrame(med_rows)

mod_rows = []
for m_var, x_var, y_var in moderations:
    s_m, s_x, s_y = res["scores"][m_var].ravel(), res["scores"][x_var].ravel(), res["scores"][y_var].ravel()
    X_base = np.column_stack([np.ones(n_obs), s_x, s_m])
    X_full = np.column_stack([np.ones(n_obs), s_x, s_m, s_m * s_x])
    c_base = np.linalg.lstsq(X_base, s_y, rcond=None)[0]
    c_full = np.linalg.lstsq(X_full, s_y, rcond=None)[0]
    ss_tot = max(float(np.sum((s_y - np.mean(s_y)) ** 2)), 1e-9)
    r2_base = 1.0 - float(np.sum((s_y - X_base @ c_base) ** 2)) / ss_tot
    r2_full = 1.0 - float(np.sum((s_y - X_full @ c_full) ** 2)) / ss_tot
    f2_mod = (r2_full - r2_base) / max(1.0 - r2_full, 1e-6)
    beta_inter = float(c_full[3])
    se, t_val, p_val, ci_l, ci_h, status = summarize_boot(beta_inter, boot_mod[(m_var, x_var, y_var)])
    mod_rows.append({
        "Efek Moderasi": f"{m_var} * {x_var} -> {y_var}",
        "Moderation Effect": round(beta_inter, 4),
        "STDEV": round(se, 4),
        "T-Stat": round(t_val, 4),
        "P-Value": round(p_val, 4),
        "CI 2.5%": round(ci_l, 4),
        "CI 97.5%": round(ci_h, 4),
        "R² Awal": round(float(r2_base), 4),
        "R² + Moderasi": round(float(r2_full), 4),
        "f² Moderasi": round(float(f2_mod), 4),
        "Keputusan": status,
    })
mod_df = pd.DataFrame(mod_rows)

n_ind = len(res["outer_df"])
n_sig = int((direct_df["P-Value"] < 0.05).sum()) if not direct_df.empty else 0
max_vif = float(res["vif_df"]["Inner VIF"].max()) if not res["vif_df"].empty else 0.0
st.markdown('<div class="topsem-kpi-grid">', unsafe_allow_html=True)
k1, k2, k3, k4 = st.columns(4)
for col, lbl, val in [
    (k1, "Responden", f"{len(df_num)}"),
    (k2, "Konstruk / Indikator", f"{len(constructs)} / {n_ind}"),
    (k3, "Jalur Signifikan", f"{n_sig} / {len(direct_df)}"),
    (k4, "Inner VIF Maks.", f"{max_vif:.2f}"),
]:
    col.markdown(
        f'<div class="topsem-card-3d"><div class="label">{lbl}</div><div class="value">{val}</div></div>',
        unsafe_allow_html=True,
    )
st.markdown("</div>", unsafe_allow_html=True)
st.write("")

tab_names = ["Kerangka Diagram", "Outer Model", "Inner Model", "Bootstrapping"]
if mode_analisis in ("Mediasi", "Mediasi & Moderasi"):
    tab_names.append("Mediasi")
if mode_analisis in ("Moderasi", "Mediasi & Moderasi"):
    tab_names.append("Moderasi & Simple Slope")
tab_names.append("Draf Laporan")

tabs = st.tabs(tab_names)
i = 0

with tabs[i]:
    fig = draw_smartpls_diagram(constructs, paths, res["betas"], res["r2_df"], moderations)
    st.pyplot(fig, use_container_width=True)
    png_buf, svg_buf = io.BytesIO(), io.BytesIO()
    fig.savefig(png_buf, format="png", dpi=220, bbox_inches="tight")
    fig.savefig(svg_buf, format="svg", bbox_inches="tight")
    plt.close(fig)
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Unduh Kerangka (PNG)", png_buf.getvalue(), "topsem_kerangka.png", "image/png")
    d2.download_button("⬇️ Unduh Kerangka (SVG)", svg_buf.getvalue(), "topsem_kerangka.svg", "image/svg+xml")
i += 1

with tabs[i]:
    st.subheader("Outer Loading")
    st.dataframe(res["outer_df"], use_container_width=True)
    st.subheader("Cronbach's Alpha, Composite Reliability & AVE")
    st.dataframe(res["rel_df"], use_container_width=True)
    st.subheader("HTMT")
    st.dataframe(res["htmt_df"], use_container_width=True)
    st.subheader("Fornell-Larcker Criterion (diagonal = √AVE)")
    st.dataframe(res["fl_df"], use_container_width=True)
    st.subheader("Cross Loading")
    st.dataframe(res["cross_df"], use_container_width=True)
i += 1

with tabs[i]:
    st.subheader("Inner VIF")
    st.dataframe(res["vif_df"], use_container_width=True)
    st.subheader("R² & Adjusted R²")
    st.dataframe(res["r2_df"], use_container_width=True)
    st.subheader("Effect Size (f²)")
    st.dataframe(res["f2_df"], use_container_width=True)
    st.subheader("Q² (Blindfolding / Leave-One-Out)")
    st.dataframe(res["q2_df"], use_container_width=True)
i += 1

with tabs[i]:
    st.subheader("Path Coefficient & Bootstrapping")
    st.dataframe(direct_df, use_container_width=True)
i += 1

if mode_analisis in ("Mediasi", "Mediasi & Moderasi"):
    with tabs[i]:
        if med_df.empty:
            st.warning("Tidak ada jalur mediasi (minimal 3 simpul, misal `X1 -> M -> Y`).")
        else:
            st.dataframe(med_df, use_container_width=True)
    i += 1

if mode_analisis in ("Moderasi", "Mediasi & Moderasi"):
    with tabs[i]:
        if mod_df.empty:
            st.warning("Isi kolom Moderasi dengan format `Z * X -> Y`.")
        else:
            st.dataframe(mod_df, use_container_width=True)
            for m_var, x_var, y_var in moderations:
                s_fig = draw_simple_slope(res["scores"][x_var].ravel(), res["scores"][m_var].ravel(), res["scores"][y_var].ravel(), x_var, m_var, y_var)
                st.pyplot(s_fig, use_container_width=True)
                plt.close(s_fig)
    i += 1

with tabs[i]:
    report_text = build_hair_report(len(df_num), mode_analisis, res, direct_df, med_df, mod_df, int(n_boot), tail_mode, int(seed))
    st.text_area("Draf Narasi Lengkap Setiap Hasil (Siap Disalin)", value=report_text, height=500)
    st.download_button(
        "⬇️ Unduh Draf Laporan (.txt)",
        data=report_text.encode("utf-8"),
        file_name="draf_laporan_topsem_hair.txt",
        mime="text/plain",
    )

out_buf = io.BytesIO()
with pd.ExcelWriter(out_buf, engine="openpyxl") as writer:
    res["outer_df"].to_excel(writer, sheet_name="Outer_Loading", index=False)
    res["rel_df"].to_excel(writer, sheet_name="Reliabilitas_AVE", index=False)
    res["htmt_df"].to_excel(writer, sheet_name="HTMT")
    res["fl_df"].to_excel(writer, sheet_name="Fornell_Larcker")
    res["cross_df"].to_excel(writer, sheet_name="Cross_Loading", index=False)
    res["vif_df"].to_excel(writer, sheet_name="Inner_VIF", index=False)
    res["r2_df"].to_excel(writer, sheet_name="R_Square", index=False)
    res["f2_df"].to_excel(writer, sheet_name="Effect_Size_f2", index=False)
    res["q2_df"].to_excel(writer, sheet_name="Q_Square", index=False)
    direct_df.to_excel(writer, sheet_name="Bootstrapping", index=False)
    if not med_df.empty:
        med_df.to_excel(writer, sheet_name="Mediasi", index=False)
    if not mod_df.empty:
        mod_df.to_excel(writer, sheet_name="Moderasi", index=False)

st.download_button(
    "📥 Unduh Hasil Lengkap (Excel)",
    data=out_buf.getvalue(),
    file_name="hasil_topsem_v03_hair.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)
