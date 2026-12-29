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

head_logo, head_text = st.columns([1.3, 4.7], vertical_alignment="center")
with head_logo:
    if isinstance(logo_img, Image.Image):
        st.image(logo_img, use_container_width=True)
    else:
        st.markdown("## 🌿 TopSEM")
with head_text:
    st.title("TopSEM")
    st.caption("PLS-SEM Analysis for Your Research • Acuan Hair et al. (2017/2024) • Outer, Inner, Q², Mediasi, Moderasi & Simple Slope")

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
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for label, m_val in [("Low (-1 SD)", m_mean - m_sd), ("Mean", m_mean), ("High (+1 SD)", m_mean + m_sd)]:
        y_pred = b0 + b1 * x_grid + b2 * m_val + b3 * x_grid * m_val
        ax.plot(x_grid, y_pred, lw=2.0, label=f"{m_name}: {label}")
    ax.set_title(f"Simple Slope Plot ({x_name} × {m_name} → {y_name})")
    ax.set_xlabel(f"{x_name} (standardized)")
    ax.set_ylabel(f"{y_name} (standardized)")
    ax.legend()
    ax.grid(alpha=0.25)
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

    fig, ax = plt.subplots(figsize=(15, 9.5))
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
                ax.annotate("", xy=(ix, iy - 2.2), xytext=(cx, cy + 5.0), arrowprops=dict(arrowstyle="-|>", color="#334155", lw=0.9))
                ax.add_patch(mpatches.FancyBboxPatch((ix - 4.6, iy - 1.8), 9.2, 3.6, boxstyle="round,pad=0.15,rounding_size=0.4", facecolor="#FFF200", edgecolor="#B
