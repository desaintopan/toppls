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
                ax.add_patch(mpatches.FancyBboxPatch((ix - 4.6, iy - 1.8), 9.2, 3.6, boxstyle="round,pad=0.15,rounding_size=0.4", facecolor="#FFF200", edgecolor="#B8A600", lw=0.8, zorder=4))
                ax.text(ix, iy, f"{ind} ORD", ha="center", va="center", fontsize=6.4, fontweight="bold", zorder=5)
        elif name in med:
            xs = np.linspace(cx - 12, cx + 12, m) if m > 1 else [cx]
            iy = max(-6.0, cy - 17.0)
            for ind, ix in zip(inds, xs):
                ax.annotate("", xy=(ix, iy + 2.2), xytext=(cx, cy - 5.0), arrowprops=dict(arrowstyle="-|>", color="#334155", lw=0.9))
                ax.add_patch(mpatches.FancyBboxPatch((ix - 4.6, iy - 1.8), 9.2, 3.6, boxstyle="round,pad=0.15,rounding_size=0.4", facecolor="#FFF200", edgecolor="#B8A600", lw=0.8, zorder=4))
                ax.text(ix, iy, f"{ind} ORD", ha="center", va="center", fontsize=6.4, fontweight="bold", zorder=5)
        else:
            side = -1 if cx <= 50 else 1
            spread = min(40.0, max(12.0, m * 4.2))
            ys = np.linspace(cy + spread / 2, cy - spread / 2, m) if m > 1 else [cy]
            for ind, iy in zip(inds, ys):
                ix = cx + side * 19.0
                ax.annotate("", xy=(ix - side * 4.8, iy), xytext=(cx + side * 5.0, cy), arrowprops=dict(arrowstyle="-|>", color="#334155", lw=0.9))
                ax.add_patch(mpatches.FancyBboxPatch((ix - 4.8, iy - 1.8), 9.6, 3.6, boxstyle="round,pad=0.15,rounding_size=0.4", facecolor="#FFF200", edgecolor="#B8A600", lw=0.8, zorder=4))
                ax.text(ix, iy, f"{ind} ORD", ha="center", va="center", fontsize=6.4, fontweight="bold", zorder=5)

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
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color="#0F172A", lw=2.0, mutation_scale=14), zorder=2)
        mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
        edge_midpoints[(src, dst)] = (mx, my)
        if (src, dst) in betas:
            offset_dir = -1.0 if (src in left_grp and dst in right_grp and mods) else 1.0
            lx, ly = mx + perp[0] * 4.5 * offset_dir, my + perp[1] * 4.5 * offset_dir
            ax.text(lx, ly, f"β={betas[(src, dst)]:.2f}", ha="center", va="center", fontsize=8.5, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#94A3B8"), zorder=6)

    for m_var, x_var, y_var in moderations:
        if m_var in positions and (x_var, y_var) in edge_midpoints:
            mx_s, my_s = positions[m_var]
            tx, ty = edge_midpoints[(x_var, y_var)]
            ax.annotate("", xy=(tx, ty), xytext=(mx_s, my_s - 5.2), arrowprops=dict(arrowstyle="-|>", color="#DC2626", lw=1.8, ls="--"), zorder=5)

    for name in names:
        cx, cy = positions[name]
        ax.add_patch(mpatches.Circle((cx, cy), radius=5.0, facecolor="#1D9BF0", edgecolor="#0B6FB5", lw=1.6, zorder=5))
        ax.text(cx, cy, "ORD", ha="center", va="center", fontsize=8, fontweight="bold", color="#0F172A", zorder=6)
        r2_txt = f" (R²={r2_lookup[name]:.2f})" if name in r2_lookup else ""
        label_y = cy + 6.8 if name in mods else cy - 7.5
        va_align = "bottom" if name in mods else "top"
        ax.text(cx, label_y, f"{name}{r2_txt}", ha="center", va=va_align, fontsize=9, fontweight="bold", color="#0F172A", zorder=6)

    plt.tight_layout()
    return fig

with st.sidebar:
    if isinstance(logo_img, Image.Image):
        st.image(logo_img, use_container_width=True)
    st.header("⚙️ Pengaturan Analisis")
    mode_analisis = st.radio("0. Mode Analisis (Wajib)", ["Mediasi", "Moderasi", "Mediasi & Moderasi"], index=0)
    uploaded = st.file_uploader("1. Unggah Excel / CSV", type=["xlsx", "xls", "csv"])
    n_boot = st.slider("2. Jumlah subsampel", 200, 5000, 1000, 100)
    tail_mode = st.radio("Jenis uji hipotesis", ["Two-tailed (2 arah)", "One-tailed (1 arah)"], index=0)
    seed = st.number_input("Random seed", 1, 999999, 42)

if uploaded is None:
    st.info("Unggah file `.xlsx`, `.xls`, atau `.csv` di panel kiri untuk memulai.")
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

for _ in range(int(n_boot)):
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
    d_sig = False
    if d_beta is not None:
        d_sig = summarize_boot(d_beta, boot_betas.get(d_key, []))[2] < 0.05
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
    d1.download_button("⬇️ PNG", png_buf.getvalue(), "topsem_kerangka.png", "image/png")
    d2.download_button("⬇️ SVG", svg_buf.getvalue(), "topsem_kerangka.svg", "image/svg+xml")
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
    htmt_ok = (res["htmt_df"].to_numpy(dtype=float) - np.eye(len(constructs)) < 0.90).all()
    vif_ok = (res["vif_df"]["Inner VIF"] < 5.0).all() if not res["vif_df"].empty else True
    q2_ok = (res["q2_df"]["Q² (Blindfolding/LOO)"] > 0).all() if not res["q2_df"].empty else True
    st.markdown(f"- **Outer Model:** HTMT {'< 0,90 (validitas diskriminan terpenuhi)' if htmt_ok else 'memiliki nilai >= 0,90 (perlu evaluasi)'}.")
    st.markdown(f"- **Inner Model:** Inner VIF {'< 5 (bebas multikolinearitas)' if vif_ok else '>= 5 (ada indikasi multikolinearitas)'}; Q² {'seluruhnya > 0 (memiliki predictive relevance)' if q2_ok else 'ada yang <= 0'}.")
    st.markdown("- **Mediasi & Moderasi:** Rujuk tabel *Specific Indirect Effect*, *Moderation Effect*, dan *Simple Slope Plot* untuk menafsirkan arah serta signifikansi (p < 0,05).")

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
