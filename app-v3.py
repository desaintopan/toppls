import io
import itertools
import re
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

st.set_page_config(page_title="TopPls", page_icon="🌿", layout="wide")

st.title("🌿 TopPls")
st.caption("PLS-SEM Web App • Acuan Hair et al. (2024/2027) • Mode Mediasi & Moderasi + Kerangka Visual")

ID_LIKE = {"responden", "respoden", "respondent", "id", "no", "nomor", "kode", "nama", "timestamp"}

def clean_numeric_indicators(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    candidates = []
    for c in df.columns:
        low = str(c).strip().lower()
        if low in ID_LIKE:
            continue
        converted = pd.to_numeric(df[c], errors="coerce")
        if converted.notna().sum() >= max(3, int(0.5 * len(df))):
            candidates.append(c)
    if not candidates:
        candidates = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    clean_df = df[candidates].apply(pd.to_numeric, errors="coerce").dropna().copy()
    return clean_df, candidates

def auto_group_constructs(cols: list[str]) -> str:
    groups: dict[str, list[str]] = {}
    order: list[str] = []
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
    out = (arr - np.mean(arr, axis=0)) / std
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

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
                signs = []
                for j in range(S_nb.shape[1]):
                    r = safe_corr(scores[k].ravel(), S_nb[:, j])
                    signs.append(1.0 if r >= 0 else -1.0)
                inner_proxies[k] = S_nb @ np.array(signs).reshape(-1, 1)

        new_scores = {}
        for k in names:
            w = X_blocks[k].T @ inner_proxies[k]
            norm = float(np.linalg.norm(w))
            if norm > 1e-9 and np.isfinite(norm):
                w = w / norm
            else:
                w = weights[k]
            weights[k] = w
            new_scores[k] = standardize(X_blocks[k] @ w)

        diff = max(float(np.max(np.abs(new_scores[k] - prev_scores[k]))) for k in names)
        scores = new_scores
        if diff < tol:
            break

    outer_rows = []
    rel_rows = []
    ave_map = {}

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
                "Status (Hair >=0.70)": "Valid" if abs(r) >= 0.70 else ("Pertimbangkan (0.40-0.69)" if abs(r) >= 0.40 else "Drop (<0.40)")
            })

        m = len(cols)
        ave = float(np.mean(l_arr ** 2))
        ave_map[k] = ave

        if m > 1:
            corr_mat = np.nan_to_num(np.corrcoef(blk, rowvar=False), nan=0.0)
            sum_r = float(np.sum(corr_mat))
            alpha = float((m / (m - 1)) * (1.0 - m / sum_r)) if abs(sum_r) > 1e-9 else 0.0
            alpha = float(np.clip(alpha, -1.0, 1.0))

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
            "Jumlah Indikator": m,
            "Cronbach's Alpha": round(alpha, 4),
            "CR (rho_a)": round(rho_a, 4),
            "CR (rho_c)": round(cr_c, 4),
            "AVE": round(ave, 4),
            "Status Reliabilitas & AVE": "Memenuhi" if (cr_c >= 0.70 and ave >= 0.50) else "Periksa"
        })

    htmt_df = pd.DataFrame(index=names, columns=names, dtype=float)
    for a, b in itertools.product(names, names):
        if a == b:
            htmt_df.loc[a, b] = 1.0
            continue
        A, B = X_blocks[a], X_blocks[b]
        cross = np.abs(np.nan_to_num(np.corrcoef(A.T, B.T)[:A.shape[1], A.shape[1]:], nan=0.0))
        mean_cross = float(np.mean(cross))
        corr_A = np.nan_to_num(np.corrcoef(A, rowvar=False), nan=0.0) if A.shape[1] > 1 else np.array([[1.0]])
        corr_B = np.nan_to_num(np.corrcoef(B, rowvar=False), nan=0.0) if B.shape[1] > 1 else np.array([[1.0]])
        mean_A = float(np.mean(np.abs(corr_A[~np.eye(corr_A.shape[0], dtype=bool)]))) if A.shape[1] > 1 else 1.0
        mean_B = float(np.mean(np.abs(corr_B[~np.eye(corr_B.shape[0], dtype=bool)]))) if B.shape[1] > 1 else 1.0
        denom = np.sqrt(max(mean_A * mean_B, 1e-9))
        htmt_df.loc[a, b] = round(mean_cross / denom, 4)

    score_mat = np.column_stack([scores[k].ravel() for k in names])
    fl_df = pd.DataFrame(np.nan_to_num(np.corrcoef(score_mat, rowvar=False), nan=0.0), index=names, columns=names)
    for k in names:
        fl_df.loc[k, k] = np.sqrt(max(ave_map[k], 0.0))
    fl_df = fl_df.round(4)

    preds_by_dst = {k: [] for k in names}
    for src, dst in paths:
        preds_by_dst[dst].append(src)

    betas, f2_map, r2_rows, vif_rows = {}, {}, [], []
    for dst in names:
        preds = preds_by_dst[dst]
        if not preds:
            continue
        y = scores[dst].ravel()
        X = np.column_stack([scores[p].ravel() for p in preds])
        X_des = np.column_stack([np.ones(len(y)), X])
        coef, _, _, _ = np.linalg.lstsq(X_des, y, rcond=None)
        y_hat = X_des @ coef
        ss_tot = max(float(np.sum((y - np.mean(y)) ** 2)), 1e-9)
        r2 = float(np.clip(1.0 - float(np.sum((y - y_hat) ** 2)) / ss_tot, -1.0, 1.0))
        n_obs, k_pred = len(y), len(preds)
        adj_r2 = 1.0 - (1.0 - r2) * (n_obs - 1) / max(n_obs - k_pred - 1, 1)

        r2_rows.append({
            "Konstruk Endogen": dst,
            "R Square": round(r2, 4),
            "Adjusted R Square": round(float(adj_r2), 4),
            "Kategori (Hair)": "Substansial (>=0.75)" if r2 >= 0.75 else ("Moderat (>=0.50)" if r2 >= 0.50 else ("Lemah (>=0.25)" if r2 >= 0.25 else "Sangat Lemah"))
        })

        for i, p in enumerate(preds):
            betas[(p, dst)] = float(coef[i + 1])
            if k_pred > 1:
                others = np.column_stack([np.ones(len(y))] + [X[:, j] for j in range(k_pred) if j != i])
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
                "Status (<3 Ideal)": "Ideal" if vif < 3 else ("Waspada (3-5)" if vif <= 5 else "Kolinearitas (>5)")
            })
            X_red = np.column_stack([np.ones(len(y))] + [X[:, j] for j in range(k_pred) if j != i])
            c_red, _, _, _ = np.linalg.lstsq(X_red, y, rcond=None)
            r2_excl = 1.0 - float(np.sum((y - X_red @ c_red) ** 2)) / ss_tot
            f2_map[(p, dst)] = float((r2 - r2_excl) / max(1.0 - r2, 1e-6))

    return {
        "scores": scores,
        "outer_df": pd.DataFrame(outer_rows),
        "rel_df": pd.DataFrame(rel_rows),
        "htmt_df": htmt_df,
        "fl_df": fl_df,
        "vif_df": pd.DataFrame(vif_rows),
        "r2_df": pd.DataFrame(r2_rows),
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

    max_ind = max((len(v) for v in constructs.values()), default=1)
    fig, ax = plt.subplots(figsize=(15, max(9.5, 0.5 * max_ind + 6.5)))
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

    if med:
        for name, x in zip(med, np.linspace(40, 62, len(med))):
            if name not in positions:
                positions[name] = (float(x), 24.0)

    if mods:
        for name, x in zip(mods, np.linspace(42, 62, len(mods))):
            if name not in positions:
                positions[name] = (float(x), 88.0)

    for name in names:
        if name not in positions:
            positions[name] = (50.0, 50.0)

    for name, inds in constructs.items():
        cx, cy = positions[name]
        m = len(inds)
        if name in mods:
            xs = np.linspace(cx - 14, cx + 14, m) if m > 1 else [cx]
            iy = min(114.0, cy + 18.0)
            for ind, ix in zip(inds, xs):
                ax.annotate("", xy=(ix, iy - 2.2), xytext=(cx, cy + 5.0),
                            arrowprops=dict(arrowstyle="-|>", color="#334155", lw=0.9))
                box = mpatches.FancyBboxPatch((ix - 4.6, iy - 1.8), 9.2, 3.6,
                                              boxstyle="round,pad=0.15,rounding_size=0.4",
                                              facecolor="#FFF200", edgecolor="#B8A600", lw=0.8, zorder=4)
                ax.add_patch(box)
                ax.text(ix, iy, f"{ind} ORD", ha="center", va="center", fontsize=6.4, fontweight="bold", zorder=5)
        elif name in med:
            xs = np.linspace(cx - 12, cx + 12, m) if m > 1 else [cx]
            iy = max(-6.0, cy - 17.0)
            for ind, ix in zip(inds, xs):
                ax.annotate("", xy=(ix, iy + 2.2), xytext=(cx, cy - 5.0),
                            arrowprops=dict(arrowstyle="-|>", color="#334155", lw=0.9))
                box = mpatches.FancyBboxPatch((ix - 4.6, iy - 1.8), 9.2, 3.6,
                                              boxstyle="round,pad=0.15,rounding_size=0.4",
                                              facecolor="#FFF200", edgecolor="#B8A600", lw=0.8, zorder=4)
                ax.add_patch(box)
                ax.text(ix, iy, f"{ind} ORD", ha="center", va="center", fontsize=6.4, fontweight="bold", zorder=5)
        else:
            side = -1 if cx <= 50 else 1
            spread = min(40.0, max(12.0, m * 4.2))
            ys = np.linspace(cy + spread / 2, cy - spread / 2, m) if m > 1 else [cy]
            for ind, iy in zip(inds, ys):
                ix = cx + side * 19.0
                ax.annotate("", xy=(ix - side * 4.8, iy), xytext=(cx + side * 5.0, cy),
                            arrowprops=dict(arrowstyle="-|>", color="#334155", lw=0.9))
                box = mpatches.FancyBboxPatch((ix - 4.8, iy - 1.8), 9.6, 3.6,
                                              boxstyle="round,pad=0.15,rounding_size=0.4",
                                              facecolor="#FFF200", edgecolor="#B8A600", lw=0.8, zorder=4)
                ax.add_patch(box)
                ax.text(ix, iy, f"{ind} ORD", ha="center", va="center", fontsize=6.4, fontweight="bold", zorder=5)

    edge_midpoints = {}
    for src, dst in paths:
        if src not in positions or dst not in positions:
            continue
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
        ax.annotate("", xy=end, xytext=start,
                    arrowprops=dict(arrowstyle="-|>", color="#0F172A", lw=2.0, mutation_scale=14), zorder=2)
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
            ax.annotate("", xy=(tx, ty), xytext=(mx_s, my_s - 5.2),
                        arrowprops=dict(arrowstyle="-|>", color="#DC2626", lw=1.8, ls="--"), zorder=5)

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
    st.header("⚙️ Pengaturan Analisis")
    st.subheader("0. Pilih Mode Analisis (Wajib)")
    mode_analisis = st.radio("Mode Analisis", ["Mediasi", "Moderasi", "Mediasi & Moderasi"], index=0)
    st.subheader("1. Unggah tabulasi data")
    uploaded = st.file_uploader("Pilih file Excel atau CSV", type=["xlsx", "xls", "csv"])
    st.subheader("2. Pengaturan Bootstrapping")
    n_boot = st.slider("Jumlah subsampel", 200, 5000, 1000, 100)
    tail_mode = st.radio("Jenis uji hipotesis", ["Two-tailed (2 arah)", "One-tailed (1 arah)"], index=0)
    seed = st.number_input("Random seed", 1, 999999, 42)

if uploaded is None:
    st.info("Unggah file `.xlsx`, `.xls`, atau `.csv` di panel kiri untuk memulai.")
    st.stop()

df = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
df_num, num_cols = clean_numeric_indicators(df)
if len(num_cols) < 2 or len(df_num) < 5:
    st.error("Data harus memiliki minimal 2 kolom indikator numerik dan minimal 5 baris valid.")
    st.stop()

st.success(f"Data terbaca: **{len(df_num)} baris** × **{len(num_cols)} indikator** • Mode: **{mode_analisis}**")

col_a, col_b, col_c = st.columns(3)
with col_a:
    sample_c = auto_group_constructs(num_cols)
    construct_text = st.text_area("Definisi Konstruk (NAMA: ind1, ind2)", value=sample_c, height=140)
with col_b:
    path_text = st.text_area("Jalur Struktural (A -> B)", value="X1 -> M\nM -> Y\nX1 -> Y", height=140)
with col_c:
    mod_text = st.text_area("Moderasi (Z * X -> Y)", value="" if mode_analisis == "Mediasi" else "M * X1 -> Y",
                             height=140, disabled=(mode_analisis == "Mediasi"))

if not st.button("🚀 Jalankan TopPls", type="primary"):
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
        for hop in range(len(ch) - 1):
            key = (ch[hop], ch[hop + 1])
            if key not in b_res["betas"]:
                ok = False
                break
            val *= b_res["betas"][key]
        if ok:
            boot_med[tuple(ch)].append(val)
    for m_var, x_var, y_var in moderations:
        s_m = b_res["scores"][m_var].ravel()
        s_x = b_res["scores"][x_var].ravel()
        s_y = b_res["scores"][y_var].ravel()
        X_m = np.column_stack([np.ones(n_obs), s_x, s_m, s_m * s_x])
        coef_m, _, _, _ = np.linalg.lstsq(X_m, s_y, rcond=None)
        boot_mod[(m_var, x_var, y_var)].append(float(coef_m[3]))

def summarize_boot(orig_val, samples):
    arr = np.asarray(samples, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return 0.0, 0.0, 1.0, 0.0, 0.0, "Tidak tersedia"
    se = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    t_val = float(orig_val / se) if se > 1e-12 else 0.0
    if tail_mode.startswith("Two-tailed"):
        p_val = float(2 * (1 - stats.t.cdf(abs(t_val), df=max(n_obs - 1, 1))))
    else:
        p_val = float(1 - stats.t.cdf(t_val, df=max(n_obs - 1, 1)))
    ci_l, ci_h = np.percentile(arr, [2.5, 97.5])
    return se, t_val, p_val, float(ci_l), float(ci_h), ("Signifikan" if p_val < 0.05 else "Tidak Signifikan")

direct_df = pd.DataFrame([
    {
        "Jalur": f"{s} -> {d}",
        "Beta": round(res["betas"].get((s, d), 0.0), 4),
        "Std. Error": round(summarize_boot(res["betas"].get((s, d), 0.0), boot_betas[(s, d)])[0], 4),
        "T-Stat": round(summarize_boot(res["betas"].get((s, d), 0.0), boot_betas[(s, d)])[1], 4),
        "P-Value": round(summarize_boot(res["betas"].get((s, d), 0.0), boot_betas[(s, d)])[2], 4),
        "CI 2.5%": round(summarize_boot(res["betas"].get((s, d), 0.0), boot_betas[(s, d)])[3], 4),
        "CI 97.5%": round(summarize_boot(res["betas"].get((s, d), 0.0), boot_betas[(s, d)])[4], 4),
        "f²": round(res["f2_map"].get((s, d), 0.0), 4),
        "Keputusan": summarize_boot(res["betas"].get((s, d), 0.0), boot_betas[(s, d)])[5],
    }
    for s, d in paths
])

med_rows = []
for ch in chains:
    ind_eff = 1.0
    for hop in range(len(ch) - 1):
        ind_eff *= res["betas"].get((ch[hop], ch[hop + 1]), 0.0)
    se, t_val, p_val, ci_l, ci_h, status = summarize_boot(ind_eff, boot_med[tuple(ch)])
    direct_key = (ch[0], ch[-1])
    direct_beta = res["betas"].get(direct_key)
    direct_sig = False
    if direct_beta is not None:
        _, _, d_p, _, _, _ = summarize_boot(direct_beta, boot_betas.get(direct_key, []))
        direct_sig = d_p < 0.05
    med_sig = p_val < 0.05
    tipologi = "Partial Mediation" if (med_sig and direct_sig) else ("Full Mediation" if med_sig else "No Mediation")
    med_rows.append({
        "Jalur Mediasi": " -> ".join(ch),
        "Direct Effect (c')": "N/A" if direct_beta is None else round(direct_beta, 4),
        "Indirect Effect (a*b)": round(ind_eff, 4),
        "Std. Error": round(se, 4),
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
    c_base, _, _, _ = np.linalg.lstsq(X_base, s_y, rcond=None)
    c_full, _, _, _ = np.linalg.lstsq(X_full, s_y, rcond=None)
    ss_tot = max(float(np.sum((s_y - np.mean(s_y)) ** 2)), 1e-9)
    r2_base = 1.0 - float(np.sum((s_y - X_base @ c_base) ** 2)) / ss_tot
    r2_full = 1.0 - float(np.sum((s_y - X_full @ c_full) ** 2)) / ss_tot
    f2_mod = (r2_full - r2_base) / max(1.0 - r2_full, 1e-6)
    beta_inter = float(c_full[3])
    se, t_val, p_val, ci_l, ci_h, status = summarize_boot(beta_inter, boot_mod[(m_var, x_var, y_var)])
    mod_rows.append({
        "Efek Moderasi": f"{m_var} * {x_var} -> {y_var}",
        "Beta Interaksi": round(beta_inter, 4),
        "Std. Error": round(se, 4),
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

tab_names = ["Kerangka Diagram", "Outer Model", "HTMT & FL", "Inner Model", "Bootstrapping"]
if mode_analisis in ("Mediasi", "Mediasi & Moderasi"):
    tab_names.append("Uji Mediasi")
if mode_analisis in ("Moderasi", "Mediasi & Moderasi"):
    tab_names.append("Uji Moderasi")

tabs = st.tabs(tab_names)
idx = 0

with tabs[idx]:
    fig = draw_smartpls_diagram(constructs, paths, res["betas"], res["r2_df"], moderations)
    st.pyplot(fig, use_container_width=True)
    png_buf, svg_buf = io.BytesIO(), io.BytesIO()
    fig.savefig(png_buf, format="png", dpi=220, bbox_inches="tight")
    fig.savefig(svg_buf, format="svg", bbox_inches="tight")
    plt.close(fig)
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Unduh Kerangka (PNG)", png_buf.getvalue(), "toppls_kerangka.png", "image/png")
    c2.download_button("⬇️ Unduh Kerangka (SVG)", svg_buf.getvalue(), "toppls_kerangka.svg", "image/svg+xml")
idx += 1

with tabs[idx]:
    st.dataframe(res["outer_df"], use_container_width=True)
    st.dataframe(res["rel_df"], use_container_width=True)
idx += 1

with tabs[idx]:
    st.dataframe(res["htmt_df"], use_container_width=True)
    st.dataframe(res["fl_df"], use_container_width=True)
idx += 1

with tabs[idx]:
    st.subheader("R Square")
    st.dataframe(res["r2_df"], use_container_width=True)
    st.subheader("Inner VIF")
    st.dataframe(res["vif_df"], use_container_width=True)
idx += 1

with tabs[idx]:
    st.subheader("Bootstrapping Direct Effects & f²")
    st.dataframe(direct_df, use_container_width=True)
idx += 1

if mode_analisis in ("Mediasi", "Mediasi & Moderasi"):
    with tabs[idx]:
        if med_df.empty:
            st.warning("Tidak ada rantai mediasi (minimal 3 simpul, misal `X1 -> M -> Y`).")
        else:
            st.dataframe(med_df, use_container_width=True)
    idx += 1

if mode_analisis in ("Moderasi", "Mediasi & Moderasi"):
    with tabs[idx]:
        if mod_df.empty:
            st.warning("Isi kolom Moderasi dengan format `Z * X -> Y`.")
        else:
            st.dataframe(mod_df, use_container_width=True)

out_buf = io.BytesIO()
with pd.ExcelWriter(out_buf, engine="openpyxl") as writer:
    res["outer_df"].to_excel(writer, sheet_name="Outer_Loading", index=False)
    res["rel_df"].to_excel(writer, sheet_name="Reliabilitas_AVE", index=False)
    res["htmt_df"].to_excel(writer, sheet_name="HTMT")
    res["fl_df"].to_excel(writer, sheet_name="Fornell_Larcker")
    res["r2_df"].to_excel(writer, sheet_name="R_Square", index=False)
    res["vif_df"].to_excel(writer, sheet_name="Inner_VIF", index=False)
    direct_df.to_excel(writer, sheet_name="Bootstrapping_Direct", index=False)
    if not med_df.empty:
        med_df.to_excel(writer, sheet_name="Uji_Mediasi", index=False)
    if not mod_df.empty:
        mod_df.to_excel(writer, sheet_name="Uji_Moderasi", index=False)

st.download_button(
    "📥 Unduh Hasil Lengkap (Excel)",
    data=out_buf.getvalue(),
    file_name="hasil_toppls_v04.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)
