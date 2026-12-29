import io
import itertools
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

st.set_page_config(page_title="TopPls", page_icon="🌿", layout="wide")

st.title("🌿 TopPls")
st.caption("PLS-SEM Web App • Acuan Hair et al. (2024/2027) • Mode Mediasi & Moderasi + Kerangka Visual")

# ---------------- Helper Parsers ----------------
def parse_constructs(text: str, available_cols: list[str]) -> dict[str, list[str]]:
    constructs = {}
    col_set = set(available_cols)
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or ":" not in line:
            continue
        name, items_str = line.split(":", 1)
        name = name.strip()
        items = [c.strip() for c in items_str.split(",") if c.strip() and c.strip() in col_set]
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
    std = np.std(arr, axis=0, ddof=1)
    std = np.where(std == 0, 1.0, std)
    return (arr - np.mean(arr, axis=0)) / std

def pls_outer_inner(df_num: pd.DataFrame, constructs: dict[str, list[str]], paths: list[tuple[str, str]], max_iter=300, tol=1e-7):
    names = list(constructs.keys())
    X_blocks = {k: standardize(df_num[v].to_numpy(dtype=float)) for k, v in constructs.items()}
    weights = {k: np.ones((v.shape[1], 1)) / np.sqrt(v.shape[1]) for k, v in X_blocks.items()}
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
                corr = np.corrcoef(scores[k].ravel(), S_nb, rowvar=False)[0, 1:]
                signs = np.where(np.isnan(corr) | (corr == 0), 1.0, np.sign(corr))
                inner_proxies[k] = (S_nb @ signs.reshape(-1, 1))
        new_scores = {}
        for k in names:
            w = X_blocks[k].T @ inner_proxies[k]
            norm = np.linalg.norm(w)
            w = w / norm if norm > 0 else weights[k]
            weights[k] = w
            s = X_blocks[k] @ w
            new_scores[k] = standardize(s)
        diff = max(np.max(np.abs(new_scores[k] - prev_scores[k])) for k in names)
        scores = new_scores
        if diff < tol:
            break

    loadings = {}
    outer_rows = []
    rel_rows = []
    ave_map = {}

    for k in names:
        blk = X_blocks[k]
        sc = scores[k].ravel()
        cols = constructs[k]
        l_vec = []
        for idx, col in enumerate(cols):
            r = np.corrcoef(blk[:, idx], sc)[0, 1]
            r = 0.0 if np.isnan(r) else float(r)
            l_vec.append(r)
            outer_rows.append({
                "Konstruk": k,
                "Indikator": col,
                "Outer Loading": round(r, 4),
                "Status (Hair >=0.70)": "Valid" if abs(r) >= 0.70 else ("Pertimbangkan (0.40-0.69)" if abs(r) >= 0.40 else "Drop (<0.40)")
            })
        l_arr = np.array(l_vec)
        loadings[k] = l_arr

        m = len(cols)
        ave = float(np.mean(l_arr ** 2))
        ave_map[k] = ave

        corr_mat = np.corrcoef(blk, rowvar=False) if m > 1 else np.array([[1.0]])
        sum_r = float(np.sum(corr_mat))
        alpha = float((m / (m - 1)) * (1.0 - m / sum_r)) if (m > 1 and sum_r != 0) else 1.0
        alpha = float(np.clip(alpha, -1.0, 1.0))

        e_var = np.maximum(1.0 - (l_arr ** 2), 1e-6)
        w_vec = weights[k].ravel()
        cr_c = float(((np.sum(w_vec * l_arr)) ** 2) / (((np.sum(w_vec * l_arr)) ** 2) + np.sum((w_vec ** 2) * e_var))) if m > 1 else 1.0

        # rho_A (Dijkstra-Henseler)
        if m > 1:
            w_hat = w_vec.reshape(-1, 1)
            denom = float((w_hat.T @ (corr_mat - np.diag(np.diag(corr_mat))) @ w_hat)[0, 0])
            num = float((w_hat.T @ (w_hat @ w_hat.T - np.diag(np.diag(w_hat @ w_hat.T))) @ w_hat)[0, 0])
            rho_a = float(np.clip(num / denom, 0.0, 1.0)) if denom != 0 else cr_c
        else:
            rho_a = 1.0

        rel_rows.append({
            "Konstruk": k,
            "Jumlah Indikator": m,
            "Cronbach's Alpha": round(alpha, 4),
            "CR (rho_a)": round(rho_a, 4),
            "CR (rho_c)": round(cr_c, 4),
            "AVE": round(ave, 4),
            "Status Reliabilitas & AVE": "Memenuhi" if (cr_c >= 0.70 and ave >= 0.50) else "Periksa"
        })

    # HTMT
    htmt_df = pd.DataFrame(index=names, columns=names, dtype=float)
    for a, b in itertools.product(names, names):
        if a == b:
            htmt_df.loc[a, b] = 1.0
            continue
        A = X_blocks[a]
        B = X_blocks[b]
        cross = np.abs(np.corrcoef(A.T, B.T)[:A.shape[1], A.shape[1]:])
        mean_cross = float(np.mean(cross))
        corr_A = np.corrcoef(A, rowvar=False) if A.shape[1] > 1 else np.array([[1.0]])
        corr_B = np.corrcoef(B, rowvar=False) if B.shape[1] > 1 else np.array([[1.0]])
        mask_A = ~np.eye(corr_A.shape[0], dtype=bool)
        mask_B = ~np.eye(corr_B.shape[0], dtype=bool)
        mean_A = float(np.mean(np.abs(corr_A[mask_A]))) if np.any(mask_A) else 1.0
        mean_B = float(np.mean(np.abs(corr_B[mask_B]))) if np.any(mask_B) else 1.0
        denom = np.sqrt(max(mean_A * mean_B, 1e-9))
        htmt_df.loc[a, b] = round(mean_cross / denom, 4)

    # Fornell-Larcker
    score_mat = np.column_stack([scores[k].ravel() for k in names])
    fl_df = pd.DataFrame(np.corrcoef(score_mat, rowvar=False), index=names, columns=names)
    for k in names:
        fl_df.loc[k, k] = np.sqrt(max(ave_map[k], 0.0))
    fl_df = fl_df.round(4)

    # Structural regressions, R2, f2, Inner VIF
    preds_by_dst = {k: [] for k in names}
    for src, dst in paths:
        preds_by_dst[dst].append(src)

    betas = {}
    r2_rows = []
    vif_rows = []
    f2_map = {}

    for dst in names:
        preds = preds_by_dst[dst]
        if not preds:
            continue
        y = scores[dst].ravel()
        X = np.column_stack([scores[p].ravel() for p in preds])
        X_des = np.column_stack([np.ones(len(y)), X])
        coef, _, _, _ = np.linalg.lstsq(X_des, y, rcond=None)
        y_hat = X_des @ coef
        ss_res = float(np.sum((y - y_hat) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        n_obs, k_pred = len(y), len(preds)
        adj_r2 = 1.0 - (1.0 - r2) * (n_obs - 1) / max(n_obs - k_pred - 1, 1)

        r2_rows.append({
            "Konstruk Endogen": dst,
            "R Square": round(r2, 4),
            "Adjusted R Square": round(adj_r2, 4),
            "Kategori (Hair)": "Substansial (>=0.75)" if r2 >= 0.75 else ("Moderat (>=0.50)" if r2 >= 0.50 else ("Lemah (>=0.25)" if r2 >= 0.25 else "Sangat Lemah"))
        })

        for i, p in enumerate(preds):
            betas[(p, dst)] = float(coef[i + 1])
            # Inner VIF
            if k_pred > 1:
                others = np.column_stack([np.ones(len(y))] + [X[:, j] for j in range(k_pred) if j != i])
                xp = X[:, i]
                c_p, _, _, _ = np.linalg.lstsq(others, xp, rcond=None)
                r2_p = 1.0 - np.sum((xp - others @ c_p) ** 2) / max(np.sum((xp - np.mean(xp)) ** 2), 1e-9)
                vif = 1.0 / max(1.0 - r2_p, 1e-6)
            else:
                vif = 1.0
            vif_rows.append({
                "Prediktor": p,
                "Endogen": dst,
                "Inner VIF": round(float(vif), 4),
                "Status (<3 Ideal)": "Ideal" if vif < 3 else ("Waspada (3-5)" if vif <= 5 else "Kolinearitas (>5)")
            })
            # f2
            X_red = np.column_stack([np.ones(len(y))] + [X[:, j] for j in range(k_pred) if j != i])
            c_red, _, _, _ = np.linalg.lstsq(X_red, y, rcond=None)
            r2_excl = 1.0 - np.sum((y - X_red @ c_red) ** 2) / max(ss_tot, 1e-9)
            f2 = (r2 - r2_excl) / max(1.0 - r2, 1e-6)
            f2_map[(p, dst)] = float(f2)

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
        "preds_by_dst": preds_by_dst,
    }

def find_mediation_chains(paths: list[tuple[str, str]], max_hops: int = 3) -> list[list[str]]:
    adj = {}
    for s, d in paths:
        adj.setdefault(s, []).append(d)
    chains = []
    for start in adj:
        stack = [[start]]
        while stack:
            cur = stack.pop()
            if 3 <= len(cur) <= max_hops + 1:
                chains.append(cur)
            if len(cur) <= max_hops:
                for nxt in adj.get(cur[-1], []):
                    if nxt not in cur:
                        stack.append(cur + [nxt])
    return chains

def draw_smartpls_diagram(constructs: dict[str, list[str]], paths: list[tuple[str, str]], betas: dict, r2_df: pd.DataFrame):
    names = list(constructs.keys())
    r2_lookup = dict(zip(r2_df["Konstruk Endogen"], r2_df["R Square"])) if not r2_df.empty else {}

    # Layout otomatis berdasarkan topologi (X -> M/Z -> Y)
    in_deg = {k: 0 for k in names}
    out_deg = {k: 0 for k in names}
    for s, d in paths:
        out_deg[s] += 1
        in_deg[d] += 1

    exogenous = [k for k in names if in_deg[k] == 0]
    endogenous_only = [k for k in names if out_deg[k] == 0 and in_deg[k] > 0]
    mediators = [k for k in names if k not in exogenous and k not in endogenous_only]

    layers = [grp for grp in [exogenous, mediators, endogenous_only] if grp]
    if not layers:
        layers = [names]

    fig, ax = plt.subplots(figsize=(13, max(7, 1.3 * max(len(v) for v in constructs.values()))))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    positions = {}
    n_layers = len(layers)
    for li, grp in enumerate(layers):
        x = 18 if n_layers == 1 else 18 + li * (64 / (n_layers - 1))
        ys = np.linspace(82, 18, len(grp)) if len(grp) > 1 else [50]
        for name, y in zip(grp, ys):
            positions[name] = (x, float(y))

    # Gambar indikator kuning & panah keluar
    for name, inds in constructs.items():
        cx, cy = positions[name]
        m = len(inds)
        spread = min(34.0, max(12.0, m * 3.1))
        y_vals = np.linspace(cy + spread / 2, cy - spread / 2, m) if m > 1 else [cy]
        side = -1 if cx > 65 else (1 if cx < 35 else -1)

        for ind, iy in zip(inds, y_vals):
            ix = cx + side * 14.5
            ax.annotate(
                "",
                xy=(ix + (3.2 if side < 0 else -3.2), iy),
                xytext=(cx + side * 4.2, cy),
                arrowprops=dict(arrowstyle="-|>", color="#222222", lw=1.0, shrinkA=0, shrinkB=0),
                zorder=1,
            )
            box = mpatches.FancyBboxPatch(
                (ix - 4.2 if side < 0 else ix - 3.2, iy - 1.4),
                7.4,
                2.8,
                boxstyle="round,pad=0.15,rounding_size=0.3",
                facecolor="#FFF200",
                edgecolor="#D4C200",
                linewidth=0.8,
                zorder=3,
            )
            ax.add_patch(box)
            ax.text(
                ix - 0.5 if side < 0 else ix + 0.5,
                iy,
                f"{ind} ORD",
                ha="center",
                va="center",
                fontsize=6.5,
                fontweight="bold",
                color="#111111",
                zorder=4,
            )

    # Gambar panah struktural antar konstruk
    for src, dst in paths:
        sx, sy = positions[src]
        dx, dy = positions[dst]
        vec = np.array([dx - sx, dy - sy], dtype=float)
        dist = np.linalg.norm(vec)
        if dist == 0:
            continue
        unit = vec / dist
        start = (sx + unit[0] * 4.8, sy + unit[1] * 4.8)
        end = (dx - unit[0] * 4.8, dy - unit[1] * 4.8)
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops=dict(arrowstyle="-|>", color="#111111", lw=1.9, mutation_scale=14),
            zorder=2,
        )
        beta = betas.get((src, dst))
        if beta is not None:
            mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
            ax.text(
                mx,
                my + 2.4,
                f"β={beta:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold",
                color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
                zorder=5,
            )

    # Gambar lingkaran biru konstruk
    for name in names:
        cx, cy = positions[name]
        circle = mpatches.Circle((cx, cy), radius=4.6, facecolor="#1D9BF0", edgecolor="#0B6FB5", linewidth=1.5, zorder=4)
        ax.add_patch(circle)
        ax.text(cx, cy, "ORD", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#0F172A", zorder=5)
        r2_txt = f" (R²={r2_lookup[name]:.2f})" if name in r2_lookup else ""
        ax.text(cx, cy - 6.8, f"{name}{r2_txt}", ha="center", va="top", fontsize=8.5, fontweight="bold", color="#111111", zorder=5)

    plt.tight_layout()
    return fig

# ---------------- Sidebar Controls ----------------
with st.sidebar:
    st.header("⚙️ Pengaturan Analisis")

    st.subheader("0. Pilih Mode Analisis (Wajib)")
    mode_analisis = st.radio(
        "Pilih pendekatan sebelum menjalankan PLS-SEM:",
        ["Mediasi", "Moderasi", "Mediasi & Moderasi"],
        index=0,
        help="Pilih Mediasi untuk memastikan tabel & uji efek tidak langsung ditampilkan."
    )

    st.subheader("1. Unggah tabulasi data")
    uploaded = st.file_uploader("Pilih file Excel atau CSV", type=["xlsx", "xls", "csv"])

    st.subheader("2. Pengaturan Bootstrapping")
    n_boot = st.slider("Jumlah subsampel", min_value=200, max_value=5000, value=1000, step=100)
    tail_mode = st.radio("Jenis uji hipotesis", ["Two-tailed (2 arah)", "One-tailed (1 arah)"], index=0)
    seed = st.number_input("Random seed", min_value=1, max_value=999999, value=42)

if uploaded is None:
    st.info("Unggah file `.xlsx`, `.xls`, atau `.csv` di panel kiri untuk memulai.")
    st.stop()

df = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
if len(num_cols) < 2:
    st.error("Data harus memiliki minimal 2 kolom numerik indikator.")
    st.stop()

df_num = df[num_cols].dropna().copy()
st.success(f"Data terbaca: **{len(df_num)} baris** × **{len(num_cols)} indikator numerik** • Mode aktif: **{mode_analisis}**")

col_a, col_b, col_c = st.columns(3)
with col_a:
    default_constructs = "\n".join([
        f"X1: {', '.join(num_cols[:min(2, len(num_cols))])}",
        f"M: {', '.join(num_cols[min(2, len(num_cols)):min(4, len(num_cols))])}" if len(num_cols) > 2 else "M: ",
        f"Y: {', '.join(num_cols[min(4, len(num_cols)):])}" if len(num_cols) > 4 else f"Y: {num_cols[-1]}",
    ])
    construct_text = st.text_area("Definisi Konstruk (NAMA: ind1, ind2)", value=default_constructs, height=140)
with col_b:
    default_paths = "X1 -> M\nM -> Y\nX1 -> Y" if mode_analisis != "Moderasi" else "X1 -> Y"
    path_text = st.text_area("Jalur Struktural (A -> B)", value=default_paths, height=140)
with col_c:
    mod_disabled = (mode_analisis == "Mediasi")
    mod_text = st.text_area(
        "Moderasi (Z * X -> Y)",
        value="" if mod_disabled else "M * X1 -> Y",
        height=140,
        disabled=mod_disabled,
        help="Aktif jika memilih Moderasi atau Mediasi & Moderasi."
    )

run_btn = st.button("🚀 Jalankan TopPls", type="primary")
if not run_btn:
    st.stop()

constructs = parse_constructs(construct_text, num_cols)
paths = parse_paths(path_text, list(constructs.keys()))
moderations = [] if mode_analisis == "Mediasi" else parse_moderations(mod_text, list(constructs.keys()))

if len(constructs) < 2 or not paths:
    st.error("Pastikan minimal 2 konstruk valid dan minimal 1 jalur struktural `A -> B` terisi.")
    st.stop()

res = pls_outer_inner(df_num, constructs, paths)
chains = find_mediation_chains(paths, max_hops=3)

# Bootstrapping
rng = np.random.default_rng(int(seed))
n_obs = len(df_num)
boot_betas = {p: [] for p in paths}
boot_med = {tuple(ch): [] for ch in chains}
boot_mod = {m: [] for m in moderations}

for _ in range(int(n_boot)):
    idx = rng.integers(0, n_obs, size=n_obs)
    b_res = pls_outer_inner(df_num.iloc[idx], constructs, paths, max_iter=100, tol=1e-5)
    for p in paths:
        if p in b_res["betas"]:
            boot_betas[p].append(b_res["betas"][p])
    for ch in chains:
        val = 1.0
        ok = True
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
        inter = s_m * s_x
        X_m = np.column_stack([np.ones(n_obs), s_x, s_m, inter])
        coef_m, _, _, _ = np.linalg.lstsq(X_m, s_y, rcond=None)
        boot_mod[(m_var, x_var, y_var)].append(float(coef_m[3]))

def summarize_boot(orig_val, samples):
    arr = np.array(samples, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0, 1.0, 0.0, 0.0, "Tidak tersedia"
    se = float(np.std(arr, ddof=1))
    t_val = float(orig_val / se) if se > 1e-12 else 0.0
    if tail_mode.startswith("Two-tailed"):
        p_val = float(2 * (1 - stats.t.cdf(abs(t_val), df=max(n_obs - 1, 1))))
        sig = p_val < 0.05
    else:
        p_val = float(1 - stats.t.cdf(t_val, df=max(n_obs - 1, 1)))
        sig = p_val < 0.05
    ci_low, ci_high = np.percentile(arr, [2.5, 97.5])
    return se, t_val, p_val, float(ci_low), float(ci_high), ("Signifikan" if sig else "Tidak Signifikan")

# Tabel Direct
direct_rows = []
for src, dst in paths:
    beta = res["betas"].get((src, dst), 0.0)
    se, t_val, p_val, ci_l, ci_h, status = summarize_boot(beta, boot_betas[(src, dst)])
    direct_rows.append({
        "Jalur": f"{src} -> {dst}",
        "Beta": round(beta, 4),
        "Std. Error": round(se, 4),
        "T-Stat": round(t_val, 4),
        "P-Value": round(p_val, 4),
        "CI 2.5%": round(ci_l, 4),
        "CI 97.5%": round(ci_h, 4),
        "f²": round(res["f2_map"].get((src, dst), 0.0), 4),
        "Keputusan": status
    })
direct_df = pd.DataFrame(direct_rows)

# Tabel Mediasi
med_rows = []
for ch in chains:
    ind_eff = 1.0
    for hop in range(len(ch) - 1):
        ind_eff *= res["betas"].get((ch[hop], ch[hop + 1]), 0.0)
    se, t_val, p_val, ci_l, ci_h, status = summarize_boot(ind_eff, boot_med[tuple(ch)])
    direct_key = (ch[0], ch[-1])
    direct_sig = False
    if direct_key in res["betas"]:
        d_beta = res["betas"][direct_key]
        _, _, d_p, _, _, _ = summarize_boot(d_beta, boot_betas.get(direct_key, []))
        direct_sig = d_p < 0.05
    med_sig = p_val < 0.05
    if med_sig and direct_sig:
        tipologi = "Partial Mediation (Komplementer/Kompetitif)"
    elif med_sig and not direct_sig:
        tipologi = "Full Mediation"
    else:
        tipologi = "No Mediation"
    med_rows.append({
        "Jalur Mediasi": " -> ".join(ch),
        "Indirect Effect": round(ind_eff, 4),
        "Std. Error": round(se, 4),
        "T-Stat": round(t_val, 4),
        "P-Value": round(p_val, 4),
        "CI 2.5%": round(ci_l, 4),
        "CI 97.5%": round(ci_h, 4),
        "Keputusan": status,
        "Tipologi (Hair et al.)": tipologi
    })
med_df = pd.DataFrame(med_rows)

# Tabel Moderasi
mod_rows = []
for m_var, x_var, y_var in moderations:
    s_m = res["scores"][m_var].ravel()
    s_x = res["scores"][x_var].ravel()
    s_y = res["scores"][y_var].ravel()
    inter = s_m * s_x
    X_base = np.column_stack([np.ones(n_obs), s_x, s_m])
    X_full = np.column_stack([np.ones(n_obs), s_x, s_m, inter])
    c_base, _, _, _ = np.linalg.lstsq(X_base, s_y, rcond=None)
    c_full, _, _, _ = np.linalg.lstsq(X_full, s_y, rcond=None)
    r2_base = 1.0 - np.sum((s_y - X_base @ c_base) ** 2) / max(np.sum((s_y - np.mean(s_y)) ** 2), 1e-9)
    r2_full = 1.0 - np.sum((s_y - X_full @ c_full) ** 2) / max(np.sum((s_y - np.mean(s_y)) ** 2), 1e-9)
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
        "Keputusan": status
    })
mod_df = pd.DataFrame(mod_rows)

# ---------------- Tabs ----------------
tabs = ["Kerangka Diagram", "Outer Model", "HTMT & FL", "Inner Model & Bootstrapping"]
if mode_analisis in ("Mediasi", "Mediasi & Moderasi"):
    tabs.append("Uji Mediasi")
if mode_analisis in ("Moderasi", "Mediasi & Moderasi"):
    tabs.append("Uji Moderasi")

rendered_tabs = st.tabs(tabs)
tab_idx = 0

with rendered_tabs[tab_idx]:
    fig = draw_smartpls_diagram(constructs, paths, res["betas"], res["r2_df"])
    st.pyplot(fig, use_container_width=True)
    png_buf = io.BytesIO()
    fig.savefig(png_buf, format="png", dpi=220, bbox_inches="tight")
    svg_buf = io.BytesIO()
    fig.savefig(svg_buf, format="svg", bbox_inches="tight")
    plt.close(fig)
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Unduh Kerangka (PNG)", png_buf.getvalue(), "toppls_kerangka.png", "image/png")
    c2.download_button("⬇️ Unduh Kerangka (SVG)", svg_buf.getvalue(), "toppls_kerangka.svg", "image/svg+xml")
tab_idx += 1

with rendered_tabs[tab_idx]:
    st.subheader("Outer Loadings")
    st.dataframe(res["outer_df"], use_container_width=True)
    st.subheader("Reliabilitas & AVE")
    st.dataframe(res["rel_df"], use_container_width=True)
tab_idx += 1

with rendered_tabs[tab_idx]:
    st.subheader("HTMT")
    st.dataframe(res["htmt_df"], use_container_width=True)
    st.subheader("Fornell-Larcker (diagonal = √AVE)")
    st.dataframe(res["fl_df"], use_container_width=True)
tab_idx += 1

with rendered_tabs[tab_idx]:
    st.subheader("R Square")
    st.dataframe(res["r2_df"], use_container_width=True)
    st.subheader("Inner VIF")
    st.dataframe(res["vif_df"], use_container_width=True)
    st.subheader("Bootstrapping Direct Effects & f²")
    st.dataframe(direct_df, use_container_width=True)
tab_idx += 1

if mode_analisis in ("Mediasi", "Mediasi & Moderasi"):
    with rendered_tabs[tab_idx]:
        if med_df.empty:
            st.warning("Tidak ada rantai mediasi (minimal 3 konstruk berurutan seperti `X1 -> M -> Y`) ditemukan pada Jalur Struktural.")
        else:
            st.dataframe(med_df, use_container_width=True)
    tab_idx += 1

if mode_analisis in ("Moderasi", "Mediasi & Moderasi"):
    with rendered_tabs[tab_idx]:
        if mod_df.empty:
            st.warning("Kolom Moderasi masih kosong atau formatnya belum sesuai (`Z * X -> Y`).")
        else:
            st.dataframe(mod_df, use_container_width=True)

# Export Excel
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
