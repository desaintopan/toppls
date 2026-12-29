import io
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import norm

st.set_page_config(
    page_title="SmartPLS Analyzer v0.3 (Hair et al.)",
    page_icon="🌿",
    layout="wide",
)

# Tema bersih & modern bernuansa Hijau Matcha
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.8rem; max-width: 1400px; }
    h1, h2, h3 { color: #2d472c; }
    [data-testid="stMetric"] {
        background: #f2f7ee;
        border: 1px solid #d5e5cc;
        padding: 14px 16px;
        border-radius: 12px;
    }
    [data-testid="stMetricLabel"] { color: #4a6b48; font-weight: 600; }
    [data-testid="stMetricValue"] { color: #223821; }
    .stButton > button[kind="primary"] {
        background-color: #4f772d;
        border-color: #4f772d;
        color: #ffffff;
        font-weight: 600;
        border-radius: 10px;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #3f6123;
        border-color: #3f6123;
    }
    .small-note { color: #5c6f5a; font-size: 0.88rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🌿 SmartPLS Analyzer v0.3")
st.caption(
    "PLS-SEM Web App • Acuan Hair et al. (2024/2027) & SmartPLS 4 • Lengkap dengan Mediasi & Moderasi"
)
st.info(
    "Mendukung model reflektif (Mode A): Outer Loading, Cronbach's Alpha, "
    "CR (ρa & ρc), AVE, HTMT, Fornell-Larcker, Inner VIF, R² & Adjusted R², "
    "f², Bootstrapping, **Uji Mediasi (Specific Indirect Effects & Tipologi Hair et al.)**, "
    "serta **Uji Moderasi (Two-Stage Approach)**."
)


# ---------------------------------------------------------------------------
# Utilitas Data & Parsing Model
# ---------------------------------------------------------------------------
def read_file(upload):
    name = upload.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(upload)
    return pd.read_excel(upload)


def standardize(df):
    x = df.astype(float).copy()
    sd = x.std(ddof=0).replace(0, np.nan)
    return (x - x.mean()) / sd


def _std_vec(v):
    sd = np.std(v)
    return (v - np.mean(v)) / (sd if sd > 0 else 1.0)


def parse_constructs(text, columns):
    constructs = {}
    errors = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            errors.append(f"Format konstruk tidak valid: {line}")
            continue
        name, items = line.split(":", 1)
        name = name.strip()
        indicators = [x.strip() for x in items.replace(";", ",").split(",") if x.strip()]
        if not name or len(indicators) < 2:
            errors.append(f"{name or line}: minimal dua indikator diperlukan.")
        missing = [x for x in indicators if x not in columns]
        if missing:
            errors.append(f"{name}: kolom tidak ditemukan: {', '.join(missing)}")
        if name in constructs:
            errors.append(f"Nama konstruk duplikat: {name}")
        constructs[name] = indicators
    return constructs, errors


def parse_paths(text, names):
    paths, errors = [], []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "->" not in line:
            errors.append(f"Format jalur tidak valid: {line}")
            continue
        a, b = [x.strip() for x in line.split("->", 1)]
        if a not in names or b not in names or a == b:
            errors.append(f"Jalur {line}: pastikan kedua konstruk ada dan tidak sama.")
        elif (a, b) not in paths:
            paths.append((a, b))
    return paths, errors


def parse_moderations(text, names):
    """Parse baris moderasi dengan format: M * X -> Y"""
    mods, errors = [], []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "->" not in line or "*" not in line:
            errors.append(f"Format moderasi tidak valid (gunakan 'M * X -> Y'): {line}")
            continue
        lhs, target = [x.strip() for x in line.split("->", 1)]
        parts = [x.strip() for x in lhs.split("*", 1)]
        if len(parts) != 2:
            errors.append(f"Format interaksi tidak valid: {line}")
            continue
        mod, iv = parts
        if mod not in names or iv not in names or target not in names:
            errors.append(f"Moderasi {line}: pastikan konstruk '{mod}', '{iv}', dan '{target}' sudah didefinisikan.")
        elif mod == iv or mod == target or iv == target:
            errors.append(f"Moderasi {line}: moderator, independen, dan dependen harus berbeda.")
        elif (mod, iv, target) not in mods:
            mods.append((mod, iv, target))
    return mods, errors


# ---------------------------------------------------------------------------
# Algoritma PLS-SEM (Mode A) + Mediasi + Moderasi (Two-Stage)
# ---------------------------------------------------------------------------
def _ols_fit(X_mat, y_vec):
    A = np.column_stack([np.ones(len(y_vec)), X_mat])
    beta = np.linalg.lstsq(A, y_vec, rcond=None)[0]
    fitted = A @ beta
    ss_res = np.sum((y_vec - fitted) ** 2)
    ss_tot = np.sum((y_vec - y_vec.mean()) ** 2)
    r2_val = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return beta[1:], r2_val


def find_indirect_paths(paths, max_len=4):
    """Temukan seluruh jalur tidak langsung (mediasi) dari grafik berarah."""
    adj = {}
    for a, b in paths:
        adj.setdefault(a, []).append(b)
    indirect = []

    def dfs(node, trail):
        if len(trail) > max_len + 1:
            return
        if len(trail) >= 3:
            indirect.append(tuple(trail))
        for nxt in adj.get(node, []):
            if nxt not in trail:
                dfs(nxt, trail + [nxt])

    for start in list(adj.keys()):
        dfs(start, [start])
    return indirect


def compute_indirect_effects(path_values, indirect_paths):
    effects = {}
    for chain in indirect_paths:
        prod = 1.0
        for i in range(len(chain) - 1):
            prod *= path_values.get((chain[i], chain[i + 1]), 0.0)
        effects[chain] = float(prod)
    return effects


def estimate_pls(data, constructs, paths, max_iter=300, tol=1e-7):
    names = list(constructs)
    indicators = [i for v in constructs.values() for i in v]
    X = standardize(data[indicators]).to_numpy()
    blocks, start = {}, 0
    for name, cols in constructs.items():
        blocks[name] = list(range(start, start + len(cols)))
        start += len(cols)

    # Inisialisasi skor konstruk
    scores = {}
    for name, idx in blocks.items():
        block = X[:, idx]
        scores[name] = _std_vec(block.mean(axis=1))

    incoming = {n: [a for a, b in paths if b == n] for n in names}
    outgoing = {n: [b for a, b in paths if a == n] for n in names}

    # Iterasi Mode A dengan inner proxy
    for _ in range(max_iter):
        old = np.column_stack([scores[n] for n in names])
        for n in names:
            neighbors = incoming[n] + outgoing[n]
            if not neighbors:
                continue
            proxy = np.zeros(X.shape[0])
            for other in neighbors:
                proxy += scores[other]
            if np.std(proxy) == 0:
                continue
            proxy = _std_vec(proxy)
            idx = blocks[n]
            w = np.array([np.corrcoef(X[:, j], proxy)[0, 1] for j in idx])
            w = np.nan_to_num(w)
            if np.linalg.norm(w) == 0:
                w = np.ones(len(idx))
            w = w / np.linalg.norm(w)
            scores[n] = _std_vec(X[:, idx] @ w)
        new = np.column_stack([scores[n] for n in names])
        if np.max(np.abs(new - old)) < tol:
            break

    # Orientasi tanda skor konstruk searah rata-rata indikator
    weights = {}
    for n, idx in blocks.items():
        avg = X[:, idx].mean(axis=1)
        sign = -1.0 if np.corrcoef(scores[n], avg)[0, 1] < 0 else 1.0
        scores[n] *= sign
        raw_w = np.array([np.corrcoef(X[:, j], scores[n])[0, 1] for j in idx])
        raw_w = np.nan_to_num(raw_w)
        norm_w = np.linalg.norm(raw_w)
        weights[n] = raw_w / norm_w if norm_w > 0 else np.ones(len(idx)) / np.sqrt(len(idx))

    score_df = pd.DataFrame(scores)

    # Outer loadings
    loadings = {}
    for n, idx in blocks.items():
        for j in idx:
            loadings[(n, indicators[j])] = float(np.corrcoef(scores[n], X[:, j])[0, 1])

    # Path coefficients, R², dan Adjusted R²
    path_values, r2, r2_adj = {}, {}, {}
    n_obs = len(score_df)
    for target in names:
        preds = incoming[target]
        if not preds:
            continue
        A = score_df[preds].to_numpy()
        y = score_df[target].to_numpy()
        coef, r2_val = _ols_fit(A, y)
        for p, c in zip(preds, coef):
            path_values[(p, target)] = float(c)
        r2[target] = r2_val
        k = len(preds)
        r2_adj[target] = (
            float(1.0 - (1.0 - r2_val) * (n_obs - 1) / (n_obs - k - 1))
            if n_obs > k + 1
            else np.nan
        )

    return score_df, loadings, weights, path_values, r2, r2_adj


def estimate_moderations_two_stage(score_df, paths, moderations):
    """
    Two-Stage Approach (Hair et al. 2024/2027 & SmartPLS 4):
    Stage 1: menggunakan skor konstruk terstandardisasi.
    Stage 2: menambahkan interaction term (M * X) ke model regresi target (Y).
    """
    results = {}
    incoming = {}
    for a, b in paths:
        incoming.setdefault(b, []).append(a)

    for mod, iv, target in moderations:
        preds = list(dict.fromkeys(incoming.get(target, []) + [mod, iv]))
        inter_vec = _std_vec(score_df[mod].to_numpy() * score_df[iv].to_numpy())
        X_main = score_df[preds].to_numpy()
        y_vec = score_df[target].to_numpy()

        _, r2_main = _ols_fit(X_main, y_vec)
        X_full = np.column_stack([X_main, inter_vec])
        beta_full, r2_full = _ols_fit(X_full, y_vec)

        inter_coef = float(beta_full[-1])
        denom = 1.0 - r2_full
        f2_mod = float((r2_full - r2_main) / denom) if denom > 0 else np.nan
        results[(mod, iv, target)] = {
            "coef": inter_coef,
            "r2_main": r2_main,
            "r2_full": r2_full,
            "f2": f2_mod,
        }
    return results


# ---------------------------------------------------------------------------
# Metrik Outer Model (Hair et al. 2024/2027)
# ---------------------------------------------------------------------------
def compute_reliability(data, constructs, loadings, weights):
    rows = []
    for c, inds in constructs.items():
        lam = np.array([loadings[(c, i)] for i in inds], dtype=float)
        ave = float(np.mean(lam ** 2))
        sum_lam_sq = float(np.sum(lam) ** 2)
        err_var = float(np.sum(1.0 - lam ** 2))
        cr_c = sum_lam_sq / (sum_lam_sq + err_var) if (sum_lam_sq + err_var) > 0 else np.nan

        # Dijkstra-Henseler rho_A
        S = np.corrcoef(data[inds].astype(float).to_numpy(), rowvar=False)
        w = weights[c]
        ww = np.outer(w, w)
        off_mask = ~np.eye(len(inds), dtype=bool)
        denom = float(np.sum(ww[off_mask]))
        num = float(np.sum(S[off_mask]))
        if denom > 0 and num > 0:
            rho_a = float(np.clip((w @ w) ** 2 * (num / denom), 0.0, 1.0))
        else:
            rho_a = np.nan

        # Cronbach's Alpha
        vals = data[inds].astype(float)
        k = len(inds)
        item_var = vals.var(axis=0, ddof=1).sum()
        total_var = vals.sum(axis=1).var(ddof=1)
        alpha = float((k / (k - 1)) * (1.0 - item_var / total_var)) if k > 1 and total_var else np.nan

        if ave >= 0.50 and alpha >= 0.70 and cr_c >= 0.70:
            status = "Perhatian (ρc > 0.95 redundan)" if cr_c > 0.95 else "Valid & Reliabel"
        else:
            status = "Perlu Evaluasi"

        rows.append([c, len(inds), alpha, rho_a, cr_c, ave, status])

    return pd.DataFrame(
        rows,
        columns=[
            "Konstruk",
            "Indikator",
            "Cronbach Alpha",
            "CR (ρa)",
            "CR (ρc)",
            "AVE",
            "Status (Hair et al.)",
        ],
    )


def compute_htmt(data, constructs):
    names = list(constructs)
    corr_full = data.astype(float).corr().abs()
    htmt_mat = pd.DataFrame(index=names, columns=names, dtype=float)
    for i, c1 in enumerate(names):
        for j, c2 in enumerate(names):
            if i == j:
                htmt_mat.loc[c1, c2] = np.nan
                continue
            inds1, inds2 = constructs[c1], constructs[c2]
            hetero = corr_full.loc[inds1, inds2].to_numpy().mean()
            mono1 = corr_full.loc[inds1, inds1].to_numpy()
            mono2 = corr_full.loc[inds2, inds2].to_numpy()
            m1_vals = mono1[~np.eye(len(inds1), dtype=bool)]
            m2_vals = mono2[~np.eye(len(inds2), dtype=bool)]
            mean_m1 = m1_vals.mean() if len(m1_vals) else 1.0
            mean_m2 = m2_vals.mean() if len(m2_vals) else 1.0
            denom = np.sqrt(mean_m1 * mean_m2)
            htmt_mat.loc[c1, c2] = float(hetero / denom) if denom > 0 else np.nan
    return htmt_mat


def compute_fornell_larcker(score_df, rel_df):
    names = list(score_df.columns)
    corr = score_df.corr().copy()
    ave_map = dict(zip(rel_df["Konstruk"], rel_df["AVE"]))
    for c in names:
        corr.loc[c, c] = np.sqrt(ave_map[c]) if ave_map[c] >= 0 else np.nan
    return corr


# ---------------------------------------------------------------------------
# Metrik Inner Model: VIF & f² (Effect Size)
# ---------------------------------------------------------------------------
def compute_inner_vif(score_df, paths):
    names = list(score_df.columns)
    incoming = {n: [a for a, b in paths if b == n] for n in names}
    rows = []
    for target, preds in incoming.items():
        if len(preds) == 1:
            rows.append([preds[0], target, 1.0, "Ideal (≤ 3.00)"])
        elif len(preds) > 1:
            for p in preds:
                others = [o for o in preds if o != p]
                _, r2_aux = _ols_fit(score_df[others].to_numpy(), score_df[p].to_numpy())
                vif = float(1.0 / (1.0 - r2_aux)) if r2_aux < 1.0 else np.inf
                if vif <= 3.0:
                    status = "Ideal (≤ 3.00)"
                elif vif <= 5.0:
                    status = "Evaluasi (3.01–5.00)"
                else:
                    status = "Kritis (> 5.00)"
                rows.append([p, target, vif, status])
    return pd.DataFrame(rows, columns=["Prediktor", "Endogen", "Inner VIF", "Status (Hair et al.)"])


def compute_f2(score_df, paths, r2):
    names = list(score_df.columns)
    incoming = {n: [a for a, b in paths if b == n] for n in names}
    f2_map = {}
    for target, preds in incoming.items():
        r2_inc = r2.get(target, 0.0)
        denom = 1.0 - r2_inc
        for p in preds:
            others = [o for o in preds if o != p]
            r2_exc = 0.0 if not others else _ols_fit(score_df[others].to_numpy(), score_df[target].to_numpy())[1]
            f2_map[(p, target)] = float((r2_inc - r2_exc) / denom) if denom > 0 else np.nan
    return f2_map


def classify_mediation(ind_coef, ind_sig, dir_coef, dir_sig):
    """Klasifikasi tipologi mediasi menurut Hair et al. (Zhao, Lynch, & Chen, 2010)."""
    if ind_sig:
        if dir_sig:
            if (ind_coef * dir_coef) > 0:
                return "Complementary Partial Mediation"
            return "Competitive Partial Mediation"
        return "Indirect-Only (Full Mediation)"
    else:
        if dir_sig:
            return "Direct-Only (No Mediation)"
        return "No-Effect (No Mediation)"


# ---------------------------------------------------------------------------
# Pewarnaan Bersyarat (Hijau Matcha / Kuning / Merah)
# ---------------------------------------------------------------------------
def color_loading(val):
    if pd.isna(val):
        return ""
    if val >= 0.708:
        return "background-color: #dcfce7; color: #166534; font-weight: 600;"
    if val >= 0.40:
        return "background-color: #fef9c3; color: #854d0e;"
    return "background-color: #fee2e2; color: #991b1b; font-weight: 600;"


def color_htmt(val):
    if pd.isna(val):
        return "background-color: #f3f4f6; color: #9ca3af;"
    if val <= 0.85:
        return "background-color: #dcfce7; color: #166534;"
    if val <= 0.90:
        return "background-color: #fef9c3; color: #854d0e;"
    return "background-color: #fee2e2; color: #991b1b; font-weight: 600;"


def color_vif(val):
    if pd.isna(val):
        return ""
    if val <= 3.0:
        return "background-color: #dcfce7; color: #166534;"
    if val <= 5.0:
        return "background-color: #fef9c3; color: #854d0e;"
    return "background-color: #fee2e2; color: #991b1b; font-weight: 600;"


def color_pvalue(val):
    if pd.isna(val):
        return ""
    if val <= 0.05:
        return "background-color: #dcfce7; color: #166534; font-weight: 600;"
    return "background-color: #fee2e2; color: #991b1b;"


# ---------------------------------------------------------------------------
# Sidebar Pengaturan
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Pengaturan Analisis")
    st.write("1. Unggah tabulasi data")
    uploaded = st.file_uploader("Pilih file Excel atau CSV", type=["xlsx", "xls", "csv"])
    st.divider()
    st.write("2. Pengaturan Bootstrapping")
    boot_n = st.select_slider(
        "Jumlah subsampel", options=[500, 1000, 2000, 5000], value=1000
    )
    tail_type = st.radio("Jenis uji hipotesis", ["Two-tailed (2 arah)", "One-tailed (1 arah)"])
    seed = st.number_input("Random seed", min_value=1, max_value=999999, value=2026)
    st.caption("Hair et al. menyarankan 5.000 subsampel untuk publikasi jurnal/disertasi.")


if uploaded is None:
    st.markdown("### Mulai dengan mengunggah tabulasi penelitian")
    st.markdown(
        "Format ideal: satu baris per responden dan satu kolom per indikator (misalnya `X1.1`, `M1`, `Y1`, `Z1`)."
    )
    sample = pd.DataFrame(
        {
            "Responden": [1, 2, 3, 4],
            "X1.1": [5, 4, 4, 3],
            "X1.2": [4, 4, 5, 3],
            "M1": [4, 5, 4, 3],
            "M2": [5, 4, 4, 3],
            "Y1": [4, 5, 3, 4],
            "Y2": [5, 4, 4, 3],
        }
    )
    st.dataframe(sample, use_container_width=True, hide_index=True)
    st.stop()

try:
    raw = read_file(uploaded)
except Exception as e:
    st.error(f"File tidak dapat dibaca: {e}")
    st.stop()

st.subheader("1. Pemeriksaan Data")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Jumlah baris", f"{len(raw):,}")
c2.metric("Jumlah kolom", f"{len(raw.columns):,}")
c3.metric("Data kosong", f"{int(raw.isna().sum().sum()):,}")
c4.metric("Kolom numerik", f"{len(raw.select_dtypes(include=np.number).columns):,}")
st.dataframe(raw.head(10), use_container_width=True)

numeric_cols = list(raw.select_dtypes(include=np.number).columns)
non_numeric = [c for c in raw.columns if c not in numeric_cols]
if non_numeric:
    st.warning("Kolom non-numerik tidak digunakan sebagai indikator: " + ", ".join(map(str, non_numeric)))

st.subheader("2. Spesifikasi Model (Konstruk, Jalur & Moderasi)")
col_left, col_mid, col_right = st.columns(3)
with col_left:
    construct_text = st.text_area(
        "Definisi konstruk (NAMA: ind1, ind2, ...)",
        value="X1: X1.1, X1.2, X1.3\nY: Y1, Y2, Y3",
        height=140,
    )
with col_mid:
    path_text = st.text_area(
        "Hubungan struktural (A -> B)\n(Mediasi terdeteksi otomatis jika ada rantai A -> M -> B)",
        value="X1 -> Y",
        height=140,
    )
with col_right:
    mod_text = st.text_area(
        "Hubungan moderasi opsional (M * X -> Y)",
        value="",
        placeholder="Contoh:\nZ * X1 -> Y",
        height=140,
    )

constructs, c_errors = parse_constructs(construct_text, raw.columns)
paths, p_errors = parse_paths(path_text, constructs.keys())
moderations, m_errors = parse_moderations(mod_text, constructs.keys())
if c_errors or p_errors or m_errors:
    for e in c_errors + p_errors + m_errors:
        st.error(e)
    st.stop()

all_indicators = [i for v in constructs.values() for i in v]
if len(all_indicators) != len(set(all_indicators)):
    st.error("Satu indikator digunakan pada lebih dari satu konstruk. Periksa definisi konstruk.")
    st.stop()

model_data = raw[all_indicators].apply(pd.to_numeric, errors="coerce")
missing_count = int(model_data.isna().sum().sum())
if missing_count:
    st.warning(f"Ditemukan {missing_count} sel kosong/non-numerik. Baris dihapus secara listwise.")
    model_data = model_data.dropna()
if len(model_data) < 10:
    st.error("Data valid kurang dari 10 baris.")
    st.stop()
if any(model_data[c].nunique() < 2 for c in all_indicators):
    st.error("Ada indikator bernilai konstan sehingga tidak dapat dianalisis.")
    st.stop()

indirect_chains = find_indirect_paths(paths)
st.write(
    f"**Ringkasan Model:** {len(constructs)} konstruk • {len(all_indicators)} indikator • "
    f"{len(paths)} jalur langsung • {len(indirect_chains)} jalur mediasi • "
    f"{len(moderations)} interaksi moderasi • **n = {len(model_data)}** responden"
)

if st.button("🚀 Jalankan PLS-SEM + Mediasi & Moderasi", type="primary", use_container_width=True):
    with st.spinner(f"Mengestimasi model dan bootstrapping ({boot_n} subsampel)..."):
        try:
            scores, loadings, weights, path_values, r2, r2_adj = estimate_pls(
                model_data, constructs, paths
            )
            rel_df = compute_reliability(model_data, constructs, loadings, weights)
            htmt_df = compute_htmt(model_data, constructs)
            fl_df = compute_fornell_larcker(scores, rel_df)
            vif_df = compute_inner_vif(scores, paths)
            f2_map = compute_f2(scores, paths, r2)

            indirect_effects = compute_indirect_effects(path_values, indirect_chains)
            mod_results = estimate_moderations_two_stage(scores, paths, moderations) if moderations else {}

            loading_rows = []
            for c, inds in constructs.items():
                for i in inds:
                    val = loadings[(c, i)]
                    if val >= 0.708:
                        st_lbl = "Valid (≥ 0.708)"
                    elif val >= 0.40:
                        st_lbl = "Evaluasi (0.40–0.707)"
                    else:
                        st_lbl = "Lemah (< 0.40)"
                    loading_rows.append([c, i, val, st_lbl])
            loading_df = pd.DataFrame(
                loading_rows, columns=["Konstruk", "Indikator", "Outer Loading", "Status"]
            )

            # Bootstrapping (Direct, Indirect/Mediasi, dan Moderasi Two-Stage)
            rng = np.random.default_rng(int(seed))
            boot_direct = {p: [] for p in path_values}
            boot_indirect = {ch: [] for ch in indirect_chains}
            boot_mod = {m: [] for m in moderations}
            n_obs = len(model_data)

            for _ in range(int(boot_n)):
                ix = rng.integers(0, n_obs, n_obs)
                s_data = model_data.iloc[ix].reset_index(drop=True)
                try:
                    b_scores, _, _, bp, _, _ = estimate_pls(s_data, constructs, paths, max_iter=150)
                    for p in boot_direct:
                        boot_direct[p].append(bp.get(p, np.nan))
                    for ch in indirect_chains:
                        prod = 1.0
                        for i in range(len(ch) - 1):
                            prod *= bp.get((ch[i], ch[i + 1]), np.nan)
                        boot_indirect[ch].append(prod)
                    if moderations:
                        b_mod = estimate_moderations_two_stage(b_scores, paths, moderations)
                        for m in moderations:
                            boot_mod[m].append(b_mod[m]["coef"])
                except Exception:
                    for p in boot_direct:
                        boot_direct[p].append(np.nan)
                    for ch in indirect_chains:
                        boot_indirect[ch].append(np.nan)
                    for m in moderations:
                        boot_mod[m].append(np.nan)

            is_one_tailed = tail_type.startswith("One")

            def _stats(est, raw_vals):
                vals = np.array(raw_vals, dtype=float)
                vals = vals[np.isfinite(vals)]
                se = float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan
                tval = abs(est / se) if se and np.isfinite(se) else np.nan
                if np.isfinite(tval):
                    pval = float(1.0 - norm.cdf(tval)) if is_one_tailed else float(2.0 * (1.0 - norm.cdf(tval)))
                else:
                    pval = np.nan
                lo, hi = np.quantile(vals, [0.025, 0.975]) if len(vals) else (np.nan, np.nan)
                sig = bool(np.isfinite(pval) and pval <= 0.05)
                return se, tval, pval, lo, hi, sig

            # 1) Direct Effects
            direct_stats_map = {}
            path_rows = []
            for p, est in path_values.items():
                se, tval, pval, lo, hi, sig = _stats(est, boot_direct[p])
                direct_stats_map[p] = (est, sig)
                f2_val = f2_map.get(p, np.nan)
                if pd.isna(f2_val):
                    f2_lbl = "—"
                elif f2_val >= 0.35:
                    f2_lbl = "Besar (≥ 0.35)"
                elif f2_val >= 0.15:
                    f2_lbl = "Sedang (0.15–0.34)"
                elif f2_val >= 0.02:
                    f2_lbl = "Kecil (0.02–0.14)"
                else:
                    f2_lbl = "Tidak berdampak (< 0.02)"
                keputusan = "Signifikan (p ≤ 0.05)" if sig else "Tidak signifikan"
                path_rows.append(
                    [p[0], p[1], est, se, tval, pval, lo, hi, f2_val, f2_lbl, keputusan]
                )

            path_df = pd.DataFrame(
                path_rows,
                columns=[
                    "Dari",
                    "Ke",
                    "Koefisien (β)",
                    "Std. Error",
                    "T-statistic",
                    "P-value",
                    "CI 2.5%",
                    "CI 97.5%",
                    "f²",
                    "Efek f²",
                    "Keputusan",
                ],
            )

            # 2) Indirect Effects (Mediasi)
            med_rows = []
            for ch in indirect_chains:
                est = indirect_effects[ch]
                se, tval, pval, lo, hi, ind_sig = _stats(est, boot_indirect[ch])
                src, dst = ch[0], ch[-1]
                dir_info = direct_stats_map.get((src, dst))
                if dir_info is not None:
                    dir_coef, dir_sig = dir_info
                    tipe = classify_mediation(est, ind_sig, dir_coef, dir_sig)
                else:
                    tipe = "Indirect-Only (Full Mediation)" if ind_sig else "Tidak signifikan (tanpa jalur langsung)"
                med_rows.append(
                    [" → ".join(ch), est, se, tval, pval, lo, hi, "Signifikan" if ind_sig else "Tidak signifikan", tipe]
                )
            med_df = pd.DataFrame(
                med_rows,
                columns=[
                    "Jalur Mediasi",
                    "Efek Tidak Langsung",
                    "Std. Error",
                    "T-statistic",
                    "P-value",
                    "CI 2.5%",
                    "CI 97.5%",
                    "Keputusan",
                    "Tipologi Mediasi (Hair et al.)",
                ],
            )

            # 3) Moderasi (Two-Stage Approach)
            mod_rows = []
            for m in moderations:
                mod, iv, target = m
                info = mod_results[m]
                est = info["coef"]
                f2_m = info["f2"]
                se, tval, pval, lo, hi, sig = _stats(est, boot_mod[m])
                # Threshold f² moderasi (Kenny, 2018 / Hair et al.)
                if pd.isna(f2_m):
                    f2_m_lbl = "—"
                elif f2_m >= 0.025:
                    f2_m_lbl = "Besar (≥ 0.025)"
                elif f2_m >= 0.01:
                    f2_m_lbl = "Sedang (0.01–0.024)"
                elif f2_m >= 0.005:
                    f2_m_lbl = "Kecil (0.005–0.009)"
                else:
                    f2_m_lbl = "Sangat kecil (< 0.005)"
                mod_rows.append(
                    [
                        f"{mod} * {iv} → {target}",
                        est,
                        se,
                        tval,
                        pval,
                        lo,
                        hi,
                        info["r2_main"],
                        info["r2_full"],
                        f2_m,
                        f2_m_lbl,
                        "Memoderasi (p ≤ 0.05)" if sig else "Tidak memoderasi",
                    ]
                )
            mod_df = pd.DataFrame(
                mod_rows,
                columns=[
                    "Interaksi Moderasi",
                    "Koefisien Interaksi",
                    "Std. Error",
                    "T-statistic",
                    "P-value",
                    "CI 2.5%",
                    "CI 97.5%",
                    "R² Tanpa Interaksi",
                    "R² Dengan Interaksi",
                    "f² Moderasi",
                    "Efek f²",
                    "Keputusan",
                ],
            )

            st.session_state["results"] = (
                rel_df, loading_df, htmt_df, fl_df, vif_df, path_df, med_df, mod_df, r2, r2_adj, scores
            )
        except Exception as e:
            st.error(f"Analisis gagal: {e}")

# ---------------------------------------------------------------------------
# Tampilan Hasil
# ---------------------------------------------------------------------------
if "results" in st.session_state:
    (
        rel_df, loading_df, htmt_df, fl_df, vif_df, path_df, med_df, mod_df, r2, r2_adj, scores
    ) = st.session_state["results"]

    st.divider()
    st.header("3. Hasil Analisis (Acuan Hair et al. 2024/2027)")

    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
        [
            "Outer Model",
            "Diskriminan (HTMT & FL)",
            "Inner Model (VIF & R²)",
            "Bootstrapping & f²",
            "Uji Mediasi",
            "Uji Moderasi",
            "Skor Konstruk",
        ]
    )

    with tab1:
        st.markdown("#### Outer Loadings")
        st.dataframe(
            loading_df.style.format({"Outer Loading": "{:.3f}"}).map(color_loading, subset=["Outer Loading"]),
            use_container_width=True,
            hide_index=True,
        )
        st.markdown("#### Reliabilitas & Validitas Konvergen")
        st.dataframe(
            rel_df.style.format(
                {"Cronbach Alpha": "{:.3f}", "CR (ρa)": "{:.3f}", "CR (ρc)": "{:.3f}", "AVE": "{:.3f}"}
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.caption("Threshold: Outer Loading ≥ 0.708 • Alpha, ρa, ρc ≥ 0.70 (waspada jika > 0.95) • AVE ≥ 0.50.")

    with tab2:
        st.markdown("#### Heterotrait-Monotrait Ratio (HTMT)")
        st.dataframe(
            htmt_df.style.format("{:.3f}", na_rep="—").map(color_htmt),
            use_container_width=True,
        )
        st.caption("Threshold: Hijau ≤ 0.85 (konservatif) • Kuning 0.85–0.90 (konstruk mirip) • Merah > 0.90 (masalah diskriminan).")
        st.markdown("#### Fornell-Larcker Criterion")
        st.dataframe(fl_df.style.format("{:.3f}"), use_container_width=True)
        st.caption("Diagonal adalah akar kuadrat AVE (√AVE), harus lebih besar daripada korelasi antar konstruk di bawahnya.")

    with tab3:
        st.markdown("#### Inner VIF (Kolinearitas Struktural)")
        st.dataframe(
            vif_df.style.format({"Inner VIF": "{:.3f}"}).map(color_vif, subset=["Inner VIF"]),
            use_container_width=True,
            hide_index=True,
        )
        st.markdown("#### Koefisien Determinasi (R² & Adjusted R²)")
        r2_rows = []
        for k, v in r2.items():
            if v >= 0.75:
                interp = "Kuat (≥ 0.75)"
            elif v >= 0.50:
                interp = "Moderat (0.50–0.74)"
            elif v >= 0.25:
                interp = "Lemah (0.25–0.49)"
            else:
                interp = "Sangat lemah (< 0.25)"
            r2_rows.append([k, v, r2_adj.get(k, np.nan), interp])
        r2_df = pd.DataFrame(r2_rows, columns=["Konstruk Endogen", "R²", "Adjusted R²", "Interpretasi (Hair et al.)"])
        st.dataframe(
            r2_df.style.format({"R²": "{:.3f}", "Adjusted R²": "{:.3f}"}),
            use_container_width=True,
            hide_index=True,
        )

    with tab4:
        st.markdown(f"#### Pengujian Hipotesis Langsung ({boot_n} subsampel • {tail_type})")
        st.dataframe(
            path_df.style.format(
                {
                    "Koefisien (β)": "{:.4f}",
                    "Std. Error": "{:.4f}",
                    "T-statistic": "{:.4f}",
                    "P-value": "{:.4f}",
                    "CI 2.5%": "{:.4f}",
                    "CI 97.5%": "{:.4f}",
                    "f²": "{:.3f}",
                }
            ).map(color_pvalue, subset=["P-value"]),
            use_container_width=True,
            hide_index=True,
        )

    with tab5:
        st.markdown(f"#### Specific Indirect Effects / Uji Mediasi ({boot_n} subsampel)")
        if med_df.empty:
            st.info("Tidak ada jalur mediasi yang terdeteksi. Tambahkan jalur berantai (contoh: `X1 -> M` dan `M -> Y`) pada spesifikasi model.")
        else:
            st.dataframe(
                med_df.style.format(
                    {
                        "Efek Tidak Langsung": "{:.4f}",
                        "Std. Error": "{:.4f}",
                        "T-statistic": "{:.4f}",
                        "P-value": "{:.4f}",
                        "CI 2.5%": "{:.4f}",
                        "CI 97.5%": "{:.4f}",
                    }
                ).map(color_pvalue, subset=["P-value"]),
                use_container_width=True,
                hide_index=True,
            )
            st.caption(
                "Tipologi mengacu pada Hair et al. (Zhao, Lynch, & Chen, 2010): "
                "Complementary Partial, Competitive Partial, Indirect-Only (Full), Direct-Only, atau No-Effect."
            )

    with tab6:
        st.markdown(f"#### Uji Moderasi — Two-Stage Approach ({boot_n} subsampel)")
        if mod_df.empty:
            st.info("Belum ada hubungan moderasi yang ditentukan. Isi kolom moderasi dengan format `M * X -> Y` (contoh: `Z * X1 -> Y`).")
        else:
            st.dataframe(
                mod_df.style.format(
                    {
                        "Koefisien Interaksi": "{:.4f}",
                        "Std. Error": "{:.4f}",
                        "T-statistic": "{:.4f}",
                        "P-value": "{:.4f}",
                        "CI 2.5%": "{:.4f}",
                        "CI 97.5%": "{:.4f}",
                        "R² Tanpa Interaksi": "{:.3f}",
                        "R² Dengan Interaksi": "{:.3f}",
                        "f² Moderasi": "{:.4f}",
                    }
                ).map(color_pvalue, subset=["P-value"]),
                use_container_width=True,
                hide_index=True,
            )
            st.caption(
                "Threshold f² efek moderasi (Hair et al. / Kenny, 2018): ≥ 0.005 (kecil), ≥ 0.01 (sedang), ≥ 0.025 (besar)."
            )

    with tab7:
        st.dataframe(scores, use_container_width=True)

    # Export Excel Multi-Sheet (10 Sheet Lengkap)
    out = io.BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        loading_df.to_excel(writer, sheet_name="Outer_Loading", index=False)
        rel_df.to_excel(writer, sheet_name="Reliabilitas_AVE", index=False)
        htmt_df.to_excel(writer, sheet_name="HTMT")
        fl_df.to_excel(writer, sheet_name="Fornell_Larcker")
        vif_df.to_excel(writer, sheet_name="Inner_VIF", index=False)
        r2_df.to_excel(writer, sheet_name="R_Square", index=False)
        path_df.to_excel(writer, sheet_name="Bootstrapping_Direct", index=False)
        if not med_df.empty:
            med_df.to_excel(writer, sheet_name="Uji_Mediasi", index=False)
        if not mod_df.empty:
            mod_df.to_excel(writer, sheet_name="Uji_Moderasi", index=False)
        scores.to_excel(writer, sheet_name="Skor_Konstruk", index=False)

    st.download_button(
        "⬇️ Download Hasil Analisis Lengkap (Excel)",
        data=out.getvalue(),
        file_name="hasil_smartpls_analyzer_v03_hair.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )

st.divider()
st.caption(
    "SmartPLS Analyzer v0.3 • Tema Hijau Matcha • Acuan Hair et al. (2024/2027) & SmartPLS 4 • Mediasi & Moderasi."
)
