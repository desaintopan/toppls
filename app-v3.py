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

HERO_NARRATIVE = (
    "TopSEM adalah platform pembelajaran dan analisis data penelitian berbasis SEM "
    "(Structural Equation Modeling) yang disediakan secara gratis untuk mendukung kemajuan "
    "dunia penelitian. Platform ini dirancang melalui proses pembelajaran dan eksplorasi "
    "teknologi dengan memanfaatkan Artificial Intelligence (AI), serta dikembangkan mengacu "
    "pada pedoman metodologis Hair et al. untuk membantu mahasiswa, peneliti, dan akademisi "
    "melakukan uji coba (pilot test) dan analisis awal penelitian—baik pada outer model, "
    "inner model, pengujian hipotesis, mediasi, maupun moderasi—secara praktis dan "
    "sistematis, sebelum melanjutkan ke perangkat lunak analisis yang lebih komprehensif."
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        color-scheme: light;
    }

    html, body, [class*="css"], .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: #0F172A;
        color-scheme: light;
    }

    [data-testid="stHeader"] {
        background: #F8FAFC !important;
        border-bottom: 1px solid #E2E8F0;
    }
    [data-testid="stHeader"] button,
    [data-testid="stToolbar"] button,
    [data-testid="stDecoration"] {
        color: #0F172A !important;
    }

    [data-testid="stSidebarCollapsedControl"] button,
    [data-testid="stSidebarCollapsedControl"] svg,
    button[kind="headerNoPadding"] {
        color: #0F172A !important;
        fill: #0F172A !important;
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 8px !important;
        opacity: 1 !important;
    }

    .stApp {
        background:
            radial-gradient(circle at 10% 8%, rgba(11, 94, 215, 0.12), transparent 36%),
            radial-gradient(circle at 92% 14%, rgba(249, 115, 22, 0.12), transparent 38%),
            linear-gradient(180deg, #EEF4FF 0%, #F8FAFC 48%, #FFFFFF 100%);
        color: #0F172A !important;
    }

    /* Sidebar kontras tinggi & konsisten */
    section[data-testid="stSidebar"] {
        background: #FFFFFF !important;
        border-right: 1px solid #CBD5E1 !important;
        box-shadow: 8px 0 28px rgba(15, 23, 42, 0.08);
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarContent"],
    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"],
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #0F172A !important;
        opacity: 1 !important;
    }

    /* Tooltip / help icon (?) */
    [data-testid="stTooltipIcon"],
    [data-testid="stTooltipIcon"] svg,
    [data-testid="stWidgetLabel"] svg {
        color: #334155 !important;
        fill: #334155 !important;
        opacity: 1 !important;
    }

    /* Radio button indikator */
    [data-testid="stRadio"] div[role="radiogroup"] label > div:first-child {
        border-color: #0F172A !important;
    }

    /* File uploader dropzone & tombol Browse files */
    [data-testid="stFileUploaderDropzone"] {
        background: #F8FAFC !important;
        border: 1.5px dashed #475569 !important;
        border-radius: 14px !important;
        color: #0F172A !important;
    }
    [data-testid="stFileUploaderDropzone"] div,
    [data-testid="stFileUploaderDropzone"] span,
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderFileName"],
    [data-testid="stFileUploaderFileSize"],
    [data-testid="stFileUploader"] small {
        color: #0F172A !important;
        opacity: 1 !important;
    }
    [data-testid="stFileUploaderDropzone"] button,
    [data-testid="stBaseButton-secondary"] {
        background: #0B5ED7 !important;
        color: #FFFFFF !important;
        border: 1px solid #0B5ED7 !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        opacity: 1 !important;
    }
    [data-testid="stFileUploaderDropzone"] button *,
    [data-testid="stBaseButton-secondary"] * {
        color: #FFFFFF !important;
        opacity: 1 !important;
    }

    /* Slider */
    [data-testid="stSlider"] [data-testid="stTickBarMin"],
    [data-testid="stSlider"] [data-testid="stTickBarMax"],
    [data-testid="stSlider"] [data-testid="stThumbValue"] {
        color: #0F172A !important;
        opacity: 1 !important;
    }

    /* Input, number_input, selectbox, radio, checkbox */
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] span,
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] * {
        color: #0F172A !important;
        opacity: 1 !important;
    }
    [data-testid="stNumberInput"] input,
    [data-testid="stTextInput"] input,
    div[data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border-color: #94A3B8 !important;
    }
    [data-testid="stNumberInput"] button {
        background-color: #E2E8F0 !important;
        color: #0F172A !important;
        border-color: #94A3B8 !important;
    }
    [data-testid="stRadio"] label p,
    [data-testid="stCheckbox"] label p {
        color: #0F172A !important;
    }

    /* Expander */
    [data-testid="stExpander"] {
        background: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 12px !important;
    }
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary *,
    [data-testid="stExpanderDetails"],
    [data-testid="stExpanderDetails"] * {
        color: #0F172A !important;
        background-color: transparent !important;
        opacity: 1 !important;
    }

    /* Alert / Info / Warning / Success / Error */
    [data-testid="stAlert"],
    [data-testid="stAlert"] > div,
    [data-testid="stAlertContentInfo"],
    [data-testid="stNotification"],
    [class*="stAlert"] {
        background-color: #EFF6FF !important;
        background: #EFF6FF !important;
        color: #0F172A !important;
        border: 1px solid #93C5FD !important;
        border-left: 5px solid #0B5ED7 !important;
        border-radius: 14px !important;
    }
    [data-testid="stAlert"] p,
    [data-testid="stAlert"] span,
    [data-testid="stAlert"] div,
    [data-testid="stNotification"] p,
    [data-testid="stNotification"] span {
        color: #0F172A !important;
        -webkit-text-fill-color: #0F172A !important;
        opacity: 1 !important;
    }

    /* Hero 3D */
    .topsem-hero-3d {
        position: relative;
        perspective: 1100px;
        margin-bottom: 18px;
    }
    .topsem-hero-inner {
        background: linear-gradient(135deg, #0F172A 0%, #0B5ED7 62%, #C2410C 100%);
        border: 1px solid rgba(255, 255, 255, 0.25);
        border-radius: 22px;
        padding: 24px 28px;
        color: #FFFFFF !important;
        box-shadow:
            0 20px 40px -16px rgba(15, 23, 42, 0.35),
            inset 0 1px 0 rgba(255, 255, 255, 0.25);
    }
    .topsem-hero-inner h1,
    .topsem-hero-inner p {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }

    /* KPI Card */
    .topsem-kpi-grid {
        perspective: 900px;
    }
    .topsem-card-3d {
        position: relative;
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-bottom: 4px solid #0B5ED7;
        border-radius: 18px;
        padding: 18px 16px;
        text-align: center;
        box-shadow: 0 12px 24px -12px rgba(15, 23, 42, 0.12);
    }
    .topsem-card-3d .label {
        font-size: 0.74rem;
        color: #334155;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .topsem-card-3d .value {
        font-size: 1.65rem;
        font-weight: 800;
        margin-top: 6px;
        color: #0B5ED7;
    }

    /* Textarea & Buttons */
    div.stTextArea textarea {
        background: #FFFFFF !important;
        color: #0F172A !important;
        border: 1px solid #94A3B8 !important;
        border-radius: 14px !important;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0B5ED7 0%, #1D4ED8 55%, #EA580C 100%) !important;
        color: #FFFFFF !important;
        border: 1px solid rgba(255, 255, 255, 0.25) !important;
        border-radius: 14px !important;
        padding: 0.65rem 1.6rem !important;
        font-weight: 700 !important;
    }
    div.stButton > button[kind="primary"] * {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }
    div.stButton > button:not([kind="primary"]):not([data-testid="stBaseButton-secondary"]),
    div.stDownloadButton > button {
        background: #FFFFFF !important;
        color: #0F172A !important;
        border: 1px solid #64748B !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
    }
    div.stButton > button:not([kind="primary"]):not([data-testid="stBaseButton-secondary"]) *,
    div.stDownloadButton > button * {
        color: #0F172A !important;
        -webkit-text-fill-color: #0F172A !important;
    }

    /* Tabs */
    div[data-testid="stTabs"] [data-baseweb="tab-list"] {
        gap: 8px;
        padding: 6px;
        background: #E2E8F0;
        border-radius: 16px;
    }
    button[data-baseweb="tab"] {
        background: transparent !important;
        border-radius: 12px !important;
        padding: 9px 16px !important;
        font-weight: 700 !important;
        color: #0F172A !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: #0B5ED7 !important;
        color: #FFFFFF !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] * {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }

    /* Status box */
    [data-testid="stStatusWidget"] {
        background: #FFFFFF !important;
        border: 1px solid #94A3B8 !important;
        border-radius: 14px !important;
    }
    [data-testid="stStatusWidget"] * {
        color: #0F172A !important;
        -webkit-text-fill-color: #0F172A !important;
    }

    /* Dataframe */
    div[data-testid="stDataFrame"] {
        border-radius: 16px;
        overflow: hidden;
        border: 1px solid #CBD5E1;
        background: #FFFFFF;
    }

    /* Penyesuaian layar HP agar sidebar tidak terlalu memakan lebar */
    @media (max-width: 768px) {
        section[data-testid="stSidebar"] {
            width: 82vw !important;
            max-width: 340px !important;
        }
        .topsem-hero-inner {
            padding: 18px 18px;
            border-radius: 16px;
        }
        .topsem-hero-inner h1 {
            font-size: 1.65rem !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="topsem-hero-3d">
        <div class="topsem-hero-inner">
            <h1 style="margin:0;font-size:2.1rem;font-weight:800;letter-spacing:-0.02em;color:#FFFFFF;">TopSEM</h1>
            <p style="margin:10px 0 0;font-size:0.95rem;line-height:1.65;color:#FFFFFF;">
                {HERO_NARRATIVE}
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

def auto_generate_paths(construct_names: list[str], mode_analisis: str) -> str:
    if len(construct_names) < 2:
        return ""
    y_name = next((k for k in reversed(construct_names) if k.upper().startswith("Y")), construct_names[-1])
    m_candidates = [
        k for k in construct_names
        if k != y_name and (k.upper().startswith("M") or k.upper().startswith("MED"))
    ]
    z_candidates = [
        k for k in construct_names
        if k != y_name and k not in m_candidates and (k.upper().startswith("Z") or k.upper().startswith("MOD"))
    ]
    x_candidates = [
        k for k in construct_names
        if k != y_name and k not in m_candidates and k not in z_candidates
    ]
    if not x_candidates:
        x_candidates = [k for k in construct_names if k != y_name and k not in m_candidates]

    paths = []
    if mode_analisis in ("Mediasi", "Mediasi & Moderasi") and m_candidates:
        for m_var in m_candidates:
            for x_var in x_candidates:
                paths.append(f"{x_var} -> {m_var}")
            paths.append(f"{m_var} -> {y_name}")
    for x_var in x_candidates:
        paths.append(f"{x_var} -> {y_name}")
    if mode_analisis == "Moderasi":
        for z_var in z_candidates:
            paths.append(f"{z_var} -> {y_name}")
    return "\n".join(dict.fromkeys(paths))

def auto_generate_moderations(construct_names: list[str], mode_analisis: str) -> str:
    if mode_analisis == "Mediasi" or len(construct_names) < 3:
        return ""
    y_name = next((k for k in reversed(construct_names) if k.upper().startswith("Y")), construct_names[-1])
    z_candidates = [
        k for k in construct_names
        if k != y_name and (k.upper().startswith("Z") or k.upper().startswith("MOD"))
    ]
    if not z_candidates:
        z_candidates = [k for k in construct_names if k != y_name and k.upper().startswith("M")]
    x_candidates = [k for k in construct_names if k != y_name and k not in z_candidates]

    mods = []
    for z_var in z_candidates:
        for x_var in x_candidates:
            mods.append(f"{z_var} * {x_var} -> {y_name}")
    return "\n".join(dict.fromkeys(mods))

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
        ("High (+1 SD)", m_mean + m_sd, "#EA580C"),
    ]:
        y_pred = b0 + b1 * x_grid + b2 * m_val + b3 * x_grid * m_val
        ax.plot(x_grid, y_pred, lw=2.6, color=color, label=f"{m_name}: {label}")
    ax.set_title(f"Simple Slope Plot ({x_name} × {m_name} → {y_name})", fontweight="bold", color="#0F172A")
    ax.set_xlabel(f"{x_name} (standardized)")
    ax.set_ylabel(f"{y_name} (standardized)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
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

    fig, ax = plt.subplots(figsize=(17.0, 12.0), facecolor="#FFFFFF")
    ax.set_xlim(-20, 120)
    ax.set_ylim(-20, 132)
    ax.axis("off")

    positions = {}
    left_grp = exo or [names[0]]
    right_grp = endo or ([names[-1]] if len(names) > 1 else [])
    for name, y in zip(left_grp, np.linspace(98, 12, len(left_grp)) if len(left_grp) > 1 else [52.0]):
        positions[name] = (20.0, float(y))
    for name, y in zip(right_grp, np.linspace(86, 20, len(right_grp)) if len(right_grp) > 1 else [52.0]):
        if name not in positions:
            positions[name] = (88.0, float(y))
    for name, x in zip(med, np.linspace(44, 66, len(med))):
        positions.setdefault(name, (float(x), 22.0))
    for name, x in zip(mods, np.linspace(46, 66, len(mods))):
        positions.setdefault(name, (float(x), 100.0))
    for name in names:
        positions.setdefault(name, (54.0, 54.0))

    for name, inds in constructs.items():
        cx, cy = positions[name]
        m = len(inds)
        if name in mods:
            xs = np.linspace(cx - 14, cx + 14, m) if m > 1 else [cx]
            iy = min(121.0, cy + 16.0)
            for ind, ix in zip(inds, xs):
                ax.annotate("", xy=(ix, iy - 2.0), xytext=(cx, cy + 5.0), arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.0))
                ax.add_patch(mpatches.FancyBboxPatch((ix - 4.6, iy - 1.8), 9.2, 3.6, boxstyle="round,pad=0.15,rounding_size=0.4", facecolor="#FEF08A", edgecolor="#A16207", lw=1.0, zorder=4))
                ax.text(ix, iy, f"{ind} ORD", ha="center", va="center", fontsize=6.0, fontweight="bold", color="#0F172A", zorder=5)
        elif name in med:
            xs = np.linspace(cx - 12, cx + 12, m) if m > 1 else [cx]
            iy = max(-12.0, cy - 16.0)
            for ind, ix in zip(inds, xs):
                ax.annotate("", xy=(ix, iy + 2.0), xytext=(cx, cy - 5.0), arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.0))
                ax.add_patch(mpatches.FancyBboxPatch((ix - 4.6, iy - 1.8), 9.2, 3.6, boxstyle="round,pad=0.15,rounding_size=0.4", facecolor="#FEF08A", edgecolor="#A16207", lw=1.0, zorder=4))
                ax.text(ix, iy, f"{ind} ORD", ha="center", va="center", fontsize=6.0, fontweight="bold", color="#0F172A", zorder=5)
        else:
            side = -1 if cx <= 54 else 1
            spread = min(22.0, max(7.0, m * 1.65))
            ys = np.linspace(cy + spread / 2, cy - spread / 2, m) if m > 1 else [cy]
            for ind, iy in zip(inds, ys):
                ix = cx + side * 20.0
                ax.annotate("", xy=(ix - side * 4.8, iy), xytext=(cx + side * 5.0, cy), arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.0))
                ax.add_patch(mpatches.FancyBboxPatch((ix - 4.8, iy - 1.2), 9.6, 2.4, boxstyle="round,pad=0.1,rounding_size=0.35", facecolor="#FEF08A", edgecolor="#A16207", lw=0.9, zorder=4))
                ax.text(ix, iy, f"{ind} ORD", ha="center", va="center", fontsize=5.5, fontweight="bold", color="#0F172A", zorder=5)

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
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color="#0F172A", lw=2.2, mutation_scale=14), zorder=2)
        mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
        edge_midpoints[(src, dst)] = (mx, my)
        if (src, dst) in betas:
            lx, ly = mx + perp[0] * 4.0, my + perp[1] * 4.0
            ax.text(lx, ly, f"β={betas[(src, dst)]:.2f}", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0F172A",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="#0B5ED7", lw=1.0), zorder=6)

    for m_var, x_var, y_var in moderations:
        if m_var in positions and (x_var, y_var) in edge_midpoints:
            mx_s, my_s = positions[m_var]
            tx, ty = edge_midpoints[(x_var, y_var)]
            ax.annotate("", xy=(tx, ty), xytext=(mx_s, my_s - 5.2), arrowprops=dict(arrowstyle="-|>", color="#EA580C", lw=2.2, ls="--"), zorder=5)

    for name in names:
        cx, cy = positions[name]
        ax.add_patch(mpatches.Circle((cx, cy), radius=5.2, facecolor="#0B5ED7", edgecolor="#EA580C", lw=2.2, zorder=5))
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

    lines = [
        "1. EVALUASI OUTER MODEL (MODEL PENGUKURAN)",
        f"Evaluasi model pengukuran pada {n_obs} responden mengikuti pedoman Hair et al. (2017, 2019, 2022).\n",
        "a. Outer Loading",
    ]
    for _, row in outer_df.iterrows():
        val = float(row["Outer Loading"])
        ket = "valid (≥ 0,70)" if abs(val) >= 0.70 else ("perlu pertimbangan (0,40–0,70)" if abs(val) >= 0.40 else "hapus (< 0,40)")
        lines.append(f"- {row['Indikator']} ({row['Konstruk']}): {val:.4f} -> {ket}.")
    lines.append("\nb. Reliabilitas & AVE")
    for _, row in rel_df.iterrows():
        lines.append(f"- {row['Konstruk']}: Alpha={row['Cronbach\'s Alpha']}, rho_c={row['Composite Reliability (rho_c)']}, AVE={row['AVE']} ({row['Status']}).")
    lines.append("\nc. HTMT")
    for i_idx in range(len(c_names)):
        for j_idx in range(i_idx + 1, len(c_names)):
            c1, c2 = c_names[i_idx], c_names[j_idx]
            lines.append(f"- {c1} vs {c2}: {float(htmt_df.loc[c1, c2]):.4f}.")
    lines.append("\nd. Fornell-Larcker")
    for k in c_names:
        lines.append(f"- {k}: √AVE={float(fl_df.loc[k, k]):.4f}.")
    lines.append("\ne. Cross Loading")
    for _, row in cross_df.iterrows():
        asal = row["Konstruk Asal"]
        lines.append(f"- {row['Indikator']} ({asal}): {float(row[asal]):.4f}.")
    lines.append("\n2. EVALUASI INNER MODEL")
    for _, row in vif_df.iterrows():
        lines.append(f"- VIF {row['Prediktor']} -> {row['Endogen']}: {row['Inner VIF']} ({row['Status']}).")
    for _, row in r2_df.iterrows():
        lines.append(f"- R² {row['Konstruk Endogen']}: {row['R Square']} (Adj={row['Adjusted R Square']}).")
    for _, row in f2_df.iterrows():
        lines.append(f"- f² {row['Prediktor']} -> {row['Endogen']}: {row['f²']}.")
    for _, row in q2_df.iterrows():
        lines.append(f"- Q² {row['Konstruk Endogen']}: {row['Q² (Blindfolding/LOO)']}")
    lines.append("\n3. PENGUJIAN HIPOTESIS (PATH COEFFICIENT & BOOTSTRAPPING)")
    lines.append(
        f"Bootstrapping nonparametrik {n_boot_used} subsampel, uji {tail_label}, random seed {seed_used} "
        "(Hair et al., 2017; Hair et al., 2022)."
    )
    for _, row in direct_df.iterrows():
        lines.append(f"- {row['Jalur']}: beta={row['Original Sample']}, T={row['T-Stat']}, P={row['P-Value']} ({row['Keputusan']}).")
    if mode_analisis in ("Mediasi", "Mediasi & Moderasi") and not med_df.empty:
        lines.append("\n4. MEDIASI")
        for _, row in med_df.iterrows():
            lines.append(f"- {row['Jalur']}: IE={row['Indirect Effect']}, T={row['T-Stat']}, P={row['P-Value']} ({row['Tipologi']}).")
    if mode_analisis in ("Moderasi", "Mediasi & Moderasi") and not mod_df.empty:
        lines.append("\n5. MODERASI")
        for _, row in mod_df.iterrows():
            lines.append(f"- {row['Efek Moderasi']}: beta={row['Moderation Effect']}, T={row['T-Stat']}, P={row['P-Value']}, f²={row['f² Moderasi']}.")
    return "\n".join(lines)

with st.sidebar:
    if isinstance(logo_img, Image.Image):
        st.image(logo_img, use_container_width=True)
    st.header("⚙️ Pengaturan Analisis")
    mode_analisis = st.radio("0. Mode Analisis (Wajib)", ["Mediasi", "Moderasi", "Mediasi & Moderasi"], index=0)
    uploaded = st.file_uploader("1. Unggah Excel / CSV", type=["xlsx", "xls", "csv"])
    n_boot = st.slider(
        "2. Jumlah subsampel", 200, 5000, 1000, 100,
        help="1000 untuk uji coba, 5000 untuk final (Hair et al., 2017; Hair et al., 2022)."
    )
    tail_mode = st.radio(
        "Jenis uji hipotesis", ["Two-tailed (2 arah)", "One-tailed (1 arah)"], index=0,
        help="Two-tailed jika arah belum dikunci; one-tailed jika arah hipotesis tegas (Hair et al., 2017; Hair et al., 2022)."
    )
    seed = st.number_input(
        "Random seed", 1, 999999, 42,
        help="Kunci angka acak agar hasil bootstrapping dapat direplikasi (Hair et al., 2017)."
    )

    with st.expander("📘 Panduan Detail Parameter Bootstrapping (Wajib Dibaca Mahasiswa)"):
        st.markdown(
            """
**1. Jumlah Subsampel:** 1.000 untuk uji awal, 5.000 untuk laporan akhir agar STDEV, t-statistik, dan p-value stabil *(Hair et al., 2017; Hair et al., 2022)*.  
**2. Jenis Uji Hipotesis:** *Two-tailed* untuk uji dua arah (default aman); *one-tailed* jika arah hipotesis sudah dikunci *(Hair et al., 2017; Hair et al., 2022)*.  
**3. Random Seed:** Angka tetap (mis. `42`) untuk reproduktibilitas hasil *(Hair et al., 2017)*.
            """
        )

if uploaded is None:
    st.markdown(
        '<div style="background:#EFF6FF;color:#0F172A;-webkit-text-fill-color:#0F172A;'
        'border:1px solid #93C5FD;border-left:5px solid #0B5ED7;border-radius:14px;'
        'padding:14px 18px;font-weight:500;">'
        'Unggah file <b>.xlsx</b>, <b>.xls</b>, atau <b>.csv</b> di panel kiri untuk memulai analisis TopSEM.'
        '</div>',
        unsafe_allow_html=True,
    )
    st.stop()

df = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
df_num, num_cols = clean_numeric_indicators(df)
if len(num_cols) < 2 or len(df_num) < 5:
    st.error("Minimal 2 indikator numerik dan 5 baris valid.")
    st.stop()

st.success(f"Data terbaca: **{len(df_num)} baris** × **{len(num_cols)} indikator** • Mode: **{mode_analisis}**")

default_construct_text = auto_group_constructs(num_cols)
preview_constructs = list(parse_constructs(default_construct_text, num_cols).keys())
auto_sig = f"{uploaded.name}|{mode_analisis}|{'|'.join(preview_constructs)}"

if st.session_state.get("topsem_auto_sig") != auto_sig:
    st.session_state["topsem_auto_sig"] = auto_sig
    st.session_state["topsem_construct_text"] = default_construct_text
    st.session_state["topsem_path_text"] = auto_generate_paths(preview_constructs, mode_analisis)
    st.session_state["topsem_mod_text"] = auto_generate_moderations(preview_constructs, mode_analisis)

col_reset, _ = st.columns([1.4, 4.6])
with col_reset:
    if st.button("🔄 Reset Otomatis Jalur"):
        parsed_now = list(parse_constructs(st.session_state["topsem_construct_text"], num_cols).keys())
        st.session_state["topsem_path_text"] = auto_generate_paths(parsed_now, mode_analisis)
        st.session_state["topsem_mod_text"] = auto_generate_moderations(parsed_now, mode_analisis)
        st.rerun()

c1, c2, c3 = st.columns(3)
with c1:
    construct_text = st.text_area("Definisi Konstruk (NAMA: ind1, ind2)", key="topsem_construct_text", height=140)
with c2:
    path_text = st.text_area("Jalur Struktural (A -> B)", key="topsem_path_text", height=140)
with c3:
    mod_text = st.text_area(
        "Moderasi (Z * X -> Y)",
        key="topsem_mod_text",
        height=140,
        disabled=(mode_analisis == "Mediasi"),
    )

if not st.button("🚀 Jalankan TopSEM", type="primary"):
    st.stop()

constructs = parse_constructs(construct_text, num_cols)
paths = parse_paths(path_text, list(constructs.keys()))
moderations = [] if mode_analisis == "Mediasi" else parse_moderations(mod_text, list(constructs.keys()))
if len(constructs) < 2 or not paths:
    st.error("Minimal 2 konstruk valid dan 1 jalur struktural `A -> B` wajib diisi.")
    st.stop()

connected = {s for s, _ in paths} | {d for _, d in paths}
unconnected = [k for k in constructs if k not in connected]
if unconnected:
    st.warning(
        f"Konstruk belum punya jalur di 'Jalur Struktural': {', '.join(unconnected)}. "
        "Tambahkan jalur A -> B agar masuk model/mediasi, atau pilih mode Moderasi jika berperan sebagai moderator."
    )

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
