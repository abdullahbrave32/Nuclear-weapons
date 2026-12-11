import io
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

st.set_page_config(page_title="Data Workbench", page_icon="🧪", layout="wide")

# --------------------------------------------------------------------------
# Design tokens
# --------------------------------------------------------------------------
INK, PANEL, LINE = "#0D1520", "#151F2E", "#243247"
TEXT, MUTED = "#E8EEF6", "#8A9BB0"
TEAL, BLUE, AMBER, ROSE, VIOLET, GREEN = "#3FD6C4", "#6C9CFF", "#F4B942", "#F2677E", "#B78CFF", "#7BE08A"

CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=DM+Sans:wght@400;500;600&display=swap');
.stApp, .stApp p, .stApp label, .stApp li, .stApp span {{ font-family:'DM Sans',sans-serif; }}
h1, h2, h3, .score, .hero h1 {{ font-family:'Bricolage Grotesque',sans-serif !important; letter-spacing:-0.02em; }}
header[data-testid="stHeader"] {{ background:transparent; }}
#MainMenu, footer {{ visibility:hidden; }}
.block-container {{ padding-top:2.2rem; max-width:1250px; }}
[data-testid="stSidebar"] {{ background:{PANEL}; border-right:1px solid {LINE}; }}
[data-testid="stSidebar"] [data-testid="stExpander"] {{ border:1px solid {LINE}; border-radius:10px; background:{INK}; }}
.hero h1 {{ font-size:2.8rem; margin:0 0 4px 0; font-weight:700; }}
.hero p {{ color:{MUTED}; margin:0 0 12px 0; font-size:1.02rem; max-width:620px; }}
.chip {{ display:inline-block; padding:3px 12px; border:1px solid {LINE}; border-radius:999px; color:{MUTED}; font-size:.82rem; margin-right:8px; background:{PANEL}; }}
.card {{ background:{PANEL}; border:1px solid {LINE}; border-radius:16px; padding:22px 26px; height:100%; }}
.muted {{ color:{MUTED}; font-size:.88rem; }}
.score {{ font-size:4.4rem; line-height:1.05; font-weight:700; margin:6px 0 12px 0; }}
.score .was {{ color:{MUTED}; font-size:2.4rem; font-weight:500; }}
.score .arrow {{ color:{MUTED}; font-size:2rem; margin:0 12px; }}
.score .now {{ color:{TEAL}; }}
.score small {{ color:{MUTED}; font-size:1rem; margin-left:6px; font-weight:400; }}
.bar {{ position:relative; height:8px; background:{LINE}; border-radius:99px; margin:4px 0 12px 0; }}
.bar .fill {{ display:block; height:100%; background:{TEAL}; border-radius:99px; }}
.bar .tick {{ position:absolute; top:-4px; width:2px; height:16px; background:{AMBER}; }}
.kpi {{ background:{PANEL}; border:1px solid {LINE}; border-radius:12px; padding:14px 18px; height:100%; }}
.kpi .l {{ color:{MUTED}; font-size:.85rem; }}
.kpi .v {{ font-size:1.7rem; font-weight:600; margin:2px 0; }}
.kpi .s {{ font-size:.82rem; color:{MUTED}; }}
.kpi .s.good {{ color:{TEAL}; }}
.kpi .s.warn {{ color:{AMBER}; }}
.step {{ padding:10px 16px; margin-bottom:8px; background:{PANEL}; border:1px solid {LINE}; border-left:3px solid {TEAL}; border-radius:4px 10px 10px 4px; }}
.stTabs [data-baseweb="tab-list"] {{ gap:6px; border-bottom:1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{ height:44px; padding:0 18px; border-radius:8px 8px 0 0; color:{MUTED}; }}
.stTabs [aria-selected="true"] {{ color:{TEXT}; background:{PANEL}; }}
.stTabs [data-baseweb="tab-highlight"] {{ background:{TEAL}; }}
[data-testid="stImage"] img {{ border-radius:14px; border:1px solid {LINE}; }}
[data-testid="stDataFrame"] {{ border:1px solid {LINE}; border-radius:12px; overflow:hidden; }}
.stDownloadButton button {{ background:{TEAL}; color:{INK}; border:none; font-weight:600; border-radius:10px; padding:.6rem 1.4rem; }}
.stDownloadButton button:hover {{ background:#6FE8DA; color:{INK}; }}
"""
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def apply_plot_theme():
    sns.set_theme(style="darkgrid", rc={
        "figure.facecolor": PANEL, "axes.facecolor": PANEL, "savefig.facecolor": PANEL,
        "axes.edgecolor": LINE, "grid.color": LINE, "text.color": TEXT,
        "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.titlecolor": TEXT, "axes.titlesize": 13, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "legend.facecolor": PANEL, "legend.edgecolor": LINE, "figure.autolayout": True,
    })
    sns.set_palette([TEAL, BLUE, AMBER, ROSE, VIOLET, GREEN])


apply_plot_theme()
PALETTE = [TEAL, BLUE, AMBER, ROSE, VIOLET, GREEN]


def show(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
@st.cache_data
def make_sample_data(n=500, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        " Age ": rng.normal(38, 12, n).round(0),
        "Salary": rng.normal(60000, 15000, n).round(2),
        "Experience": rng.integers(0, 30, n).astype(float),
        "Department": rng.choice(["Sales", "HR", "IT", "Finance", " IT "], n),
        "City": rng.choice(["Karachi", "Lahore", "Hyderabad", "Islamabad"], n),
        "Score": rng.uniform(40, 100, n).round(1),
    })
    for col in ["Salary", "Score", "Department"]:
        df.loc[rng.choice(n, 40, replace=False), col] = np.nan
    df.loc[rng.choice(n, 6, replace=False), "Salary"] = rng.choice([250000, 300000, -5000], 6)
    return pd.concat([df, df.sample(25, random_state=1)], ignore_index=True)


@st.cache_data
def load_file(file_bytes, filename):
    if filename.lower().endswith(".csv"):
        return pd.read_csv(io.BytesIO(file_bytes))
    return pd.read_excel(io.BytesIO(file_bytes))


def tidy_names(cols):
    return cols.astype(str).str.strip().str.lower().str.replace(r"\s+", "_", regex=True)


def clean_data(df, o):
    df, log = df.copy(), []
    if o["tidy"]:
        df.columns = tidy_names(df.columns)
        log.append("Standardised column names")
    text_cols = df.select_dtypes(include=["object", "string"]).columns
    if o["strip"] and len(text_cols):
        for c in text_cols:
            df[c] = df[c].str.strip().replace("", np.nan)
        log.append("Trimmed whitespace in text columns")
    if o["dupes"]:
        before = len(df)
        df = df.drop_duplicates()
        log.append(f"Removed {before - len(df)} duplicate rows")
    if o["col_thresh"] < 100:
        drop = df.columns[df.isna().mean() > o["col_thresh"] / 100].tolist()
        df = df.drop(columns=drop)
        if drop:
            log.append(f"Dropped columns over {o['col_thresh']}% missing: {', '.join(map(str, drop))}")

    nums = df.select_dtypes(include=np.number).columns.tolist()
    cats = [c for c in df.columns if c not in nums]

    if o["num_na"] == "Drop rows" and nums:
        before = len(df)
        df = df.dropna(subset=nums)
        log.append(f"Dropped {before - len(df)} rows with missing numbers")
    elif o["num_na"] in ("Mean", "Median", "Zero"):
        for c in nums:
            val = {"Mean": df[c].mean(), "Median": df[c].median(), "Zero": 0}[o["num_na"]]
            df[c] = df[c].fillna(val)
        log.append(f"Filled missing numbers with the {o['num_na'].lower()}")

    if o["cat_na"] == "Drop rows" and cats:
        before = len(df)
        df = df.dropna(subset=cats)
        log.append(f"Dropped {before - len(df)} rows with missing text values")
    elif o["cat_na"] == "Mode":
        for c in cats:
            if df[c].isna().any() and not df[c].mode().empty:
                df[c] = df[c].fillna(df[c].mode().iloc[0])
        log.append("Filled missing text values with the most common value")
    elif o["cat_na"] == "Unknown":
        df[cats] = df[cats].fillna("Unknown")
        log.append("Filled missing text values with 'Unknown'")

    if o["outlier"] != "Off":
        for c in o["outlier_cols"]:
            if c not in df.columns:
                continue
            q1, q3 = df[c].quantile([0.25, 0.75])
            lo, hi = q1 - o["iqr_k"] * (q3 - q1), q3 + o["iqr_k"] * (q3 - q1)
            if o["outlier"] == "Remove rows":
                before = len(df)
                df = df[df[c].isna() | df[c].between(lo, hi)]
                log.append(f"{c}: removed {before - len(df)} outlier rows")
            else:
                n_out = int(((df[c] < lo) | (df[c] > hi)).sum())
                df[c] = df[c].clip(lo, hi)
                log.append(f"{c}: clipped {n_out} outliers to {lo:,.1f} – {hi:,.1f}")
    return df.reset_index(drop=True), log


def quality(d):
    if d.empty:
        return {"Completeness": 0.0, "Uniqueness": 0.0, "Validity": 0.0}
    comp = 1 - d.isna().sum().sum() / d.size
    uniq = 1 - d.duplicated().mean()
    nums = d.select_dtypes(include=np.number)
    valid = 1.0
    if not nums.empty and nums.notna().sum().sum() > 0:
        q1, q3 = nums.quantile(0.25), nums.quantile(0.75)
        iqr = q3 - q1
        out = ((nums < q1 - 1.5 * iqr) | (nums > q3 + 1.5 * iqr)).sum().sum()
        valid = 1 - out / nums.notna().sum().sum()
    return {"Completeness": comp * 100, "Uniqueness": uniq * 100, "Validity": valid * 100}


# --------------------------------------------------------------------------
# Small HTML helpers (single-line strings so Markdown doesn't break them)
# --------------------------------------------------------------------------
def kpi(label, value, sub="", tone=""):
    return f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div><div class="s {tone}">{sub}</div></div>'


def compare(label, a, b, lower_better=None, fmt="{:,.0f}"):
    d = b - a
    tone = "" if (lower_better is None or d == 0) else ("good" if (d < 0) == lower_better else "warn")
    sign = "+" if d > 0 else ""
    return kpi(label, fmt.format(b), f"was {fmt.format(a)} ({sign}{fmt.format(d)})", tone)


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Data Workbench")
    up = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx", "xls"])
    if up is None:
        st.caption("Showing a sample dataset with gaps, duplicates and outliers.")
        raw, source = make_sample_data(), "Sample dataset"
    else:
        raw, source = load_file(up.getvalue(), up.name), up.name

    opts = {}
    with st.expander("Tidy up", expanded=True):
        opts["tidy"] = st.checkbox("Standardise column names", True)
        opts["strip"] = st.checkbox("Trim whitespace in text", True)
        opts["dupes"] = st.checkbox("Remove duplicate rows", True)
    with st.expander("Missing values", expanded=True):
        opts["col_thresh"] = st.slider("Drop columns that are missing over (%)", 10, 100, 100, 5)
        opts["num_na"] = st.selectbox("Numbers", ["Keep", "Drop rows", "Mean", "Median", "Zero"], index=3)
        opts["cat_na"] = st.selectbox("Text", ["Keep", "Drop rows", "Mode", "Unknown"], index=2)
    with st.expander("Outliers"):
        opts["outlier"] = st.selectbox("Action", ["Off", "Clip", "Remove rows"])
        opts["iqr_k"] = st.slider("IQR multiplier", 1.0, 3.0, 1.5, 0.1)
        names = tidy_names(raw.columns) if opts["tidy"] else raw.columns
        num_choices = [n for n, t in zip(names, raw.dtypes) if pd.api.types.is_numeric_dtype(t)]
        opts["outlier_cols"] = st.multiselect("Apply to columns", num_choices)

df, log = clean_data(raw, opts)
nums = df.select_dtypes(include=np.number).columns.tolist()
cats = [c for c in df.columns if c not in nums]
q_raw, q_new = quality(raw), quality(df)
s_raw, s_new = np.mean(list(q_raw.values())), np.mean(list(q_new.values()))

# --------------------------------------------------------------------------
# Hero
# --------------------------------------------------------------------------
st.markdown(
    f'<div class="hero"><h1>Data Workbench</h1>'
    f'<p>Set your cleaning rules on the left, check how the quality score moves, then explore the result in charts.</p>'
    f'<span class="chip">{source}</span><span class="chip">{len(df):,} rows × {df.shape[1]} columns</span></div>',
    unsafe_allow_html=True,
)

left, *right = st.columns([1.5, 1, 1, 1], gap="medium")
gain = s_new - s_raw
left.markdown(
    f'<div class="card"><div class="muted">Data quality score</div>'
    f'<div class="score"><span class="was">{s_raw:.0f}</span><span class="arrow">→</span>'
    f'<span class="now">{s_new:.0f}</span><small>/ 100</small></div>'
    f'<div class="bar"><span class="fill" style="width:{s_new:.1f}%"></span>'
    f'<span class="tick" style="left:{s_raw:.1f}%"></span></div>'
    f'<div class="muted">{"+" if gain >= 0 else ""}{gain:.1f} points after cleaning. Amber marker shows the raw score.</div></div>',
    unsafe_allow_html=True,
)
for col, name in zip(right, q_new):
    col.markdown(compare(name, q_raw[name], q_new[name], lower_better=False, fmt="{:.1f}%"), unsafe_allow_html=True)

st.write("")
tab_data, tab_log, tab_charts, tab_export = st.tabs(["Data", "Cleaning log", "Charts", "Export"])

# ---- Data -----------------------------------------------------------------
with tab_data:
    k = st.columns(4)
    k[0].markdown(kpi("Rows", f"{len(raw):,}"), unsafe_allow_html=True)
    k[1].markdown(kpi("Columns", raw.shape[1]), unsafe_allow_html=True)
    k[2].markdown(kpi("Missing cells", f"{int(raw.isna().sum().sum()):,}"), unsafe_allow_html=True)
    k[3].markdown(kpi("Duplicate rows", int(raw.duplicated().sum())), unsafe_allow_html=True)
    st.write("")
    st.markdown("##### Raw data")
    st.dataframe(raw.head(200), use_container_width=True, height=320)
    a, b = st.columns([1, 2])
    a.markdown("##### Column types")
    a.dataframe(raw.dtypes.astype(str).rename("type"), use_container_width=True)
    b.markdown("##### Summary statistics")
    b.dataframe(raw.describe(include="all").T, use_container_width=True)

# ---- Cleaning log ---------------------------------------------------------
with tab_log:
    k = st.columns(4)
    k[0].markdown(compare("Rows", len(raw), len(df)), unsafe_allow_html=True)
    k[1].markdown(compare("Columns", raw.shape[1], df.shape[1]), unsafe_allow_html=True)
    k[2].markdown(compare("Missing cells", raw.isna().sum().sum(), df.isna().sum().sum(), True), unsafe_allow_html=True)
    k[3].markdown(compare("Duplicate rows", raw.duplicated().sum(), df.duplicated().sum(), True), unsafe_allow_html=True)
    st.write("")
    a, b = st.columns([1, 1.4], gap="large")
    with a:
        st.markdown("##### What changed")
        if log:
            st.markdown("".join(f'<div class="step">{item}</div>' for item in log), unsafe_allow_html=True)
        else:
            st.info("Nothing applied yet. Turn on a cleaning rule in the sidebar.")
    with b:
        st.markdown("##### Missing values by column")
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=False)
        for ax, data, title, colour in [(axes[0], raw, "Before", AMBER), (axes[1], df, "After", TEAL)]:
            miss = data.isna().sum()
            miss = miss[miss > 0].sort_values(ascending=False)
            if miss.empty:
                ax.text(0.5, 0.5, "No missing values", ha="center", va="center", color=MUTED)
                ax.set_xticks([]); ax.set_yticks([])
            else:
                sns.barplot(x=miss.values, y=miss.index.astype(str), ax=ax, color=colour)
            ax.set_title(title)
        show(fig)
    st.markdown("##### Cleaned data")
    st.dataframe(df.head(200), use_container_width=True, height=300)

# ---- Charts ---------------------------------------------------------------
with tab_charts:
    if df.empty:
        st.warning("The cleaned dataset has no rows. Loosen the cleaning rules in the sidebar.")
    else:
        ctrl, plot = st.columns([1, 3], gap="large")
        with ctrl:
            chart = st.selectbox("Chart", ["Histogram", "Box plot", "Scatter plot", "Category counts",
                                           "Correlation heatmap", "All distributions", "Pair plot"])
            if chart == "Histogram" and nums:
                col = st.selectbox("Column", nums)
                bins = st.slider("Bins", 5, 100, 30)
                kde = st.checkbox("Density curve", True)
            elif chart == "Box plot" and nums:
                y = st.selectbox("Numeric column", nums)
                grp = st.selectbox("Group by", ["None"] + [c for c in cats if df[c].nunique() <= 20])
            elif chart == "Scatter plot" and len(nums) >= 2:
                x = st.selectbox("X axis", nums, index=0)
                y = st.selectbox("Y axis", nums, index=1)
                hue = st.selectbox("Colour by", ["None"] + [c for c in cats if df[c].nunique() <= 15])
                reg = st.checkbox("Trend line")
            elif chart == "Category counts" and cats:
                col = st.selectbox("Column", cats)
                top_n = st.slider("Top categories", 3, 30, 10)
            elif chart == "Correlation heatmap":
                method = st.radio("Method", ["pearson", "spearman", "kendall"])
            elif chart == "Pair plot":
                chosen = st.multiselect("Columns (max 5)", nums, default=nums[:3], max_selections=5)

        with plot:
            if chart in ("Histogram", "Box plot", "All distributions") and not nums:
                st.info("This chart needs a numeric column.")
            elif chart == "Scatter plot" and len(nums) < 2:
                st.info("This chart needs at least two numeric columns.")
            elif chart == "Category counts" and not cats:
                st.info("This chart needs a text column.")
            elif chart in ("Correlation heatmap", "Pair plot") and len(nums) < 2:
                st.info("This chart needs at least two numeric columns.")
            elif chart == "Histogram":
                fig, ax = plt.subplots(figsize=(9, 5))
                sns.histplot(df[col], bins=bins, kde=kde, ax=ax, color=TEAL, edgecolor=PANEL)
                ax.set_title(f"Distribution of {col}")
                show(fig)
            elif chart == "Box plot":
                fig, ax = plt.subplots(figsize=(9, 5))
                if grp == "None":
                    sns.boxplot(y=df[y], ax=ax, color=BLUE, linecolor=TEXT)
                else:
                    sns.boxplot(data=df, x=grp, y=y, ax=ax, palette=PALETTE, hue=grp, legend=False)
                    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
                ax.set_title(f"Spread of {y}")
                show(fig)
            elif chart == "Scatter plot":
                fig, ax = plt.subplots(figsize=(9, 5.5))
                sns.scatterplot(data=df, x=x, y=y, hue=None if hue == "None" else hue, ax=ax, alpha=0.75, s=40)
                if reg:
                    sns.regplot(data=df, x=x, y=y, scatter=False, ax=ax, color=AMBER)
                ax.set_title(f"{y} vs {x}")
                show(fig)
            elif chart == "Category counts":
                counts = df[col].value_counts().head(top_n)
                fig, ax = plt.subplots(figsize=(9, 5))
                sns.barplot(x=counts.index.astype(str), y=counts.values, ax=ax, color=TEAL)
                plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
                ax.set_ylabel("Count")
                ax.set_title(f"Most common values in {col}")
                show(fig)
            elif chart == "Correlation heatmap":
                corr = df[nums].corr(method=method)
                fig, ax = plt.subplots(figsize=(8, 6.5))
                cmap = sns.diverging_palette(250, 15, s=80, l=45, n=9, center="dark", as_cmap=True)
                sns.heatmap(corr, mask=np.triu(np.ones_like(corr, dtype=bool)), annot=True, fmt=".2f",
                            cmap=cmap, vmin=-1, vmax=1, square=True, linewidths=2, linecolor=PANEL,
                            cbar_kws={"shrink": 0.7}, ax=ax)
                ax.set_title(f"{method.title()} correlation")
                show(fig)
            elif chart == "All distributions":
                cols_ = nums[:12]
                n_rows = math.ceil(len(cols_) / 3)
                fig, axes = plt.subplots(n_rows, 3, figsize=(11, 2.8 * n_rows), squeeze=False)
                for i, ax in enumerate(axes.flat):
                    if i < len(cols_):
                        sns.histplot(df[cols_[i]], bins=25, ax=ax, color=PALETTE[i % len(PALETTE)], edgecolor=PANEL)
                        ax.set_title(cols_[i]); ax.set_xlabel(""); ax.set_ylabel("")
                    else:
                        ax.axis("off")
                show(fig)
            elif chart == "Pair plot":
                if len(chosen) < 2:
                    st.info("Pick at least two columns.")
                else:
                    g = sns.pairplot(df[chosen].sample(min(len(df), 500), random_state=0), corner=True,
                                     diag_kind="kde", plot_kws={"alpha": 0.6, "s": 18, "color": TEAL},
                                     diag_kws={"color": TEAL})
                    show(g.figure)

# ---- Export ---------------------------------------------------------------
with tab_export:
    st.markdown(f"##### Your cleaned dataset has {len(df):,} rows and {df.shape[1]} columns")
    st.write(f"Quality score: {s_raw:.0f} before, {s_new:.0f} after.")
    c1, c2, _ = st.columns([1, 1, 2])
    c1.download_button("Download cleaned CSV", df.to_csv(index=False).encode("utf-8"),
                       file_name="cleaned_data.csv", mime="text/csv")
    c2.download_button("Download cleaning log", "\n".join(f"- {i}" for i in log).encode("utf-8"),
                       file_name="cleaning_log.txt", mime="text/plain")
