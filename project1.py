import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from io import StringIO, BytesIO

# ML fallback imports (kept for completeness, though not used in the final response logic provided)
try:
    from sklearn.linear_model import LinearRegression

    SKLEARN_OK = True
except Exception:
    SKLEARN_OK = False

# Wordcloud removed
WORDCLOUD_OK = False

# --- UI ENHANCEMENT 1: Page
st.set_page_config(page_title="Startup Funding — Project 1 (Advanced)", layout="wide", initial_sidebar_state="expanded")

# --- UI ENHANCEMENT 2: DARK THEME CSS (glassmorphism, gradient headings, cards, hover effects) ---
DARK_CSS = """
<style>
:root{
  --card-bg: rgba(255,255,255,0.04);
  --card-border: rgba(255,255,255,0.06);
  --muted: rgba(255,255,255,0.7);
  --accent: #36b1ff;
  --bg-dark: #071025;
  --bg-mid: #0b1220;
  --text-light: #e6eef8;
  --text-muted: #9fb7d8;
  --gradient-blue: linear-gradient(90deg, #4facfe, #00f2fe);
}

/* page background */
[data-testid="stApp"] {
  background: linear-gradient(180deg, var(--bg-dark) 0%, var(--bg-mid) 100%);
  color: var(--text-light);
}

/* main container cards - adds the glass-like effect */
.section-card {
  background: var(--card-bg);
  padding: 20px; /* Slightly more padding */
  border-radius: 16px; /* Slightly larger radius */
  border: 1px solid var(--card-border);
  box-shadow: 0 8px 30px rgba(2,6,23,0.7); /* Stronger shadow */
  margin-bottom: 25px; /* More vertical separation */
  transition: all 0.3s ease-in-out;
}
.section-card:hover {
    border-color: rgba(255,255,255,0.15);
}


/* metric cards */
div[data-testid="stMetric"] {
  background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01));
  padding: 18px !important;
  border-radius: 12px !important;
  border: 1px solid var(--card-border) !important;
  box-shadow: 0 4px 15px rgba(2,6,23,0.4);
}
div[data-testid="stMetric"] label p { /* Metric label */
    color: var(--text-muted);
    font-size: 14px;
    font-weight: 500;
}
div[data-testid="stMetric"] div > div:first-child p { /* Metric value */
    font-weight: 700;
    font-size: 24px;
    color: var(--accent);
}

/* nice tab style */
.stTabs [data-baseweb="tab-list"] button {
  font-weight: 700 !important;
  color: var(--text-muted) !important;
  transition: all 0.2s;
}
.stTabs [data-baseweb="tab-list"] button[aria-selected="true"] {
  background: linear-gradient(90deg,#2b7cff,#00e5ff) !important;
  color: var(--bg-dark) !important; /* Dark text on bright tab */
  border-radius: 10px !important;
  box-shadow: 0 2px 10px rgba(0, 229, 255, 0.3);
}

/* table hover */
.stDataFrame tbody tr:hover { 
    background-color: rgba(55, 152, 255, 0.1) !important; 
    transition: background-color 0.2s;
}

/* badges (used for sectors/titles) */
.badge { 
    padding:6px 10px; 
    border-radius:999px; 
    font-size:12px; 
    color:white; 
    display:inline-block; 
    margin-right:8px;
    font-weight: 600;
    text-transform: uppercase;
}

/* header with gradient effect */
.header-gradient {
  font-size:42px; /* Slightly larger */
  font-weight:800;
  background: var(--gradient-blue);
  -webkit-background-clip: text; 
  color:transparent;
  margin-bottom: 0;
}

/* Sub-headers inside cards */
h3 {
    border-left: 4px solid var(--accent);
    padding-left: 10px;
    margin-top: 15px;
    margin-bottom: 15px;
    color: var(--text-light);
}
h4 {
    color: #00f2fe; /* Light cyan for titles */
    margin-top: 10px;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #020918 0%, #071025 100%);
    border-right: 2px solid #00f2fe; /* Accent border */
}
.stSelectbox, .stSlider, .stNumberInput {
    padding-top: 5px;
    padding-bottom: 5px;
}
.stButton>button {
    background-color: #00f2fe;
    color: var(--bg-dark);
    font-weight: 700;
    border-radius: 8px;
    border: none;
    box-shadow: 0 4px 10px rgba(0, 242, 254, 0.3);
    transition: all 0.2s;
}
.stButton>button:hover {
    background-color: #4facfe;
    color: white;
}
</style>
"""

st.markdown(DARK_CSS, unsafe_allow_html=True)

# --- decorative main header ---
st.markdown("""
<div class='section-card' style='margin-bottom: 30px; padding: 25px; background: rgba(255,255,255,0.06);'>
  <div style='display:flex;align-items:center;gap:20px'>
    <div style='flex:1'>
      <div class='header-gradient'>🚀 Startup Funding Dashboard</div>
      <div style='color:var(--text-muted);margin-top:8px; font-size: 16px;'>
        Advanced analytics for your funding dataset.
      </div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)


# ------------------------------
# Helper functions (No changes needed here)
# ------------------------------
def standardize_columns(df):
    rename_map = {
        "Startup Name": "startup",
        "Founded Year": "year",
        "Headquarters": "city",
        "Location (Locality)": "locality",
        "Sector/Industry": "sector",
        "Total Funding (INR)": "amount",
        "Round Type": "round_type",
        "Investor/s (Proxy)": "investors"
    }
    df = df.rename(columns={c: c.strip() for c in df.columns})
    rename_map = {k: v for k, v in rename_map.items() if k in df.columns}
    df = df.rename(columns=rename_map)
    return df


def clean_amount_series(s):
    return (
        s.astype(str)
        .str.replace("₹", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.replace("INR", "", regex=False)
        .str.strip()
    )


def df_to_csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8")


# Splits the comma-separated investor string, explodes the list into individual rows,
# strips whitespace, and returns sorted unique names.
def extract_investor_list(df):
    inv_series = (
        df.get("investors", pd.Series([], dtype=str))
        .fillna("")
        .astype(str)
        .str.split(",")
        .explode()
        .str.strip()
    )
    inv_series = inv_series[inv_series != ""]
    return sorted(inv_series.unique())


# Applies a custom function to split, strip, and check for an exact match within the investor list,
# preventing incorrect substring matches (e.g., matching "Capital" inside "Global Capital")
def safe_contains(series, pat):
    pat_str = str(pat).strip()
    if not pat_str:
        return pd.Series([False] * len(series))

    def check_investors(investor_str):
        if pd.isna(investor_str) or not investor_str:
            return False
        investors = [inv.strip() for inv in investor_str.split(',')]
        return pat_str in investors

    return series.apply(check_investors)


# ------------------------------
# Load & prepare data (No changes needed here)
# ------------------------------
@st.cache_data(show_spinner=False)
def load_data(path="project.csv"):
    raw = pd.read_csv(path)
    df = standardize_columns(raw)

    if "amount" in df.columns:
        df["amount"] = clean_amount_series(df["amount"])
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0)
    else:
        df["amount"] = 0

    if "year" in df.columns:
        df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    else:
        df["year"] = pd.NA

    df["startup"] = df.get("startup", pd.Series([""] * len(df))).astype(str)
    df["city"] = df.get("city", pd.Series([""] * len(df))).astype(str)
    df["sector"] = df.get("sector", pd.Series([""] * len(df))).astype(str)
    df["investors"] = df.get("investors", pd.Series([""] * len(df))).astype(str)

    df["sector"] = df["sector"].str.title().str.strip()

    def is_valid_sector(s):
        s = str(s).strip()
        if not s:
            return False
        return not s.replace(".", "", 1).isdigit()

    df = df[df["sector"].apply(is_valid_sector)]

    return df


try:
    df = load_data("project.csv")
except Exception as e:
    st.error(f"Could not load project.csv: {e}")
    st.stop()

st.session_state.setdefault("raw_df", df.copy())
st.session_state.setdefault("working_df", df.copy())
working_df = st.session_state["working_df"]


# ------------------------------
# Aggregations for business recommendation (No changes needed here)
# ------------------------------
@st.cache_data
def sector_summary(df):
    s = (
        df.groupby("sector")["amount"]
        .agg(["sum", "mean", "min", "max", "count"])
        .rename(columns={"sum": "total_funding", "mean": "avg_funding", "count": "deals"})
        .reset_index()
    )

    uniq = df.groupby("sector")["startup"].nunique().reset_index()
    uniq = uniq.rename(columns={"startup": "unique_startups"})
    s = s.merge(uniq, on="sector", how="left")

    if "year" in df.columns and df["year"].notna().any():
        years = sorted([int(y) for y in df["year"].dropna().unique()])
        if len(years) >= 2:
            last_year = years[-1]
            recent = (
                df[df["year"] >= last_year - 1]
                .groupby("sector")["amount"]
                .sum()
                .reset_index()
                .rename(columns={"amount": "recent_funding"})
            )
            s = s.merge(recent, on="sector", how="left")
            s["recent_funding"] = s["recent_funding"].fillna(0)
        else:
            s["recent_funding"] = 0
    else:
        s["recent_funding"] = 0

    return s.fillna(0)


@st.cache_data
def sector_city_breakdown(df):
    records = {}
    for sector, grp in df.groupby("sector"):
        by_city = grp.groupby("city")["amount"].sum().reset_index().sort_values("amount", ascending=False)
        records[sector] = by_city
    return records


sector_stats = sector_summary(working_df)
sector_city = sector_city_breakdown(working_df)


# ------------------------------
# Recommendation logic (No changes needed here)
# ------------------------------
def recommend_businesses(budget, preferred_sector=None, preferred_city=None, top_n=5):
    results = []

    W_fit = 0.45
    W_demand = 0.25
    W_growth = 0.15
    W_competition = 0.15

    for _, row in sector_stats.iterrows():
        sector = row["sector"]
        avg_f = float(row["avg_funding"])
        min_f = float(row["min"])
        max_f = float(row["max"])
        total = float(row["total_funding"])
        unique = float(row["unique_startups"])
        deals = float(row["deals"])
        recent = float(row["recent_funding"])

        if budget <= 0:
            fit_score = 0
        else:
            if avg_f == 0:
                fit_score = 0.2
            else:
                ratio = min(budget / avg_f, 10)
                fit_score = np.tanh(np.log1p(ratio))
                fit_score = float(np.clip(fit_score, 0, 1))

        demand_score = np.tanh(np.log1p(unique + deals))
        growth_score = float(np.clip((recent / total) if total > 0 else 0, 0, 1))
        competition_score = float(np.clip(1 - np.tanh(np.log1p(unique)), 0, 1))

        score = (
                W_fit * fit_score
                + W_demand * demand_score
                + W_growth * growth_score
                + W_competition * competition_score
        )

        city_df = sector_city.get(sector, pd.DataFrame(columns=["city", "amount"]))
        top_cities = city_df.head(5).to_dict(orient="records")

        if preferred_sector and preferred_sector.lower() == sector.lower():
            score *= 1.08

        suggested_min = int(min_f) if min_f > 0 else int(avg_f * 0.5)
        suggested_max = int(max_f) if max_f > 0 else int(avg_f * 1.5)

        results.append({
            "sector": sector,
            "score": float(score),
            "fit_score": float(fit_score),
            "demand_score": float(demand_score),
            "growth_score": float(growth_score),
            "competition_score": float(competition_score),
            "suggested_min": suggested_min,
            "suggested_max": suggested_max,
            "unique_startups": int(unique),
            "deals": int(deals),
            "top_cities": top_cities
        })

    results = [r for r in results if r["sector"].strip() != ""]
    results = sorted(results, key=lambda x: x["score"], reverse=True)
    return results[:top_n], results


# --- Helper for custom colored badges ---
def color_for_page(page_name):
    # Map pages to hex colors for sidebar title styling
    colors = {
        "Overview": "#00f2fe", "Startups": "#ab47bc", "Investors": "#66bb6a",
        "Investor Analysis": "#66bb6a", "Sectors": "#ff9800", "Cities": "#29b6f6",
        "Investor Comparison": "#7c4dff", "Trends": "#1976d2", "Business Recommendation": "#4caf50",
        "Data & Tools": "#009688"
    }
    return colors.get(page_name, "#FFFFFF")


# ------------------------------
# Sidebar Navigation (UI Enhancement 2: Styled Sidebar)
# ------------------------------
page_color = color_for_page(st.session_state.get('page', "Overview"))
st.sidebar.markdown(f"<h1 style='color:{page_color};'>🚀 Funding Tracker</h1>", unsafe_allow_html=True)

# Use st.session_state to track the current page, ensuring the sidebar reflects the current state
if 'page' not in st.session_state:
    st.session_state['page'] = "Overview"

page = st.sidebar.radio("Navigate", [
    "Overview",
    "Startups",
    "Investors",
    "Investor Analysis",
    "Sectors",
    "Cities",
    "Investor Comparison",
    "Trends",
    "Business Recommendation",
    "Data & Tools"
], index=[
    "Overview", "Startups", "Investors", "Investor Analysis", "Sectors", "Cities",
    "Investor Comparison", "Trends", "Business Recommendation", "Data & Tools"
].index(st.session_state['page']), key='page_radio')
st.session_state['page'] = page

# ------------------------------
# PAGES (UI Enhancements applied to each section)
# ------------------------------

if page == "Overview":
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.markdown("<h2 style='color:#00f2fe;'>📊 Ecosystem Overview</h2>", unsafe_allow_html=True)

    total_funding = working_df["amount"].sum()
    total_startups = working_df["startup"].nunique()
    total_deals = len(working_df)
    unique_investors = len(extract_investor_list(working_df))
    sector_count = working_df["sector"].nunique()
    top_sector = working_df.groupby("sector")["amount"].sum().idxmax()

    # UI Enhancement 3: Use metrics in columns for quick summary
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Funding (INR)", f"₹{int(total_funding):,}")
    col2.metric("Total Startups", total_startups)
    col3.metric("Total Deals", total_deals)
    col4.metric("Unique Investors", unique_investors)
    col5.metric("Total Sectors", sector_count)

    st.metric("Most Funded Sector", top_sector)

    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)

    # UI Enhancement 4: Use tabs for organized view
    trend_tab, sector_tab = st.tabs(["📈 Funding Trend (YoY)", "🏭 Top Sectors"])

    with trend_tab:
        st.subheader("Funding Growth Over Time (Year-on-Year %)")

        yearly = (
            working_df.groupby("year")["amount"]
            .sum()
            .reset_index()
            .sort_values("year")
        )
        yearly["growth_%"] = yearly["amount"].pct_change() * 100

        st.plotly_chart(px.line(yearly, x="year", y="amount", markers=True,
                                title="Total Funding Over Time (INR)"), use_container_width=True)
        st.dataframe(yearly.style.format({'amount': '₹{:,.0f}', 'growth_%': '{:.2f}%'}), use_container_width=True,
                     height=200)

    with sector_tab:
        sec = (
            working_df.groupby("sector")["amount"]
            .sum()
            .reset_index()
            .sort_values("amount", ascending=False)
            .head(15)  # Show top 15 for better context
        )
        st.subheader("Top 15 Funded Sectors")
        st.plotly_chart(px.bar(sec, x="sector", y="amount", text="amount",
                               title="Funding Distribution by Sector"), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


elif page == "Startups":
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.markdown("<h2 style='color:#d4a8ff;'>🚀 Startup Deep Dive</h2>", unsafe_allow_html=True)
    selected = st.selectbox("Select Startup", sorted(working_df["startup"].unique()))

    data = working_df[working_df["startup"] == selected]

    # 🐞 FIX IMPLEMENTATION: Remove the first row (index 0)
    if not data.empty and len(data) > 1:
        data = data.iloc[1:]
    elif not data.empty and len(data) == 1:
        # If there's only one row, display it
        pass

    st.markdown(f"### Funding Rounds for **{selected}**")
    st.dataframe(data, use_container_width=True)

    if "round_type" in data.columns and not data.empty:
        st.subheader("Funding by Round Type")
        st.plotly_chart(px.bar(data, x="round_type", y="amount",
                               title=f"Funding Amounts by Round Type for {selected}"), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

elif page == "Investors":
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.markdown("<h2 style='color:#9fe6a8;'>💼 Investor Portfolio</h2>", unsafe_allow_html=True)

    investors = extract_investor_list(working_df)
    investor = st.selectbox("Select Investor", ["-- choose --"] + investors)

    if investor != "-- choose --":
        data = working_df[safe_contains(working_df["investors"], investor)]

        col_m1, col_m2 = st.columns(2)
        col_m1.metric("Total Investment", f"₹{data['amount'].sum():,.0f}")
        col_m2.metric("Total Deals", len(data))

        st.markdown("### Deals by Investor")
        st.dataframe(data, use_container_width=True)

        sec = data.groupby("sector")["amount"].sum().reset_index()
        st.subheader("Sector Allocation")
        st.plotly_chart(px.pie(sec, names="sector", values="amount",
                               title=f"Sector Allocation for {investor}"), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

elif page == "Investor Analysis":
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.markdown("<h2 style='color:#9fe6a8;'>📈 Investor Performance</h2>", unsafe_allow_html=True)

    inv_list = extract_investor_list(working_df)
    sel_inv = st.selectbox("Select Investor", ["-- choose --"] + inv_list)

    if sel_inv != "-- choose --":
        df_inv = working_df[safe_contains(working_df["investors"], sel_inv)]

        st.markdown(f"### Deals by **{sel_inv}**")
        st.dataframe(df_inv, use_container_width=True)

        bar = df_inv.groupby("sector")["amount"].sum().reset_index()
        st.subheader("Funding by Sector")
        st.plotly_chart(px.bar(bar, x="sector", y="amount",
                               title=f"Funding by Sector for {sel_inv}"), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

elif page == "Sectors":
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.markdown("<h2 style='color:#ffc58a;'>🏭 Sector Investment Breakdown</h2>", unsafe_allow_html=True)

    clean_sectors = sorted([s for s in working_df["sector"].unique() if s.strip() != ""])
    sector = st.selectbox("Select Sector", ["-- choose --"] + clean_sectors)

    if sector != "-- choose --":
        data = working_df[working_df["sector"] == sector]

        summary = (
            data.groupby("startup")
            .agg(
                total_funding=("amount", "sum"),
                years=("year", lambda x: ", ".join(sorted({str(int(y)) for y in x if pd.notna(y)})))
            )
            .reset_index()
            .sort_values("total_funding", ascending=False)
        )

        col_s1, col_s2, col_s3 = st.columns(3)
        col_s1.metric("Total Funding in Sector", f"₹{data['amount'].sum():,.0f}")
        col_s2.metric("Total Startups in Sector", data['startup'].nunique())
        col_s3.metric("Total Deals", len(data))

        st.markdown(f"### Top Funded Startups in **{sector}**")
        st.dataframe(summary.style.format({'total_funding': '₹{:,.0f}'}), use_container_width=True)
        st.plotly_chart(px.bar(summary.head(10), x="startup", y="total_funding",
                               title=f"Top 10 Startups by Funding in {sector}"), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

elif page == "Cities":
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.markdown("<h2 style='color:#8fd9ff;'>📍 City Investment Hubs</h2>", unsafe_allow_html=True)

    cities = sorted(working_df["city"].dropna().unique())
    city = st.selectbox("Select City", ["-- choose --"] + cities)

    if city != "-- choose --":
        df_city = working_df[working_df["city"] == city]

        total_funding = df_city["amount"].sum()
        total_startups = df_city["startup"].nunique()
        total_deals = len(df_city)

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Funding", f"₹{int(total_funding):,}")
        c2.metric("Total Startups", total_startups)
        c3.metric("Total Deals", total_deals)

        # UI Enhancement 5: Use tabs to separate tables and trends
        top_tab, trend_tab = st.tabs(["Top Startups", "Funding Trend"])

        with top_tab:
            top = df_city.groupby("startup")["amount"].sum().reset_index().sort_values("amount", ascending=False)
            st.markdown(f"### Top Funded Startups in **{city}**")
            st.dataframe(top.style.format({'amount': '₹{:,.0f}'}), use_container_width=True)

        with trend_tab:
            trend = df_city.groupby("year")["amount"].sum().reset_index()
            st.subheader("Funding Trend Over Years")
            st.plotly_chart(px.line(trend, x="year", y="amount", title=f"Funding Trend in {city}"),
                            use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

elif page == "Investor Comparison":
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.markdown("<h2 style='color:#d9b8ff;'>⚔️ Compare Investor Portfolios</h2>", unsafe_allow_html=True)

    inv_list = extract_investor_list(working_df)

    col_i1, col_i2 = st.columns(2)
    inv1 = col_i1.selectbox("Investor 1", ["-- choose --"] + inv_list)
    inv2 = col_i2.selectbox("Investor 2", ["-- choose --"] + inv_list)

    if inv1 != "-- choose --" and inv2 != "-- choose --":
        df1 = working_df[safe_contains(working_df["investors"], inv1)]
        df2 = working_df[safe_contains(working_df["investors"], inv2)]

        c1, c2 = st.columns(2)
        c1.metric(f"Total Funded by {inv1}", f"₹{df1['amount'].sum():,.0f}")
        c2.metric(f"Total Funded by {inv2}", f"₹{df2['amount'].sum():,.0f}")

        st.markdown("<hr style='border-top: 1px solid rgba(255,255,255,0.1); margin: 20px 0;'>", unsafe_allow_html=True)

        st.subheader("Sector Investment Comparison")
        sec1 = df1.groupby("sector")["amount"].sum().reset_index()
        sec2 = df2.groupby("sector")["amount"].sum().reset_index()

        colA, colB = st.columns(2)
        colA.markdown(f"#### **{inv1}** Sector Distribution")
        colA.plotly_chart(px.pie(sec1, names="sector", values="amount", title=inv1), use_container_width=True)

        colB.markdown(f"#### **{inv2}** Sector Distribution")
        colB.plotly_chart(px.pie(sec2, names="sector", values="amount", title=inv2), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

elif page == "Trends":
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.markdown("<h2 style='color:#8fd9ff;'>📈 Funding Trends over Years</h2>", unsafe_allow_html=True)

    yearly = (
        working_df.groupby("year")
        .agg(
            total_funding=("amount", "sum"),
            deal_count=("startup", "count"),
            avg_funding=("amount", "mean"),
        )
        .reset_index()
        .sort_values("year")
    )

    st.dataframe(yearly.style.format({'total_funding': '₹{:,.0f}', 'avg_funding': '₹{:,.0f}'}),
                 use_container_width=True)

    fund_tab, deal_tab, avg_tab = st.tabs(["Total Funding", "Deal Count", "Average Funding"])

    with fund_tab:
        st.plotly_chart(px.line(yearly, x="year", y="total_funding", markers=True,
                                title="Total Funding by Year"), use_container_width=True)
    with deal_tab:
        st.plotly_chart(px.bar(yearly, x="year", y="deal_count",
                               title="Total Deals by Year"), use_container_width=True)
    with avg_tab:
        st.plotly_chart(px.line(yearly, x="year", y="avg_funding", markers=True,
                                title="Average Funding per Deal by Year"), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


elif page == "Business Recommendation":
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.markdown("<h2 style='color:#a8ffd9;'>💡 Business Recommendation Engine</h2>", unsafe_allow_html=True)

    with st.expander("🛠 Set Recommendation Parameters", expanded=True):
        col_b1, col_b2, col_b3 = st.columns(3)
        default_budget = int(np.median(working_df["amount"]))
        budget = col_b1.number_input("Available Budget (₹)", min_value=0, value=default_budget, step=10000)

        clean_sectors = sorted([
            s for s in sector_stats["sector"].astype(str).unique()
            if s.strip() != "" and not s.replace(".", "", 1).isdigit()
        ])

        preferred_sector = col_b2.selectbox("Preferred Sector (optional)", ["-- any --"] + clean_sectors)
        if preferred_sector == "-- any --":
            preferred_sector = None

        cities = sorted(working_df["city"].dropna().unique())
        preferred_city = col_b3.selectbox("Preferred City (optional)", ["-- any --"] + cities)
        if preferred_city == "-- any --":
            preferred_city = None

        top_k = st.slider("Number of recommendations", 1, 10, 5)

        if st.button("🚀 Recommend Business Ideas"):
            st.session_state["show_recs"] = True
            st.session_state["recs_params"] = (budget, preferred_sector, preferred_city, top_k)

    st.markdown("</div>", unsafe_allow_html=True)  # End of parameter card

    if st.session_state.get("show_recs", False) and "recs_params" in st.session_state:

        budget, preferred_sector, preferred_city, top_k = st.session_state["recs_params"]

        recs, all_recs = recommend_businesses(
            budget=budget,
            preferred_sector=preferred_sector,
            preferred_city=preferred_city,
            top_n=top_k
        )

        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.subheader(f"Top {top_k} Recommendations for Budget ₹{budget:,}")

        out_rows = []

        for i, r in enumerate(recs, start=1):

            # --- Recommendation Card ---
            st.markdown(
                f"<div style='border: 1px solid #4caf50; border-radius: 12px; padding: 15px; margin-bottom: 15px; background: rgba(76, 175, 80, 0.05);'>",
                unsafe_allow_html=True)

            # UI Enhancement 6: Use columns for scores and main details for clarity
            col_rec1, col_rec2 = st.columns([3, 1])

            col_rec1.markdown(f"#### {i}. **{r['sector']}**")
            col_rec1.markdown(
                f"<p style='color:var(--text-muted);'>Suggested Funding Range: <span style='font-weight:700;'>₹{r['suggested_min']:,} — ₹{r['suggested_max']:,}</span></p>",
                unsafe_allow_html=True)
            col_rec1.markdown(
                f"<p style='font-size:12px; color:var(--text-muted);'>Deals: {r['deals']} | Unique Startups: {r['unique_startups']}</p>",
                unsafe_allow_html=True)

            col_rec2.markdown(
                f"<h3 style='margin:0; border-left: none; color:#4caf50;'>Score: **{r['score']:.3f}**</h3>",
                unsafe_allow_html=True)

            with st.expander(f"Details & Top Cities for {r['sector']}"):

                score_cols = st.columns(4)
                score_cols[0].metric("Funding Fit", f"{r['fit_score']:.3f}")
                score_cols[1].metric("Market Demand", f"{r['demand_score']:.3f}")
                score_cols[2].metric("Growth Potential", f"{r['growth_score']:.3f}")
                score_cols[3].metric("Competition", f"{r['competition_score']:.3f}")

                if r["top_cities"]:
                    st.subheader("Top Investment Hubs")
                    df_city = pd.DataFrame(r["top_cities"])
                    df_city["amount"] = df_city["amount"].apply(lambda x: f"₹{int(x):,}")
                    st.table(df_city)

            st.markdown("</div>", unsafe_allow_html=True)  # End of recommendation wrapper

            out_rows.append({
                "rank": i,
                "sector": r["sector"],
                "score": r["score"],
                "suggested_min": r['suggested_min'],
                "suggested_max": r['suggested_max'],
            })

        export_df = pd.DataFrame(out_rows)
        st.download_button("Download Recommendations CSV", df_to_csv_bytes(export_df),
                           "business_recommendations.csv")
        st.markdown("</div>", unsafe_allow_html=True)


elif page == "Data & Tools":
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.markdown("<h2 style='color:#9fe6ff;'>🛠 Data Management & Utilities</h2>", unsafe_allow_html=True)

    # UI Enhancement 7: Use tabs for Data & Tools section
    preview_tab, analyzer_tab, filter_tab, export_tab = st.tabs(
        ["Preview Data", "Column Analyzer", "Data Filter", "Export CSV"])

    with preview_tab:
        st.subheader("Full Dataset Preview")
        st.dataframe(working_df, use_container_width=True)

    with analyzer_tab:
        col = st.selectbox("Choose Column to Analyze", working_df.columns)
        st.write("### Column Info")
        col_type, col_unique = st.columns(2)
        col_type.write(f"**Data Type:** `{working_df[col].dtype}`")
        col_unique.write(f"**Unique Values:** `{working_df[col].nunique()}`")

        st.subheader(f"Value Counts for {col}")
        vc = working_df[col].value_counts().reset_index()
        if len(vc.columns) >= 2:
            vc.columns = [col, "Count"]
        st.dataframe(vc, use_container_width=True)

    with filter_tab:
        start_list = ["All"] + sorted(working_df["startup"].dropna().unique())
        city_list = ["All"] + sorted(working_df["city"].dropna().unique())
        sec_list = ["All"] + sorted(working_df["sector"].dropna().unique())

        c1, c2, c3 = st.columns(3)

        s_start = c1.selectbox("Filter by Startup", start_list)
        s_city = c2.selectbox("Filter by City", city_list)
        s_sec = c3.selectbox("Filter by Sector", sec_list)

        min_amt = int(working_df["amount"].min())
        max_amt = int(working_df["amount"].max())

        amt_range = st.slider("Funding Range (INR)", min_amt, max_amt, (min_amt, max_amt))

        filtered = working_df.copy()
        if s_start != "All":
            filtered = filtered[filtered["startup"] == s_start]
        if s_city != "All":
            filtered = filtered[filtered["city"] == s_city]
        if s_sec != "All":
            filtered = filtered[filtered["sector"] == s_sec]

        filtered = filtered[(filtered["amount"] >= amt_range[0]) & (filtered["amount"] <= amt_range[1])]

        st.subheader(f"Filtered Data ({len(filtered)} rows)")
        st.dataframe(filtered, use_container_width=True)
        st.download_button("Download Filtered CSV", df_to_csv_bytes(filtered), "filtered_data.csv")

    with export_tab:
        st.subheader("Export Cleaned Dataset")
        st.write("Download the full, cleaned dataset (after normalization of sectors and numeric values).")
        st.download_button("Download Cleaned CSV", df_to_csv_bytes(working_df), "cleaned_project.csv")

    st.markdown("</div>", unsafe_allow_html=True)