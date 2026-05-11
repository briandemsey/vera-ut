import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="VERA Utah -- EL Insight Dashboard",
    page_icon="🏔️",
    layout="wide",
    initial_sidebar_state="expanded",
)

UT_BLUE = "#002855"
UT_RED = "#CC0000"
UT_LIGHT_BLUE = "#4A90D9"
UT_GOLD = "#F0B323"
UT_GRAY = "#6C757D"
PALETTE = [UT_BLUE, UT_RED, UT_LIGHT_BLUE, UT_GOLD, UT_GRAY, "#2E8B57", "#FF6347"]

PASSWORD = "vera2026"

# ---------------------------------------------------------------------------
# Synthetic data generators
# ---------------------------------------------------------------------------

@st.cache_data
def build_district_data() -> pd.DataFrame:
    """Synthetic Utah district-level EL data aligned to real enrollment orders."""
    districts = [
        ("Granite", 10, 66000, 12876, 19.5),
        ("Salt Lake City", 11, 22800, 4516, 19.8),
        ("Ogden", 12, 11700, 2155, 18.4),
        ("Davis", 13, 73000, 5110, 7.0),
        ("Jordan", 14, 56000, 3920, 7.0),
        ("Canyons", 15, 34000, 2720, 8.0),
        ("Weber", 16, 32000, 2560, 8.0),
        ("Alpine", 17, 82000, 4100, 5.0),
        ("Provo", 18, 16500, 2475, 15.0),
        ("Nebo", 19, 33000, 1650, 5.0),
        ("Washington", 20, 36000, 1440, 4.0),
        ("Tooele", 21, 19500, 1170, 6.0),
        ("Logan", 22, 7500, 1125, 15.0),
        ("Box Elder", 23, 14000, 700, 5.0),
        ("Murray", 24, 6800, 816, 12.0),
        ("Park City", 25, 5200, 520, 10.0),
        ("Iron", 26, 10500, 420, 4.0),
        ("Cache", 27, 18000, 720, 4.0),
        ("Uintah", 28, 7700, 385, 5.0),
        ("Duchesne", 29, 4600, 230, 5.0),
        ("Carbon", 30, 3200, 192, 6.0),
        ("Emery", 31, 2200, 110, 5.0),
        ("Grand", 32, 1700, 119, 7.0),
        ("San Juan", 33, 3100, 186, 6.0),
        ("Sevier", 34, 4800, 192, 4.0),
        ("Millard", 35, 3400, 170, 5.0),
        ("Juab", 36, 3000, 120, 4.0),
        ("Sanpete", 37, 4700, 235, 5.0),
        ("Summit", 38, 7100, 497, 7.0),
        ("Wasatch", 39, 8000, 480, 6.0),
        ("South Sanpete", 40, 2800, 140, 5.0),
        ("North Sanpete", 41, 1900, 95, 5.0),
        ("Garfield", 42, 1200, 48, 4.0),
        ("Kane", 43, 1300, 52, 4.0),
        ("Wayne", 44, 600, 24, 4.0),
        ("Piute", 45, 400, 16, 4.0),
        ("Beaver", 46, 1800, 72, 4.0),
        ("Rich", 47, 500, 20, 4.0),
        ("Daggett", 48, 200, 8, 4.0),
        ("Tintic", 49, 500, 25, 5.0),
        ("Morgan", 50, 3700, 148, 4.0),
    ]
    df = pd.DataFrame(districts, columns=[
        "District", "Code", "Total_Enrollment", "EL_Count", "EL_Pct"
    ])
    rng = np.random.default_rng(42)
    df["Composite_Avg"] = np.round(rng.uniform(2.8, 4.8, len(df)), 1)
    df["Listening_Avg"] = np.round(df["Composite_Avg"] + rng.uniform(-0.3, 0.5, len(df)), 1)
    df["Speaking_Avg"] = np.round(df["Composite_Avg"] + rng.uniform(-0.5, 0.3, len(df)), 1)
    df["Reading_Avg"] = np.round(df["Composite_Avg"] + rng.uniform(-0.4, 0.4, len(df)), 1)
    df["Writing_Avg"] = np.round(df["Composite_Avg"] + rng.uniform(-0.6, 0.2, len(df)), 1)
    df["Exit_Pct"] = np.round(rng.uniform(5, 28, len(df)), 1)
    df["LTEL_Pct"] = np.round(rng.uniform(10, 45, len(df)), 1)
    df["RISE_Proficient_Pct"] = np.round(rng.uniform(8, 38, len(df)), 1)
    return df


@st.cache_data
def build_trend_data() -> pd.DataFrame:
    """State-level longitudinal EL metrics 2018-2025."""
    years = list(range(2018, 2026))
    rng = np.random.default_rng(7)
    el_counts = [38000, 40500, 42000, 43800, 46200, 49000, 52000, 54000]
    composites = [3.1, 3.2, 3.15, 3.0, 3.25, 3.3, 3.35, 3.4]
    exit_rates = [12.0, 13.1, 12.5, 10.2, 13.8, 14.5, 15.0, 15.8]
    rise_prof = [14.0, 15.2, 15.8, 13.0, 16.5, 17.8, 18.5, 19.2]
    rows = []
    for i, y in enumerate(years):
        rows.append({
            "Year": y,
            "EL_Count": el_counts[i],
            "Composite_Avg": composites[i],
            "Exit_Rate": exit_rates[i],
            "RISE_Proficient_Pct": rise_prof[i],
            "EL_Pct_State": round(el_counts[i] / 585000 * 100, 1),
        })
    return pd.DataFrame(rows)


@st.cache_data
def build_access_domain_data() -> pd.DataFrame:
    """Synthetic WIDA ACCESS domain scores by grade band."""
    rng = np.random.default_rng(99)
    bands = ["K-2", "3-5", "6-8", "9-12"]
    domains = ["Listening", "Speaking", "Reading", "Writing"]
    rows = []
    for b in bands:
        for d in domains:
            base = rng.uniform(2.5, 4.5)
            rows.append({"Grade_Band": b, "Domain": d, "Avg_Score": round(base, 1)})
    return pd.DataFrame(rows)


@st.cache_data
def build_rise_data() -> pd.DataFrame:
    """RISE proficiency by subject -- EL vs non-EL."""
    subjects = ["ELA", "Math", "Science"]
    rows = []
    rng = np.random.default_rng(33)
    for s in subjects:
        non_el = round(rng.uniform(42, 55), 1)
        el = round(non_el - rng.uniform(28, 38), 1)
        rows.append({"Subject": s, "EL_Proficient_Pct": max(el, 5), "NonEL_Proficient_Pct": non_el})
    return pd.DataFrame(rows)


@st.cache_data
def build_language_data() -> pd.DataFrame:
    """Top home languages of Utah ELs."""
    langs = [
        ("Spanish", 39420, 73.0),
        ("Arabic", 2160, 4.0),
        ("Somali", 1620, 3.0),
        ("Portuguese", 1350, 2.5),
        ("Mandarin", 1080, 2.0),
        ("Vietnamese", 810, 1.5),
        ("Tongan", 756, 1.4),
        ("Samoan", 648, 1.2),
        ("Russian", 540, 1.0),
        ("Other", 5616, 10.4),
    ]
    return pd.DataFrame(langs, columns=["Language", "Count", "Pct"])


# ---------------------------------------------------------------------------
# Auth gate
# ---------------------------------------------------------------------------
def check_password() -> bool:
    if st.session_state.get("authenticated"):
        return True
    st.markdown(
        f"""
        <div style="text-align:center;padding:3rem 1rem 1rem 1rem;">
            <h1 style="color:{UT_BLUE};">🏔️ VERA Utah</h1>
            <p style="color:{UT_GRAY};font-size:1.1rem;">
                English Learner Insight Dashboard
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.form("login"):
        pwd = st.text_input("Password", type="password", placeholder="Enter password")
        submit = st.form_submit_button("Enter", use_container_width=True)
    if submit:
        if pwd == PASSWORD:
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Incorrect password.")
    return False


# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------
def inject_css():
    st.markdown(
        f"""
        <style>
        .main .block-container {{padding-top:1.5rem;}}
        [data-testid="stSidebar"] {{background-color:{UT_BLUE};}}
        [data-testid="stSidebar"] * {{color:#FFFFFF !important;}}
        [data-testid="stSidebar"] .stRadio label span {{color:#FFFFFF !important;}}
        h1, h2, h3 {{color:{UT_BLUE};}}
        .metric-card {{
            background:#FFFFFF;border-left:4px solid {UT_BLUE};
            border-radius:8px;padding:1.1rem 1.3rem;
            box-shadow:0 1px 4px rgba(0,0,0,0.08);margin-bottom:0.5rem;
        }}
        .metric-card .label {{font-size:0.85rem;color:{UT_GRAY};}}
        .metric-card .value {{font-size:1.7rem;font-weight:700;color:{UT_BLUE};}}
        </style>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str) -> str:
    return (
        f'<div class="metric-card">'
        f'<div class="label">{label}</div>'
        f'<div class="value">{value}</div></div>'
    )


# ===== PAGE FUNCTIONS ======================================================

def page_overview():
    st.title("Statewide Overview")
    st.caption("Synthetic demonstration data -- not for policy use")
    df = build_district_data()
    trend = build_trend_data()
    latest = trend.iloc[-1]

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(metric_card("Total EL Enrollment", f"{int(latest['EL_Count']):,}"), unsafe_allow_html=True)
    c2.markdown(metric_card("EL % of State", f"{latest['EL_Pct_State']}%"), unsafe_allow_html=True)
    c3.markdown(metric_card("Avg Composite (ACCESS)", f"{latest['Composite_Avg']}"), unsafe_allow_html=True)
    c4.markdown(metric_card("Exit Rate", f"{latest['Exit_Rate']}%"), unsafe_allow_html=True)

    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        fig = px.line(
            trend, x="Year", y="EL_Count",
            title="Utah EL Enrollment Growth",
            labels={"EL_Count": "EL Students"},
            color_discrete_sequence=[UT_BLUE],
        )
        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        fig2 = px.line(
            trend, x="Year", y="Exit_Rate",
            title="Statewide EL Exit Rate (%)",
            labels={"Exit_Rate": "Exit %"},
            color_discrete_sequence=[UT_RED],
        )
        fig2.update_layout(template="plotly_white")
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Top 10 Districts by EL Enrollment")
    top10 = df.nlargest(10, "EL_Count")[["District", "Code", "Total_Enrollment", "EL_Count", "EL_Pct"]]
    st.dataframe(top10.reset_index(drop=True), use_container_width=True, hide_index=True)


def page_access():
    st.title("WIDA ACCESS Performance")
    st.caption("4 domains -- Listening, Speaking, Reading, Writing | Exit: Composite >= 4.2 AND Speaking >= 3.5")
    df = build_district_data()
    domain_df = build_access_domain_data()

    st.subheader("Domain Averages by Grade Band")
    fig = px.bar(
        domain_df, x="Grade_Band", y="Avg_Score", color="Domain",
        barmode="group", color_discrete_sequence=PALETTE,
        title="Average WIDA ACCESS Domain Scores by Grade Band",
    )
    fig.add_hline(y=4.2, line_dash="dash", line_color=UT_RED, annotation_text="Exit composite (4.2)")
    fig.update_layout(template="plotly_white", yaxis_range=[0, 6])
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("District-Level Composite & Speaking Averages")
    sorted_df = df.nlargest(15, "EL_Count")
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(name="Composite", x=sorted_df["District"], y=sorted_df["Composite_Avg"], marker_color=UT_BLUE))
    fig2.add_trace(go.Bar(name="Speaking", x=sorted_df["District"], y=sorted_df["Speaking_Avg"], marker_color=UT_LIGHT_BLUE))
    fig2.add_hline(y=4.2, line_dash="dash", line_color=UT_RED, annotation_text="Composite exit (4.2)")
    fig2.add_hline(y=3.5, line_dash="dot", line_color=UT_GOLD, annotation_text="Speaking exit (3.5)")
    fig2.update_layout(barmode="group", template="plotly_white", title="Top 15 Districts -- Composite vs Speaking", yaxis_range=[0, 6])
    st.plotly_chart(fig2, use_container_width=True)

    with st.expander("Full District ACCESS Data"):
        view_cols = ["District", "Code", "EL_Count", "Composite_Avg", "Listening_Avg", "Speaking_Avg", "Reading_Avg", "Writing_Avg", "Exit_Pct"]
        st.dataframe(df[view_cols].sort_values("EL_Count", ascending=False).reset_index(drop=True), use_container_width=True, hide_index=True)


def page_rise():
    st.title("RISE Academic Assessment")
    st.caption("4 performance levels: Below Proficient, Approaching Proficient, Proficient, Highly Proficient")
    rise = build_rise_data()
    df = build_district_data()

    st.subheader("EL vs Non-EL Proficiency Gap")
    fig = go.Figure()
    fig.add_trace(go.Bar(name="EL", x=rise["Subject"], y=rise["EL_Proficient_Pct"], marker_color=UT_RED))
    fig.add_trace(go.Bar(name="Non-EL", x=rise["Subject"], y=rise["NonEL_Proficient_Pct"], marker_color=UT_BLUE))
    fig.update_layout(barmode="group", template="plotly_white", title="RISE Proficiency (% at or above Proficient)", yaxis_title="%")
    st.plotly_chart(fig, use_container_width=True)

    for _, row in rise.iterrows():
        gap = round(row["NonEL_Proficient_Pct"] - row["EL_Proficient_Pct"], 1)
        st.markdown(f"**{row['Subject']}** gap: **{gap} pp** &nbsp;(EL {row['EL_Proficient_Pct']}% vs Non-EL {row['NonEL_Proficient_Pct']}%)")

    st.markdown("---")
    st.subheader("District RISE Proficiency (EL Students)")
    top15 = df.nlargest(15, "EL_Count")
    fig2 = px.bar(
        top15, x="District", y="RISE_Proficient_Pct",
        title="% EL Students at/above Proficient (Top 15 Districts)",
        color_discrete_sequence=[UT_BLUE],
    )
    fig2.update_layout(template="plotly_white", yaxis_title="% Proficient+")
    st.plotly_chart(fig2, use_container_width=True)


def page_districts():
    st.title("District Explorer")
    df = build_district_data()
    selected = st.selectbox("Select a district", df["District"].sort_values().tolist())
    row = df[df["District"] == selected].iloc[0]

    c1, c2, c3 = st.columns(3)
    c1.markdown(metric_card("District Code", f"{int(row['Code']):02d}"), unsafe_allow_html=True)
    c2.markdown(metric_card("Total Enrollment", f"{int(row['Total_Enrollment']):,}"), unsafe_allow_html=True)
    c3.markdown(metric_card("EL Students", f"{int(row['EL_Count']):,} ({row['EL_Pct']}%)"), unsafe_allow_html=True)

    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        domains = ["Listening", "Speaking", "Reading", "Writing"]
        vals = [row["Listening_Avg"], row["Speaking_Avg"], row["Reading_Avg"], row["Writing_Avg"]]
        fig = go.Figure(go.Bar(x=domains, y=vals, marker_color=[UT_BLUE, UT_LIGHT_BLUE, UT_GOLD, UT_RED]))
        fig.add_hline(y=4.2, line_dash="dash", line_color=UT_RED, annotation_text="Composite exit")
        fig.add_hline(y=3.5, line_dash="dot", line_color=UT_GOLD, annotation_text="Speaking exit")
        fig.update_layout(title="WIDA ACCESS Domain Averages", template="plotly_white", yaxis_range=[0, 6])
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        labels = ["Exit-Eligible", "LTEL (6+ yrs)", "Progressing"]
        sizes = [row["Exit_Pct"], row["LTEL_Pct"], round(100 - row["Exit_Pct"] - row["LTEL_Pct"], 1)]
        fig2 = px.pie(names=labels, values=sizes, title="EL Classification Breakdown",
                      color_discrete_sequence=[UT_BLUE, UT_RED, UT_LIGHT_BLUE])
        fig2.update_layout(template="plotly_white")
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    st.subheader("Key Metrics")
    m1, m2, m3 = st.columns(3)
    m1.markdown(metric_card("Composite Avg", str(row["Composite_Avg"])), unsafe_allow_html=True)
    m2.markdown(metric_card("Exit Rate", f"{row['Exit_Pct']}%"), unsafe_allow_html=True)
    m3.markdown(metric_card("RISE Proficient", f"{row['RISE_Proficient_Pct']}%"), unsafe_allow_html=True)


def page_demographics():
    st.title("EL Demographics")
    lang_df = build_language_data()
    df = build_district_data()

    col_a, col_b = st.columns(2)
    with col_a:
        fig = px.pie(
            lang_df, names="Language", values="Count",
            title="Home Languages of Utah ELs",
            color_discrete_sequence=PALETTE,
        )
        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        fig2 = px.bar(
            lang_df.head(8), x="Language", y="Count",
            title="Top Home Languages (Count)",
            color_discrete_sequence=[UT_BLUE],
        )
        fig2.update_layout(template="plotly_white")
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    st.subheader("EL Concentration by District")
    fig3 = px.scatter(
        df, x="Total_Enrollment", y="EL_Pct", size="EL_Count",
        hover_name="District", color="EL_Pct",
        color_continuous_scale=[[0, UT_LIGHT_BLUE], [1, UT_RED]],
        title="District Size vs EL Percentage (bubble = EL count)",
        labels={"Total_Enrollment": "Total Enrollment", "EL_Pct": "EL %"},
    )
    fig3.update_layout(template="plotly_white")
    st.plotly_chart(fig3, use_container_width=True)


def page_policy():
    st.title("Policy & Funding Landscape")

    st.subheader("HB 215 -- Utah Fits All (Universal ESA)")
    st.markdown(
        f"""
        <div style="background:#F8F9FA;border-left:4px solid {UT_RED};padding:1rem 1.3rem;border-radius:6px;margin-bottom:1rem;">
        <strong>Universal Education Savings Account (ESA)</strong><br>
        Every Utah family eligible for <strong>~$8,000/year</strong> per student for approved educational expenses
        including private school tuition, tutoring, curriculum, and therapy services.<br><br>
        <strong>EL Implications:</strong> EL families may use ESA funds for private language instruction,
        bilingual tutoring, or heritage-language programs -- but lose access to Title III and state EL
        services when they leave public schools.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Key Utah EL Policy Facts")
    facts = [
        ("Data System", "UTREx (Utah Teacher & Student Record Exchange) -- 2-digit district codes"),
        ("ELP Assessment", "WIDA ACCESS for ELLs -- administered annually K-12"),
        ("Exit Criteria", "Composite >= 4.2 **AND** Speaking >= 3.5"),
        ("Academic Assessment", "RISE -- 4 levels: Below, Approaching, Proficient, Highly Proficient"),
        ("EL Population", "~54,000 ELs (9.2% of enrollment) -- fastest growth in US"),
        ("Proficiency Gap", "30+ percentage points between EL and non-EL on RISE"),
        ("Public Dashboard", "datagateway.schools.utah.gov"),
    ]
    for label, detail in facts:
        st.markdown(f"**{label}:** {detail}")

    st.markdown("---")
    st.subheader("Funding Considerations")
    fund_data = pd.DataFrame({
        "Source": ["Title III Federal", "State EL Supplement", "Title I (EL overlap)", "HB 215 ESA", "Local Funds"],
        "Approx_Per_Pupil": [150, 250, 400, 8000, 300],
        "Type": ["Federal", "State", "Federal", "State", "Local"],
    })
    fig = px.bar(
        fund_data, x="Source", y="Approx_Per_Pupil", color="Type",
        title="Approximate Per-Pupil EL Funding Streams",
        labels={"Approx_Per_Pupil": "$/Student"},
        color_discrete_sequence=[UT_BLUE, UT_RED, UT_GOLD],
    )
    fig.update_layout(template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)


def page_data():
    st.title("Data Export & Reference")
    df = build_district_data()
    trend = build_trend_data()
    lang_df = build_language_data()

    tab1, tab2, tab3 = st.tabs(["District Data", "Trend Data", "Language Data"])
    with tab1:
        st.dataframe(df.sort_values("EL_Count", ascending=False).reset_index(drop=True), use_container_width=True, hide_index=True)
        st.download_button("Download District CSV", df.to_csv(index=False), "vera_ut_districts.csv", "text/csv")
    with tab2:
        st.dataframe(trend, use_container_width=True, hide_index=True)
        st.download_button("Download Trend CSV", trend.to_csv(index=False), "vera_ut_trends.csv", "text/csv")
    with tab3:
        st.dataframe(lang_df, use_container_width=True, hide_index=True)
        st.download_button("Download Language CSV", lang_df.to_csv(index=False), "vera_ut_languages.csv", "text/csv")

    st.markdown("---")
    st.subheader("Data Notes")
    st.markdown(
        """
        - All data in this dashboard is **synthetic / demonstration** data.
        - Real Utah EL data is available through [Data Gateway](https://datagateway.schools.utah.gov).
        - UTREx uses **2-digit district codes** (e.g., 10 = Granite, 11 = Salt Lake City).
        - WIDA ACCESS scores range from 1.0 to 6.0 across all four domains.
        - RISE performance levels: Below Proficient, Approaching Proficient, Proficient, Highly Proficient.
        """
    )


# ---------------------------------------------------------------------------
# Navigation & Main
# ---------------------------------------------------------------------------
PAGES = {
    "Statewide Overview": page_overview,
    "WIDA ACCESS": page_access,
    "RISE Academics": page_rise,
    "District Explorer": page_districts,
    "EL Demographics": page_demographics,
    "Policy & Funding": page_policy,
    "Data Export": page_data,
}


def main():
    if not check_password():
        return

    inject_css()

    with st.sidebar:
        st.markdown(f"### VERA Utah")
        st.markdown("EL Insight Dashboard")
        st.markdown("---")
        page = st.radio("Navigate", list(PAGES.keys()), label_visibility="collapsed")
        st.markdown("---")
        st.markdown(
            f'<div style="font-size:0.75rem;opacity:0.7;">'
            f'~54K ELs | 41 districts<br>'
            f'Data: Synthetic demo<br>'
            f'Built with Streamlit</div>',
            unsafe_allow_html=True,
        )

    PAGES[page]()


if __name__ == "__main__":
    main()
