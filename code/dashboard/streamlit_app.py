"""Movie industry EDA dashboard (operation 59).

    pip install streamlit plotly pandas pyarrow
    streamlit run dashboard/streamlit_app.py

Reads outputs/full_eda/films_analysis.parquet, which notebook 08 writes. Every number on the page comes from that
file; nothing is typed in. Filters (release years, genres, language, budget range) update every panel.
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "outputs" / "full_eda" / "films_analysis.parquet"

st.set_page_config(page_title="Movie industry EDA", layout="wide")


@st.cache_data
def load():
    df = pd.read_parquet(DATA)
    df["genre_list"] = df["Genres"].fillna("").str.split(",")
    df["budget_m"] = df["Budget_2025usd"] / 1e6
    df["gross_m"] = df["Revenue_2025usd"] / 1e6
    return df


if not DATA.exists():
    st.error(f"Missing {DATA}. Run notebooks/08_full_eda_and_ml_90_topics.ipynb first.")
    st.stop()

films = load()

st.title("What makes a movie successful")
st.caption("Financial sample: films with budget and revenue recorded, released by 2025. Money in constant 2025 US dollars.")

with st.sidebar:
    st.header("Filters")
    lo, hi = int(films.Release_Year.min()), int(films.Release_Year.max())
    years = st.slider("Release years", lo, hi, (lo, hi))
    genres = sorted({g.strip() for gl in films.genre_list for g in gl if g.strip()})
    pick = st.multiselect("Genres (films matching any)", genres)
    langs = st.multiselect("Original language", sorted(films.Original_Language.dropna().unique()))
    bmin, bmax = float(films.budget_m.min()), float(films.budget_m.max())
    brange = st.slider("Budget ($M, 2025)", bmin, bmax, (bmin, bmax))

sel = films[films.Release_Year.between(*years) & films.budget_m.between(*brange)]
if pick:
    sel = sel[sel.genre_list.apply(lambda gl: any(g.strip() in pick for g in gl))]
if langs:
    sel = sel[sel.Original_Language.isin(langs)]

if sel.empty:
    st.warning("No films match these filters.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Films", f"{len(sel):,}")
c2.metric("Median budget", f"${sel.budget_m.median():,.1f}M")
c3.metric("Median gross", f"${sel.gross_m.median():,.1f}M")
c4.metric("Share that out-grossed budget", f"{100 * sel.profitable.mean():.1f}%")

tab1, tab2, tab3 = st.tabs(["Money", "Genres", "Ratings and timing"])

with tab1:
    fig = px.scatter(sel, x="budget_m", y="gross_m", color="profitable", log_x=True, log_y=True, opacity=0.5,
                     hover_name="Title", hover_data={"Release_Year": True, "rating": ":.1f", "roi": ":.2f"},
                     labels={"budget_m": "budget ($M, 2025, log)", "gross_m": "worldwide gross ($M, 2025, log)"},
                     title="Budget against gross (dots above the diagonal out-grossed their budget)")
    fig.add_shape(type="line", x0=sel.budget_m.min(), y0=sel.budget_m.min(), x1=sel.budget_m.max(),
                  y1=sel.budget_m.max(), line=dict(dash="dash", color="red"))
    st.plotly_chart(fig, use_container_width=True)
    yearly = sel.groupby("Release_Year").agg(median_roi=("roi", "median"), films=("roi", "size")).reset_index()
    fig2 = px.line(yearly, x="Release_Year", y="median_roi", hover_data=["films"],
                   title="Median ROI by release year (1 = budget recovered)")
    fig2.add_hline(y=1, line_dash="dash")
    st.plotly_chart(fig2, use_container_width=True)

with tab2:
    gen = sel.explode("genre_list")
    gen["genre_list"] = gen["genre_list"].str.strip()
    gg = gen.groupby("genre_list").agg(films=("roi", "size"), median_gross=("gross_m", "median"),
                                       median_roi=("roi", "median"))
    gg = gg[gg.films >= 30].reset_index()
    st.caption("Genres with at least 30 films in the current selection.")
    st.plotly_chart(px.bar(gg.sort_values("median_gross"), x="median_gross", y="genre_list", orientation="h",
                           hover_data=["films", "median_roi"], title="Median gross by genre ($M, 2025)"),
                    use_container_width=True)
    st.plotly_chart(px.bar(gg.sort_values("median_roi"), x="median_roi", y="genre_list", orientation="h",
                           hover_data=["films"], title="Median ROI by genre (ratio)"), use_container_width=True)

with tab3:
    c5, c6 = st.columns(2)
    c5.plotly_chart(px.box(sel, x="Content_Rating", y="rating", title="Rating by content rating"),
                    use_container_width=True)
    c6.plotly_chart(px.box(sel, x="studio_tier", y="gross_m", log_y=True,
                           title="Gross by studio tier ($M, 2025, log)"), use_container_width=True)
    st.plotly_chart(px.scatter(sel, x="rating", y="gross_m", log_y=True, trendline=None,
                               title="Audience rating against gross (log scale)"), use_container_width=True)
