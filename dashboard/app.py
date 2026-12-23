"""BookWise dashboard.  Run:  streamlit run dashboard/app.py

It only DISPLAYS the small result files written by the Spark pipeline.
All data processing happens in Spark (src/)."""
import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / os.environ.get("BOOKWISE_RESULTS", "results")
st.set_page_config(page_title="BookWise", page_icon="📚", layout="wide")


def table(name):
    path = RESULTS / f"{name}.csv"
    return pd.read_csv(path) if path.exists() else None


def bar(df, x, y, title, **kw):
    fig = px.bar(df, x=x, y=y, title=title, **kw)
    st.plotly_chart(fig, width="stretch")


if not (RESULTS / "dataset_summary.json").exists():
    st.error("No results yet. Run first:  python src/run_pipeline.py")
    st.stop()
info = json.loads((RESULTS / "dataset_summary.json").read_text())

st.title("📚 BookWise: book recommendations with Apache Spark")
st.caption("Dataset: goodbooks-10k (github.com/zygmuntz/goodbooks-10k), CC BY-SA 4.0")
page = st.sidebar.radio("Page", ["Key insights", "Model comparison", "Recommendations",
                                 "Similar books", "Scalability"])

if page == "Key insights":
    a, b, c, d = st.columns(4)
    a.metric("Ratings", f"{info['clean_ratings']:,}")
    b.metric("Readers", f"{info['users']:,}")
    c.metric("Books", f"{info['books_rated']:,}")
    d.metric("Empty matrix cells", f"{info['sparsity_pct']}%")
    st.info(f"Readers are generous (mean rating {info['global_mean_rating']}). The most rated 10% "
            f"of books receive {info['top10pct_books_share']}% of all ratings (long tail).")
    left, right = st.columns(2)
    with left:
        bar(table("eda_rating_distribution"), "rating", "count", "How readers rate")
        bar(table("eda_ratings_per_user"), "bucket", "count", "Ratings per reader")
        bar(table("eda_books_by_decade"), "decade", "count", "Books by publication decade (1900+)")
    with right:
        bar(table("eda_ratings_per_book"), "bucket", "count", "Ratings per book")
        bar(table("eda_top_tags"), "books", "tag_name", "Most common tags after cleaning",
            orientation="h")
        st.subheader("Most rated books")
        st.dataframe(table("eda_top_books"), hide_index=True, width="stretch")

elif page == "Model comparison":
    res = table("model_comparison")
    st.subheader("Same chronological 80/20 split, same users, same metrics")
    st.dataframe(res, hide_index=True, width="stretch")
    best_rank = res.loc[res["NDCG@10"].idxmax(), "Model"]
    best_rate = res.loc[res["RMSE"].idxmin(), "Model"]
    st.success(f"Best ranking (NDCG@10): {best_rank}. Best rating prediction (RMSE): {best_rate}.")
    metric = st.selectbox("Metric", ["NDCG@10", "Precision@10", "Recall@10", "HitRate@10",
                                     "RMSE", "MAE", "Coverage%"])
    bar(res, "Model", metric, metric + (" (lower is better)" if metric in ("RMSE", "MAE") else
                                        " (higher is better)"), color="Model")
    bar(table("ndcg_by_activity"), "group", "NDCG@10", "NDCG@10 by reader activity",
        color="Model", barmode="group")

elif page == "Recommendations":
    recs, hist = table("sample_recommendations"), table("sample_history")
    user = st.selectbox("Reader ID (sample of 100)", sorted(recs.user_id.unique()))
    st.subheader("Books this reader rated highly (training period)")
    st.dataframe(hist[hist.user_id == user][["title", "authors", "rating"]], hide_index=True,
                 width="stretch")
    st.subheader("Top 10 from each model")
    st.caption("✅ = the reader really rated it 4 or 5 later (test period)")
    models = ["Popularity", "Item-based CF", "ALS", "Content-based"]
    for col, model in zip(st.columns(4), models):
        mine = recs[(recs.user_id == user) & (recs.model == model)].sort_values("rank")
        col.markdown(f"**{model}**  \nhits: {int(mine.liked_later.sum())}/10")
        for row in mine.itertuples():
            col.markdown(f"{row.rank}. {'✅ ' if row.liked_later else ''}{row.title}  \n"
                         f"<small>{row.authors}</small>", unsafe_allow_html=True)

elif page == "Similar books":
    sim = table("similar_books")
    st.subheader("Pick a book, see its neighbours")
    title = st.selectbox("Book (1,000 most liked)", sorted(sim.title.unique()))
    for col, model in zip(st.columns(2), ["Content-based", "Item-based CF"]):
        col.markdown(f"**{model}**")
        col.dataframe(sim[(sim.title == title) & (sim.model == model)]
                      [["rank", "similar_title", "similar_authors", "similarity"]],
                      hide_index=True, width="stretch")

else:
    scale = table("scalability")
    if scale is None:
        st.warning("Run:  python src/scalability.py")
    else:
        st.subheader("Processing time on different data sizes and core counts")
        st.dataframe(scale, hide_index=True, width="stretch")
        long = scale.melt(id_vars=["cores", "fraction", "ratings"], var_name="stage",
                          value_name="seconds")
        top = long[long.cores == long.cores.max()]
        fig = px.line(top, x="ratings", y="seconds", color="stage", markers=True,
                      title="Time vs data size")
        st.plotly_chart(fig, width="stretch")
