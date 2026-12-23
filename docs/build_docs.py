"""Builds docs/BookWise_Report.docx and docs/BookWise_Presentation.pptx from results/.
Run after the pipeline:  python docs/build_docs.py   (images come from docs/img/)"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from pptx import Presentation
from pptx.dml.color import RGBColor as PC
from pptx.util import Inches as PI, Pt as PP

ROOT = Path(__file__).resolve().parents[1]
R, IMG = ROOT / "results", ROOT / "docs" / "img"
IMG.mkdir(exist_ok=True)
cmp_ = pd.read_csv(R / "model_comparison.csv")
info = json.loads((R / "dataset_summary.json").read_text())
times = json.loads((R / "stage_times.json").read_text())
scale = pd.read_csv(R / "scalability.csv") if (R / "scalability.csv").exists() else None
tune = pd.read_csv(R / "als_tuning.csv")
act = pd.read_csv(R / "ndcg_by_activity.csv")
COL = ["#8C3B2E", "#2F6F8F", "#4C8C5A", "#C79A2B"]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

# ---------- charts
def chart_metrics():
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    m = ["Precision@10", "Recall@10", "NDCG@10"]
    w = 0.2
    for i, row in cmp_.iterrows():
        ax[0].bar([x + i * w for x in range(3)], [row[k] for k in m], w, label=row["Model"], color=COL[i])
    ax[0].set_xticks([x + 1.5 * w for x in range(3)]); ax[0].set_xticklabels(m)
    ax[0].set_title("Ranking quality (higher is better)"); ax[0].legend(frameon=False, fontsize=9)
    for i, row in cmp_.iterrows():
        ax[1].bar([x + i * w for x in range(2)], [row["RMSE"], row["MAE"]], w, color=COL[i])
    ax[1].set_xticks([0.3, 1.3]); ax[1].set_xticklabels(["RMSE", "MAE"])
    ax[1].set_title("Rating error (lower is better)")
    fig.tight_layout(); fig.savefig(IMG / "metrics.png", dpi=180); plt.close(fig)

def chart_scale():
    if scale is None: return
    fig, ax = plt.subplots(figsize=(6, 3.6))
    top = scale[scale.cores == scale.cores.max()]
    for c, lab, col in [("item_cf_s", "Item-based CF fit", COL[1]), ("als_s", "ALS fit", COL[2]),
                        ("popularity_s", "Popularity fit", COL[0])]:
        ax.plot(top.ratings / 1e6, top[c], "o-", label=lab, color=col)
    ax.set_xlabel("training ratings (millions)"); ax.set_ylabel("seconds")
    ax.set_title("Time vs data size"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(IMG / "scale.png", dpi=180); plt.close(fig)

def chart_pipeline():
    fig, ax = plt.subplots(figsize=(10, 2.6)); ax.axis("off")
    steps = ["Raw CSV\n(GitHub)", "Spark ETL\nclean + dedupe", "Parquet\nratings, books,\ntags", "80/20 split\nper reader\n(by time)",
             "4 models\nPop | CF | ALS\n| Content", "Evaluation\nRMSE MAE P@K\nR@K NDCG@K", "Results CSV\n+ Streamlit /\nPower BI"]
    for i, s in enumerate(steps):
        ax.text(i * 1.5, 0.5, s, ha="center", va="center", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.5", fc="#EFE3D6" if i % 2 else "#D9E6EE", ec="#555"))
        if i < len(steps) - 1:
            ax.annotate("", xy=(i * 1.5 + 0.75, 0.5), xytext=(i * 1.5 + 0.55, 0.5),
                        arrowprops=dict(arrowstyle="->"))
    ax.set_xlim(-0.8, 9.8); ax.set_ylim(0, 1)
    fig.savefig(IMG / "pipeline.png", dpi=180, bbox_inches="tight"); plt.close(fig)

chart_metrics(); chart_scale(); chart_pipeline()
best_rank = cmp_.loc[cmp_["NDCG@10"].idxmax()]
best_rate = cmp_.loc[cmp_["RMSE"].idxmin()]
shots = sorted(IMG.glob("dash_*.png"))

def f(x): return f"{x:.4f}"
rows = [[r.Model, f(r.RMSE), f(r.MAE), f(r["Precision@10"]), f(r["Recall@10"]), f(r["NDCG@10"]),
         f"{r['HitRate@10']:.3f}", f"{r['Coverage%']:.1f}"] for _, r in cmp_.iterrows()]
HEAD = ["Model", "RMSE", "MAE", "P@10", "R@10", "NDCG@10", "HitRate@10", "Coverage %"]
WHY = (f"{best_rank.Model} has the best top-10 ranking (NDCG@10 {best_rank['NDCG@10']:.4f}, about "
       f"{best_rank['NDCG@10'] / cmp_.iloc[0]['NDCG@10']:.1f}x the popularity baseline) because the books a reader "
       "likes tend to be liked together with the same other books, and item-item similarity reads that "
       f"co-liking directly from 4.8M training ratings. {best_rate.Model} has the lowest rating error "
       f"(RMSE {best_rate.RMSE:.3f}) because it learns reader and book biases plus latent taste factors, which is what "
       "rating prediction needs. Popularity is cheap but recommends the same 52 books to everyone "
       "(coverage 0.5%), and content-based filtering only sees tags and authors, so it cannot capture taste "
       "that tags do not describe, although it covers the widest part of the catalogue.")

# ---------- REPORT
d = Document()
st = d.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
for s in ("Heading 1", "Heading 2"):
    d.styles[s].font.name = "Calibri"; d.styles[s].font.color.rgb = RGBColor(0x8C, 0x3B, 0x2E)
def H(t, l=1): d.add_heading(t, l)
def P(t): return d.add_paragraph(t)
def B(t): d.add_paragraph(t, style="List Bullet")
def table(head, body, widths=None):
    t = d.add_table(rows=1, cols=len(head)); t.style = "Light Grid Accent 1"
    for i, h in enumerate(head):
        t.rows[0].cells[i].text = h
        for p in t.rows[0].cells[i].paragraphs:
            for r in p.runs: r.bold = True
    for row in body:
        c = t.add_row().cells
        for i, v in enumerate(row): c[i].text = str(v)
    for row in t.rows:
        for cell in row.cells:
            for para in cell.paragraphs:
                for run in para.runs: run.font.size = Pt(9)
    d.add_paragraph()
def pic(path, w=6.3, cap=None):
    d.add_picture(str(path), width=Inches(w)); d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if cap:
        p = P(cap); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.runs[0].italic = True

t = d.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run("\n\nBookWise\nA Four-Model Book Recommendation System with Apache Spark"); r.bold = True; r.font.size = Pt(24)
t = d.add_paragraph("AID 411 - Big Data Course Project, Fall 2026\n\nTeam members:\n1. Hagged Tamer (320230102)\n2. Mohamed Ehab (320230105)\n3. Abdelrahman Essam (320230120)\n"
                    "Instructor: ____________________\nDate: ____________"); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
d.add_page_break()

H("1. Introduction and problem statement")
P("Readers face thousands of books and cannot try them all. A recommender system suggests the few books a given reader is most "
  "likely to enjoy. Our task is to build four different recommendation models in Apache Spark on one large dataset, evaluate them "
  "fairly with the same split and metrics, measure how the pipeline scales, and present the results in a dashboard.")
P("The central question is: which approach recommends the best books to a reader, based on what they rated in the past? "
  "We ask it both for ranking (which 10 books to show) and for rating prediction (what stars a reader would give).")

H("2. Dataset description")
P("Dataset: goodbooks-10k, published by Zygmunt Zajac (https://github.com/zygmuntz/goodbooks-10k, licence CC BY-SA 4.0). "
  "It contains ratings from Goodreads readers for the 10,000 books with the most ratings.")
table(["File", "Content", "Size"],
      [["ratings.csv", "user_id, book_id, rating (1-5), in time order", f"{info['raw_ratings']:,} rows"],
       ["books.csv", "title, authors, year, language, average rating, image", "10,000 books"],
       ["book_tags.csv + tags.csv", "reader-assigned shelves (tags) per book with counts", "about 1,000,000 rows, 34,252 tags"]])
table(["Statistic", "Value"],
      [["Ratings (after cleaning)", f"{info['clean_ratings']:,} (no rows removed: data was already valid)"],
       ["Readers / books", f"{info['users']:,} / {info['books_rated']:,}"],
       ["Ratings per reader", f"mean {info['avg_ratings_per_user']}, min {info['min_ratings_per_user']}, max {info['max_ratings_per_user']}"],
       ["Mean rating", info["global_mean_rating"]],
       ["Rating matrix sparsity", f"{info['sparsity_pct']}% of reader-book cells are empty"],
       ["Share of ratings on the top 10% of books", f"{info['top10pct_books_share']}%"],
       ["Tag features used (after cleaning)", f"{info['item_tag_rows']:,} book-tag rows, {info['distinct_tags']:,} distinct tags"]])
P("The size requirement (at least 1 million records) is met 6 times over, the item information requirement is met by tags and "
  "authors, and the whole project runs on a laptop in Spark local mode.")

H("3. System architecture and pipeline diagram")
pic(IMG / "pipeline.png", 6.5, "Figure 1. End-to-end pipeline")
P("All processing is done with Spark DataFrames and MLlib, with no pandas in the pipeline (pandas appears only in the dashboard "
  "to draw the small result files). Code modules: etl.py (cleaning, Parquet, split), eda.py, models.py (four models), evaluate.py "
  "(metrics), run_pipeline.py (orchestration, tuning, exports), scalability.py (timings), dashboard/app.py (Streamlit).")

H("4. Data preprocessing and exploratory analysis")
H("4.1 Preprocessing", 2)
B("Ratings read as a Spark RDD with zipWithIndex to keep the true line number as the time stamp (the file is sorted by time).")
B("Removed nulls and ratings outside 1-5; kept the latest rating where a reader rated a book twice (window function). All 5,976,479 rows were valid.")
B("Joined tags to books, then removed shelves that describe the reader rather than the book (to-read, favorites, owned, years, etc.) "
  "and non-alphabetic tags, leaving 25,812 distinct content tags.")
B("Everything stored as Parquet: ratings, train, test, books, item_tags and every intermediate model table.")
B("Split: for each reader the oldest 80% of ratings are training (4,759,759) and the newest 20% are test (1,216,720). "
  "This simulates predicting the future and prevents leakage from future ratings.")
H("4.2 Exploratory analysis", 2)
B(f"Readers are generous: mean rating {info['global_mean_rating']}, so 'relevant' is defined as a rating of 4 or higher.")
B(f"Long tail: the most rated 10% of books receive {info['top10pct_books_share']}% of all ratings, which is why a popularity baseline is hard to beat on easy books.")
B(f"Extreme sparsity ({info['sparsity_pct']}% empty cells) motivates matrix factorisation and neighbourhood methods with shrinkage.")
B("Every reader has between 19 and 200 ratings, so there are no cold-start readers in the evaluation; cold start is discussed under limitations.")
P("The dashboard (Section 8) shows the rating distribution, ratings per reader and per book, top tags, and books per decade.")

H("5. The four models and how each was implemented")
H("5.1 Popularity baseline", 2)
P("Ranking: books are ordered by how many training readers rated them 4 or more; each reader gets the top books they have not read. "
  "Rating: a damped (Bayesian) average, (sum of ratings + 25 x global mean) / (count + 25), so a book with 3 ratings cannot top the list. "
  "Implemented with groupBy aggregations.")
H("5.2 Item-based collaborative filtering", 2)
P("Spark cannot hold a 10,000 x 10,000 similarity matrix per reader, so similarities are computed with a self-join on reader: every "
  "pair of books rated by the same reader is a row, aggregated per pair. For ranking, similarity is cosine of the 'liked by' vectors; "
  "for rating prediction it is adjusted cosine (ratings centred on each reader's mean). Both are shrunk by n/(n+25), pairs need "
  "at least 5 common readers, and each book keeps its 50 nearest neighbours. A book's score for a reader is the sum of similarity "
  "x (rating - 3) over the books they liked; the predicted rating is the reader mean plus the similarity-weighted deviation of their neighbours.")
H("5.3 ALS matrix factorisation (Spark MLlib)", 2)
P("Two ALS fits, because rating and ranking are different tasks. (a) Explicit ALS (rank 20, regularisation 0.08, 12 iterations) is "
  "trained on the residual left after subtracting global mean, book bias and reader bias, and predicts ratings. (b) Implicit ALS "
  "(rank 100, regularisation 0.1, alpha 1.0) treats ratings of 3 or more as confidence 1-3 and produces the top-10 lists through "
  "recommendForUserSubset. Hyper-parameters were chosen on a validation split taken from the training data only (test data untouched):")
table(["Fit", "Rank", "regParam", "alpha", "Validation metric", "Value"],
      [[r.model, r["rank"], r.regParam, "" if pd.isna(r.alpha) else r.alpha, r.metric, r.value] for _, r in tune.iterrows()])
H("5.4 Content-based filtering (TF-IDF)", 2)
P("Each book is a document whose terms are its 25 strongest reader tags (term frequency log(1 + tag count)) plus its authors. Tags "
  "found on more than 20% of books or fewer than 3 books are dropped. Spark MLlib IDF down-weights common terms, vectors are "
  "L2-normalised, and cosine similarity between all books is computed with a join on shared terms; the top 50 neighbours are kept. "
  "Recommendation and rating prediction use the same neighbourhood scoring as item-based CF, but with content similarity, "
  "so the model works for a book nobody has rated yet.")

H("6. Evaluation results and model comparison")
P(f"All models use the same chronological split and the same {info['eval_users']:,} readers. Ranking metrics use K = 10 with "
  "relevant = test rating of 4 or higher; RMSE and MAE are computed on all 1,216,720 test ratings.")
table(HEAD, rows)
pic(IMG / "metrics.png", 6.5, "Figure 2. Metrics by model")
P("Why the best model performed better: " + WHY)
P("NDCG@10 by reader activity (light < 75 training ratings, medium 75-99, heavy 100+):")
pv = act.pivot(index="Model", columns="group", values="NDCG@10").reindex(cmp_.Model)
table(["Model"] + list(pv.columns), [[m] + [f"{v:.4f}" for v in r] for m, r in pv.iterrows()])
P("Absolute precision values look small (about 8%) because each reader's test set holds only about 24 books out of 10,000, so even a "
  "perfect system could place at most a few of them in a list of ten. Comparing models against the baseline is what matters.")

H("7. Performance analysis (processing time on different data sizes)")
P(f"Machine: 2 CPU cores, 8 GB RAM, Spark local mode. Full pipeline stage times (seconds): ETL to Parquet {times['1 etl to parquet']}, "
  f"EDA {times['2 eda']}, fit Popularity {times['fit Popularity']}, Item CF {times['fit Item-based CF']}, ALS (both fits) {times['fit ALS']}, "
  f"Content-based {times['fit Content-based']}.")
if scale is not None:
    cols = ["cores", "fraction", "ratings", "aggregate_s", "popularity_s", "item_cf_s", "als_s"]
    table(["Cores", "Share of readers", "Training ratings", "Aggregate s", "Popularity s", "Item CF s", "ALS (implicit) s"],
          [[int(r.cores), f"{r.fraction:.0%}", f"{int(r.ratings):,}", r.aggregate_s, r.popularity_s, r.item_cf_s, r.als_s] for _, r in scale.iterrows()])
    pic(IMG / "scale.png", 4.8, "Figure 3. Fit time against data size")
    P("Reading the table: a 10x increase in data (477k to 4.76M ratings) raises item-based CF time 4.4x (38 s to 167 s) and ALS time 3.3x "
      "(22 s to 73 s), so both scale better than linearly here because fixed Spark start-up and shuffle costs dominate small inputs. "
      "Halving the cores (2 to 1) roughly doubles the time on the full data (item CF 167 s to 346 s, ALS 73 s to 139 s), which shows "
      "Spark is using the parallelism; the same code would run unchanged on a cluster.")
    P("Note: the ALS column here is the implicit ranking model with default settings (rank 48), which is why it is faster than "
      "the 'fit ALS' stage of the main run (rank 100 plus the explicit fit).")

H("8. Dashboard screenshots")
P("The Streamlit dashboard (dashboard/app.py) has five pages: key insights, model comparison, recommendations for a sample reader "
  "with a check mark on books the reader really liked later, similar books, and scalability.")
for s in shots:
    pic(s, 6.3, "Figure: " + s.stem.replace("dash_", "").replace("_", " "))

H("9. Challenges, limitations, and future work")
B("Memory: self-joins on 4.8M ratings are heavy for 8 GB; solved with repartitioning, shrinkage thresholds, materialising to Parquet, and a 4 GB heap.")
B("Row order: monotonically_increasing_id does not follow file order, so zipWithIndex was used to get a correct time order.")
B("The tuning search for ALS is small (4 explicit, 6 implicit settings) because each fit takes minutes on 2 cores.")
B("Cold start: evaluation readers all have at least 19 ratings; new readers would need the popularity or content-based model.")
B("Dataset only has the 10,000 most rated books, so the long-tail catalogue and popularity bias are understated.")
B("Future work: hybrid model combining ALS and content scores, tag embeddings or description text, diversity and novelty metrics, "
  "running on a multi-node cluster, and streaming updates.")

H("10. Team contributions")
P("Fill in before printing (every member must be able to explain the whole pipeline):")
table(["Member", "Contribution"], [["Hagged Tamer (320230102)", ""], ["Mohamed Ehab (320230105)", ""], ["Abdelrahman Essam (320230120)", ""]])
H("References", 2)
B("Zajac, Z. goodbooks-10k dataset. https://github.com/zygmuntz/goodbooks-10k (CC BY-SA 4.0).")
B("Zaharia et al. Apache Spark: a unified engine for big data processing. CACM 2016.")
B("Hu, Koren, Volinsky. Collaborative filtering for implicit feedback datasets. ICDM 2008.")
d.save(ROOT / "docs" / "BookWise_Report.docx")

# ---------- PRESENTATION
p = Presentation(); p.slide_width, p.slide_height = PI(13.33), PI(7.5)
DARK, ACC, INK = PC(0x2B, 0x1D, 0x1A), PC(0x8C, 0x3B, 0x2E), PC(0x22, 0x22, 0x22)
def slide(title, dark=False):
    s = p.slides.add_slide(p.slide_layouts[6])
    if dark:
        s.background.fill.solid(); s.background.fill.fore_color.rgb = DARK
    tb = s.shapes.add_textbox(PI(0.6), PI(0.4), PI(12), PI(1)); tf = tb.text_frame
    tf.text = title; r = tf.paragraphs[0].runs[0]; r.font.size = PP(36); r.font.bold = True
    r.font.name = "Calibri"; r.font.color.rgb = PC(255, 255, 255) if dark else ACC
    return s
def text(s, lines, x=0.6, y=1.6, w=12, h=5, size=20, color=INK):
    tf = s.shapes.add_textbox(PI(x), PI(y), PI(w), PI(h)).text_frame; tf.word_wrap = True
    for i, l in enumerate(lines):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.text = l; para.space_after = PP(10)
        for r in para.runs: r.font.size = PP(size); r.font.name = "Calibri"; r.font.color.rgb = color
def tbl(s, head, body, x, y, w, size=16):
    t = s.shapes.add_table(len(body) + 1, len(head), PI(x), PI(y), PI(w), PI(0.5 * (len(body) + 1))).table
    for j, h in enumerate(head): t.cell(0, j).text = h
    for i, row in enumerate(body):
        for j, v in enumerate(row): t.cell(i + 1, j).text = str(v)
    for r in t.rows:
        for c in r.cells:
            for para in c.text_frame.paragraphs:
                for run in para.runs: run.font.size = PP(size); run.font.name = "Calibri"
s = slide("BookWise", True)
text(s, ["Four recommendation models on Apache Spark", "AID 411 Big Data Project, Fall 2026", "Team:", "1. Hagged Tamer  320230102", "2. Mohamed Ehab  320230105", "3. Abdelrahman Essam  320230120"],
     y=2.0, size=28, color=PC(240, 225, 210))
s = slide("The problem")
text(s, ["Thousands of books, limited attention: which 10 should we show each reader?",
         "Build 4 models on one large dataset, compare them fairly, and explain the winner.",
         "Two tasks: top-10 ranking and star-rating prediction.",
         "Everything processed with Spark DataFrames and MLlib, stored as Parquet."], size=24)
s = slide("Dataset: goodbooks-10k")
text(s, [f"{info['clean_ratings']:,} ratings (1-5)", f"{info['users']:,} readers   |   {info['books_rated']:,} books",
         f"{info['sparsity_pct']}% of the rating matrix is empty",
         f"Item information: {info['distinct_tags']:,} reader tags + authors",
         "Source: github.com/zygmuntz/goodbooks-10k (CC BY-SA 4.0)"], size=26)
s = slide("Pipeline"); s.shapes.add_picture(str(IMG / "pipeline.png"), PI(0.4), PI(1.8), width=PI(12.5))
text(s, ["Chronological split per reader: oldest 80% train, newest 20% test. Same 10,000 readers for every model."], y=5.6, h=1.2, size=20)
s = slide("Preprocessing and exploration")
text(s, ["Dedupe, range checks, tag cleaning (removed to-read, favorites, years...) with Spark",
         f"Mean rating {info['global_mean_rating']}: relevant = rating 4 or higher",
         f"Long tail: top 10% of books get {info['top10pct_books_share']}% of ratings",
         "Readers have 19 to 200 ratings (no cold-start readers in the test)"], size=24)
s = slide("The four models")
tbl(s, ["Model", "How it works"],
    [["Popularity", "Most liked books for everyone; damped mean for ratings"],
     ["Item-based CF", "Spark self-join, cosine / adjusted cosine, shrinkage, 50 neighbours"],
     ["ALS (MLlib)", "Explicit on bias residuals for ratings; implicit for top-10"],
     ["Content-based", "TF-IDF on tags + authors, cosine similarity"]], 0.6, 1.8, 12.1, 20)
s = slide("Results: one comparison table")
tbl(s, HEAD, rows, 0.6, 1.7, 12.1, 16)
text(s, [f"Best ranking: {best_rank.Model} (NDCG@10 {best_rank['NDCG@10']:.4f}).  Best ratings: {best_rate.Model} (RMSE {best_rate.RMSE:.3f})."],
     y=5.3, h=1, size=22)
s = slide("Why the winner won")
text(s, [WHY], size=24)
s = slide("Metrics chart"); s.shapes.add_picture(str(IMG / "metrics.png"), PI(1.2), PI(1.6), width=PI(11))
s = slide("Performance and scalability")
if scale is not None:
    s.shapes.add_picture(str(IMG / "scale.png"), PI(0.5), PI(1.5), width=PI(6.4))
    top = scale[scale.cores == scale.cores.max()]
    tbl(s, ["Ratings", "Item CF s", "ALS s"], [[f"{int(r.ratings):,}", r.item_cf_s, r.als_s] for _, r in top.iterrows()], 7.2, 1.7, 5.6, 16)
    text(s, ["10x more data: item CF 4.4x slower, ALS 3.3x. 1 core instead of 2: about 2x slower."], x=7.2, y=4.3, w=5.6, h=2, size=18)
for sh in shots[:3]:
    s = slide("Dashboard: " + sh.stem.replace("dash_", "").replace("_", " "))
    from PIL import Image
    crop = IMG / ("crop_" + sh.name); im = Image.open(sh); im.crop((300, 60, im.width, 1000)).save(crop)
    s.shapes.add_picture(str(crop), PI(2.4), PI(1.3), height=PI(5.9))
s = slide("Challenges and future work")
text(s, ["Memory limits on 8 GB: repartitioning, shrinkage, Parquet checkpoints",
         "Correct time order needed zipWithIndex",
         "Limitations: top-10,000 books only, small ALS search",
         "Next: hybrid ALS + content model, diversity metrics, cluster run"], size=24)
s = slide("Thank you", True)
text(s, ["Questions?  Live demo: python src/run_pipeline.py --quick"], y=3, size=30, color=PC(240, 225, 210))
p.save(ROOT / "docs" / "BookWise_Presentation.pptx")
print("docs built")
