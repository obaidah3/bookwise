# BookWise: a four-model book recommender on Apache Spark (AID 411)

Spark (PySpark, local mode) pipeline that builds **four recommendation models** on one dataset,
compares them with the **same chronological 80/20 split, same users and same metrics**, and shows
the results in a **Streamlit dashboard** (a Power BI option is in `powerbi/README_PowerBI.md`).

## Dataset (download link)
**goodbooks-10k**: 5,976,479 ratings (1-5) by 53,424 readers on 10,000 books, plus book metadata
and ~1M user tags (shelves) per book. Licence CC BY-SA 4.0 (Zygmunt Zajac).

* Home page: https://github.com/zygmuntz/goodbooks-10k
* Direct files (the code downloads them for you, links are in `src/config.py`):
  * https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/ratings.csv
  * https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/books.csv
  * https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/book_tags.csv
  * https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/tags.csv

## The four models (all Spark DataFrames / MLlib)
| Model | Idea |
|---|---|
| Popularity | most "liked" (rating >= 4) books for everyone; damped mean for rating prediction |
| Item-based CF | item-item similarity computed with Spark joins (cosine / adjusted cosine, shrunk) |
| ALS | Spark MLlib ALS: explicit (on bias residuals) for ratings, implicit for top-10 |
| Content-based | TF-IDF (MLlib `IDF`) over reader tags + authors, cosine similarity |

## How to run
Needs Python 3.10+ and Java 17 or 21 (Spark needs Java). 8 GB RAM recommended.
```bash
pip install -r requirements.txt
python src/run_pipeline.py --quick    # 2-3 min demo on 10% of readers (use this in the lab)
python src/run_pipeline.py            # full run, about 25 min on 2 cores / 8 GB
python src/run_pipeline.py --tune     # optional: re-search ALS settings first (about +15 min)
python src/scalability.py             # timing on 10/25/50/100% of data and 1 vs all cores
streamlit run dashboard/app.py        # dashboard (BOOKWISE_RESULTS=results_quick for the demo run)
```
If memory is tight: `BOOKWISE_MEMORY=4g python src/run_pipeline.py`.
Google Colab: `!apt-get install -y openjdk-17-jdk-headless`, `!pip install pyspark`, clone the repo, same commands.

## Folder layout
```
src/        download_data, etl (Parquet), eda, models (4 models), evaluate, run_pipeline, scalability
dashboard/  app.py (Streamlit)
results/    small CSV/JSON outputs read by the dashboard and Power BI
data/       raw CSVs and Parquet (created by the code, not committed)
docs/       Power BI guide, report and presentation
```

## Evaluation design
* Split: for each reader, the **oldest 80% of ratings train, newest 20% test** (the file is time ordered).
* 10,000 fixed readers (same for all models) who liked at least one test book.
* Relevant = test rating >= 4; K = 10; Precision@10, Recall@10, NDCG@10 (+ HitRate, Coverage).
* RMSE / MAE on all 1.2M test ratings; pairs a model cannot score fall back to the reader's mean.
* ALS settings were chosen on a validation split cut from the training data only.

## GitHub
```bash
git init && git add . && git commit -m "BookWise"   # every team member should commit their own parts
git remote add origin <your-repo-url> && git push -u origin main
```
