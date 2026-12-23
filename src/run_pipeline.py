"""Run everything: download -> Parquet -> EDA -> 4 models -> evaluation -> exports.

    python src/run_pipeline.py            full data (all ratings)
    python src/run_pipeline.py --quick    10% of users, for a live demo
    python src/run_pipeline.py --tune     also search the ALS settings on a validation split
"""
import argparse
import json
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--quick", action="store_true")
parser.add_argument("--tune", action="store_true")
args = parser.parse_args()
if args.quick:
    os.environ["BOOKWISE_QUICK"] = "1"

from pyspark.sql import Window, functions as F   # noqa: E402

import config            # noqa: E402
import download_data     # noqa: E402
import eda               # noqa: E402
import etl               # noqa: E402
import evaluate as ev    # noqa: E402
import models as M       # noqa: E402
from common import get_spark, materialise, save_json, save_rows, timed   # noqa: E402


def tune(spark, train):
    """Grid search on a validation split cut from TRAIN only (test stays untouched)."""
    w = Window.partitionBy("user_id")
    t = (train.withColumn("pos", F.row_number().over(w.orderBy("seq")))
         .withColumn("n", F.count("*").over(w)))
    fit = materialise(t.filter(F.col("pos") <= F.floor(F.col("n") * 0.875)).drop("pos", "n"), "val_fit.parquet")
    val = materialise(t.filter(F.col("pos") > F.floor(F.col("n") * 0.875)).drop("pos", "n"), "val.parquet")
    means = fit.groupBy("user_id").agg(F.avg("rating").alias("user_mean"))
    users = materialise(ev.eval_users(val).limit(3000), "val_users.parquet")
    n_books = fit.select("book_id").distinct().count()
    log, best_e, best_i = [], None, None
    for rank, reg in [(10, 0.08), (20, 0.08), (20, 0.15), (50, 0.15)]:
        params = {"rank": rank, "regParam": reg, "maxIter": 12}
        model = M.ALSModel(explicit=params).fit_rating(fit)
        score = ev.rating_metrics(model.predict(val, means))["RMSE"]
        log.append({"model": "explicit", "rank": rank, "regParam": reg, "alpha": "",
                    "metric": "val RMSE", "value": round(score, 4)})
        print("   ", log[-1], flush=True)
        if best_e is None or score < best_e[0]:
            best_e = (score, params)
    for rank, alpha in [(48, 0.3), (48, 1.0), (48, 2.0), (48, 10.0), (48, 40.0), (100, 1.0)]:
        params = {"rank": rank, "regParam": 0.1, "alpha": alpha, "maxIter": 12}
        model = M.ALSModel(implicit=params).fit_ranking(fit)
        score = ev.ranking_metrics(ev.top_k(model.recommend(users)), val, users, n_books)[0][f"NDCG@{config.K}"]
        log.append({"model": "implicit", "rank": rank, "regParam": 0.1, "alpha": alpha,
                    "metric": "val NDCG@10", "value": round(score, 4)})
        print("   ", log[-1], flush=True)
        if best_i is None or score > best_i[0]:
            best_i = (score, params)
    save_rows(log, "als_tuning")
    save_json({"explicit": best_e[1], "implicit": best_i[1]}, "als_best")


def main():
    times = {}
    with timed("0 download", times):
        download_data.main()
    spark = get_spark()
    spark.sparkContext.setCheckpointDir(str(config.ROOT / "data" / "checkpoints"))
    read = lambda name: spark.read.parquet(str(config.PROCESSED / name))

    with timed("1 etl to parquet", times):
        info = etl.run(spark)
    ratings, train, test = read("ratings.parquet"), read("train.parquet"), read("test.parquet")
    books, item_tags = read("books.parquet"), read("item_tags.parquet")
    with timed("2 eda", times):
        info.update(eda.run(spark, ratings, books, item_tags))

    means = materialise(train.groupBy("user_id").agg(F.avg("rating").alias("user_mean")),
                        "user_means.parquet")
    if args.tune:
        with timed("3 als tuning", times):
            tune(spark, train)
    # settings found by --tune are stored in results/als_best.json and reused
    best_file = config.ROOT / "results" / "als_best.json"
    best = json.loads(best_file.read_text()) if best_file.exists() else {}

    users = materialise(ev.eval_users(test), "eval_users.parquet")
    n_books = info["books_rated"]
    info["eval_users"] = users.count()

    table, activity, predictions, built = [], [], {}, {}
    builders = {
        "Popularity": lambda: M.Popularity().fit(train),
        "Item-based CF": lambda: M.ItemCF().fit(train, means),
        "ALS": lambda: M.ALSModel(best.get("explicit"), best.get("implicit"))
                        .fit_rating(train).fit_ranking(train),
        "Content-based": lambda: M.ContentBased().fit(train, books, item_tags),
    }
    for name, build in builders.items():
        slug = name.lower().replace(" ", "_").replace("-", "_")
        row = {}
        with timed(f"fit {name}", times):
            model = built[name] = build()
        with timed(f"rank {name}", times):
            recs = materialise(ev.top_k(model.recommend(users)).select("user_id", "book_id", "rank"),
                               f"recs_{slug}.parquet")
            ranking, per_user = ev.ranking_metrics(recs, test, users, n_books)
        with timed(f"predict {name}", times):
            pred = materialise(model.predict(test, means), f"pred_{slug}.parquet")
            row.update(ev.rating_metrics(pred))
        row.update(ranking)
        table.append({"Model": name, **{k: round(v, 4) for k, v in row.items()},
                      "Fit_s": times[f"fit {name}"], "Rank_s": times[f"rank {name}"]})
        predictions[name] = recs
        # how good is the model for light vs heavy readers?
        history = train.groupBy("user_id").count()
        groups = (per_user.join(history, "user_id")
                  .withColumn("group", F.when(F.col("count") < 75, "1. light (<75 ratings)")
                              .when(F.col("count") < 100, "2. medium (75-99)")
                              .otherwise("3. heavy (100+)"))
                  .groupBy("group").agg(F.avg("ndcg").alias("ndcg"), F.count("*").alias("users"))
                  .orderBy("group").collect())
        activity += [{"Model": name, "group": g["group"], "NDCG@10": round(g["ndcg"], 4),
                      "users": g["users"]} for g in groups]
        save_rows(table, "model_comparison")        # saved after each model
        print("   ", table[-1], flush=True)
    save_rows(activity, "ndcg_by_activity")

    with timed("5 export for dashboard", times):
        export_examples(users, predictions, built, train, test, books)
    save_json(info, "dataset_summary")
    save_json(times, "stage_times")
    print("\nFinished. Results are in", config.RESULTS)
    spark.stop()


def export_examples(users, predictions, built, train, test, books):
    """Small files for the dashboard: 100 sample users and similar books."""
    sample = users.orderBy(F.xxhash64("user_id", F.lit(7))).limit(100)
    info = books.select("book_id", "title", "authors")
    held = test.filter(F.col("rating") >= config.RELEVANT).select(
        "user_id", "book_id", F.lit(1).alias("liked_later"))
    rows = []
    for name, recs in predictions.items():
        rows += (recs.join(sample, "user_id", "left_semi").join(info, "book_id")
                 .join(held, ["user_id", "book_id"], "left").fillna(0, ["liked_later"])
                 .select(F.lit(name).alias("model"), "user_id", "rank", "title", "authors", "liked_later")
                 .orderBy("user_id", "rank").collect())
    save_rows(rows, "sample_recommendations")
    save_rows(M.top_n(train.join(sample, "user_id", "left_semi"), "user_id", "rating", 10, "book_id")
              .join(info, "book_id").select("user_id", "title", "authors", "rating")
              .orderBy("user_id", F.desc("rating")).collect(), "sample_history")
    popular = built["Popularity"].stats.orderBy(F.desc("likes")).limit(1000).select("book_id")
    similar = []
    for name in ("Content-based", "Item-based CF"):
        sim = built[name].rank_sim.join(F.broadcast(popular), "book_id", "left_semi")
        similar += (M.top_n(sim, "book_id", "sim", 10, "other_id")
                    .join(info.select("book_id", "title"), "book_id")
                    .join(info.select(F.col("book_id").alias("other_id"),
                                      F.col("title").alias("similar_title"),
                                      F.col("authors").alias("similar_authors")), "other_id")
                    .select(F.lit(name).alias("model"), "title", "rank", "similar_title",
                            "similar_authors", F.round("sim", 4).alias("similarity"))
                    .orderBy("title", "rank").collect())
    save_rows(similar, "similar_books")


if __name__ == "__main__":
    sys.exit(main())
