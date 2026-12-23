"""Step 4: the same split, users and metrics for every model."""
import math

from pyspark.sql import functions as F

import config
from models import top_n


def eval_users(test):
    """A fixed, reproducible sample of users who liked at least one test book."""
    users = test.filter(F.col("rating") >= config.RELEVANT).select("user_id").distinct()
    return users.orderBy(F.xxhash64("user_id", F.lit(config.SEED))).limit(config.EVAL_USERS)


def rating_metrics(pred):
    r = pred.agg(F.sqrt(F.avg((F.col("rating") - F.col("pred")) ** 2)).alias("rmse"),
                 F.avg(F.abs(F.col("rating") - F.col("pred"))).alias("mae")).first()
    return {"RMSE": r["rmse"], "MAE": r["mae"]}


def ranking_metrics(recs, test, users, n_books, k=config.K):
    """recs: (user_id, book_id, rank<=k). Binary relevance: test rating >= 4."""
    relevant = (test.join(users, "user_id", "left_semi")
                .filter(F.col("rating") >= config.RELEVANT).select("user_id", "book_id"))
    n_rel = relevant.groupBy("user_id").agg(F.count("*").alias("n_rel"))
    hits = (recs.join(relevant, ["user_id", "book_id"]).groupBy("user_id")
            .agg(F.count("*").alias("hits"),
                 F.sum(1.0 / F.log2(F.col("rank") + 1)).alias("dcg")))
    # ideal DCG for min(n_rel, k) relevant books
    ideal = F.create_map(*[F.lit(x) for n in range(1, k + 1)
                           for x in (n, sum(1 / math.log2(i + 2) for i in range(n)))])
    per_user = (users.join(n_rel, "user_id").join(hits, "user_id", "left").fillna(0, ["hits", "dcg"])
                .withColumn("precision", F.col("hits") / k)
                .withColumn("recall", F.col("hits") / F.col("n_rel"))
                .withColumn("ndcg", F.col("dcg") / ideal[F.least(F.col("n_rel"), F.lit(k)).cast("int")])
                .withColumn("hit", (F.col("hits") > 0).cast("int")))
    r = per_user.agg(F.avg("precision"), F.avg("recall"), F.avg("ndcg"), F.avg("hit")).first()
    covered = recs.select("book_id").distinct().count()
    return {f"Precision@{k}": r[0], f"Recall@{k}": r[1], f"NDCG@{k}": r[2],
            f"HitRate@{k}": r[3], "Coverage%": 100 * covered / n_books}, per_user


def top_k(candidates):
    return top_n(candidates, "user_id", "score", config.K, "book_id")
