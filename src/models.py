"""Step 3: the four recommendation models (Spark DataFrames + MLlib only).

Every model offers two things:
  recommend(users)  -> (user_id, book_id, score)   candidates, unseen books only
  predict(pairs)    -> (user_id, book_id, pred)    predicted rating 1..5
"""
from pyspark.ml.feature import IDF
from pyspark.ml.functions import vector_to_array
from pyspark.ml.linalg import Vectors, VectorUDT
from pyspark.ml.recommendation import ALS
from pyspark.sql import Window, functions as F

import config
from common import materialise


def top_n(df, key, score, n, tie):
    w = Window.partitionBy(key).orderBy(F.desc(score), F.asc(tie))
    return df.withColumn("rank", F.row_number().over(w)).filter(F.col("rank") <= n)


def unseen(candidates, train):
    return candidates.join(train.select("user_id", "book_id"), ["user_id", "book_id"], "left_anti")


def finish_predictions(pairs, raw, user_means):
    """Fill pairs a model cannot score with the user's mean, then clip to 1..5."""
    return (pairs.join(raw, ["user_id", "book_id"], "left")
            .join(user_means, "user_id", "left")
            .withColumn("pred", F.least(F.lit(5.0), F.greatest(F.lit(1.0),
                        F.coalesce("pred", "user_mean", F.lit(3.9)))))
            .select("user_id", "book_id", "rating", "pred"))


# ---------------------------------------------------------------- 1. popularity
class Popularity:
    """Ranking: number of users who liked the book (rating >= 4).
    Rating : Bayesian (damped) book mean, so a book with 3 ratings cannot win."""
    name = "Popularity"

    def fit(self, train, damping=25.0):
        self.train = train
        self.mean = train.agg(F.avg("rating")).first()[0]
        stats = train.groupBy("book_id").agg(
            F.sum((F.col("rating") >= config.RELEVANT).cast("int")).alias("likes"),
            F.sum("rating").alias("s"), F.count("*").alias("n"))
        self.stats = materialise(stats.withColumn(
            "bayes", (F.col("s") + damping * self.mean) / (F.col("n") + damping)), "pop_stats.parquet")
        return self

    def recommend(self, users):
        head = self.stats.orderBy(F.desc("likes"), "book_id").limit(300).select(
            "book_id", F.col("likes").cast("double").alias("score"))
        return unseen(users.crossJoin(F.broadcast(head)), self.train)

    def predict(self, pairs, user_means):
        raw = pairs.join(self.stats.select("book_id", F.col("bayes").alias("pred")), "book_id")
        return finish_predictions(pairs, raw.select("user_id", "book_id", "pred"), user_means)


# ------------------------------------------------- shared neighbourhood scoring
class Neighbourhood:
    """Base class for item-item models. self.rank_sim / self.rate_sim hold
    (book_id, other_id, sim) with the NEIGHBOURS most similar books."""

    def recommend(self, users):
        liked = (self.train.join(users, "user_id", "left_semi")
                 .filter(F.col("rating") >= config.RELEVANT)
                 .select("user_id", F.col("book_id").alias("other_id"), "rating"))
        scores = (liked.join(self.rank_sim, "other_id")
                  .groupBy("user_id", "book_id")
                  .agg(F.sum(F.col("sim") * (F.col("rating") - 3)).alias("score")))
        return unseen(scores, self.train)

    def predict(self, pairs, user_means):
        hist = self.train.select("user_id", F.col("book_id").alias("other_id"),
                                 F.col("rating").alias("r"))
        raw = (pairs.select("user_id", "book_id")
               .join(self.rate_sim, "book_id")
               .join(hist, ["user_id", "other_id"])
               .join(user_means, "user_id")
               .groupBy("user_id", "book_id", "user_mean")
               .agg((F.sum(F.col("sim") * (F.col("r") - F.col("user_mean")))
                     / F.sum(F.abs("sim"))).alias("dev"))
               .select("user_id", "book_id", (F.col("user_mean") + F.col("dev")).alias("pred")))
        return finish_predictions(pairs, raw, user_means)


# ------------------------------------------------ 2. item-based collaborative
class ItemCF(Neighbourhood):
    """Item-item collaborative filtering.
    Ranking: cosine similarity of "who liked the book".
    Rating : adjusted cosine (ratings centred on each user's mean).
    Both are shrunk by n/(n+CF_SHRINK) so thin evidence counts less."""
    name = "Item-based CF"

    def fit(self, train, user_means):
        self.train = train
        data = (train.join(user_means, "user_id")
                .select("user_id", "book_id",
                        (F.col("rating") - F.col("user_mean")).alias("c"),
                        (F.col("rating") >= config.RELEVANT).cast("int").alias("liked"))
                .repartition(128, "user_id"))
        a = data.select("user_id", F.col("book_id").alias("i"), F.col("c").alias("ci"),
                        F.col("liked").alias("li"))
        b = data.select("user_id", F.col("book_id").alias("j"), F.col("c").alias("cj"),
                        F.col("liked").alias("lj"))
        pairs = (a.join(b, "user_id").filter("i < j").groupBy("i", "j").agg(
            F.count("*").alias("common"),
            F.sum(F.col("ci") * F.col("cj")).alias("dot"),
            F.sum(F.col("ci") * F.col("ci")).alias("ni"),
            F.sum(F.col("cj") * F.col("cj")).alias("nj"),
            F.sum(F.col("li") * F.col("lj")).alias("both_liked"))
            .filter(F.col("common") >= config.CF_MIN_COMMON))
        pairs = materialise(pairs, "cf_pairs.parquet")
        likes = data.groupBy("book_id").agg(F.sum("liked").alias("likes"))
        sym = pairs.select(F.col("i").alias("book_id"), F.col("j").alias("other_id"),
                           "common", "dot", "ni", "nj", "both_liked").unionByName(
            pairs.select(F.col("j").alias("book_id"), F.col("i").alias("other_id"),
                         "common", "dot", F.col("nj").alias("ni"), F.col("ni").alias("nj"),
                         "both_liked"))
        rank = (sym.filter("both_liked > 0")
                .join(likes.withColumnRenamed("likes", "l1"), "book_id")
                .join(likes.select(F.col("book_id").alias("other_id"), F.col("likes").alias("l2")),
                      "other_id")
                .withColumn("sim", F.col("both_liked") / F.sqrt(F.col("l1") * F.col("l2"))
                            * F.col("both_liked") / (F.col("both_liked") + config.CF_SHRINK)))
        self.rank_sim = materialise(top_n(rank, "book_id", "sim", config.NEIGHBOURS, "other_id")
                                    .select("book_id", "other_id", "sim"), "cf_rank_sim.parquet")
        rate = (sym.filter("ni > 0 AND nj > 0")
                .withColumn("sim", F.col("dot") / F.sqrt(F.col("ni") * F.col("nj"))
                            * F.col("common") / (F.col("common") + config.CF_SHRINK))
                .filter("sim > 0"))
        self.rate_sim = materialise(top_n(rate, "book_id", "sim", config.NEIGHBOURS, "other_id")
                                    .select("book_id", "other_id", "sim"), "cf_rate_sim.parquet")
        return self


# ----------------------------------------------------------------------- 3. ALS
class ALSModel:
    """Spark MLlib ALS. Two fits, because the two tasks differ:
      explicit ALS -> rating prediction (RMSE/MAE)
      implicit ALS -> top-K ranking (confidence grows with the rating)"""
    name = "ALS"

    def __init__(self, explicit=None, implicit=None):
        self.explicit = explicit or {"rank": 20, "regParam": 0.08, "maxIter": 12}
        self.implicit = implicit or {"rank": 48, "regParam": 0.1, "alpha": 10.0, "maxIter": 12}

    @staticmethod
    def make(params, implicit):
        return ALS(userCol="user_id", itemCol="book_id", ratingCol="value",
                   implicitPrefs=implicit, coldStartStrategy="drop", seed=config.SEED,
                   checkpointInterval=5, **params)

    def fit_rating(self, train):
        self.mu = train.agg(F.avg("rating")).first()[0]
        # factorise the residual after user + book biases
        self.bi = materialise(train.groupBy("book_id").agg(
            (F.sum(F.col("rating") - self.mu) / (F.count("*") + 10)).alias("bi")), "als_bi.parquet")
        self.bu = materialise(train.join(self.bi, "book_id").groupBy("user_id").agg(
            (F.sum(F.col("rating") - self.mu - F.col("bi")) / (F.count("*") + 10)).alias("bu")),
            "als_bu.parquet")
        residual = (train.join(self.bi, "book_id").join(self.bu, "user_id")
                    .withColumn("value", F.col("rating") - self.mu - F.col("bi") - F.col("bu")))
        self.rating_model = self.make(self.explicit, False).fit(residual)
        return self

    def fit_ranking(self, train):
        self.train = train
        data = train.withColumn("value", F.when(F.col("rating") >= 3, F.col("rating") - 2.0)
                                .otherwise(F.lit(0.0)))
        self.rank_model = self.make(self.implicit, True).fit(data)
        return self

    def recommend(self, users):
        recs = self.rank_model.recommendForUserSubset(users, config.K + 200)
        flat = recs.select("user_id", F.explode("recommendations").alias("r")).select(
            "user_id", F.col("r.book_id").alias("book_id"), F.col("r.rating").alias("score"))
        return unseen(flat, self.train)

    def predict(self, pairs, user_means):
        base = (pairs.join(self.bi, "book_id", "left").join(self.bu, "user_id", "left")
                .fillna(0.0, ["bi", "bu"]))
        scored = self.rating_model.setColdStartStrategy("nan").transform(base)
        raw = scored.select("user_id", "book_id",
                            (F.lit(self.mu) + F.col("bi") + F.col("bu") +
                             F.when(F.isnan("prediction"), 0.0).otherwise(F.col("prediction"))
                             ).alias("pred"))
        return finish_predictions(pairs, raw, user_means)


# ------------------------------------------------------------- 4. content-based
class ContentBased(Neighbourhood):
    """TF-IDF over each book's reader tags + its authors; cosine similarity.
    Term frequency is log(1 + tag count)."""
    name = "Content-based"

    def fit(self, train, books, item_tags):
        self.train = train
        spark = train.sparkSession
        n_books = books.count()
        usage = item_tags.groupBy("tag_name").agg(F.count("*").alias("df"))
        keep = usage.filter((F.col("df") >= 3) & (F.col("df") <= config.MAX_TAG_DF * n_books))
        tags = top_n(item_tags.join(F.broadcast(keep), "tag_name"), "book_id", "count",
                     config.TAGS_PER_BOOK, "tag_name")
        tag_terms = tags.select("book_id", F.col("tag_name").alias("term"),
                                F.log1p("count").alias("tf"))
        authors = books.select("book_id", F.explode(F.split("authors", r",\s*")).alias("a"))
        author_terms = authors.select("book_id", F.concat(F.lit("author:"), F.lower("a")).alias("term"),
                                      F.lit(5.0).alias("tf"))
        # a book can list the same author twice -> keep one row per (book, term)
        terms = (tag_terms.unionByName(author_terms)
                 .groupBy("book_id", "term").agg(F.max("tf").alias("tf")))
        vocab = materialise(terms.select("term").distinct().coalesce(1)
                            .withColumn("tid", F.row_number().over(Window.orderBy("term")) - 1),
                            "vocab.parquet")
        size = vocab.count()

        to_vector = F.udf(lambda pairs: Vectors.sparse(size, sorted((p[0], p[1]) for p in pairs)),
                          VectorUDT())
        docs = (terms.join(vocab, "term").groupBy("book_id")
                .agg(F.collect_list(F.struct("tid", "tf")).alias("p"))
                .select("book_id", to_vector("p").alias("tf_vec")))
        docs = materialise(docs, "content_tf.parquet")
        tfidf = IDF(inputCol="tf_vec", outputCol="vec").fit(docs).transform(docs)

        # explode to (book, term, weight) and L2-normalise, so cosine = sum of products
        values = F.udf(lambda v: [(int(i), float(x)) for i, x in zip(v.indices, v.values)],
                       "array<struct<tid:int,w:double>>")
        long = tfidf.select("book_id", F.explode(values("vec")).alias("p")).select(
            "book_id", "p.tid", "p.w").filter("w > 0")
        norm = long.groupBy("book_id").agg(F.sqrt(F.sum(F.col("w") ** 2)).alias("norm"))
        long = materialise(long.join(norm, "book_id")
                           .select("book_id", "tid", (F.col("w") / F.col("norm")).alias("w")),
                           "content_weights.parquet")
        other = long.select(F.col("book_id").alias("other_id"), "tid", F.col("w").alias("w2"))
        sims = (long.repartition(128, "tid").join(other, "tid").filter("book_id != other_id")
                .groupBy("book_id", "other_id").agg(F.sum(F.col("w") * F.col("w2")).alias("sim"))
                .filter("sim > 0.05"))
        sims = materialise(top_n(sims, "book_id", "sim", config.NEIGHBOURS, "other_id")
                           .select("book_id", "other_id", "sim"), "content_sim.parquet")
        self.rank_sim = self.rate_sim = sims
        return self
