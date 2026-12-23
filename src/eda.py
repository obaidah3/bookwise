"""Step 2: exploratory analysis with Spark DataFrames."""
from pyspark.sql import functions as F

from common import save_rows


def run(spark, ratings, books, item_tags):
    save_rows(ratings.groupBy("rating").count().orderBy("rating").collect(), "eda_rating_distribution")

    per_user = ratings.groupBy("user_id").agg(F.count("*").alias("n"), F.avg("rating").alias("avg"))
    per_book = ratings.groupBy("book_id").agg(F.count("*").alias("n"), F.avg("rating").alias("avg"))

    def buckets(df, edges, name):
        col = F.lit(f"{edges[-1]}+")
        for low, high in reversed(list(zip(edges[:-1], edges[1:]))):
            col = F.when(F.col("n") < high, F.lit(f"{low}-{high - 1}")).otherwise(col)
        rows = (df.withColumn("bucket", col).groupBy("bucket")
                .agg(F.count("*").alias("count"), F.min("n").alias("low")).orderBy("low")
                .select("bucket", "count").collect())
        save_rows(rows, name)

    buckets(per_user, [1, 50, 75, 100, 125, 150, 175], "eda_ratings_per_user")
    buckets(per_book, [1, 100, 200, 400, 800, 1600, 5000], "eda_ratings_per_book")

    save_rows(per_book.join(books, "book_id").orderBy(F.desc("n")).limit(15)
              .select("title", "authors", F.col("n").alias("ratings"),
                      F.round("avg", 2).alias("mean_rating")).collect(), "eda_top_books")
    save_rows(item_tags.groupBy("tag_name").agg(F.count("*").alias("books"))
              .orderBy(F.desc("books"), "tag_name").limit(20).collect(), "eda_top_tags")
    save_rows(books.filter("year >= 1900")
              .groupBy((F.floor(F.col("year") / 10) * 10).cast("int").alias("decade"))
              .count().orderBy("decade").collect(), "eda_books_by_decade")

    # long tail: share of all ratings received by the most rated 10% of books
    total, n_books = ratings.count(), per_book.count()
    top = per_book.orderBy(F.desc("n")).limit(n_books // 10).agg(F.sum("n")).first()[0]
    u = per_user.agg(F.avg("n"), F.min("n"), F.max("n")).first()
    mean = ratings.agg(F.avg("rating")).first()[0]
    return {"top10pct_books_share": round(100 * top / total, 1),
            "avg_ratings_per_user": round(u[0], 1), "min_ratings_per_user": u[1],
            "max_ratings_per_user": u[2], "global_mean_rating": round(mean, 3)}
