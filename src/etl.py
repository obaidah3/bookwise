"""Step 1: raw CSV -> cleaned Parquet, plus the chronological train/test split."""
from pyspark.sql import Window, functions as F

import config
from common import materialise

# shelves that describe the reader, not the book
NOISE = (r"(to-read|read|reading|favou?rite|own|library|kindle|ebook|e-book|audio|book-?club|"
         r"wish|buy|bought|borrow|default|finish|shelf|my-|did-not|dnf|20\d\d|19\d\d|stars?$|"
         r"^books?$|^novels?$|calibre|maybe|abandoned|re-?read|series$)")


def read_csv(spark, name):
    return (spark.read.option("header", True).option("multiLine", True)
            .option("escape", '"').csv(str(config.RAW / name)))


def load_ratings(spark):
    """ratings.csv is sorted by time, so the line number is our time stamp.
    zipWithIndex keeps the true file order (monotonically_increasing_id does not)."""
    lines = spark.sparkContext.textFile(str(config.RAW / "ratings.csv"))
    rows = (lines.zipWithIndex().filter(lambda x: x[1] > 0)
            .map(lambda x: (*map(int, x[0].split(",")), x[1])))
    return spark.createDataFrame(rows, "user_id int, book_id int, rating int, seq long")


def run(spark):
    raw = load_ratings(spark)
    n_raw = raw.count()
    # cleaning: valid ranges, no nulls, one rating per (user, book) - keep the latest
    w = Window.partitionBy("user_id", "book_id").orderBy(F.desc("seq"))
    clean = (raw.dropna().filter(F.col("rating").between(1, 5))
             .withColumn("rn", F.row_number().over(w)).filter("rn = 1").drop("rn"))
    if config.QUICK:
        clean = clean.filter(F.pmod(F.hash("user_id"), F.lit(100)) < int(config.QUICK_FRACTION * 100))
    ratings = materialise(clean, "ratings.parquet")

    # per-user chronological split
    by_user = Window.partitionBy("user_id")
    split = (ratings
             .withColumn("pos", F.row_number().over(by_user.orderBy("seq")))
             .withColumn("n", F.count("*").over(by_user))
             .withColumn("is_train", F.col("pos") <= F.floor(F.col("n") * config.TRAIN_SHARE)))
    split = materialise(split, "split.parquet")
    train = materialise(split.filter("is_train").select("user_id", "book_id", "rating", "seq"),
                        "train.parquet")
    test = materialise(split.filter(~F.col("is_train")).select("user_id", "book_id", "rating", "seq"),
                       "test.parquet")

    books = read_csv(spark, "books.csv").select(
        F.col("book_id").cast("int"), F.col("goodreads_book_id").cast("int"),
        "title", "authors",
        F.col("original_publication_year").cast("float").cast("int").alias("year"),
        F.col("language_code").alias("language"),
        F.col("average_rating").cast("double"), "image_url").dropDuplicates(["book_id"])
    books = materialise(books, "books.parquet")

    tags = read_csv(spark, "tags.csv").select(F.col("tag_id").cast("int"), "tag_name")
    book_tags = read_csv(spark, "book_tags.csv").select(
        F.col("goodreads_book_id").cast("int"), F.col("tag_id").cast("int"),
        F.col("count").cast("int"))
    item_tags = (book_tags.filter("count > 0")
                 .join(F.broadcast(tags), "tag_id")
                 .join(F.broadcast(books.select("book_id", "goodreads_book_id")), "goodreads_book_id")
                 .filter(~F.col("tag_name").rlike(NOISE))
                 .filter(F.col("tag_name").rlike("^[a-z][a-z-]{2,}$"))
                 .groupBy("book_id", "tag_name").agg(F.sum("count").alias("count")))
    item_tags = materialise(item_tags, "item_tags.parquet")

    info = {"raw_ratings": n_raw, "clean_ratings": ratings.count(),
            "users": ratings.select("user_id").distinct().count(),
            "books_rated": ratings.select("book_id").distinct().count(),
            "books": books.count(), "train_rows": train.count(), "test_rows": test.count(),
            "item_tag_rows": item_tags.count(),
            "distinct_tags": item_tags.select("tag_name").distinct().count(),
            "quick_mode": config.QUICK}
    info["sparsity_pct"] = round(100 * (1 - info["clean_ratings"] /
                                        (info["users"] * info["books_rated"])), 3)
    return info
