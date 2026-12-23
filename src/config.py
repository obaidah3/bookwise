"""Central settings for BookWise (AID 411 Big Data project).

DATASET: goodbooks-10k (5,976,479 ratings, 53,424 users, 10,000 books)
  Home page : https://github.com/zygmuntz/goodbooks-10k
  Releases  : https://github.com/zygmuntz/goodbooks-10k/releases
  Licence   : CC BY-SA 4.0 (credit the author, Zygmunt Zajac)
Direct download links are in FILES below.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/"
FILES = {name: BASE_URL + name for name in
         ("ratings.csv", "books.csv", "book_tags.csv", "tags.csv")}

RAW = ROOT / "data" / "raw"
QUICK = os.environ.get("BOOKWISE_QUICK") == "1"      # small sample for a fast demo
PROCESSED = ROOT / "data" / ("processed_quick" if QUICK else "processed")
RESULTS = ROOT / ("results_quick" if QUICK else "results")
QUICK_FRACTION = 0.10

SEED = 411
K = 10
RELEVANT = 4.0            # a test book is "relevant" if rated >= 4
TRAIN_SHARE = 0.80        # first 80% of each user's ratings (by time)
EVAL_USERS = 2000 if QUICK else 10000   # same users for all 4 models
NEIGHBOURS = 50
CF_MIN_COMMON = 5
CF_SHRINK = 25.0
MAX_TAG_DF = 0.20         # drop tags found on more than 20% of books
TAGS_PER_BOOK = 25
DRIVER_MEMORY = os.environ.get("BOOKWISE_MEMORY", "5g")
