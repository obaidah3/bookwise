"""Spark session and small helpers shared by all stages."""
import csv
import json
import os
import sys
import time
from contextlib import contextmanager

from pyspark.sql import SparkSession

import config


def get_spark(cores=None):
    cores = cores or os.environ.get("BOOKWISE_CORES", "*")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    spark = (SparkSession.builder
             .appName("BookWise")
             .master(f"local[{cores}]")
             .config("spark.driver.memory", config.DRIVER_MEMORY)
             .config("spark.sql.shuffle.partitions", "64")
             .config("spark.sql.adaptive.enabled", "true")
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


@contextmanager
def timed(name, store):
    start = time.time()
    print(f"[start] {name}", flush=True)
    yield
    store[name] = round(time.time() - start, 1)
    print(f"[done ] {name}: {store[name]} s", flush=True)


def save_rows(rows, name):
    """Write a SMALL Spark result (already aggregated) to results/<name>.csv."""
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    rows = [r if isinstance(r, dict) else r.asDict() for r in rows]
    with open(config.RESULTS / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_json(obj, name):
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    with open(config.RESULTS / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def materialise(df, name):
    """Write to Parquet and read back: saves the result and cuts the lineage."""
    path = str(config.PROCESSED / name)
    df.write.mode("overwrite").parquet(path)
    return df.sparkSession.read.parquet(path)
