"""Step 5: processing time on 10% / 25% / 50% / 100% of users, and on 1 vs all cores.

    python src/scalability.py          (run after run_pipeline.py)
"""
import json
import os
import subprocess
import sys

from pyspark.sql import functions as F

import config
import models as M
from common import get_spark, materialise, save_rows, timed

FRACTIONS = [0.10, 0.25, 0.50, 1.00]


def measure(cores, fractions):
    """One process per core setting, because a JVM cannot change its core count."""
    spark = get_spark(cores)
    spark.sparkContext.setCheckpointDir(str(config.ROOT / "data" / "checkpoints"))
    full = spark.read.parquet(str(config.PROCESSED / "train.parquet"))
    out = []
    # separate folder, so the timing runs never overwrite the real results
    config.PROCESSED = config.ROOT / "data" / "scalability"
    for fraction in fractions:
        times = {}
        train = materialise(full.filter(F.pmod(F.hash("user_id"), F.lit(100)) < int(fraction * 100)),
                            "train_part.parquet")
        n = train.count()
        with timed("aggregate_s", times):
            means = materialise(train.groupBy("user_id").agg(F.avg("rating").alias("user_mean")),
                                "means.parquet")
        with timed("popularity_s", times):
            M.Popularity().fit(train)
        with timed("item_cf_s", times):
            M.ItemCF().fit(train, means)
        with timed("als_s", times):
            M.ALSModel().fit_ranking(train)
        out.append({"cores": spark.sparkContext.defaultParallelism, "fraction": fraction,
                    "ratings": n, **times})
    spark.stop()
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1:                       # child process
        cores, fractions = sys.argv[1], [float(x) for x in sys.argv[2].split(",")]
        print("RESULT " + json.dumps(measure(cores, fractions)))
    else:
        jobs = [("*", FRACTIONS)]
        if (os.cpu_count() or 1) > 1:
            jobs.append(("1", [0.25, 1.00]))
        rows = []
        for cores, fractions in jobs:
            done = subprocess.run([sys.executable, __file__, cores, ",".join(map(str, fractions))],
                                  capture_output=True, text=True, check=True)
            line = [l for l in done.stdout.splitlines() if l.startswith("RESULT ")][0]
            rows += json.loads(line[7:])
            save_rows(rows, "scalability")
            print(f"cores={cores} finished")
