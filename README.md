# BookWise — Big Data Book Recommendation System

<p align="center">
  <strong>Four recommendation models · Apache Spark · MLlib · Streamlit · Power BI</strong>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="Apache Spark" src="https://img.shields.io/badge/Apache%20Spark-PySpark-E25A1C?logo=apachespark&logoColor=white">
  <img alt="MLlib" src="https://img.shields.io/badge/Spark-MLlib-F36C21">
  <img alt="Streamlit" src="https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="Power BI" src="https://img.shields.io/badge/BI-Power%20BI-F2C811?logo=powerbi&logoColor=black">
  <img alt="License" src="https://img.shields.io/badge/Dataset%20license-CC%20BY--SA%204.0-blue">
</p>

BookWise is an end-to-end Big Data book recommendation project developed for **AID 411 — Big Data**. It uses **PySpark in local mode** to process the `goodbooks-10k` dataset, builds four recommendation approaches, evaluates them under one shared experimental protocol, measures processing scalability, and exposes the results through two dashboard options:

- **Streamlit:** the interactive dashboard included with the original application.
- **Power BI:** an additional, ready-to-open seven-page PBIP report project included in `powerbi/`.

The central design principle is a fair comparison: every model uses the same chronological train/test split, the same evaluation readers, and the same metric definitions.

> **Main finding:** Item-based Collaborative Filtering achieves the strongest top-10 ranking quality (NDCG@10 = **0.0877**), while ALS achieves the lowest rating-prediction error (RMSE = **0.8520**). Content-based filtering achieves the broadest catalogue coverage (**69.90%**).

---

## Contents

- [Project at a glance](#project-at-a-glance)
- [Features](#features)
- [Dashboard preview](#dashboard-preview)
- [System architecture](#system-architecture)
- [Dataset](#dataset)
- [Data engineering pipeline](#data-engineering-pipeline)
- [Train/test design and leakage prevention](#traintest-design-and-leakage-prevention)
- [Recommendation models](#recommendation-models)
- [Evaluation methodology](#evaluation-methodology)
- [Experimental results](#experimental-results)
- [Scalability experiment](#scalability-experiment)
- [Streamlit dashboard](#streamlit-dashboard)
- [Power BI report](#power-bi-report)
- [Repository structure](#repository-structure)
- [Environment and installation](#environment-and-installation)
- [Run BookWise](#run-bookwise)
- [Outputs and data dictionary](#outputs-and-data-dictionary)
- [Reproducibility and configuration](#reproducibility-and-configuration)
- [Limitations and future work](#limitations-and-future-work)
- [Troubleshooting](#troubleshooting)
- [Team](#team)
- [References and attribution](#references-and-attribution)

---

## Project at a glance

| Item | Description |
|---|---|
| Project | BookWise — Four-Model Book Recommendation System |
| Course | AID 411 — Big Data, Fall 2026 |
| Dataset | `goodbooks-10k` |
| Processing engine | Apache Spark using PySpark DataFrames |
| Machine learning | Spark MLlib ALS and IDF, plus DataFrame-based recommendation models |
| Storage | Parquet for processed and intermediate Spark tables; CSV/JSON for compact outputs |
| Recommendation tasks | Top-10 ranking and explicit rating prediction |
| Models | Popularity, Item-based CF, ALS, Content-based TF-IDF |
| Evaluation | RMSE, MAE, Precision@10, Recall@10, NDCG@10, HitRate@10, Coverage |
| Interactive application | Streamlit |
| Additional BI layer | Power BI Desktop project (PBIP) |
| Execution mode | Spark local mode; no multi-node cluster is required |

### Dataset scale

| Statistic | Value |
|---|---:|
| Ratings | **5,976,479** |
| Readers | **53,424** |
| Books | **10,000** |
| Mean rating | **3.92 / 5** |
| Average ratings per reader | **111.9** |
| Minimum / maximum ratings per reader | **19 / 200** |
| Clean book-tag rows | **539,206** |
| Distinct retained tags | **25,812** |
| Empty cells in reader-book matrix | **98.881%** |
| Ratings received by the most-rated 10% of books | **53.2%** |

The cleaning stage retained all 5,976,479 rating rows in the delivered full run because the source ratings were valid. The ETL still performs null/range checks and duplicate handling so that the pipeline has explicit data-quality rules.

---

## Features

### Big Data processing

- Downloads the four source CSV files when they are not already available locally.
- Reads and processes the ratings with Spark.
- Preserves the original line order of the time-sorted ratings file for chronological splitting.
- Cleans and deduplicates ratings and filters noisy book tags.
- Materialises intermediate Spark DataFrames as Parquet.
- Computes EDA summaries using Spark DataFrames and aggregations.

### Recommendation and prediction

- Produces top-10 recommendations from four different modelling strategies.
- Excludes books already present in a reader's training history.
- Predicts numeric ratings for test user-book pairs.
- Falls back to the reader's mean rating when a model cannot score a pair, then clips predictions to the valid 1–5 range.
- Uses validation data derived from the training portion only when tuning ALS hyperparameters.

### Evaluation and analysis

- Applies the same chronological split to all models.
- Uses the same fixed evaluation-reader sample for every model's ranking evaluation.
- Reports ranking quality and rating-prediction error separately.
- Breaks down NDCG by reader activity level.
- Measures training time over multiple data sizes and CPU-core settings.

### Visualisation

- Five Streamlit pages for insights, comparison, recommendations, similar books, and scalability.
- Seven Power BI report pages for deeper analytical exploration, including separate data-distribution and ALS-tuning pages.

---

## Dashboard preview

The screenshots below are from the delivered Streamlit application.

### 1. Key insights

![BookWise key insights dashboard](docs/img/dash_key_insights.png)

The page displays the dataset KPIs, rating distributions, reader/book activity buckets, frequent tags, publication decades, and most-rated books.

### 2. Model comparison

![BookWise model comparison dashboard](docs/img/dash_model_comparison.png)

The page compares all four models using the same experiment protocol and lets the viewer select a metric for visual comparison. It also shows NDCG by reader activity group.

### 3. Recommendations

![BookWise recommendations dashboard](docs/img/dash_recommendations.png)

A sample reader can be selected to inspect highly rated training-history books and the top-10 lists produced by each model. A check mark indicates that the reader later rated the recommended test-period book at least 4/5.

### 4. Similar books

![BookWise similar books dashboard](docs/img/dash_similar_books.png)

The viewer selects a source book and compares its nearest neighbours from Content-based and Item-based CF.

### 5. Scalability

![BookWise scalability dashboard](docs/img/dash_scalability.png)

The page displays runtime measurements across data sizes and CPU-core settings.

---

## System architecture

### End-to-end flow

```mermaid
flowchart TD
    A[goodbooks-10k source CSV files] --> B[Download and ingest]
    B --> C[Spark ETL and data cleaning]
    C --> D[Parquet materialisation]
    D --> E[Chronological 80/20 split per reader]
    E --> F[Exploratory Data Analysis]
    E --> G[Train four recommendation models]
    F --> H[Dataset summaries and EDA outputs]
    G --> I[Top-K recommendation generation]
    G --> J[Rating prediction]
    I --> K[Ranking evaluation]
    J --> L[RMSE and MAE evaluation]
    K --> M[CSV and JSON result exports]
    L --> M
    H --> M
    M --> N[Streamlit dashboard]
    M --> O[Power BI report]
    M --> P[DOCX report and PPTX presentation]
```

The pipeline diagram included in the project report is also available as an image:

![BookWise end-to-end pipeline](docs/img/pipeline.png)

### Runtime responsibilities

```mermaid
flowchart LR
    subgraph Spark[Apache Spark processing]
        A[CSV ingestion] --> B[ETL / DataFrames]
        B --> C[Parquet]
        C --> D[EDA]
        C --> E[Model fitting]
        E --> F[Evaluation]
        F --> G[Small CSV / JSON exports]
    end
    G --> H[Streamlit]
    G --> I[Power BI]
    G --> J[Report builder]
```

**Important implementation boundary:** Spark is responsible for data processing, model fitting, recommendations, and evaluation. Streamlit and Power BI consume compact exported result tables. Pandas is used only in the Streamlit presentation layer to read small CSV result files; it is not used for the Spark pipeline's data processing.

### Pipeline modules

| Stage | File | Responsibility |
|---|---|---|
| Configuration | `src/config.py` | Paths, dataset URLs, split ratio, thresholds, model constants, Spark memory |
| Spark session and helpers | `src/common.py` | Spark session, timing, Parquet materialisation, CSV/JSON export helpers |
| Download | `src/download_data.py` | Downloads missing raw CSV files |
| ETL | `src/etl.py` | Rating order, cleaning, deduplication, split, books and tag preparation |
| EDA | `src/eda.py` | Rating, reader, book, tag, and decade summaries |
| Models | `src/models.py` | Four recommendation models and shared scoring utilities |
| Evaluation | `src/evaluate.py` | Rating and ranking metrics, evaluation-user selection |
| Orchestration | `src/run_pipeline.py` | Executes the complete training/evaluation/export workflow |
| Scalability | `src/scalability.py` | Runtime measurements across data fractions and CPU-core counts |
| Streamlit | `dashboard/app.py` | Interactive results dashboard |
| Document generation | `docs/build_docs.py` | Builds the DOCX report and PPTX presentation from result files |

---

## Dataset

### Source

BookWise uses the **goodbooks-10k** dataset published by Zygmunt Zajac.

- Project page: <https://github.com/zygmuntz/goodbooks-10k>
- Dataset licence: **CC BY-SA 4.0**. Attribute the dataset to Zygmunt Zajac and comply with the licence terms when redistributing dataset-derived material.
- The project downloads the raw files from the URLs configured in `src/config.py`.

### Source files

| File | Main fields | Role |
|---|---|---|
| `ratings.csv` | `user_id`, `book_id`, `rating` | Reader-book ratings (1–5); source file is ordered by time |
| `books.csv` | `book_id`, Goodreads ID, title, authors, publication year, language, average rating, image URL | Book metadata |
| `book_tags.csv` | Goodreads book ID, tag ID, count | Tag usage counts for each book |
| `tags.csv` | `tag_id`, `tag_name` | Tag identifier-to-name mapping |

### Why this dataset is suitable

1. **Volume:** nearly six million rating records, comfortably above the one-million-record scale requirement.
2. **Users and items:** 53,424 readers and 10,000 books provide a substantial user-item interaction matrix.
3. **Sparsity:** 98.881% of possible reader-book combinations are not rated, making recommendation non-trivial.
4. **Content metadata:** tags and authors support content-based recommendations in addition to collaborative filtering.
5. **Long-tail behaviour:** the most-rated 10% of books account for 53.2% of ratings, making popularity bias measurable.

### Rating matrix and sparsity

A rating matrix conceptually looks like this:

| Reader | Book A | Book B | Book C | Book D |
|---|---:|---:|---:|---:|
| Reader 1 | 5 | — | 4 | — |
| Reader 2 | — | 3 | — | — |
| Reader 3 | 4 | — | — | 5 |

The dash means there is no recorded rating. The matrix is sparse because readers rate only a small fraction of all available books.

The project's sparsity calculation is:

\[
\text{Sparsity} = 1 - \frac{\text{number of observed ratings}}{\text{number of readers} \times \text{number of books}}.
\]

For the full dataset, the reported sparsity is **98.881%**.

### Rating distribution

![Goodreads rating distribution](docs/img/readme_rating_distribution.png)

The mean rating is 3.92. BookWise therefore defines a relevant test item as a book with an actual rating of **4 or 5**.

---

## Data engineering pipeline

### 1. Download and ingestion

`src/download_data.py` downloads the raw source files into `data/raw/` if they are not already present. The download URLs are defined centrally in `src/config.py`.

### 2. Recovering the source order

The ratings file is time-ordered, but it does not provide a conventional timestamp column for each row. BookWise reads the file with Spark's RDD API and uses `zipWithIndex()` to attach the original row position as `seq`.

This is deliberate: `monotonically_increasing_id()` does not preserve the original file order and is not suitable for reconstructing this sequence.

The `seq` value is used as an **ordering proxy** for the file's chronology; it is not a real-world datetime.

### 3. Cleaning and deduplication

The ETL stage applies the following rules:

- Drop rows with null values.
- Keep ratings in the inclusive range 1–5.
- If the same reader rated the same book more than once, keep the latest row according to `seq`.
- In quick mode, retain a deterministic 10% hash-based sample of readers.

The delivered full run retained all 5,976,479 rating rows after cleaning.

### 4. Book metadata preparation

The selected book metadata includes:

- `book_id`
- `goodreads_book_id`
- `title`
- `authors`
- publication `year`
- `language`
- Goodreads `average_rating`
- `image_url`

Duplicate metadata records are removed by `book_id`.

### 5. Tag cleaning

Tag data is joined to its tag names and book metadata. The ETL removes shelves that describe a reader's reading state or personal collection rather than a book's content. Examples include `to-read`, `favorites`, `owned`, reading-state labels, year shelves, and generic shelf names.

The remaining tag names are required to match the project's alphabetic tag pattern. The full delivered run produces:

- **539,206** retained book-tag rows.
- **25,812** distinct retained tag names.

### 6. Parquet storage

Intermediate and processed Spark DataFrames are written to Parquet and read back through the shared `materialise()` helper in `src/common.py`.

This provides a durable intermediate representation and cuts long Spark lineage between expensive processing stages. Parquet is columnar and is appropriate for analytical reads where Spark may need only selected columns.

```mermaid
flowchart LR
    A[Raw CSV] --> B[Read with Spark]
    B --> C[Clean and transform]
    C --> D[Write Parquet]
    D --> E[Read materialised DataFrame]
    E --> F[EDA / model stages]
```

### Processed data paths

| Mode | Processed data directory | Result directory |
|---|---|---|
| Full | `data/processed/` | `results/` |
| Quick | `data/processed_quick/` | `results_quick/` |
| Scalability experiment | `data/scalability/` (temporary experiment outputs) | `results/scalability.csv` |

The raw data and Parquet outputs are generated locally and are excluded from the source archive through `.gitignore`.

---

## Train/test design and leakage prevention

### Chronological per-reader split

BookWise does not randomly split individual ratings. It sorts each reader's ratings by the recovered sequence, then assigns:

- The oldest **80%** of each reader's ratings to training.
- The newest **20%** of each reader's ratings to testing.

This simulates the intended real-world task: use a reader's past behaviour to predict their future preferences.

```mermaid
flowchart LR
    A[Reader's ratings in original time order] --> B[Oldest 80%]
    A --> C[Newest 20%]
    B --> D[TRAIN]
    C --> E[TEST — held out]
    D --> F[Fit recommendation models]
    F --> G[Generate top-10 candidates]
    E --> H[Evaluate predictions and ranking]
    G --> H
```

For the full delivered dataset:

| Partition | Rows | Share |
|---|---:|---:|
| Training | **4,759,759** | 80% |
| Testing | **1,216,720** | 20% |
| Total | **5,976,479** | 100% |

The split is performed independently for each reader. As a result, a reader's own oldest interactions are used for learning and their newest interactions are held out for evaluation.

### Fixed ranking evaluation readers

For ranking evaluation, the project selects readers who have at least one relevant test-period book (actual rating ≥ 4). The user list is deterministically ordered using `xxhash64` and the configured seed, then limited to:

- **10,000 readers** in full mode.
- **2,000 readers** in quick mode.

The same selected readers are used for every model, so model differences are not caused by evaluating different reader samples.

### ALS validation split

ALS hyperparameters are selected using a validation split cut **only from the training data**. The test partition remains untouched during tuning.

Within each reader's training rows, the tuning procedure uses the first 87.5% for validation fitting and the remaining 12.5% for validation evaluation. It tests a small, compute-conscious grid of explicit and implicit ALS configurations.

```mermaid
flowchart TD
    A[Full ratings] --> B[Chronological 80/20 split]
    B --> C[TRAIN 80%]
    B --> D[TEST 20% — untouched during tuning]
    C --> E[ALS validation split]
    E --> F[Validation fit portion]
    E --> G[Validation holdout portion]
    F --> H[Try ALS parameter combinations]
    G --> I[Select by validation RMSE / NDCG]
    H --> I
    I --> J[Train final ALS models on TRAIN]
    J --> D
    D --> K[Final test evaluation]
```

This separation prevents the final test set from influencing ALS parameter selection.

---

## Recommendation models

All four models expose a common conceptual interface:

- `fit(...)`: learn model statistics or parameters from training data.
- `recommend(users)`: generate candidate books for readers.
- `predict(pairs, user_means)`: predict numeric ratings for user-book pairs.

Already-rated training books are excluded from recommendation candidates using a left anti join.

### Model 1 — Popularity baseline

**Idea:** recommend books that received the largest number of positive ratings in the training data.

A rating is counted as a like when:

\[
r_{ui} \ge 4.
\]

For ranking, books are ordered by the number of readers who liked them. A common popularity list is generated for all users, after which books already present in each user's training history are removed.

For rating prediction, the model uses a damped (Bayesian) book average:

\[
\text{BayesScore}(i)=\frac{S_i + \lambda\mu}{N_i+\lambda},
\]

where:

- \(S_i\) is the sum of training ratings for book \(i\).
- \(N_i\) is the number of training ratings for book \(i\).
- \(\mu\) is the global mean rating in the training data.
- \(\lambda=25\) is the damping strength.

The damping term prevents a book with only a few unusually high ratings from outranking a well-supported book solely because of a tiny sample.

**Strength:** simple, inexpensive baseline and useful for users with little information.

**Limitation:** it is not strongly personalised; readers can receive very similar recommendations.

### Model 2 — Item-based Collaborative Filtering

**Idea:** recommend books that tend to be liked by readers who liked the books in the current reader's history.

Instead of directly constructing a dense 10,000 × 10,000 similarity matrix, the implementation builds item pairs through a Spark self-join on `user_id`:

1. Select the books rated by each reader.
2. Self-join the reader's records to form pairs of co-rated books.
3. Aggregate pair-level evidence across readers.
4. Discard pairs with fewer than five common readers.
5. Compute ranking and rating-prediction similarity variants.
6. Shrink noisy similarities and retain the top 50 neighbours per book.

#### Ranking similarity

The ranking representation uses binary liked/not-liked values, where a rating ≥ 4 means liked. The similarity is based on co-likes and is shrunk according to the amount of evidence.

#### Rating-prediction similarity

For rating prediction, each rating is centred around that reader's own mean:

\[
c_{ui}=r_{ui}-\bar r_u.
\]

The adjusted-cosine similarity uses these centred values, so it accounts for the fact that some users systematically rate more generously than others.

The project applies a shrinkage factor of the form:

\[
\text{Shrinkage}(n)=\frac{n}{n+25}.
\]

For ranking, the implementation's evidence count is the number of co-likes; for rating prediction, it is the number of common readers. This reduces confidence in similarities supported by very little evidence.

The recommendation score aggregates the similarity-weighted preference deviations of books the user liked:

\[
\text{Score}(u,i)=\sum_{j\in L(u)}s(i,j)(r_{uj}-3),
\]

where \(L(u)\) is the set of training books liked by user \(u\), and \(s(i,j)\) is the learned ranking similarity.

**Strength:** learns item-to-item relationships directly from co-reading/co-liking behaviour and achieved the highest NDCG@10 in the delivered experiment.

**Limitation:** expensive pair generation and weaker support for books with very little interaction evidence.

### Model 3 — ALS Matrix Factorization (Spark MLlib)

**ALS** means Alternating Least Squares. It approximates the sparse reader-book interaction matrix using lower-dimensional latent representations for users and books.

The model learns latent factors instead of storing an independent prediction for every possible reader-book pair.

```mermaid
flowchart LR
    A[User-item rating matrix] --> B[User latent factors]
    A --> C[Book latent factors]
    B --> D[Factor interaction]
    C --> D
    D --> E[Estimated preference / rating]
```

BookWise trains **two ALS fits**, because explicit star prediction and implicit top-10 ranking represent different objectives.

#### A. Explicit ALS — rating prediction

The implementation first calculates:

- Global mean rating \(\mu\).
- Smoothed book bias \(b_i\).
- Smoothed user bias \(b_u\).

It trains ALS on the residual:

\[
e_{ui}=r_{ui}-\mu-b_i-b_u.
\]

The final prediction adds the baseline terms back:

\[
\hat r_{ui}=\mu+b_i+b_u+\hat e_{ui}.
\]

Selected configuration in the delivered full run:

| Parameter | Value |
|---|---:|
| Rank | 20 |
| Regularisation (`regParam`) | 0.08 |
| Maximum iterations | 12 |

#### B. Implicit ALS — top-10 ranking

The ranking model converts ratings into an implicit preference-strength value:

| Original rating | Implicit value |
|---:|---:|
| 1 | 0 |
| 2 | 0 |
| 3 | 1 |
| 4 | 2 |
| 5 | 3 |

This encodes no positive preference for ratings below 3 and increasing preference strength for ratings 3–5. Spark MLlib's implicit ALS uses this signal with its confidence formulation.

Selected configuration in the delivered full run:

| Parameter | Value |
|---|---:|
| Rank | 100 |
| Regularisation (`regParam`) | 0.1 |
| Alpha | 1.0 |
| Maximum iterations | 12 |

#### Hyperparameter tuning

The delivered tuning search examines four explicit configurations and six implicit configurations. Explicit ALS is selected by the lowest validation RMSE; implicit ALS is selected by the highest validation NDCG@10.

The best recorded validation results were:

| Fit | Selected configuration | Validation result |
|---|---|---:|
| Explicit | Rank 20, regParam 0.08 | RMSE **0.8509** |
| Implicit | Rank 100, regParam 0.1, alpha 1.0 | NDCG@10 **0.0584** |

**Strength:** learns latent user and item factors and achieved the lowest test rating error.

**Limitation:** factorisation requires interaction data; completely new readers or books remain a cold-start challenge.

### Model 4 — Content-based filtering (TF-IDF)

**Idea:** recommend books with metadata similar to books the reader already likes.

Each book becomes a document composed of:

- Up to 25 of its strongest retained reader tags.
- Its author names, added as explicit author terms.

The pipeline then:

1. Removes tags used on fewer than three books.
2. Removes tags used on more than 20% of books.
3. Selects each book's top 25 tags by count.
4. Converts tag counts to log-scaled term frequency:

   \[
   TF(t,i)=\log(1+\text{count}(t,i)).
   \]

5. Adds author terms with a fixed term-frequency weight of 5.
6. Uses Spark MLlib `IDF` to down-weight common terms.
7. L2-normalises the document vectors.
8. Computes cosine similarity through joins on shared terms.
9. Keeps the top 50 neighbours for each source book, subject to the implementation's similarity threshold.

After vector normalisation, cosine similarity is the dot product of the normalised vectors:

\[
\text{cosine}(i,j)=\hat v_i\cdot\hat v_j.
\]

The neighbourhood scoring logic is shared with Item-based CF, but the similarity evidence comes from book content rather than reader co-ratings.

**Strength:** can identify similar books from tags and authors even when an individual book has few or no ratings.

**Limitation:** it cannot discover preferences that are not represented by the available tags/authors, and a new reader still needs an initial profile or preference signal for personalised recommendations.

### Model comparison at a glance

```mermaid
flowchart TD
    U[Reader training history] --> P[Popularity]
    U --> C[Item-based CF]
    U --> A[ALS implicit ranking]
    U --> B[Content-based]
    M[Book metadata: tags + authors] --> B
    P --> R[Unseen candidate books]
    C --> R
    A --> R
    B --> R
    R --> K[Rank candidates and return Top 10]
```

| Model | Main evidence | Primary advantage | Main weakness |
|---|---|---|---|
| Popularity | Global positive-rating counts | Simple and fast baseline | Low personalisation and low coverage |
| Item-based CF | Co-rated / co-liked books | Strong personalised ranking | Pairwise computation can be expensive |
| ALS | Latent user/item factors | Strong rating prediction and ranking | Cold-start limitations and tuning cost |
| Content-based | Tags and authors | Broad item coverage and metadata similarity | Limited to the available content representation |

---

## Evaluation methodology

The evaluation is split into two separate tasks.

### Task A — Rating prediction

The models predict a numeric rating for each test user-book pair. The project reports:

#### RMSE — Root Mean Squared Error

\[
RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(r_i-\hat r_i)^2}.
\]

RMSE penalises larger errors more strongly because the differences are squared. **Lower is better.**

#### MAE — Mean Absolute Error

\[
MAE=\frac{1}{n}\sum_{i=1}^{n}|r_i-\hat r_i|.
\]

MAE expresses the average absolute difference between the predicted and actual star rating. **Lower is better.**

RMSE and MAE are computed over all **1,216,720** test ratings in the delivered full run. Where a model cannot produce a score, the implementation falls back to the user's training mean; if that is unavailable it uses 3.9, then clips the prediction to [1, 5].

### Task B — Top-10 ranking

The recommender returns up to 10 previously unseen books for each evaluation reader. A test book is considered relevant if its actual rating is **≥ 4**.

For a reader:

- `hits` = recommended books that are relevant in the test set.
- `K` = 10.
- `n_rel` = number of relevant books in that reader's test set.

#### Precision@10

\[
Precision@10=\frac{hits}{10}.
\]

Of the ten recommended positions, what fraction are relevant?

#### Recall@10

\[
Recall@10=\frac{hits}{n_{rel}}.
\]

What fraction of the reader's relevant test books did the recommendations retrieve?

#### NDCG@10

NDCG measures ranking quality and gives more credit when relevant books appear near the top of the list. The implementation uses binary relevance and logarithmic rank discount:

\[
DCG@10=\sum_{k=1}^{10}\frac{rel_k}{\log_2(k+1)},
\]

\[
NDCG@10=\frac{DCG@10}{IDCG@10}.
\]

Here, \(rel_k\) is 1 when the item at rank \(k\) is relevant and 0 otherwise. IDCG is the ideal DCG for that reader's number of relevant test books, capped at 10.

#### HitRate@10

The fraction of evaluated readers who receive at least one relevant recommendation:

\[
HitRate@10=\mathbb{1}(hits>0)
\]

averaged across readers.

#### Catalogue Coverage

The percentage of the rated-book catalogue appearing at least once in the evaluated recommendation lists:

\[
Coverage=100\times\frac{\text{distinct recommended books}}{\text{books in catalogue}}.
\]

Coverage indicates catalogue breadth, not recommendation correctness by itself.

### Why raw Precision@10 values are small

Each reader has only a small test history compared with the 10,000-book catalogue. The absolute precision values should therefore be interpreted alongside the shared baseline and the other ranking metrics. The fair comparison between models is more informative than treating one absolute Precision value in isolation.

---

## Experimental results

The following values are from the delivered full-run `results/model_comparison.csv`.

### Full comparison table

| Model | RMSE ↓ | MAE ↓ | Precision@10 ↑ | Recall@10 ↑ | NDCG@10 ↑ | HitRate@10 ↑ | Coverage ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Popularity | 0.9379 | 0.7433 | 0.0403 | 0.0261 | 0.0446 | 0.2038 | 0.52% |
| Item-based CF | 0.9695 | 0.7091 | **0.0796** | **0.0534** | **0.0877** | 0.4086 | 38.24% |
| ALS | **0.8520** | **0.6589** | 0.0711 | 0.0485 | 0.0768 | **0.4184** | 25.28% |
| Content-based | 0.9713 | 0.7122 | 0.0573 | 0.0387 | 0.0646 | 0.3117 | **69.90%** |

Arrows indicate the preferred direction: lower is better for RMSE/MAE, while higher is better for ranking metrics and coverage.

### Ranking quality

![NDCG at 10 comparison](docs/img/readme_ndcg.png)

Item-based CF achieves the highest NDCG@10 (**0.0877**), followed by ALS (**0.0768**), Content-based (**0.0646**), and Popularity (**0.0446**).

Its NDCG is approximately **1.97×** the Popularity baseline:

\[
\frac{0.0877}{0.0446}\approx1.97.
\]

### Rating prediction error

![Ranking and rating metric comparison](docs/img/metrics.png)

ALS achieves the lowest RMSE (**0.8520**) and MAE (**0.6589**). Its bias terms and latent factors are well suited to modelling numeric rating patterns.

### Catalogue coverage

![Catalogue coverage by model](docs/img/readme_coverage.png)

Content-based filtering reaches the widest catalogue coverage (**69.90%**). Popularity has the lowest coverage (**0.52%**) because its recommendation pool is highly concentrated around a small set of globally popular books.

### NDCG by reader activity

Reader groups are defined from the number of training ratings:

- Light: fewer than 75 training ratings.
- Medium: 75–99 training ratings.
- Heavy: 100 or more training ratings.

| Model | Light | Medium | Heavy |
|---|---:|---:|---:|
| Popularity | 0.0344 | 0.0408 | 0.0586 |
| Item-based CF | **0.0872** | **0.0855** | **0.0917** |
| ALS | 0.0766 | 0.0749 | 0.0801 |
| Content-based | 0.0724 | 0.0613 | 0.0643 |

Item-based CF leads all three activity groups in the delivered results. The strongest value is for heavy readers (NDCG@10 = 0.0917), while its performance remains relatively consistent across activity groups.

### Interpretation — why there is no single universal winner

- **Item-based CF wins most ranking metrics** because it captures which books are liked together by overlapping readers.
- **ALS wins rating prediction** because the latent-factor model, combined with user and book bias terms, models numeric rating structure effectively.
- **Content-based wins catalogue coverage** because tag and author similarity can surface a wider range of books than the popularity-heavy baseline.
- **Popularity remains useful as a baseline** because it is simple, fast, and provides a reference point for measuring personalisation gains.

The right model depends on the objective: ranking, rating prediction, or catalogue breadth.

---

## Scalability experiment

The scalability script evaluates selected pipeline operations at 10%, 25%, 50%, and 100% of the training readers, then repeats selected sizes with one CPU core. Each core configuration runs in a separate process because a Spark JVM's core setting is established when the session starts.

The reported machine for the original experiment was a local machine with **2 CPU cores and 8 GB RAM**.

### Runtime versus dataset size (2 cores)

| Training ratings | Data fraction | Popularity fit (s) | Item CF fit (s) | ALS fit (s) |
|---:|---:|---:|---:|---:|
| 477,391 | 10% | 1.8 | 38.3 | 21.9 |
| 1,200,223 | 25% | 0.8 | 53.3 | 25.6 |
| 2,377,972 | 50% | 1.0 | 100.4 | 35.8 |
| 4,759,759 | 100% | 0.8 | 166.9 | 72.7 |

![Scalability line graph](docs/img/readme_scalability.png)

### One core versus two cores

| Training ratings | Cores | Item CF fit (s) | ALS fit (s) |
|---:|---:|---:|---:|
| 1,200,223 | 2 | 53.3 | 25.6 |
| 1,200,223 | 1 | 97.7 | 42.4 |
| 4,759,759 | 2 | 166.9 | 72.7 |
| 4,759,759 | 1 | 345.6 | 139.1 |

The full-data run takes approximately twice as long for Item CF and ALS when reducing from two cores to one, demonstrating that the local Spark workload benefits from CPU parallelism.

### Important comparability note

The scalability script calls `ALSModel()` with its class defaults. In the current code these are Rank 48, regParam 0.1, and alpha 10.0 for implicit ALS. The main full pipeline uses the tuned implicit configuration (Rank 100, regParam 0.1, alpha 1.0) when the delivered `results/als_best.json` is available. Therefore, the ALS scalability times are measurements of the scalability experiment's configuration, not a timing benchmark of the exact tuned production configuration.

### Full-pipeline stage times

![Recorded pipeline stage times](docs/img/readme_stage_times.png)

The delivered full run records the following notable durations:

| Stage | Time (seconds) |
|---|---:|
| ETL to Parquet | 74.0 |
| EDA | 5.7 |
| Popularity fit | 0.9 |
| Item-based CF fit | 211.6 |
| ALS (both fits) | 309.0 |
| Content-based fit | 96.0 |
| Dashboard exports | 6.5 |

These are measurements from the recorded run and will vary with hardware, JVM warm-up, memory pressure, filesystem performance, and Spark execution conditions.

---

## Streamlit dashboard

### Pages

| Page | Main content |
|---|---|
| Key insights | Dataset KPIs, rating distribution, reader/book activity, top tags, publication decades, top books |
| Model comparison | Unified metric table, selectable metric chart, NDCG by reader activity, winner explanations |
| Recommendations | Sample reader selector, top training-history ratings, top-10 recommendations from each model, liked-later hits |
| Similar books | Source-book selector and nearest neighbours from Item-based CF and Content-based models |
| Scalability | Runtime table and time-versus-data-size plot |

### Data source behaviour

The Streamlit app reads small CSV/JSON exports from `results/` by default. It does not load the raw multi-million-row ratings file into Pandas. This keeps the display layer separate from Spark processing.

The app's sample recommendation page uses exported examples for 100 sample readers. This is a dashboard sample, not a live recommendation API that retrains a model when a new reader ID is typed.

### Run the dashboard

For full pipeline results:

```bash
streamlit run dashboard/app.py
```

For quick-run results:

**Windows CMD**

```cmd
set BOOKWISE_RESULTS=results_quick
streamlit run dashboard\app.py
```

**PowerShell**

```powershell
$env:BOOKWISE_RESULTS = "results_quick"
streamlit run dashboard/app.py
```

Streamlit normally opens the local app in a browser at `http://localhost:8501`.

---

## Power BI report

The project also includes a ready-to-open **Power BI Project (PBIP)** inside `powerbi/`. It is an additional reporting layer; it does not replace Spark or retrain recommendation models.

### Report pages

The PBIP project contains seven report pages and 47 configured visual objects.

| Page | Contents | Visual objects |
|---|---|---:|
| 01 Overview | Dataset KPIs, rating summary, tags, top books, decades | 10 |
| 02 Data Distribution | Ratings per reader and per book | 5 |
| 03 Model Comparison | Model metrics, winning-model cards, NDCG by activity | 8 |
| 04 Recommendations | Reader/model selectors, recommendation table, training history | 6 |
| 05 Similar Books | Source-book and model selectors, similar-book table | 4 |
| 06 Scalability & Pipeline | Core-count selector, runtime charts, stage times | 8 |
| 07 ALS Tuning | Explicit/implicit validation search and selected parameter results | 6 |
| **Total** |  | **47** |

### Power BI architecture

```mermaid
flowchart TD
    A[Spark pipeline outputs] --> B[Curated CSVs in powerbi/data]
    B --> C[Power Query DataFolder parameter]
    C --> D[Power BI semantic model]
    D --> E[16 imported tables]
    E --> F[DAX measures]
    F --> G[Seven-page PBIP report]
    G --> H[Save As BookWise.pbix]
```

The only explicit table relationship in the supplied semantic model connects `sample_recommendations[user_id]` with `sample_history[user_id]` so the reader selection can filter both recommendation and history views. The other tables are independent analytical/result tables.

### Included Power BI data tables

| CSV | Purpose |
|---|---|
| `kpi_summary.csv` | Dataset-level KPI values |
| `eda_rating_distribution.csv` | Counts for each rating value |
| `eda_ratings_per_user.csv` | Reader activity buckets |
| `eda_ratings_per_book.csv` | Book activity buckets |
| `eda_top_books.csv` | Most-rated books |
| `eda_top_tags.csv` | Most common retained tags |
| `eda_books_by_decade.csv` | Book counts by publication decade |
| `model_comparison.csv` | One row per model with all evaluation metrics |
| `model_metrics_long.csv` | Long-format model metrics for a selectable metric chart |
| `ndcg_by_activity.csv` | NDCG split by reader activity group |
| `sample_history.csv` | Training-history examples for sample readers |
| `sample_recommendations.csv` | Sample top-10 recommendation records and later-like indicator |
| `similar_books.csv` | Similar-book neighbour examples |
| `scalability.csv` | Runtime by data fraction and core count |
| `stage_times.csv` | Recorded pipeline-stage timings |
| `als_tuning.csv` | Explicit and implicit ALS validation trials |

The sample tables are deliberately compact exports for report interaction:

- `sample_recommendations.csv`: 4,000 rows — 100 sample readers × four models × up to ten recommendations.
- `sample_history.csv`: 1,000 rows — up to ten high-rated training books for each of the 100 sample readers.
- `similar_books.csv`: 20,000 rows — neighbour examples for selected popular books, from two similarity models.

### Open the PBIP project on Windows

**Power BI Desktop must be installed.** The Store edition is acceptable.

1. Extract the complete project folder.
2. Keep the `powerbi/data/` folder in its current relative location; do not separate it from the PBIP project.
3. Double-click `powerbi/Open_BookWise.cmd`. The launcher runs `Set_Data_Path.ps1`, updates the `DataFolder` parameter to the extracted `powerbi/data/` directory, and opens `BookWise.pbip`.
4. In Power BI Desktop, select **Home → Refresh** if data has not refreshed automatically.
5. To apply the supplied report theme, use **View → Themes → Browse for themes** and choose `powerbi/BookWise_Theme.json`.
6. Use **File → Save As** and save the compiled report as `BookWise.pbix` in the `powerbi/` folder or the required submission directory.

If double-clicking the PBIP file does not open Power BI Desktop, open Power BI Desktop from the Start menu and use **File → Open report** to select `powerbi/BookWise.pbip`.

### Power BI scope and verification

- Power BI imports the compact result CSVs; Spark remains the processing and modelling engine.
- Recommendation and similar-book pages display the saved sample exports, not a live recommendation service.
- The PBIP source and its report/semantic-model structure are included. The final opening, refresh, and PBIX save must be performed in Power BI Desktop on Windows; this repository build process does not execute the Windows Power BI Desktop engine.
- Streamlit remains a valid dashboard deliverable. Power BI is an additional dashboard option.

---

## Repository structure

```text
bookwise/
├── README.md
├── requirements.txt
├── .gitignore
│
├── src/
│   ├── config.py              # Central settings and dataset paths
│   ├── common.py              # Spark session, Parquet, timing, exports
│   ├── download_data.py       # Raw dataset download
│   ├── etl.py                 # Cleaning, chronological split, tag processing
│   ├── eda.py                 # Exploratory summaries
│   ├── models.py              # Four recommendation models
│   ├── evaluate.py            # Ranking and rating metrics
│   ├── run_pipeline.py        # Main pipeline and optional ALS tuning
│   └── scalability.py         # Scaling experiment
│
├── dashboard/
│   └── app.py                 # Streamlit application
│
├── results/                   # Full-run CSV/JSON exports (delivered examples)
├── results_quick/             # Created by --quick when executed
│
├── data/                      # Created locally; raw CSVs and Parquet are git-ignored
│   ├── raw/
│   ├── processed/
│   ├── processed_quick/
│   ├── scalability/
│   └── checkpoints/
│
├── powerbi/
│   ├── BookWise.pbip          # Power BI Project entry point
│   ├── BookWise.Report/       # Seven report pages and visual definitions
│   ├── BookWise.SemanticModel/# TMDL semantic model and DAX measures
│   ├── data/                  # 16 curated CSV tables imported by Power BI
│   ├── BookWise_Theme.json
│   ├── Open_BookWise.cmd      # Configures the local data path and opens PBIP
│   ├── Set_Data_Path.ps1
│   └── README_AR.md           # Arabic Power BI opening guide
│
└── docs/
    ├── BookWise_Report.docx
    ├── BookWise_Report.pdf
    ├── BookWise_Presentation.pptx
    ├── BookWise_Presentation.pdf
    ├── build_docs.py
    └── img/
        ├── pipeline.png
        ├── metrics.png
        ├── scale.png
        ├── dash_key_insights.png
        ├── dash_model_comparison.png
        ├── dash_recommendations.png
        ├── dash_similar_books.png
        ├── dash_scalability.png
        └── readme_*.png
```

Some generated folders (especially `data/processed*`, `data/raw/`, `data/checkpoints/`, and `results_quick/`) are created during execution and are not expected to exist in a clean source checkout.

---

## Environment and installation

### Requirements

| Component | Requirement |
|---|---|
| Operating system | Windows, Linux, or macOS for the Spark/Streamlit pipeline; Power BI Desktop is Windows-only |
| Python | 3.10 or newer |
| Java | JDK 17 or JDK 21 |
| Memory | 8 GB RAM recommended for the full local run |
| CPU | 2 or more logical cores recommended for the full experiment |
| Internet | Required on first run to download the raw dataset, unless the four CSVs are already present |

Python dependencies are defined in `requirements.txt`:

```text
pyspark>=3.5,<5
numpy
streamlit
plotly
pandas
matplotlib
python-docx
python-pptx
```

Java is required by Spark. Confirm both runtimes before installing Python packages:

```bash
python --version
java -version
```

On Windows, if `py` is not recognised or reports that no Python runtime is available, use `python` rather than `py` after confirming that `python --version` works. The Python launcher (`py.exe`) and the Python interpreter are separate commands.

### Windows — CMD

Open **Command Prompt** in the repository root (the folder containing `requirements.txt`).

```cmd
python --version
java -version
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

To exit the virtual environment:

```cmd
deactivate
```

### Windows — PowerShell

Open **Windows PowerShell** in the repository root.

```powershell
python --version
java -version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks the activation script, allow scripts for the current PowerShell process only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

`Set-ExecutionPolicy` is a PowerShell command, not a CMD command. If using Command Prompt, activate with `.venv\Scripts\activate.bat` instead.

### Linux / macOS

Install a compatible JDK first, then:

```bash
python3 --version
java -version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Google Colab

The project can also be run in Colab after installing Java and PySpark and making the project files available:

```python
!apt-get update -y
!apt-get install -y openjdk-17-jdk-headless
!pip install -r requirements.txt
```

Then execute the same pipeline commands from the repository root. Colab runtime memory and session lifetime may limit the full experiment.

---

## Run BookWise

Run all commands from the repository root — the folder containing `src/`, `dashboard/`, `results/`, and `requirements.txt`.

### 1. Quick demo

```bash
python src/run_pipeline.py --quick
```

Quick mode:

- Selects a deterministic 10% hash-based reader sample.
- Uses up to 2,000 evaluation readers.
- Writes processed Parquet files to `data/processed_quick/`.
- Writes summary outputs to `results_quick/`.
- Runs all four models and the main evaluation/export stages on the sample.

The quick run still downloads the full raw CSV source files if they are not already present. It reduces the Spark modelling sample; it does not change the source dataset download itself.

### 2. Launch Streamlit on quick results

**Windows CMD:**

```cmd
set BOOKWISE_RESULTS=results_quick
streamlit run dashboard\app.py
```

**PowerShell:**

```powershell
$env:BOOKWISE_RESULTS = "results_quick"
streamlit run dashboard/app.py
```

### 3. Full pipeline

```bash
python src/run_pipeline.py
```

The full run processes all 5,976,479 ratings, uses up to 10,000 ranking evaluation readers, trains the four models, evaluates rating/ranking performance, and exports the dashboard examples and result files.

The original report records approximately 25 minutes for the full run on its reference machine (2 CPU cores and 8 GB RAM). Actual time can differ substantially with processor, memory, JVM warm-up, storage, and runtime environment.

### 4. Optional ALS tuning

```bash
python src/run_pipeline.py --tune
```

This option performs the validation search for explicit and implicit ALS configurations before continuing with the full pipeline. It writes:

- `results/als_tuning.csv`
- `results/als_best.json`

The main pipeline reads the saved `results/als_best.json` when it exists. Tuning adds compute time; use it when you intend to repeat or update the parameter search, not for every dashboard launch.

### 5. Scalability measurements

Run after the full ETL/pipeline has created the full training Parquet data:

```bash
python src/scalability.py
```

The experiment writes `results/scalability.csv`. It measures selected operations at 10%, 25%, 50%, and 100% of the training readers, and uses a separate process for different CPU-core settings.

### 6. Rebuild the report and presentation

After the full pipeline has produced its result files:

```bash
python docs/build_docs.py
```

The script builds:

- `docs/BookWise_Report.docx`
- `docs/BookWise_Presentation.pptx`
- Chart assets in `docs/img/`

It uses the CSV/JSON result tables and the dashboard screenshots already stored in `docs/img/`.

### 7. Memory adjustment

The default Spark driver memory is configured in `src/config.py` through `BOOKWISE_MEMORY`, with a default of `5g`.

To override it:

**Windows CMD:**

```cmd
set BOOKWISE_MEMORY=4g
python src/run_pipeline.py
```

**PowerShell:**

```powershell
$env:BOOKWISE_MEMORY = "4g"
python src/run_pipeline.py
```

**Linux / macOS:**

```bash
BOOKWISE_MEMORY=4g python src/run_pipeline.py
```

Choose a value that leaves sufficient memory for the operating system and other processes. Reducing the Spark driver heap can help on constrained machines, but it may also make the full run slower or more likely to fail on memory-intensive stages.

---

## Outputs and data dictionary

### Main result files

| File | Format | Description |
|---|---|---|
| `dataset_summary.json` | JSON | Dataset counts, split counts, sparsity, global mean, EDA summary values, evaluation-user count |
| `model_comparison.csv` | CSV | One row per model with RMSE, MAE, ranking metrics, coverage, fit time, and ranking time |
| `ndcg_by_activity.csv` | CSV | NDCG@10 by model and reader activity group |
| `als_tuning.csv` | CSV | ALS validation parameter trials and validation values |
| `als_best.json` | JSON | Selected explicit and implicit ALS configurations |
| `stage_times.json` | JSON | Recorded stage/model operation durations |
| `scalability.csv` | CSV | Runtime measurements by core count and data fraction |
| `eda_rating_distribution.csv` | CSV | Count for each rating value |
| `eda_ratings_per_user.csv` | CSV | Reader rating-count buckets |
| `eda_ratings_per_book.csv` | CSV | Book rating-count buckets |
| `eda_top_books.csv` | CSV | Most-rated books and their observed mean ratings |
| `eda_top_tags.csv` | CSV | Most-used retained tags |
| `eda_books_by_decade.csv` | CSV | Book counts by publication decade |
| `sample_history.csv` | CSV | Top training-history examples for sample readers |
| `sample_recommendations.csv` | CSV | Top-10 recommendation samples per reader and model, with `liked_later` marker |
| `similar_books.csv` | CSV | Similar-book neighbour examples for Content-based and Item-based CF |

### Important result columns

#### `model_comparison.csv`

| Column | Meaning |
|---|---|
| `Model` | Model name |
| `RMSE`, `MAE` | Rating-prediction errors |
| `Precision@10`, `Recall@10`, `NDCG@10` | Top-10 ranking metrics |
| `HitRate@10` | Share of evaluation readers with at least one relevant recommendation |
| `Coverage%` | Share of the catalogue covered by distinct recommended books |
| `Fit_s` | Model-fitting time in seconds |
| `Rank_s` | Recommendation generation/ranking time in seconds |

#### `sample_recommendations.csv`

| Column | Meaning |
|---|---|
| `model` | Model that generated the recommendation |
| `user_id` | Sample reader identifier |
| `rank` | Position in that model's recommendation list |
| `title`, `authors` | Recommended book metadata |
| `liked_later` | 1 if the reader rated the book ≥ 4 in the held-out test period; otherwise 0 |

The `liked_later` field is included for retrospective evaluation and dashboard explanation. It is not available to the model at recommendation-generation time.

#### `similar_books.csv`

| Column | Meaning |
|---|---|
| `model` | Similarity approach (`Content-based` or `Item-based CF`) |
| `title` | Source book |
| `rank` | Neighbour rank |
| `similar_title`, `similar_authors` | Similar book metadata |
| `similarity` | Computed similarity score |

### Power BI curated tables

`powerbi/data/` contains the 16 compact tables loaded by the PBIP semantic model. These include the main result outputs plus `kpi_summary.csv` and `model_metrics_long.csv`, which are prepared for Power BI KPI cards and metric selection visuals.

---

## Reproducibility and configuration

The central constants are in `src/config.py`:

| Setting | Value | Meaning |
|---|---:|---|
| `SEED` | 411 | Deterministic hash ordering for evaluation-user selection and ALS seed |
| `K` | 10 | Number of recommendation positions evaluated |
| `RELEVANT` | 4.0 | Minimum actual test rating considered relevant |
| `TRAIN_SHARE` | 0.80 | Per-reader training share |
| `EVAL_USERS` | 10,000 (full) / 2,000 (quick) | Maximum ranking evaluation readers |
| `QUICK_FRACTION` | 0.10 | Quick-mode hash sample fraction |
| `NEIGHBOURS` | 50 | Maximum retained nearest neighbours per book |
| `CF_MIN_COMMON` | 5 | Minimum shared-reader evidence for Item CF pairs |
| `CF_SHRINK` | 25.0 | Similarity shrinkage strength |
| `MAX_TAG_DF` | 0.20 | Maximum tag document frequency as a fraction of books |
| `TAGS_PER_BOOK` | 25 | Maximum content tags retained per book |
| `DRIVER_MEMORY` | `5g` | Spark driver-memory setting; overridable by environment variable |

For a fair comparison, avoid changing the split, sample of users, relevant threshold, or K for only one model. If you change a shared evaluation setting, rerun the full experiment and report the new protocol clearly.

### Reproducing the delivered full-run result set

The repository includes result files from the delivered full run. To regenerate them from the raw dataset:

1. Install Python dependencies and Java.
2. Run `python src/run_pipeline.py` from the project root.
3. Run `python src/scalability.py` to regenerate scalability results.
4. Optionally run `python docs/build_docs.py` to regenerate report and presentation files from current outputs.
5. Launch Streamlit or open the Power BI PBIP project to inspect the exported results.

Runtime values can differ between machines even when the same configuration and dataset are used. Model quality metrics may also differ if the dataset files, dependency versions, or model configuration are changed.

---

## Limitations and future work

### Current limitations

1. **Local-mode execution:** the delivered experiments use Spark local mode, not a multi-node cluster. The pipeline is organised around Spark APIs, but distributed-cluster performance has not been demonstrated in this project.
2. **Cold-start readers:** the ranking evaluation selects readers with at least one relevant test book and all source readers have an existing history. Completely new readers are not directly evaluated.
3. **Cold-start books:** collaborative models need interaction evidence for item relationships. Content-based filtering can use tags/authors for a book with little rating history, provided its metadata exists.
4. **Catalogue scope:** the source dataset contains the 10,000 most-rated books, not the complete Goodreads catalogue. Long-tail behaviour beyond these selected books is not represented.
5. **Popularity concentration:** the most-rated 10% of books receive 53.2% of ratings, and the popularity model has only 0.52% coverage in the evaluation lists.
6. **ALS tuning budget:** the search is intentionally small because Spark model fitting is costly on a local machine.
7. **Dashboard sample scope:** Streamlit and Power BI recommendation pages use pre-exported examples for a limited number of readers and books. They do not expose a live serving endpoint for arbitrary users.
8. **Runtime dependence:** Spark stage times depend on available CPU, memory, JVM behaviour, file caching, and system load.

### Future work

- Build a hybrid recommender combining ALS scores and content-based similarities.
- Add book descriptions, richer metadata, or tag embeddings.
- Evaluate diversity, novelty, serendipity, and catalogue exposure in addition to accuracy.
- Run the same pipeline on a multi-node Spark cluster and compare against local mode.
- Add incremental or streaming updates as new ratings arrive.
- Add a live recommendation service and user-facing API for arbitrary readers.
- Evaluate cold-start behaviour explicitly with reader/item holdout designs.
- Expand tuning with a larger validation search when compute resources permit.

---

## Troubleshooting

### `python` is not recognised

Python may be installed but not available on the current `PATH`.

1. Open a new terminal after installing Python.
2. Run `python --version`.
3. Run `where.exe python` in CMD or `Get-Command python -All` in PowerShell.
4. If the interpreter is available at a known full path, use that executable to create the virtual environment.
5. The `py` launcher is optional; `python` can be used instead.

### `py` says “No suitable Python runtime found”

This is a Python Launcher discovery issue. It does not, by itself, prove that Python is absent. Check `python --version` and use `python` if that command works.

### `Set-ExecutionPolicy` is not recognised

That command belongs to PowerShell. It will fail in Command Prompt. In CMD activate with:

```cmd
.venv\Scripts\activate.bat
```

In PowerShell use:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### `JAVA_HOME` or Java runtime error

- Confirm `java -version` works.
- Install JDK 17 or JDK 21.
- Open a new terminal after installation.
- If necessary, configure `JAVA_HOME` to the JDK installation directory and ensure `%JAVA_HOME%\bin` is on `PATH`.

### Spark fails to start or exits during a heavy join

- Confirm that Java is compatible with the installed PySpark version.
- Close memory-heavy applications.
- Lower the driver heap through `BOOKWISE_MEMORY` only if the machine is constrained; more memory may be needed for full CF pair generation.
- Check that the process is not being killed by the operating system due to memory pressure.
- Use `--quick` first to verify the environment before attempting a full run.

### Streamlit says there are no results

The dashboard expects `dataset_summary.json` in the selected results directory.

- Full run: `results/dataset_summary.json` must exist.
- Quick run: set `BOOKWISE_RESULTS=results_quick` before launching Streamlit.
- If no results exist, execute the relevant pipeline command first.

### Port 8501 is already in use

Run Streamlit on another port:

```bash
streamlit run dashboard/app.py --server.port 8502
```

### Power BI cannot find the CSV files

- Keep `powerbi/data/` inside the `powerbi/` project directory.
- Start the report with `powerbi/Open_BookWise.cmd` so the local `DataFolder` parameter is rewritten.
- If you moved the extracted project, close Power BI and launch it again through the CMD file.
- If the PBIP file does not open automatically, open it from Power BI Desktop using **File → Open report**.
- Refresh the report after correcting the path.

---

## Team

| Member | Student ID |
|---|---:|
| Hagged Tamer | 320230102 |
| Mohamed Ehab | 320230105 |
| Abdelrahman Essam | 320230120 |

Team contribution details should be completed in the final report according to the actual work performed by each member.

---

## References and attribution

1. Zajac, Z. **goodbooks-10k dataset**. <https://github.com/zygmuntz/goodbooks-10k>. Dataset licence: CC BY-SA 4.0.
2. Zaharia, M. et al. **Apache Spark: A Unified Engine for Big Data Processing**. *Communications of the ACM*, 2016.
3. Hu, Y., Koren, Y., and Volinsky, C. **Collaborative Filtering for Implicit Feedback Datasets**. *IEEE International Conference on Data Mining (ICDM)*, 2008.
4. Apache Spark documentation: <https://spark.apache.org/docs/latest/>.
5. PySpark MLlib ALS documentation: <https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.recommendation.ALS.html>.
6. Streamlit documentation: <https://docs.streamlit.io/>.
7. Microsoft Power BI Project (PBIP) documentation: <https://learn.microsoft.com/power-bi/developer/projects/projects-overview>.

### Dataset attribution

When redistributing or publishing dataset-derived outputs, acknowledge the original `goodbooks-10k` dataset and its author, Zygmunt Zajac, and follow the CC BY-SA 4.0 licence terms applicable to the dataset. The dataset licence should not be interpreted as a licence declaration for all project source code or other project materials.

---

<p align="center"><strong>BookWise · AID 411 Big Data Project · Fall 2026</strong></p>
