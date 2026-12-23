# BookWise Power BI kit (about 30-40 minutes to finish)

Power BI Desktop is Windows only. Everything below is prepared; you only assemble it.

## Files here
* `data/`                 clean tables to load (all small CSVs written by the Spark pipeline)
* `BookWise_Theme.json`   professional colour theme (View > Themes > Browse for themes)
* `measures.dax`          all measures to paste (Home > New measure)

## Step 1. Load data
Home > Get data > Text/CSV, load every file in `data/` (select all > Load). Then Model view:
no relationships are needed except: `sample_recommendations[user_id]` -> `sample_history[user_id]` (many-to-many, single direction is fine)
if you want one reader slicer to filter both tables. Check numeric columns are "Decimal number".
In `eda_ratings_per_user` and `eda_ratings_per_book`: select the `bucket` column > Column tools > Sort by column > `order`.

## Step 2. Theme and canvas
View > Themes > Browse > `BookWise_Theme.json`. Page size 16:9. Add a title text box at the top of each page
(Segoe UI Semibold 24, colour #8C3B2E) and a subtitle "Goodbooks-10k | Apache Spark | 5.98M ratings".

## Step 3. Pages (build in this order)
**Page 1 Key insights**: 4 *Card* visuals = measures Ratings, Readers, Books, Sparsity %; a *Card* for Mean Rating.
*Column chart* `eda_rating_distribution` (X rating, Y count). *Column* `eda_ratings_per_user` (X bucket, Y count).
*Column* `eda_ratings_per_book`. *Bar* `eda_top_tags` (Y tag_name, X books). *Column* `eda_books_by_decade`.
*Table* `eda_top_books`. Add a text box insight: "Top 10% of books get 53% of all ratings" (or use measure Top10 Share in a card).

**Page 2 Model comparison**: *Table* from `model_comparison` (Model + all metrics). Select NDCG@10, Precision@10, Recall@10 columns >
Conditional formatting > Data bars or Background colour (green high). For RMSE and MAE use the reverse colour scale.
*Slicer* on `model_metrics_long[Metric]` (tile style) + *Clustered column* (X Model, Y Metric Value, Legend Model) so one chart switches metric.
*Cards*: Best NDCG Model, Best RMSE Model, NDCG Lift vs Popularity (format %). *Clustered column* from
`ndcg_by_activity` (X group, Y NDCG@10, Legend Model).

**Page 3 Recommendations**: *Slicer* (dropdown) on `sample_recommendations[user_id]`; *Slicer* (tiles) on `model`.
*Table* with rank, title, authors, liked_later (sort by rank; Conditional formatting > Icons on liked_later: 1 = green check).
*Table* `sample_history` (title, authors, rating) with the same reader slicer. *Card*: Hits in Top 10.

**Page 4 Similar books**: *Slicer* on `similar_books[title]` (search box on), *Slicer* on `model`; *Table* rank, similar_title,
similar_authors, similarity.

**Page 5 Scalability**: *Line chart* X = `ratings`, Y = item_cf_s, als_s, popularity_s (filter cores = 2); *Table* with cores, fraction,
ratings, times; *Clustered column* of 1 core vs 2 cores for fraction 100% (Legend = cores). Add stage times as a *Bar* from `stage_times`.

## Step 4. Polish checklist
Same fonts and colours on every page; each visual has a title; align with View > Gridlines + Snap to grid; no more than 6 visuals per page;
add *Bookmarks/Page navigator* (Insert > Buttons > Navigator > Page navigator) on every page; hide the sidebar of the default filters pane.
Save as `BookWise.pbix` into the `powerbi/` folder and export screenshots (Windows+Shift+S) for the report.
