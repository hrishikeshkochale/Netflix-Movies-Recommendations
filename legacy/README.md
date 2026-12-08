# Legacy: v1 R notebook

`NetfllixMoviesRecommendation.Rmd` is the first version of this project. It reads the
Kaggle "The Movies Dataset" metadata from a local folder, turns each movie's genres
into a TF-IDF vector, and lists the five movies with the most similar genres to
"The Dark Knight", with a heatmap and a bar chart.

Why version 2 replaced it:

* **Genres alone cannot separate movies.** Every action-crime-drama is equally similar
  to The Dark Knight, so the top five are effectively arbitrary among hundreds of ties.
* **No ratings were used.** What people actually watch together is the strongest
  signal a recommender has, and the notebook ignored it.
* **No measurement.** There was no way to tell whether the recommendations were good.
  In version 2 the same idea (content similarity, now with tags as well) is measured
  against held-out ratings: it scores about five times worse than simply recommending
  the most popular movies (see `reports/`).
* **Not reproducible.** The data path pointed to a folder on one laptop.

The content model lives on in `src/movierecs/models/content.py`, as one of six models
and as half of the hybrid.
