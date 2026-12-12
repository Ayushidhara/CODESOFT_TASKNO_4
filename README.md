# CineMatch — AI Movie Recommendation System

CineMatch is an interactive Streamlit app for discovering movies similar to a
favorite film. It uses **content-based filtering with TF-IDF and cosine
similarity**. When MovieLens ratings are available, it can also combine the
content score with an item-based collaborative score.

> The checked-in `data/movies.csv` is a small MovieLens starter subset so the
> project can run immediately. Download the full MovieLens dataset below for a
> larger catalog and the optional hybrid method. MovieLens does not provide
> plot overviews or poster URLs in this release; the app gracefully reports
> missing descriptions and only renders posters when a URL is present.

## Features

- Search/select a movie and request the top 5 or 10 similar titles.
- Compute recommendations from the loaded dataset and similarity scores; no
  recommendations are hardcoded.
- Show genres, available overviews, optional posters, and similarity scores.
- Handle blank metadata, unknown titles, invalid IDs, and missing dataset files.
- Optional hybrid recommendations using MovieLens user ratings.
- Reusable `MovieRecommender` class and focused automated tests.

## Dataset setup

### Recommended: full MovieLens latest-small dataset

1. Download the official ZIP from
   [GroupLens MovieLens latest-small](https://files.grouplens.org/datasets/movielens/ml-latest-small.zip).
2. In Windows File Explorer, right-click the ZIP and choose **Extract All**.
3. Open the extracted `ml-latest-small` folder.
4. Copy `movies.csv` and `ratings.csv` into this project's `data` folder,
   replacing the starter `movies.csv`.
5. Keep the filenames exactly `movies.csv` and `ratings.csv`.

The app uses `movieId`, `title`, and `genres` from `movies.csv`; it also
recognizes optional `overview`, `keywords`, and `poster_url` columns. The
official MovieLens file includes 9,742 movie rows and the ratings file has the
user/movie/rating columns needed for hybrid mode. The official MovieLens
metadata has no plot summaries or poster URLs. You can use another dataset if
it has a title and genre column; optional text fields can be added as columns
to `movies.csv`.

## Windows and VS Code setup

1. Install Python 3.10 or newer and VS Code with the **Python** extension.
2. Open the `Task4_Recommendation_System` folder in VS Code.
3. Open **Terminal → New Terminal** and create a virtual environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, use Command Prompt's
   `.\.venv\Scripts\activate.bat`, or run the venv Python directly as shown
   below.

4. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

5. In VS Code, press `Ctrl+Shift+P`, run **Python: Select Interpreter**, and
   select the interpreter inside `.venv`.
6. Ensure `data\movies.csv` exists. For optional hybrid mode, also add
   `data\ratings.csv` from the extracted MovieLens archive.

## Run the application

From the project directory with the environment active:

```powershell
python -m streamlit run app.py
```

Streamlit opens the local app in your browser (normally
`http://localhost:8501`). Select a favorite movie, choose the result count and
recommendation method, then click **Recommend movies**.

## How the algorithm works

### Content-based filtering

Content-based filtering compares movie attributes rather than requiring a
history for the current app user. For each movie, CineMatch combines its title,
genres, and any available overview or keywords into a text document. Genre
terms are repeated in that document to give the structured genre tags extra
weight. Blank optional fields become empty strings.

### TF-IDF

TF-IDF (term frequency–inverse document frequency) turns the movie text into
numeric vectors:

- **Term frequency (TF)** reflects how often a word appears for a movie.
- **Inverse document frequency (IDF)** reduces the influence of words that
  occur in many movie descriptions and emphasizes more distinguishing terms.

The vectorizer uses English stop words and unigrams/bigrams. A word's exact
weight depends on the complete dataset loaded, so downloading the full catalog
can change scores and results.

### Cosine similarity

Cosine similarity measures the angle between two TF-IDF vectors. For
normalized vectors, a score closer to `1` means more similar text features;
`0` means no shared weighted features. The app computes the selected movie's
scores against the catalog, excludes that movie, sorts by score, and displays
the requested number of results. It does not allocate a full movie-by-movie
similarity matrix.

### Optional collaborative signal

When `ratings.csv` is present, the hybrid option treats each movie's ratings
across users as a sparse vector and compares those vectors using cosine
similarity. This captures patterns in what the same users rated, which can
surface a useful relationship even when descriptions overlap less. Hybrid
score = `0.75 × content similarity + 0.25 × rating-pattern similarity`.
When the selected movie has no ratings overlap, the content score remains the
fallback. This is item-based collaborative filtering, not personalized
recommendation for a known user account.

## Example output

With the small starter subset, selecting **Toy Story (1995)** will rank movies
with related genres such as **Balto (1995)** and **Jumanji (1995)** above
unrelated titles. Exact ordering and scores are computed from the current
dataset, and can change when using the full MovieLens catalog. The selected
movie is never listed as its own recommendation.

## Tests

Run the automated tests from the project directory:

```powershell
python -m pytest -q
```

Included test cases verify:

1. Similar genre movies rank ahead of unrelated movies.
2. The selected movie is excluded from results.
3. Invalid titles produce a useful error.
4. Missing optional overview/poster columns are handled.
5. Hybrid recommendations use collaborative rating patterns.
6. Malformed ratings files report missing columns.
7. Invalid result counts are rejected.

For a quick manual check, run the app, select **Toy Story (1995)**, request five
movies, and confirm the results show titles, genres, scores, and do not include
Toy Story itself. Try searching an unknown title through the recommender API
or temporarily rename `data\movies.csv` to verify the app's dataset guidance.

## Screenshots

Save screenshots of the running app in the `screenshots` folder before
submitting. Suggested captures:

- Initial page and movie selector.
- Recommendations after selecting a movie.
- Hybrid option with the full ratings dataset installed.

## GitHub upload

1. Create a new empty repository on GitHub (for example
   `codsoft-task4-movie-recommender`).
2. Open a terminal in this project folder and run:

   ```powershell
   git init
   git add .gitignore app.py recommender.py requirements.txt README.md test_recommender.py data screenshots
   git commit -m "Build CineMatch movie recommendation system"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<repository-name>.git
   git push -u origin main
   ```

3. Do not upload `.venv`. Add a `.gitignore` if you create a virtual
   environment in this folder.
4. Check the dataset's current terms before redistribution. If you prefer not
   to upload MovieLens CSVs, remove the data files from the Git commit and keep
   the download instructions in this README.

## Project demonstration video script (about 2 minutes)

1. **Introduction (15 sec):** “This is CineMatch, a movie recommender built
   with Python and Streamlit for my CodSoft AI internship Task 4.”
2. **Dataset (20 sec):** Show `data/movies.csv` and explain that MovieLens
   supplies actual movie titles and genres; ratings enable the optional hybrid
   mode.
3. **Recommendation demo (35 sec):** Select a movie, request five results, and
   point out that the selected title is excluded and each result has a genre
   and similarity score.
4. **Algorithm (35 sec):** Explain that TF-IDF converts title/genre/optional
   description text into weighted vectors, then cosine similarity ranks
   movies. Mention the optional item-rating similarity in hybrid mode.
5. **Code and tests (20 sec):** Briefly show `recommender.py` and run
   `python -m pytest -q`.
6. **Closing (10 sec):** Summarize that results are calculated dynamically
   from the dataset rather than being a fixed list.

## Viva and interview questions

**1. What is a recommendation system?**  
A system that ranks items a person may like based on item properties,
preferences, or behavior from users with similar preferences.

**2. What is content-based filtering?**  
It recommends items whose features resemble a chosen or liked item. Here, movie
text and genres form the features.

**3. Why use TF-IDF?**  
It converts text into numerical features while reducing the weight of common
words and emphasizing terms that distinguish movies in the loaded catalog.

**4. What does cosine similarity measure?**  
It compares the angle between two feature vectors. A higher score indicates
more similar feature direction, independent of vector magnitude.

**5. Why not build a complete similarity matrix?**  
It would use memory proportional to the square of the movie count. CineMatch
computes similarities only between the selected movie and the catalog.

**6. What is collaborative filtering?**  
It uses user-item interaction patterns, such as ratings, to find related
movies. This project optionally compares sparse per-movie rating vectors.

**7. What is the cold-start problem?**  
New movies or users have little or no interaction data. CineMatch can still
recommend a new/unrated movie from content features.

**8. Why combine content and collaborative signals?**  
Content compares what movies are about; ratings capture behavior. A blend can
use both kinds of evidence.

**9. How are missing values handled?**  
Missing genres, overviews, keywords, or poster URLs become empty values. A
missing overview is displayed as an explanatory message rather than guessed.

**10. How would you evaluate recommendation quality?**  
Use held-out ratings and ranking metrics such as Precision@K, Recall@K, or
NDCG@K, and supplement them with diversity and user feedback. The current
project demonstrates similarity ranking rather than claiming a measured
personalization accuracy.
