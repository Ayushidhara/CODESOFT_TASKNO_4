"""Content-based and optional item-based collaborative movie recommendations."""

from __future__ import annotations

from difflib import get_close_matches
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MOVIES_PATH = PROJECT_DIR / "data" / "movies.csv"
DEFAULT_RATINGS_PATH = PROJECT_DIR / "data" / "ratings.csv"


class MovieRecommender:
    """Build movie similarities from metadata, with optional MovieLens ratings."""

    def __init__(
        self,
        movies_path: str | Path = DEFAULT_MOVIES_PATH,
        ratings_path: str | Path | None = DEFAULT_RATINGS_PATH,
    ) -> None:
        self.movies_path = Path(movies_path)
        if not self.movies_path.is_file():
            raise FileNotFoundError(
                f"Movie data not found: {self.movies_path}. "
                "See README.md for the MovieLens download instructions."
            )

        movies = pd.read_csv(self.movies_path)
        if "title" not in movies.columns:
            raise ValueError("movies.csv must contain a 'title' column.")
        if "genres" not in movies.columns:
            movies["genres"] = ""

        movies = movies.copy()
        movies["title"] = movies["title"].fillna("").astype(str).str.strip()
        movies = movies.loc[movies["title"].ne("")].reset_index(drop=True)
        if movies.empty:
            raise ValueError("movies.csv does not contain any movie titles.")

        if "movieId" not in movies.columns:
            movies["movieId"] = np.arange(len(movies), dtype=np.int64)
        if movies["movieId"].duplicated().any():
            raise ValueError("Each movieId in movies.csv must be unique.")

        for column in ("genres", "overview", "keywords", "poster_url"):
            if column not in movies.columns:
                movies[column] = ""
            movies[column] = movies[column].fillna("").astype(str)

        self.movies = movies.reset_index(drop=True)
        self._id_to_index = {
            movie_id: index for index, movie_id in enumerate(self.movies["movieId"])
        }
        self._title_to_indices: dict[str, list[int]] = {}
        for index, title in enumerate(self.movies["title"]):
            self._title_to_indices.setdefault(title.casefold(), []).append(index)

        # Repeat genres to give structured tags more weight than incidental text.
        feature_text = (
            self.movies["title"]
            + " "
            + self.movies["genres"].str.replace("|", " ", regex=False) * 2
            + " "
            + self.movies["overview"]
            + " "
            + self.movies["keywords"]
        )
        self._tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self._features = self._tfidf.fit_transform(feature_text)

        self._ratings_path = (
            Path(ratings_path) if ratings_path is not None else None
        )
        self._item_user_matrix: csr_matrix | None = None
        if self._ratings_path is not None and self._ratings_path.is_file():
            self._load_ratings(self._ratings_path)

    @property
    def has_collaborative_data(self) -> bool:
        """Whether usable user-rating data was loaded."""
        return self._item_user_matrix is not None

    def available_movies(self) -> pd.DataFrame:
        """Return a copy of the movie list for use in a UI or search."""
        columns = ["movieId", "title", "genres", "overview", "poster_url"]
        return self.movies[columns].copy()

    def search_movies(self, query: str, limit: int = 20) -> pd.DataFrame:
        """Find titles containing query text, ignoring letter case."""
        if limit < 1:
            raise ValueError("limit must be at least 1.")
        query = query.strip().casefold()
        if not query:
            return self.available_movies().head(limit)
        matches = self.movies["title"].str.casefold().str.contains(
            re.escape(query), regex=True
        )
        return self.available_movies().loc[matches].head(limit).reset_index(drop=True)

    def recommend(
        self, movie_title: str, n: int = 5, method: str = "content"
    ) -> pd.DataFrame:
        """Recommend movies by exact title, excluding the selected movie."""
        title_key = movie_title.strip().casefold()
        indices = self._title_to_indices.get(title_key, [])
        if not indices:
            choices = get_close_matches(
                title_key, list(self._title_to_indices), n=3, cutoff=0.45
            )
            suggestion = ""
            if choices:
                suggested_titles = [self.movies.iloc[self._title_to_indices[key][0]]["title"] for key in choices]
                suggestion = f" Did you mean: {', '.join(suggested_titles)}?"
            raise ValueError(f"Movie title not found: {movie_title!r}.{suggestion}")
        return self.recommend_by_id(self.movies.iloc[indices[0]]["movieId"], n, method)

    def recommend_by_id(
        self, movie_id: int | str, n: int = 5, method: str = "content"
    ) -> pd.DataFrame:
        """Return the top n recommendations for a MovieLens movieId."""
        if n < 1:
            raise ValueError("n must be at least 1.")
        if method not in {"content", "hybrid"}:
            raise ValueError("method must be 'content' or 'hybrid'.")
        if method == "hybrid" and not self.has_collaborative_data:
            raise ValueError("Hybrid recommendations require a usable ratings.csv.")

        try:
            index = self._id_to_index[movie_id]
        except KeyError:
            try:
                index = self._id_to_index[int(movie_id)]
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Unknown movieId: {movie_id!r}.") from error

        content_scores = (
            self._features[index] @ self._features.T
        ).toarray().ravel()
        scores = content_scores
        if method == "hybrid":
            collaborative_scores = self._collaborative_scores(index)
            # Keep content-based results useful for cold-start titles.
            if collaborative_scores.max(initial=0.0) > 0:
                scores = 0.75 * content_scores + 0.25 * collaborative_scores

        scores[index] = -1.0
        order = np.argsort(-scores, kind="stable")
        order = [candidate for candidate in order if scores[candidate] >= 0][:n]
        results = self.movies.iloc[order][
            ["movieId", "title", "genres", "overview", "poster_url"]
        ].copy()
        results["score"] = scores[order]
        return results.reset_index(drop=True)

    def _load_ratings(self, ratings_path: Path) -> None:
        ratings = pd.read_csv(ratings_path)
        required = {"userId", "movieId", "rating"}
        if not required.issubset(ratings.columns):
            missing = ", ".join(sorted(required.difference(ratings.columns)))
            raise ValueError(f"ratings.csv is missing required columns: {missing}.")

        ratings = ratings.loc[
            ratings["movieId"].isin(self._id_to_index)
            & ratings["userId"].notna()
            & ratings["rating"].notna()
        ]
        if ratings.empty:
            raise ValueError(
                "ratings.csv has no usable ratings for movieIds in movies.csv."
            )

        user_codes, _ = pd.factorize(ratings["userId"], sort=True)
        item_codes = ratings["movieId"].map(self._id_to_index).to_numpy()
        user_count = int(user_codes.max()) + 1
        item_count = len(self.movies)
        user_item = csr_matrix(
            (
                ratings["rating"].astype(float).to_numpy(),
                (user_codes, item_codes),
            ),
            shape=(user_count, item_count),
        )
        self._item_user_matrix = normalize(user_item.T, norm="l2", axis=1)

    def _collaborative_scores(self, movie_index: int) -> np.ndarray:
        if self._item_user_matrix is None:
            return np.zeros(len(self.movies), dtype=float)
        scores = self._item_user_matrix[movie_index] @ self._item_user_matrix.T
        return np.asarray(scores.toarray()).ravel()
