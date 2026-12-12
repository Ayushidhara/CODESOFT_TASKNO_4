"""Streamlit interface for the movie recommendation project."""

from __future__ import annotations

import streamlit as st

from recommender import MovieRecommender


st.set_page_config(
    page_title="CineMatch | Movie Recommender",
    page_icon="🎬",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(135deg, #0b1020 0%, #131b31 60%, #20152a 100%); }
    .block-container { max-width: 1180px; padding-top: 2rem; }
    .hero { padding: 2rem 2.2rem; border: 1px solid #34405c; border-radius: 22px;
            background: linear-gradient(115deg, rgba(38,53,85,.88), rgba(54,34,65,.82)); }
    .hero h1 { margin: 0; font-size: 2.7rem; color: #f7f8ff; }
    .hero p { color: #c6cee0; font-size: 1.05rem; margin-bottom: .3rem; }
    .movie-card { height: 100%; padding: 1.15rem; border: 1px solid #343e56;
                  border-radius: 16px; background: rgba(22,30,49,.92); }
    .movie-card h3 { margin: .55rem 0; color: #f6f7fb; font-size: 1.12rem; }
    .movie-card p { color: #b7c1d5; line-height: 1.5; }
    .genre-pill { display: inline-block; color: #d7ceff; background: #332b52;
                  border-radius: 99px; padding: .22rem .62rem; font-size: .78rem; }
    .score { color: #f4c96b; font-size: .88rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>🎬 CineMatch</h1>
      <p>Discover your next favorite movie with machine-learning-powered recommendations.</p>
      <p>Choose a film, pick a recommendation method, and explore movies with similar themes.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource
def load_recommender() -> MovieRecommender:
    return MovieRecommender()


try:
    recommender = load_recommender()
except (FileNotFoundError, ValueError, OSError) as error:
    st.error(f"Could not load the movie dataset: {error}")
    st.info("Follow the dataset setup steps in README.md, then restart the app.")
    st.stop()

movies = recommender.available_movies()
title_by_id = dict(zip(movies["movieId"], movies["title"]))
st.write("")
with st.container(border=True):
    st.subheader("Find similar movies")
    controls = st.columns([3, 1, 1])
    selected_id = controls[0].selectbox(
        "Search or select a favorite movie",
        options=movies["movieId"].tolist(),
        format_func=lambda movie_id: title_by_id[movie_id],
        help="Start typing a title to search the dataset.",
    )
    count = controls[1].selectbox("Number of results", [5, 10], index=0)
    methods = ["Content-based (TF-IDF)"]
    if recommender.has_collaborative_data:
        methods.append("Hybrid (TF-IDF + ratings)")
    method_label = controls[2].selectbox("Recommendation method", methods)

    recommend_clicked = st.button(
        "✨  Recommend movies", type="primary", use_container_width=True
    )

if not recommender.has_collaborative_data:
    st.caption(
        "Content-based recommendations are ready. Add the MovieLens ratings.csv "
        "file beside movies.csv to enable the optional hybrid method."
    )

if recommend_clicked:
    method = "hybrid" if method_label.startswith("Hybrid") else "content"
    selected = movies.loc[movies["movieId"].eq(selected_id)].iloc[0]
    st.markdown(f"### Because you selected **{selected['title']}**")
    try:
        recommendations = recommender.recommend_by_id(
            selected_id, n=int(count), method=method
        )
    except ValueError as error:
        st.error(str(error))
    else:
        if recommendations.empty:
            st.warning("No other movies are available in this dataset.")
        else:
            for start in range(0, len(recommendations), 2):
                columns = st.columns(2, gap="medium")
                for column, (_, movie) in zip(
                    columns, recommendations.iloc[start : start + 2].iterrows()
                ):
                    with column:
                        with st.container(border=True):
                            if movie["poster_url"].strip().startswith(("https://", "http://")):
                                st.image(movie["poster_url"], use_container_width=True)
                            st.markdown(f"### {movie['title']}")
                            genres = movie["genres"].replace("|", " · ")
                            st.markdown(
                                f'<span class="genre-pill">{genres or "Genre not listed"}</span>',
                                unsafe_allow_html=True,
                            )
                            overview = movie["overview"].strip()
                            st.write(
                                overview
                                if overview
                                else "No overview is provided in this dataset."
                            )
                            st.caption(f"Similarity score: {movie['score']:.3f}")

with st.expander("How does CineMatch choose recommendations?"):
    st.markdown(
        """
        1. **Content-based filtering** combines each movie's title, genres, overview,
           and keywords into text. Missing optional fields are treated as empty.
        2. **TF-IDF** gives higher weight to words that help distinguish one movie
           from the rest of the catalog, and lower weight to common words.
        3. **Cosine similarity** compares the resulting vectors. A score closer to
           1 means the movies have more similar text features. The selected movie
           is excluded, and the highest-scoring results are shown first.
        4. **Hybrid mode** (when ratings.csv is present) combines content similarity
           (75%) with item-based rating-pattern similarity (25%). Without ratings
           for a selected movie, the system falls back to content similarity.
        """
    )

st.caption("Built with Python · Pandas · scikit-learn · Streamlit")
