import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

# -------------------- Page Configuration --------------------
st.set_page_config(
    page_title="Book Recommendation System",
    page_icon="📚",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
PLACEHOLDER_IMG = "https://placehold.co/300x440?text=Book+Cover"

# -------------------- Load & Validate Model Files --------------------
@st.cache_resource
def load_data():
    required_files = ["popular.pkl", "pt.pkl", "books.pkl", "similarity_scores.pkl"]
    missing = [f for f in required_files if not (BASE_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing file(s): {', '.join(missing)}. Keep all 4 .pkl files in the same folder as app.py."
        )

    with open(BASE_DIR / "popular.pkl", "rb") as f:
        popular_df = pickle.load(f)
    with open(BASE_DIR / "pt.pkl", "rb") as f:
        pt = pickle.load(f)
    with open(BASE_DIR / "books.pkl", "rb") as f:
        books = pickle.load(f)
    with open(BASE_DIR / "similarity_scores.pkl", "rb") as f:
        similarity_scores = pickle.load(f)

    return popular_df, pt, books, np.asarray(similarity_scores)


try:
    popular_df, pt, books, similarity_scores = load_data()
except Exception as exc:
    st.error(f"Error loading model files: {exc}")
    st.stop()


# -------------------- Helper Functions --------------------
def get_book_image(row, title_val):
    """Automatically detect valid book cover image URL or return a clean placeholder."""
    for col in row.index:
        if any(key in str(col).lower() for key in ("img", "image", "url")):
            val = row[col]
            if isinstance(val, str) and val.strip().lower().startswith(("http://", "https://")):
                return val.strip()

    match = books[books["title"] == title_val]
    if not match.empty:
        for col in match.columns:
            if any(key in str(col).lower() for key in ("img", "image", "url")):
                vals = match[col].dropna().tolist()
                for v in vals:
                    if isinstance(v, str) and v.strip().lower().startswith(("http://", "https://")):
                        return v.strip()
    return PLACEHOLDER_IMG


def recommend(book_name, top_n=5):
    """Model 3: Item-Based Collaborative Filtering recommendation function."""
    if book_name not in pt.index:
        return []

    index = np.where(pt.index == book_name)[0][0]
    similar_items = sorted(
        list(enumerate(similarity_scores[index])),
        key=lambda x: x[1],
        reverse=True
    )[1 : top_n + 1]

    data = []
    for i, score in similar_items:
        rec_title = pt.index[i]
        temp_df = books[books["title"] == rec_title].drop_duplicates("title")
        if temp_df.empty:
            author = "Unknown"
            image = PLACEHOLDER_IMG
        else:
            row = temp_df.iloc[0]
            author = row.get("author", "Unknown")
            image = get_book_image(row, rec_title)

        data.append({
            "title": rec_title,
            "author": author,
            "image": image,
            "score": round(float(score), 3)
        })
    return data


# -------------------- Sidebar Navigation --------------------
st.title("📚 Hybrid Book Recommendation System")
st.sidebar.header("Navigation")
menu = st.sidebar.radio(
    "Choose a View:",
    [
        "🔥 Top Popular Books (Model 1)",
        "🔍 Personalized Recommender (Model 3)",
        "ℹ️ How This System Works"
    ]
)

# ==========================================
# PAGE 1: POPULARITY-BASED FILTERING (MODEL 1)
# ==========================================
if menu == "🔥 Top Popular Books (Model 1)":
    max_available = len(popular_df)

    col_ctrl1, col_ctrl2 = st.columns([1, 2])
    with col_ctrl1:
        preset_options = [5, 10, 20, 40, 50, 100]
        valid_presets = [n for n in preset_options if n <= max_available]
        if max_available not in valid_presets:
            valid_presets.append(max_available)
        selected_preset = st.selectbox(
            "Quick Select Top N Books:",
            valid_presets,
            index=valid_presets.index(50) if 50 in valid_presets else 0
        )
    with col_ctrl2:
        top_n = st.slider(
            f"Or drag to choose exact number of Top Books (Max available: {max_available}):",
            min_value=1,
            max_value=max_available,
            value=selected_preset
        )

    st.header(f"🔥 Top {top_n} Most Popular Books")

    with st.expander("💡 Why are these books shown here? (Click to understand)", expanded=True):
        st.markdown(f"""
        - **Why we use Model 1 (Popularity-Based Filtering):** When a **new visitor** opens the app without any reading history, personalized models cannot guess their taste—this is called the **Cold Start Problem**. Model 1 solves this by showing globally trusted books.
        - **How it filters books:** Out of thousands of books, we strictly filter only those books that have received **at least 100 user ratings (`num_ratings >= 100`)** so that a single biased 10/10 rating does not push an unknown book to the top.
        - **Why these Top {top_n} books are recommended:** They are ranked by the highest **Average Rating** among heavily-reviewed books, guaranteeing high reader satisfaction.
        """)

    top_books = popular_df.head(top_n).reset_index(drop=True)
    cols_per_row = 5
    for i in range(0, len(top_books), cols_per_row):
        cols = st.columns(cols_per_row)
        for j in range(cols_per_row):
            if i + j < len(top_books):
                row = top_books.iloc[i + j]
                img_url = get_book_image(row, row["title"])
                with cols[j]:
                    st.markdown(f"**#{i + j + 1}**")
                    st.image(img_url, use_container_width=True)
                    st.markdown(f"**{row['title']}**")
                    st.caption(f"Author: {row['author']}")
                    st.write(f"⭐ **{round(float(row['avg_rating']), 2)}** ({int(row['num_ratings'])} ratings)")

# ==========================================
# PAGE 2: COLLABORATIVE FILTERING (MODEL 3)
# ==========================================
elif menu == "🔍 Personalized Recommender (Model 3)":
    st.header("🔍 Personalized Book Recommender")

    with st.expander("💡 How & Why are similar books recommended? (Click to understand)", expanded=True):
        st.markdown(f"""
        - **Why we use Model 3 (Item-Based Collaborative Filtering):** Unlike Content-Based models that only match title keywords or the same author, Collaborative Filtering discovers **real reader taste** across different authors and genres.
        - **How it filters noise:** We built a **User-Item Rating Matrix** (`{pt.shape[0]}` books × `{pt.shape[1]}` active readers) using active readers (**`>= 50` ratings given**) and well-reviewed books (**`>= 30` ratings received**) to remove sparse, unreliable ratings.
        - **Why a book is recommended:** Using **Cosine Similarity**, the system finds books that received **similar rating patterns from the same group of readers**. A higher **Similarity Score** means readers who loved your selected book also rated the recommended book highly.
        """)

    selected_book = st.selectbox("Select a book you enjoyed:", list(pt.index))

    if st.button("Get Recommendations", type="primary"):
        recommendations = recommend(selected_book, top_n=5)
        st.subheader(f"Because you liked *{selected_book}*, readers also loved:")

        cols = st.columns(5)
        for idx, rec in enumerate(recommendations):
            with cols[idx]:
                st.image(rec["image"], use_container_width=True)
                st.markdown(f"**{rec['title']}**")
                st.caption(f"Author: {rec['author']}")
                st.success(f"Similarity Score: {rec['score']}")

# ==========================================
# PAGE 3: PROJECT ARCHITECTURE & MODEL CHOICE
# ==========================================
elif menu == "ℹ️ How This System Works":
    st.header("ℹ️ Why We Deployed a Hybrid System (Model 1 + Model 3)")
    st.markdown("""
    ### 1. Why Two Models Instead of One?
    - **Model 1 (Popularity-Based):** Handles **new users** (solves the *Cold Start Problem*) by displaying the Top N highest-rated books with `>= 100` votes.
    - **Model 3 (Item-Based Collaborative Filtering):** Handles **active users** by computing **Cosine Similarity** on a filtered User-Item matrix (`>= 50` user ratings & `>= 30` book ratings) to recommend books based on shared reader behavior.

    ### 2. Why Not Models 2, 4, or 5?
    - **Model 2 (Content-Based):** Only matches title/author keywords, so it mostly recommends books from the same series or author.
    - **Model 4 (KNN) & Model 5 (SVD):** Produce the exact same similarity results (`0.375` avg similarity on *Harry Potter Book 2*) as Model 3 on our filtered matrix, so deploying Model 3 gives identical accuracy with faster, simpler execution.
    """)

    st.divider()
    st.subheader("📊 Deployed Model Summary")
    col1, col2, col3 = st.columns(3)
    col1.metric("Popular Books (Model 1)", f"{len(popular_df):,}")
    col2.metric("Books in CF Matrix (Model 3)", f"{pt.shape[0]:,}")
    col3.metric("Active Readers Analyzed", f"{pt.shape[1]:,}")