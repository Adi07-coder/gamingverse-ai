import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import plotly.express as px

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="GamingVerse AI",
    page_icon="🎮",
    layout="wide"
)

# =====================================================
# LOAD DATA
# =====================================================

games = pd.read_csv("advanced_hybrid_games_dataset.csv")

games = games.fillna('')

# =====================================================
# FEATURE ENGINEERING
# =====================================================

games['features'] = (
    games['Genre'].astype(str) + ' ' +
    games['Platform'].astype(str) + ' ' +
    games['Mode'].astype(str) + ' ' +
    games['Style'].astype(str) + ' ' +
    games['Difficulty'].astype(str) + ' ' +
    games['Developer'].astype(str) + ' ' +
    games['Graphics Type'].astype(str) + ' ' +
    games['Game Length'].astype(str) + ' ' +
    games['Multiplayer Type'].astype(str)
)

# =====================================================
# TEXT VECTORIZATION
# =====================================================

cv = CountVectorizer()
feature_matrix = cv.fit_transform(games['features'])

# =====================================================
# COSINE SIMILARITY
# =====================================================

similarity = cosine_similarity(feature_matrix)

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background-image:
    linear-gradient(
        rgba(5, 10, 25, 0.82),
        rgba(5, 10, 25, 0.88)
    ),
    url("https://images.unsplash.com/photo-1542751371-adc38448a05e?q=80&w=2070&auto=format&fit=crop");

    background-size: cover;
    background-position: center;
    background-attachment: fixed;
    color: white;
}

.stApp::before {
    content: "";
    position: fixed;
    inset: 0;

    background-image:
    linear-gradient(
        rgba(10,20,40,0.78),
        rgba(10,20,40,0.88)
    ),
    url("https://images.unsplash.com/photo-1542751371-adc38448a05e?q=80&w=2070&auto=format&fit=crop");

    background-size: cover;
    background-position: center;

    filter: blur(10px);
    transform: scale(1.05);

    z-index: -2;
}

.stApp::after {
    content: "";
    position: fixed;
    inset: 0;

    background:
    radial-gradient(circle at top,
    rgba(0,183,255,0.12),
    rgba(0,0,0,0.72));

    z-index: -1;
}

.main-title {
    text-align: center;
    font-size: 70px;
    font-weight: 900;
    color: #00E5FF;
    letter-spacing: 2px;

    text-shadow:
    0 0 10px #00E5FF,
    0 0 20px #00E5FF;

    margin-top: 10px;
}

.subtitle {
    text-align: center;
    font-size: 22px;
    color: #E2E8F0;
    margin-bottom: 35px;
}

.info-card {
    background: rgba(17,25,40,0.72);
    backdrop-filter: blur(18px);

    border-radius: 24px;
    padding: 28px;

    border: 1px solid rgba(255,255,255,0.08);

    box-shadow:
    0 8px 32px rgba(0,0,0,0.35);

    text-align: center;

    transition: 0.4s ease;
}

.info-card:hover {
    transform: translateY(-5px);

    border: 1px solid rgba(0,229,255,0.28);

    box-shadow:
    0 0 25px rgba(0,229,255,0.18);
}

.info-card h3 {
    color: #CBD5E1;
    font-size: 20px;
}

.info-card h1 {
    color: #00E5FF;
    font-size: 42px;
}

section[data-testid="stSidebar"] {
    background: rgba(10,15,30,0.96);

    border-right:
    1px solid rgba(255,255,255,0.08);
}

.stButton > button {
    width: 100%;

    background:
    linear-gradient(
    135deg,
    #00C6FF,
    #0072FF
    );

    color: white;

    border: none;

    padding: 14px;

    border-radius: 14px;

    font-size: 18px;
    font-weight: 700;

    transition: 0.4s ease;

    box-shadow:
    0 0 20px rgba(0,198,255,0.35);
}

.stButton > button:hover {
    transform: scale(1.03);

    box-shadow:
    0 0 30px rgba(0,198,255,0.5);
}

.trending-box {
    background:
    rgba(17,25,40,0.68);

    backdrop-filter: blur(16px);

    border-radius: 22px;

    padding: 24px;

    border:
    1px solid rgba(255,255,255,0.08);

    box-shadow:
    0 8px 30px rgba(0,0,0,0.28);
}

.game-card {
    background:
    rgba(17,25,40,0.72);

    backdrop-filter: blur(18px);

    border-radius: 24px;

    padding: 30px;

    margin-bottom: 25px;

    border:
    1px solid rgba(255,255,255,0.08);

    transition: 0.4s ease;

    box-shadow:
    0 8px 30px rgba(0,0,0,0.25);
}

.game-card:hover {
    transform: translateY(-5px);

    border:
    1px solid rgba(0,229,255,0.25);

    box-shadow:
    0 0 30px rgba(0,229,255,0.16);
}

.game-title {
    font-size: 34px;
    font-weight: 800;
    color: #00E5FF;
    margin-bottom: 18px;
}

.feature-text {
    font-size: 17px;
    color: #E2E8F0;
    margin-bottom: 10px;
}

.stTextInput input {
    background:
    rgba(17,25,40,0.75);

    color: white;

    border-radius: 12px;

    border:
    1px solid rgba(255,255,255,0.12);
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# HEADER
# =====================================================

st.markdown("""
<div class="main-title">
🎮 GAMINGVERSE AI
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="subtitle">
AI Powered Smart Game Recommendation Platform
</div>
""", unsafe_allow_html=True)

# =====================================================
# INFO SECTION
# =====================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(f"""
    <div class="info-card">
        <h3>Total Games</h3>
        <h1>{len(games)}</h1>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <h3>Recommendation Engine</h3>
        <h1>Hybrid AI</h1>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <h3>Algorithm</h3>
        <h1>Cosine Similarity</h1>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# =====================================================
# TRENDING SECTION
# =====================================================

st.markdown("""
<div class="trending-box">
<h2>🔥 Trending Games Right Now</h2>
<p>
Cyberpunk • GTA V • Valorant • Elden Ring • Minecraft • Fortnite • Call of Duty
</p>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("🎯 Gamer Preferences")

search_game = st.sidebar.text_input(
    "🔍 Search Any Game"
)

filtered_games = games[
    games['Game Name'].str.contains(
        search_game,
        case=False,
        na=False
    )
]

if len(filtered_games) == 0:
    filtered_games = games

selected_game = st.sidebar.selectbox(
    "🎮 Select Favorite Game",
    filtered_games['Game Name'].values
)

preferred_platform = st.sidebar.selectbox(
    "🕹 Preferred Platform",
    sorted(games['Platform'].unique())
)

preferred_mode = st.sidebar.selectbox(
    "👥 Preferred Mode",
    sorted(games['Mode'].unique())
)

minimum_rating = st.sidebar.slider(
    "⭐ Minimum Rating",
    0.0,
    10.0,
    7.0
)

mood = st.sidebar.selectbox(
    "🧠 Gaming Mood",
    [
        "Competitive",
        "Relaxed",
        "Adventure",
        "Horror",
        "Multiplayer Fun"
    ]
)

player_type = st.sidebar.selectbox(
    "🎯 Gamer Type",
    [
        "Casual Gamer",
        "Hardcore Gamer",
        "Story Lover",
        "Open World Explorer",
        "Competitive Player"
    ]
)

# =====================================================
# MOOD MAPS
# =====================================================

mood_mapping = {
    "Competitive": ["Shooter", "Action", "Battle"],
    "Relaxed": ["Puzzle", "Casual", "Simulation"],
    "Adventure": ["Adventure", "Open World", "RPG"],
    "Horror": ["Horror", "Survival"],
    "Multiplayer Fun": ["Multiplayer", "Co-op", "Battle Royale"]
}

player_bonus = {
    "Casual Gamer": ["Casual", "Puzzle"],
    "Hardcore Gamer": ["Hard", "Survival"],
    "Story Lover": ["Story", "Adventure"],
    "Open World Explorer": ["Open World", "Adventure"],
    "Competitive Player": ["Shooter", "Battle"]
}

# =====================================================
# RECOMMEND FUNCTION
# =====================================================

def recommend_games(game_name):

    game_index = games[
        games['Game Name'] == game_name
    ].index[0]

    distances = similarity[game_index]

    game_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:20]

    recommended_games = []

    for i in game_list:

        game_data = games.iloc[i[0]]

        similarity_score = i[1] * 100
        rating_score = game_data['Rating'] * 10
        popularity_score = game_data['Popularity Score']

        final_score = (
            0.5 * similarity_score +
            0.3 * rating_score +
            0.2 * popularity_score
        )

        if game_data['Platform'] == preferred_platform:
            final_score += 5

        if game_data['Mode'] == preferred_mode:
            final_score += 5

        for keyword in mood_mapping[mood]:
            if keyword.lower() in str(game_data['Genre']).lower():
                final_score += 8

        for keyword in player_bonus[player_type]:
            if keyword.lower() in str(game_data['Genre']).lower():
                final_score += 6

        if game_data['Rating'] >= minimum_rating:

            match_percentage = min(int(final_score), 99)

            recommended_games.append({
                'Game': game_data['Game Name'],
                'Genre': game_data['Genre'],
                'Platform': game_data['Platform'],
                'Mode': game_data['Mode'],
                'Difficulty': game_data['Difficulty'],
                'Rating': game_data['Rating'],
                'Developer': game_data['Developer'],
                'Score': round(final_score, 2),
                'Match': match_percentage
            })

    recommendations = pd.DataFrame(recommended_games)

    recommendations = recommendations.sort_values(
        by='Score',
        ascending=False
    )

    return recommendations.head(5)

# =====================================================
# BUTTON
# =====================================================

if st.button("🚀 Generate Recommendations"):

    results = recommend_games(selected_game)

    st.markdown("## 🎯 Recommended Games")

    for i in range(len(results)):

        game = results.iloc[i]

        card_html = f"""
            <div style="background: rgba(17,25,40,0.72); backdrop-filter: blur(18px); border-radius: 24px; padding: 30px; margin-bottom: 25px; border: 1px solid rgba(255,255,255,0.08); box-shadow: 0 8px 30px rgba(0,0,0,0.25); color: #E2E8F0; font-family: Arial, sans-serif;">

                <div style="font-size: 34px; font-weight: 800; color: #00E5FF; margin-bottom: 18px;">
                🎮 {game['Game']}
                </div>

                <div style="font-size: 17px; margin-bottom: 10px;">
                🎯 Genre: {game['Genre']}
                </div>

                <div style="font-size: 17px; margin-bottom: 10px;">
                🕹 Platform: {game['Platform']}
                </div>

                <div style="font-size: 17px; margin-bottom: 10px;">
                👥 Mode: {game['Mode']}
                </div>

                <div style="font-size: 17px; margin-bottom: 10px;">
                ⚡ Difficulty: {game['Difficulty']}
                </div>

                <div style="font-size: 17px; margin-bottom: 10px;">
                🏢 Developer: {game['Developer']}
                </div>

                <div style="font-size: 17px; margin-bottom: 10px;">
                ⭐ Rating: {game['Rating']}
                </div>

                <div style="font-size: 17px; margin-bottom: 10px;">
                🧠 Mood Match: {mood}
                </div>

                <div style="font-size: 17px; margin-bottom: 10px;">
                🎯 Gamer Type: {player_type}
                </div>

                <div style="font-size: 22px; color: #00E5FF; margin-top: 12px; font-weight: 700;">
                🔥 {game['Match']}% Match
                </div>

            </div>
        """

        components.html(card_html, height=320, scrolling=False)

    # =====================================================
    # ANALYTICS
    # =====================================================

    st.markdown("## 📊 Recommendation Analytics")

    chart_data = pd.DataFrame({
        'Game': results['Game'],
        'Recommendation Score': results['Score']
    })

    st.dataframe(chart_data, use_container_width=True)

    # =====================================================
    # BAR CHART
    # =====================================================

    visual_df = chart_data.sort_values(
        by="Recommendation Score",
        ascending=True
    )

    fig = px.bar(
        visual_df,
        x="Recommendation Score",
        y="Game",
        orientation='h',
        text="Recommendation Score",
        height=500
    )

    fig.update_traces(
        textposition='outside',
        marker_color='#00E5FF'
    )

    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='white',
        title="Top Recommended Games",
        title_x=0.25,
        xaxis_title="Recommendation Score",
        yaxis_title="Games",
        showlegend=False
    )

    st.plotly_chart(fig, use_container_width=True)

    # =====================================================
    # PIE CHART
    # =====================================================

    st.markdown("## 🔥 Popular Genre Analytics")

    genre_counts = games['Genre'].value_counts().head(10)

    genre_df = pd.DataFrame({
        'Genre': genre_counts.index,
        'Count': genre_counts.values
    })

    fig2 = px.pie(
        genre_df,
        names='Genre',
        values='Count',
        hole=0.45
    )

    fig2.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        font_color='white'
    )

    st.plotly_chart(fig2, use_container_width=True)

# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<br><br>

<center>

<h4 style='color:#94A3B8;'>

🎮 Powered by GamingVerse AI Recommendation Engine

</h4>

</center>
""", unsafe_allow_html=True)