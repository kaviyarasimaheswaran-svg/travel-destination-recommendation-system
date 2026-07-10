import streamlit as st
import pandas as pd
import pickle

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Travel Destination Recommendation",
    page_icon="🌍",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------
model = pickle.load(open("travel_model.pkl", "rb"))
state_encoder = pickle.load(open("state_encoder.pkl", "rb"))
type_encoder = pickle.load(open("type_encoder.pkl", "rb"))
besttime_encoder = pickle.load(open("besttime_encoder.pkl", "rb"))

# ---------------- CSS ----------------
st.markdown("""
<style>

[data-testid="stAppViewContainer"]{
background-color:#f4f7fc;
}

.navbar{
background:#0E1117;
padding:15px;
border-radius:10px;
text-align:center;
font-size:20px;
font-weight:bold;
color:white;
margin-bottom:20px;
}

.title{
text-align:center;
font-size:50px;
font-weight:bold;
color:#0d47a1;
}

.subtitle{
text-align:center;
font-size:20px;
color:#555555;
}

.result{
background:#d4edda;
padding:25px;
border-radius:15px;
text-align:center;
font-size:28px;
font-weight:bold;
color:#155724;
margin-top:20px;
}

.stButton>button{
width:100%;
background:#0d6efd;
color:white;
font-size:18px;
border-radius:10px;
height:3em;
}

</style>
""", unsafe_allow_html=True)

# ---------------- NAVBAR ----------------
st.markdown("""
<div class="navbar">
🏠 Home &nbsp;&nbsp; | &nbsp;&nbsp;
🌍 Destinations &nbsp;&nbsp; | &nbsp;&nbsp;
📊 Recommendation &nbsp;&nbsp; | &nbsp;&nbsp;
✈ Travel Planner
</div>
""", unsafe_allow_html=True)

# ---------------- HERO IMAGE ----------------
st.image(
    "https://images.unsplash.com/photo-1488646953014-85cb44e25828",
    use_container_width=True
)

# ---------------- TITLE ----------------
st.markdown(
    "<h1 class='title'>🌍 Travel Destination Recommendation System</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p class='subtitle'>Find Your Perfect Travel Destination Using Machine Learning ✈</p>",
    unsafe_allow_html=True
)

st.markdown("---")

# ---------------- DESTINATION CARDS ----------------
col1, col2, col3 = st.columns(3)

with col1:
    st.image(
        "https://images.unsplash.com/photo-1507525428034-b723cf961d3e",
        use_container_width=True
    )
    st.success("🏖 Beach Destinations")

with col2:
    st.image(
        "https://images.unsplash.com/photo-1464822759023-fed622ff2c3b",
        use_container_width=True
    )
    st.success("⛰ Hill Stations")

with col3:
    st.image(
        "https://images.unsplash.com/photo-1516483638261-f4dbaf036963",
        use_container_width=True
    )
    st.success("🏛 Heritage Places")

st.markdown("---")

# ---------------- INPUT SECTION ----------------
st.subheader("📋 Enter Travel Details")

col1, col2 = st.columns(2)

with col1:
    state = st.selectbox(
        "📍 Select State",
        state_encoder.classes_
    )

    popularity = st.slider(
        "⭐ Popularity Score",
        min_value=1,
        max_value=100,
        value=50
    )

with col2:
    best_time = st.selectbox(
        "🗓 Best Time To Visit",
        besttime_encoder.classes_
    )

# ---------------- PREDICTION ----------------
if st.button("🚀 Recommend Destination"):

    state_encoded = state_encoder.transform([state])[0]
    besttime_encoded = besttime_encoder.transform([best_time])[0]

    input_df = pd.DataFrame(
        [[state_encoded, popularity, besttime_encoded]],
        columns=["State", "Popularity", "BestTimeToVisit"]
    )

    prediction = model.predict(input_df)

    result = type_encoder.inverse_transform(prediction)

    st.markdown(
        f"""
        <div class='result'>
        🎉 Recommended Destination Type <br><br>
        ✈ {result[0]}
        </div>
        """,
        unsafe_allow_html=True
    )

    st.balloons()

# ---------------- FOOTER ----------------
st.markdown("---")

st.markdown("""
<center>
<h3>🌍 Travel Destination Recommendation System</h3>
<p>Built with Random Forest & Streamlit</p>
<p>Developed for Machine Learning Project Demo</p>
</center>
""", unsafe_allow_html=True)