import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

# -----------------------------
# LOAD FILES
# -----------------------------
model = pickle.load(open("model.pkl","rb"))
accuracies = pickle.load(open("accuracies.pkl","rb"))

le_team = pickle.load(open("team_encoder.pkl","rb"))
le_venue = pickle.load(open("venue_encoder.pkl","rb"))

matches = pd.read_csv("matches.csv")
matches = matches[matches['winner'].notnull()]
matches = matches.sort_values('date')

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="IPL Predictor", layout="wide")

# -----------------------------
# STYLE
# -----------------------------
st.markdown("""
<style>
.stButton>button {
    height: 50px;
    width: 100%;
    border-radius: 10px;
    font-size: 18px;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# TITLE
# -----------------------------
st.title("IPL Match Prediction System")
st.subheader("Interactive Machine Learning Dashboard")

# -----------------------------
# INPUT
# -----------------------------
st.header("Match Prediction Input")

teams = sorted(matches['team1'].dropna().unique())
venues = sorted(matches['venue'].dropna().unique())

col1, col2 = st.columns(2)
team1 = col1.selectbox("Team 1", teams)
team2 = col2.selectbox("Team 2", teams)

venue = st.selectbox("Venue", venues)

col3, col4 = st.columns(2)
toss_winner = col3.selectbox("Toss Winner", [team1, team2])
toss_decision_input = col4.selectbox("Toss Decision", ["bat","field"])

# -----------------------------
# FEATURE ENGINEERING
# -----------------------------
team_wins = {}
team_matches = {}
h2h = {}
recent_results = {}

for _, row in matches.iterrows():
    t1, t2 = row['team1'], row['team2']
    winner = row['winner']

    if t1 == team1 and t2 == team2:
        break

    team_matches[t1] = team_matches.get(t1,0) + 1
    team_matches[t2] = team_matches.get(t2,0) + 1

    if winner == t1:
        team_wins[t1] = team_wins.get(t1,0) + 1
        recent_results.setdefault(t1, []).append(1)
        recent_results.setdefault(t2, []).append(0)
    elif winner == t2:
        team_wins[t2] = team_wins.get(t2,0) + 1
        recent_results.setdefault(t2, []).append(1)
        recent_results.setdefault(t1, []).append(0)

    pair = tuple(sorted([t1,t2]))
    if pair not in h2h:
        h2h[pair] = {t1:0, t2:0}

    if winner == t1:
        h2h[pair][t1] += 1
    elif winner == t2:
        h2h[pair][t2] += 1

# --- stats
t1_w = team_wins.get(team1,0)
t2_w = team_wins.get(team2,0)

t1_m = team_matches.get(team1,0)
t2_m = team_matches.get(team2,0)

team1_win_pct = t1_w/t1_m if t1_m else 0
team2_win_pct = t2_w/t2_m if t2_m else 0

pair = tuple(sorted([team1,team2]))
h2h_record = h2h.get(pair, {})

h2h_team1 = h2h_record.get(team1,0)
h2h_team2 = h2h_record.get(team2,0)

r1 = recent_results.get(team1, [])
r2 = recent_results.get(team2, [])

recent_form_t1 = sum(r1[-5:])/5 if len(r1)>=5 else 0
recent_form_t2 = sum(r2[-5:])/5 if len(r2)>=5 else 0

toss_win = 1 if toss_winner == team1 else 0
toss_decision = 0 if toss_decision_input=="bat" else 1

# -----------------------------
# VENUE FEATURE
# -----------------------------
venue_subset = matches[matches['venue'] == venue]

venue_wins = len(
    venue_subset[
        ((venue_subset['team1'] == team1) | (venue_subset['team2'] == team1)) &
        (venue_subset['winner'] == team1)
    ]
)

# -----------------------------
# ENCODING
# -----------------------------
team1_enc = le_team.transform([team1])[0]
team2_enc = le_team.transform([team2])[0]
venue_enc = le_venue.transform([venue])[0]

# -----------------------------
# FINAL INPUT
# -----------------------------
input_data = np.array([[
    team1_enc, team2_enc, venue_enc,
    team1_win_pct, team2_win_pct,
    h2h_team1, h2h_team2,
    recent_form_t1, recent_form_t2,
    toss_win, toss_decision,
    venue_wins
]])

# -----------------------------
# PREDICTION
# -----------------------------
if st.button("Predict Winner"):

    pred = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0]

    winner = team1 if pred==1 else team2

    st.subheader("Prediction Result")
    st.success(f"Predicted Winner: {winner}")

    # probability
    st.subheader("Winning Probability")
    col1, col2 = st.columns(2)
    col1.metric(team1, f"{prob[1]*100:.2f}%")
    col1.progress(int(prob[1]*100))
    col2.metric(team2, f"{prob[0]*100:.2f}%")
    col2.progress(int(prob[0]*100))

    # -----------------------------
    # CONFIDENCE GRAPH
    # -----------------------------
    st.subheader("Confidence Interval (Statistical View)")

    x = np.linspace(0, 1, 500)
    mu = 0.5
    sigma = 0.15

    y = (1/(sigma*np.sqrt(2*np.pi))) * np.exp(-0.5*((x-mu)/sigma)**2)

    fig, ax = plt.subplots(figsize=(6,3))
    ax.plot(x, y)

    ax.fill_between(x, y, where=(x < mu - sigma), alpha=0.2)
    ax.fill_between(x, y, where=(x >= mu - sigma) & (x <= mu + sigma), alpha=0.5)
    ax.fill_between(x, y, where=(x > mu + sigma), alpha=0.3)

    confidence_value = max(prob)
    ax.axvline(confidence_value, linestyle='--')
    ax.axvline(mu, linestyle=':')

    ax.text(confidence_value, max(y)*0.85, f"{confidence_value:.2f}", ha='center')

    ax.set_title("Confidence Distribution with Inference")
    ax.set_yticks([])

    ax.axvline(mu - sigma, linestyle=':')
    ax.axvline(mu + sigma, linestyle=':')

    st.pyplot(fig)

    # -----------------------------
    # RECENT FORM (FIXED)
    # -----------------------------
    st.subheader("Recent Form")

    r1_fixed = r1[-5:]
    r2_fixed = r2[-5:]

    while len(r1_fixed) < 5:
        r1_fixed.insert(0, 0)
    while len(r2_fixed) < 5:
        r2_fixed.insert(0, 0)

    form_df = pd.DataFrame({
        team1: r1_fixed,
        team2: r2_fixed
    })

    st.line_chart(form_df)

    # confidence label
    confidence = max(prob)

    if confidence > 0.8:
        st.success("High Confidence Prediction")
    elif confidence > 0.6:
        st.warning("Moderate Confidence")
    else:
        st.error("Low Confidence")

# -----------------------------
# MODEL COMPARISON
# -----------------------------
st.header("Model Comparison")

fig2, ax2 = plt.subplots(figsize=(6,3))
ax2.bar(accuracies.keys(), accuracies.values())
st.pyplot(fig2)

df_acc = pd.DataFrame({
    "Model": list(accuracies.keys()),
    "Accuracy": list(accuracies.values())
})
st.dataframe(df_acc)

best_model = max(accuracies, key=accuracies.get)
st.success(f"Best Model: {best_model}")

# -----------------------------
# CONFUSION MATRIX + REPORT
# -----------------------------
# -----------------------------
# MODEL PERFORMANCE ANALYSIS (FIXED)
# -----------------------------
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

st.header("Model Performance Analysis")

# -----------------------------
# REBUILD FEATURES FOR FULL DATASET
# -----------------------------
team_wins = {}
team_matches = {}
h2h = {}
recent_results = {}

team1_win_pct = []
team2_win_pct = []
h2h_team1 = []
h2h_team2 = []
recent_form_t1 = []
recent_form_t2 = []

for _, row in matches.iterrows():
    t1, t2 = row['team1'], row['team2']
    winner = row['winner']

    t1_w = team_wins.get(t1, 0)
    t2_w = team_wins.get(t2, 0)

    t1_m = team_matches.get(t1, 0)
    t2_m = team_matches.get(t2, 0)

    team1_win_pct.append(t1_w / t1_m if t1_m > 0 else 0)
    team2_win_pct.append(t2_w / t2_m if t2_m > 0 else 0)

    pair = tuple(sorted([t1, t2]))
    record = h2h.get(pair, {t1: 0, t2: 0})

    h2h_team1.append(record.get(t1, 0))
    h2h_team2.append(record.get(t2, 0))

    r1 = recent_results.get(t1, [])
    r2 = recent_results.get(t2, [])

    recent_form_t1.append(sum(r1[-5:]) / 5 if len(r1) >= 5 else 0)
    recent_form_t2.append(sum(r2[-5:]) / 5 if len(r2) >= 5 else 0)

    team_matches[t1] = t1_m + 1
    team_matches[t2] = t2_m + 1

    if winner == t1:
        team_wins[t1] = t1_w + 1
        recent_results.setdefault(t1, []).append(1)
        recent_results.setdefault(t2, []).append(0)
    elif winner == t2:
        team_wins[t2] = t2_w + 1
        recent_results.setdefault(t2, []).append(1)
        recent_results.setdefault(t1, []).append(0)

    if pair not in h2h:
        h2h[pair] = {t1: 0, t2: 0}

    if winner == t1:
        h2h[pair][t1] += 1
    elif winner == t2:
        h2h[pair][t2] += 1

# assign columns
matches['team1_win_pct'] = team1_win_pct
matches['team2_win_pct'] = team2_win_pct
matches['h2h_team1'] = h2h_team1
matches['h2h_team2'] = h2h_team2
matches['recent_form_t1'] = recent_form_t1
matches['recent_form_t2'] = recent_form_t2

# toss features
matches['toss_win'] = (matches['toss_winner'] == matches['team1']).astype(int)
matches['toss_decision'] = matches['toss_decision'].map({'bat':0,'field':1})

# venue wins
vw_list = []
for _, row in matches.iterrows():
    v = row['venue']
    t = row['team1']
    subset = matches[matches['venue'] == v]

    vw = len(subset[
        ((subset['team1']==t) | (subset['team2']==t)) &
        (subset['winner']==t)
    ])
    vw_list.append(vw)

matches['venue_wins'] = vw_list

# target
matches['target'] = (matches['winner'] == matches['team1']).astype(int)

# encoding
matches['team1_enc'] = le_team.transform(matches['team1'])
matches['team2_enc'] = le_team.transform(matches['team2'])
matches['venue_enc'] = le_venue.transform(matches['venue'])

# features
features = [
    'team1_enc','team2_enc','venue_enc',
    'team1_win_pct','team2_win_pct',
    'h2h_team1','h2h_team2',
    'recent_form_t1','recent_form_t2',
    'toss_win','toss_decision','venue_wins'
]

X = matches[features]
y = matches['target']

# split
split = int(len(matches)*0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# models
models = {
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8),
    "Decision Tree": DecisionTreeClassifier(max_depth=5),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC(probability=True),
    "Naive Bayes": GaussianNB()
}

# results
for name, m in models.items():
    st.subheader(name)

    m.fit(X_train, y_train)
    preds = m.predict(X_test)

    st.write("Confusion Matrix")
    st.write(pd.DataFrame(confusion_matrix(y_test, preds)))

    st.write("Classification Report")
    st.text(classification_report(y_test, preds))