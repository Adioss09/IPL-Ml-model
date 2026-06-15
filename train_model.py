import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

# LOAD
matches = pd.read_csv("matches.csv")
matches = matches[matches['winner'].notnull()]

# TEAM STATS
team_wins = matches['winner'].value_counts().to_dict()
matches['team1_wins'] = matches['team1'].map(team_wins).fillna(0)
matches['team2_wins'] = matches['team2'].map(team_wins).fillna(0)

matches['team1_matches'] = matches['team1'].map(matches['team1'].value_counts())
matches['team2_matches'] = matches['team2'].map(matches['team2'].value_counts())

matches['team1_win_pct'] = matches['team1_wins'] / matches['team1_matches']
matches['team2_win_pct'] = matches['team2_wins'] / matches['team2_matches']

matches[['team1_win_pct','team2_win_pct']] = matches[['team1_win_pct','team2_win_pct']].fillna(0)

# H2H
def get_h2h(row):
    t1, t2 = row['team1'], row['team2']
    subset = matches[((matches['team1']==t1)&(matches['team2']==t2)) |
                     ((matches['team1']==t2)&(matches['team2']==t1))]
    return pd.Series([
        len(subset[subset['winner']==t1]),
        len(subset[subset['winner']==t2])
    ])

matches[['h2h_team1','h2h_team2']] = matches.apply(get_h2h, axis=1)

# TOSS
matches['toss_win'] = (matches['toss_winner']==matches['team1']).astype(int)
matches['toss_decision'] = matches['toss_decision'].map({'bat':0,'field':1})

# VENUE
venue_win = matches.groupby(['venue','winner']).size().reset_index(name='wins') 
matches = matches.merge(venue_win, on=['venue','winner'], how='left')
matches['venue_wins'] = matches['wins'].fillna(0)

# TARGET
matches['target'] = (matches['winner']==matches['team1']).astype(int)

# ENCODING
le_team = LabelEncoder()
le_venue = LabelEncoder()

matches['team1_enc'] = le_team.fit_transform(matches['team1'])
matches['team2_enc'] = le_team.transform(matches['team2'])
matches['venue_enc'] = le_venue.fit_transform(matches['venue'])

features = [
    'team1_enc','team2_enc','venue_enc',
    'team1_wins','team2_wins',
    'team1_win_pct','team2_win_pct',
    'h2h_team1','h2h_team2',
    'toss_win','toss_decision',
    'venue_wins'
]

X = matches[features]
y = matches['target']

# SPLIT
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------------------
# HYPERPARAMETER TUNING
# -------------------------

# Random Forest
rf = GridSearchCV(
    RandomForestClassifier(),
    {
        'n_estimators':[100,200],
        'max_depth':[5,10,None]
    },
    cv=3
)

# Decision Tree
dt = GridSearchCV(
    DecisionTreeClassifier(),
    {'max_depth':[3,5,10,None]},
    cv=3
)

# KNN
knn = Pipeline([
    ('scaler', StandardScaler()),
    ('knn', GridSearchCV(KNeighborsClassifier(), {'n_neighbors':[3,5,7]}, cv=3))
])

# SVM
svm = Pipeline([
    ('scaler', StandardScaler()),
    ('svm', GridSearchCV(SVC(probability=True), {'C':[0.1,1,10]}, cv=3))
])

# NB
nb = GaussianNB()

models = {
    "Random Forest": rf,
    "Decision Tree": dt,
    "KNN": knn,
    "SVM": svm,
    "Naive Bayes": nb
}

accuracies = {}

# TRAIN
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    accuracies[name] = acc
    print(f"{name}: {acc:.4f}")

# -------------------------
# ENSEMBLE (WEIGHTED)
# -------------------------
ensemble = VotingClassifier(
    estimators=[
        ('rf', rf.best_estimator_ if hasattr(rf,'best_estimator_') else rf),
        ('dt', dt.best_estimator_ if hasattr(dt,'best_estimator_') else dt),
        ('nb', nb)
    ],
    voting='soft',
    weights=[3,2,1]
)

ensemble.fit(X_train, y_train)

# SAVE
pickle.dump(ensemble, open("model.pkl","wb"))
pickle.dump(models, open("all_models.pkl","wb"))
pickle.dump(le_team, open("team_encoder.pkl","wb"))
pickle.dump(le_venue, open("venue_encoder.pkl","wb"))
pickle.dump(accuracies, open("accuracies.pkl","wb"))

print("✅ TUNED MODEL READY")