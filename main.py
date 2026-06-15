import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from scipy.stats import chi2_contingency, ttest_ind

matches = pd.read_csv("matches.csv")
deliveries = pd.read_csv("deliveries.csv")

team_stats = matches.groupby('winner').agg({
    'id': 'count'
}).reset_index()

team_stats.columns = ['team', 'wins']

matches = matches.merge(team_stats, left_on='team1', right_on='team', how='left')
matches.rename(columns={'wins': 'team1_wins'}, inplace=True)

matches = matches.merge(team_stats, left_on='team2', right_on='team', how='left')
matches.rename(columns={'wins': 'team2_wins'}, inplace=True)

matches.fillna(0, inplace=True)

def head_to_head(team1, team2, df):
    matches_played = df[((df['team1'] == team1) & (df['team2'] == team2)) |
                        ((df['team1'] == team2) & (df['team2'] == team1))]
    
    t1_wins = len(matches_played[matches_played['winner'] == team1])
    t2_wins = len(matches_played[matches_played['winner'] == team2])
    
    return t1_wins, t2_wins

h2h_1 = []
h2h_2 = []

for i, row in matches.iterrows():
    t1, t2 = head_to_head(row['team1'], row['team2'], matches)
    h2h_1.append(t1)
    h2h_2.append(t2)

matches['h2h_team1'] = h2h_1
matches['h2h_team2'] = h2h_2

matches['toss_win_match_win'] = (matches['toss_winner'] == matches['winner']).astype(int)

venue_win = matches.groupby(['venue','winner']).size().reset_index(name='wins')

matches = matches.merge(venue_win, on=['venue','winner'], how='left')
matches.rename(columns={'wins': 'venue_wins'}, inplace=True)