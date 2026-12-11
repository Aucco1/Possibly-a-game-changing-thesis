import warnings
warnings.filterwarnings("ignore")

import numpy as np
from moabb.datasets import BNCI2014_001
from moabb.paradigms import LeftRightImagery
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut, cross_val_score
from sklearn.pipeline import make_pipeline

print("1. Loading BNCI2014_001 dataset (Subjects 1-4)...")
dataset = BNCI2014_001()
dataset.subject_list = [1, 2, 3, 4] #sanitycheck

#bandpass filter for mu / betam motor rhythms 8-32hz btw 
paradigm = LeftRightImagery(fmin=8, fmax=32)
X, labels, meta = paradigm.get_data(dataset=dataset)
subjects = meta["subject"].values

print(f"Loaded {X.shape[0]} trials | {X.shape[1]} EEG channels | {X.shape[2]} timepoints\n")

#standard riemann geometry baseline, just a quick non deep learning eeg bench
clf = make_pipeline(
    Covariances(estimator="oas"),
    TangentSpace(metric="riemann"),
    LogisticRegression(max_iter=1000)
)

# --- TEST 1: WITHIN-SUBJECT (Training & testing on the same person) --- # ill let ai construct the extraction
within_scores = []
for subj in np.unique(subjects):
    idx = subjects == subj
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(clf, X[idx], labels[idx], cv=cv, scoring="accuracy")
    within_scores.append(scores.mean())
    print(f"Subject {subj} Within-Subject Accuracy: {scores.mean():.2%}")

mean_within = np.mean(within_scores)

# --- TEST 2: CROSS-SUBJECT / LOSO (Testing on an unseen person) --- #thank god for ai efficiency (manually reviewed, its a OK!)
logo = LeaveOneGroupOut()
cross_scores = cross_val_score(clf, X, labels, groups=subjects, cv=logo, scoring="accuracy")
mean_cross = np.mean(cross_scores)

print("\n" + "=" * 45)
print(f"MEAN WITHIN-SUBJECT ACCURACY: {mean_within:.2%}")
print(f"MEAN CROSS-SUBJECT (LOSO):    {mean_cross:.2%}")
print(f"SUBJECT FINGERPRINT DROP:     {(mean_within - mean_cross):.2%}")
print("=" * 45)