"""Expert-panel aggregation rules: majority voting, mean probability, penalized
consensus and confidence-weighted plurality (CWP).

Both the per-experiment evaluation (scripts/evaluate.py) and the paper scripts
(paper/) build the reference panel from these rules; the paper uses CWP.
"""

import pandas as pd
import numpy as np
from collections import Counter

def aggregate_expert_panel(row, expert_label_cols, method="conf_weighted"):
    """
    The General Dispatcher Function.
    Call this with method="majority", "conf_weighted", "penalized", "mean_prob", or "weighted".
    """
    expert_conf_cols = [c.replace('_label', '_conf') for c in expert_label_cols]
    
    if method == "majority":
        return _majority_voting(row, expert_label_cols)
    elif method == "conf_weighted":
        return _confidence_weighted_plurality(row, expert_label_cols, expert_conf_cols)
    elif method == "penalized":
        return _penalized_consensus(row, expert_label_cols, expert_conf_cols)
    elif method == "mean_prob":
        return _mean_probability(row, expert_label_cols, expert_conf_cols)
    elif method == "weighted":
        # Placeholder for Dawid-Skene / Reliability weighting if implemented later
        return _confidence_weighted_plurality(row, expert_label_cols, expert_conf_cols) 
    else:
        raise ValueError(f"Unknown aggregation method: {method}")

# --- Individual Method Implementations ---

def _majority_voting(row, label_cols):
    """
    Hard Voting: The label is the mode of expert predictions. 
    Confidence is the proportion of experts who selected the winning label.
    """
    votes = [row[c] for c in label_cols if pd.notna(row[c])]
    if not votes: 
        return np.nan, np.nan
    count = Counter(votes)
    winner, win_count = count.most_common(1)[0]
    return winner, round(win_count / len(votes), 4)

def _confidence_weighted_plurality(row, label_cols, conf_cols):
    """
    Confidence-Weighted Plurality (formerly Soft Voting): 
    Wins by highest sum of confidence. Final confidence is the average certainty of the winning experts.
    """
    sums = {}
    counts = {}
    for l_col, c_col in zip(label_cols, conf_cols):
        if pd.notna(row[l_col]):
            label, conf = row[l_col], float(row[c_col])
            sums[label] = sums.get(label, 0.0) + conf
            counts[label] = counts.get(label, 0) + 1
    if not sums: 
        return np.nan, np.nan
    winner = max(sums, key=lambda k: sums[k])
    return winner, round(sums[winner] / counts[winner], 4)

def _penalized_consensus(row, label_cols, conf_cols):
    """
    Margin-Based Penalized Consensus (formerly Martinsen): 
    Wins by highest sum of confidence. Final confidence is the net margin 
    (winning confidence sum minus all dissenting confidence sums) normalized by total panel size.
    """
    sums = {}
    for l_col, c_col in zip(label_cols, conf_cols):
        if pd.notna(row[l_col]):
            label, conf = row[l_col], float(row[c_col])
            sums[label] = sums.get(label, 0.0) + conf
    if not sums: 
        return np.nan, np.nan
    winner = max(sums, key=lambda k: sums[k])
    
    # Confidence = (Sum of winner - Sum of all others) / total experts
    other_sums = sum(v for k, v in sums.items() if k != winner)
    conf = (sums[winner] - other_sums) / len(label_cols)
    return winner, round(max(0.0, conf), 4)

def _mean_probability(row, label_cols, conf_cols):
    """
    Unweighted Average: 
    Label is chosen via majority vote. Final confidence is the mean of all experts' reported certainty.
    """
    confs = [row[c] for c in conf_cols if pd.notna(row[c])]
    if not confs: 
        return np.nan, np.nan
    
    # Note: Mean Probability pairs the average certainty with the hard majority label
    winner, _ = _majority_voting(row, label_cols)
    return winner, round(np.mean(confs), 4)