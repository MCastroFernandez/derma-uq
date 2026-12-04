"""Evaluation of AI models against the expert panel: tables (CSV + PNG) and plots.

Entry point: :func:`generate_comprehensive_evaluation`.

Expected dataframe columns: ``filename``, ``ground_truth``, ``<model>_label``,
``<model>_conf`` for each AI model, ``<expert>_label`` / ``<expert>_conf`` for
each expert, and optional ``*_iq`` / ``*_iqa`` image-quality columns.

The expert-panel label and confidence come from one of the aggregation rules in
``uqderma.evaluation.aggregation`` (default: confidence-weighted plurality, as in
the paper), so the confidence always refers to the panel's own label.
"""

import os
import warnings
from typing import List

import matplotlib

matplotlib.use("Agg")  # headless: figures are only saved to disk
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from uqderma.evaluation.metrics import (calculate_multi_bin_ece, calculate_nll_brier,
                                        panel_labels_and_conf)

# Silence SciPy constant-input and Matplotlib empty-bin warnings
warnings.filterwarnings("ignore")

def save_table_as_image(df: pd.DataFrame, filename: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(14, 2 + len(df)*0.5))
    ax.axis('off')
    tbl = ax.table(cellText=df.values, colLabels=df.columns, loc='center', cellLoc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.1, 2.0)
    for (row, col), cell in tbl.get_celld().items():
        if row == 0: 
            cell.set_text_props(weight='bold')
    plt.title(title, pad=20, weight='bold', size=12)
    plt.savefig(filename, bbox_inches='tight', dpi=300)
    plt.close()

def run_global_analysis(df: pd.DataFrame, ai_prefixes: List[str], expert_prefixes: List[str], output_dir: str,
                        num_classes: int, panel_method: str = "conf_weighted") -> None:
    """Calibration of the panel and each model, and Spearman rho between each model's
    confidence and the panel's confidence (images with at least one expert vote)."""
    rows = []
    panel_conf_by_row = pd.Series(dtype=float)

    # 1. EVALUATE EXPERTS (Masking Applied)
    if expert_prefixes:
        expert_labels = [f"{p}_label" for p in expert_prefixes]
        
        # Only rows where at least one expert voted and ground truth exists
        valid_mask = df[expert_labels].notna().any(axis=1) & df['ground_truth'].notna()
        sub_df = df[valid_mask].copy()
        
        if not sub_df.empty:
            panel_y, panel_conf = panel_labels_and_conf(sub_df, expert_labels, panel_method)
            is_correct = (panel_y == sub_df['ground_truth'].astype(str)).values
            
            ece = calculate_multi_bin_ece(is_correct, panel_conf.values)
            nll, brier = calculate_nll_brier(is_correct, panel_conf.values, num_classes)
            panel_conf_by_row = panel_conf  # reused for the models' rho below

            rows.append({
                'Entity': 'Experts', 'Mean Conf': f"{panel_conf.mean():.4f}", 'Max Conf': f"{panel_conf.max():.4f}", 
                'Avg ECE \u2193': f"{ece:.4f}", 'NLL \u2193': f"{nll:.3f}", 'Brier \u2193': f"{brier:.3f}", 'Spearman \u03C1 vs Panel \u2191': "-"
            })
            
    # 2. EVALUATE AI MODELS (Masking Applied)
    for model in ai_prefixes:
        conf_col, label_col = f"{model}_conf", f"{model}_label"
        if label_col not in df.columns: 
            continue
            
        # Mask: Only evaluate on rows where the AI actually output a prediction
        valid_mask = df[label_col].notna() & df['ground_truth'].notna()
        sub_df = df[valid_mask]
        
        if sub_df.empty: 
            continue
        
        conf = sub_df[conf_col].values
        is_correct = (sub_df[label_col].astype(str) == sub_df['ground_truth'].astype(str)).values
        
        ece = calculate_multi_bin_ece(is_correct, conf)
        nll, brier = calculate_nll_brier(is_correct, conf, num_classes)
        shared = sub_df.index.intersection(panel_conf_by_row.dropna().index)
        rho = spearmanr(sub_df.loc[shared, conf_col], panel_conf_by_row.loc[shared])[0] if len(shared) > 1 else np.nan

        rows.append({
            'Entity': model, 'Mean Conf': f"{conf.mean():.4f}", 'Max Conf': f"{conf.max():.4f}", 
            'Avg ECE \u2193': f"{ece:.4f}", 'NLL \u2193': f"{nll:.3f}", 'Brier \u2193': f"{brier:.3f}", 'Spearman \u03C1 vs Panel \u2191': f"{rho:.3f}"
        })
        
    res_df = pd.DataFrame(rows)
    save_table_as_image(res_df, os.path.join(output_dir, "1_global_calibration.png"), "GLOBAL CONFIDENCE & CALIBRATION ANALYSIS")
    res_df.to_csv(os.path.join(output_dir, "1_global_calibration.csv"), index=False)

def run_coverage_risk_analysis(df: pd.DataFrame, ai_prefixes: List[str], expert_prefixes: List[str], output_dir: str,
                               panel_method: str = "conf_weighted") -> None:
    coverage_levels = [90, 80, 70, 60, 50, 40]
    exp_risk_dict = {}
    
    # Process Experts securely
    expert_labels = [f"{p}_label" for p in expert_prefixes]
    valid_exp_mask = df[expert_labels].notna().any(axis=1) & df['ground_truth'].notna()
    df_exp = df[valid_exp_mask].copy()
    
    if not df_exp.empty:
        df_exp['panel_consensus'], df_exp['panel_conf'] = panel_labels_and_conf(df_exp, expert_labels, panel_method)
        df_exp_sorted = df_exp.sort_values('panel_conf', ascending=False).reset_index(drop=True)
        
        for cov in coverage_levels:
            easy_exp = df_exp_sorted.iloc[:max(1, int(len(df_exp_sorted) * (cov / 100.0)))]
            exp_risk_dict[cov] = 1.0 - accuracy_score(easy_exp['ground_truth'].astype(str), easy_exp['panel_consensus'].astype(str))
    else:
        for cov in coverage_levels: 
            exp_risk_dict[cov] = 0.0

    rows = []
    for model in ai_prefixes:
        conf_col, label_col = f"{model}_conf", f"{model}_label"
        if label_col not in df.columns: 
            continue
        
        # Process AI securely
        valid_ai_mask = df[label_col].notna() & df['ground_truth'].notna()
        df_ai = df[valid_ai_mask].copy()
        if df_ai.empty: 
            continue
        
        df_ai_sorted = df_ai.sort_values(conf_col, ascending=False)
        total_errors = sum(df_ai_sorted[label_col].astype(str) != df_ai_sorted['ground_truth'].astype(str))
        
        for cov in coverage_levels:
            n_keep = max(1, int(len(df_ai_sorted) * (cov / 100.0)))
            easy_ai, hard_ai = df_ai_sorted.iloc[:n_keep], df_ai_sorted.iloc[n_keep:]
            
            ai_risk = 1.0 - accuracy_score(easy_ai['ground_truth'].astype(str), easy_ai[label_col].astype(str))
            
            # To calculate similarity safely, we need to check if experts actually graded the 'easy_ai' subset!
            easy_sim = 0.0
            hard_sim = 0.0
            kappa = 0.0
            if not df_exp.empty:
                # Merge AI subset with Expert predictions on index/filename to find intersection
                easy_merged = easy_ai.merge(df_exp[['panel_consensus']], left_index=True, right_index=True, how='inner')
                if not easy_merged.empty:
                    easy_sim = accuracy_score(easy_merged[label_col].astype(str), easy_merged['panel_consensus'].astype(str))
                    kappa = cohen_kappa_score(easy_merged[label_col].astype(str), easy_merged['panel_consensus'].astype(str))
                
                hard_merged = hard_ai.merge(df_exp[['panel_consensus']], left_index=True, right_index=True, how='inner')
                if not hard_merged.empty:
                    hard_sim = accuracy_score(hard_merged[label_col].astype(str), hard_merged['panel_consensus'].astype(str))
            
            deferred_errors = sum(hard_ai[label_col].astype(str) != hard_ai['ground_truth'].astype(str)) if len(hard_ai) > 0 else 0
            unc_acc = deferred_errors / len(hard_ai) if len(hard_ai) > 0 else 0.0
            unc_rec = deferred_errors / total_errors if total_errors > 0 else 0.0
            
            rows.append({
                'Model': model if cov == 90 else "", 'Cov %': f"{cov} %", 'Exp Risk \u2193': f"{exp_risk_dict[cov]:.2%}",
                'AI Risk \u2193': f"{ai_risk:.2%}", 'Easy Sim \u2191': f"{easy_sim:.1%}", 'Hard Sim \u2191': f"{hard_sim:.1%}",
                'Kappa \u2191': f"{kappa:.3f}", 'Unc. Acc \u2191': f"{unc_acc:.2%}", 'Unc. Rec \u2191': f"{unc_rec:.2%}"
            })
            
    res_df = pd.DataFrame(rows)
    save_table_as_image(res_df, os.path.join(output_dir, "2_coverage_risk_summary.png"), "DETECTION SUMMARY (Coverage vs Risk)")
    res_df.to_csv(os.path.join(output_dir, "2_coverage_risk_summary.csv"), index=False)

def run_class_specific_analysis(df: pd.DataFrame, ai_prefixes: List[str], output_dir: str) -> None:
    # Ensure we only check ground truth where it actually exists
    classes = sorted(df['ground_truth'].dropna().unique())
    rows = []
    
    for model in ai_prefixes:
        conf_col, label_col = f"{model}_conf", f"{model}_label"
        if label_col not in df.columns: 
            continue
        
        valid_mask = df[label_col].notna() & df['ground_truth'].notna()
        c_df_master = df[valid_mask].copy()
        
        for cls in classes:
            c_df = c_df_master[c_df_master['ground_truth'] == cls].copy()
            if c_df.empty: 
                continue
            
            c_df['is_correct'] = (c_df[label_col].astype(str) == c_df['ground_truth'].astype(str))
            rho_iqa, _ = spearmanr(c_df['mean_iq'], c_df[conf_col]) if not c_df['mean_iq'].isna().all() else (np.nan, 0)
            rho_calib, _ = spearmanr(c_df[conf_col], c_df['is_correct'].astype(int))
            
            rows.append({
                'Model': model.upper(), 'Class': cls, 'Accuracy': f"{c_df['is_correct'].mean():.1%}",
                'IQA Correlation (\u03C1)': round(rho_iqa, 3), 'Calibration (\u03C1)': round(rho_calib, 3)
            })
            
    res_df = pd.DataFrame(rows)
    save_table_as_image(res_df, os.path.join(output_dir, "3_class_performance_table.png"), "CLASS-SPECIFIC PERFORMANCE SUMMARY")
    res_df.to_csv(os.path.join(output_dir, "3_class_performance_table.csv"), index=False)

def run_agreement_matrix(df: pd.DataFrame, expert_prefixes: List[str], ai_prefixes: List[str], output_dir: str,
                         panel_method: str = "conf_weighted") -> None:
    expert_labels = [f"{p}_label" for p in expert_prefixes]
    
    entities = expert_prefixes + ['Panel'] + ai_prefixes
    rows = []
    
    for i, e1 in enumerate(entities):
        if e1 == 'Panel':
            mask1 = df[expert_labels].notna().any(axis=1) & df['ground_truth'].notna()
            if mask1.sum() == 0: 
                continue
            y1, panel_conf = panel_labels_and_conf(df.loc[mask1], expert_labels, panel_method)
            yt1 = df.loc[mask1, 'ground_truth'].astype(str)
            conf_val = panel_conf.mean()
        else:
            if f"{e1}_label" not in df.columns: 
                continue
            mask1 = df[f"{e1}_label"].notna() & df['ground_truth'].notna()
            if mask1.sum() == 0: 
                continue
            y1 = df.loc[mask1, f"{e1}_label"].astype(str)
            yt1 = df.loc[mask1, 'ground_truth'].astype(str)
            conf_val = df.loc[mask1, f"{e1}_conf"].mean()
        
        row_data = {
            'Entity': e1.upper(), 
            'Acc': f"{accuracy_score(yt1, y1):.2%}", 
            'F1-Score': f"{f1_score(yt1, y1, average='macro', zero_division=0):.2%}",
            'Conf': f"{conf_val:.2f}"
        }
        
        for j, e2 in enumerate(expert_prefixes):
            col_name = f"k_{e2}"
            if e1 == e2: 
                row_data[col_name] = "-"
                continue
            
            if f"{e2}_label" not in df.columns:
                row_data[col_name] = "N/A"
                continue
                
            mask_e2 = df[f"{e2}_label"].notna()
            intersection = mask1 & mask_e2
            
            if intersection.sum() > 0:
                y1_inter = y1.loc[intersection]
                y2_inter = df.loc[intersection, f"{e2}_label"].astype(str)
                kappa = cohen_kappa_score(y1_inter, y2_inter)
                row_data[col_name] = f"{kappa:.3f}" if i < j or e1 == 'Panel' or e1 in ai_prefixes else ""
            else:
                row_data[col_name] = "N/A" 
                
        rows.append(row_data)
        
    matrix_df = pd.DataFrame(rows)
    save_table_as_image(matrix_df, os.path.join(output_dir, "4_expert_panel_matrix.png"), "EXPERT & PANEL AGREEMENT MATRIX")
    matrix_df.to_csv(os.path.join(output_dir, "4_expert_panel_matrix.csv"), index=False)

# ---------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------

def plot_risk_coverage(df: pd.DataFrame, ai_prefixes: List[str], expert_prefixes: List[str], output_dir: str,
                       panel_method: str = "conf_weighted") -> None:
    plt.figure(figsize=(10, 6))
    coverages = np.array([90, 80, 70, 60, 50, 40])
    csv_data = {"Coverage (%)": coverages}
    
    if expert_prefixes:
        expert_labels = [f"{p}_label" for p in expert_prefixes]
        valid_exp = df[expert_labels].notna().any(axis=1) & df['ground_truth'].notna()
        df_exp = df[valid_exp].copy()
        
        if not df_exp.empty:
            df_exp['panel_consensus'], df_exp['panel_conf'] = panel_labels_and_conf(df_exp, expert_labels, panel_method)
            df_exp_sorted = df_exp.sort_values('panel_conf', ascending=False).reset_index(drop=True)
            
            exp_risks = []
            for cov in coverages:
                n_keep = max(1, int(len(df_exp_sorted) * (cov / 100.0)))
                subset = df_exp_sorted.iloc[:n_keep]
                risk = 1.0 - accuracy_score(subset['ground_truth'].astype(str), subset['panel_consensus'].astype(str))
                exp_risks.append(risk)
                
            plt.plot(coverages, exp_risks, marker='o', label='Experts')
            csv_data["Experts_Risk"] = exp_risks

    for model in ai_prefixes:
        conf_col, label_col = f"{model}_conf", f"{model}_label"
        if label_col not in df.columns: 
            continue
        
        valid_ai = df[label_col].notna() & df['ground_truth'].notna()
        df_ai = df[valid_ai].copy()
        if df_ai.empty: 
            continue
        
        df_sorted = df_ai.sort_values(conf_col, ascending=False).reset_index(drop=True)
        risks = []
        for cov in coverages:
            n_keep = max(1, int(len(df_sorted) * (cov / 100.0)))
            subset = df_sorted.iloc[:n_keep]
            risk = 1.0 - accuracy_score(subset['ground_truth'].astype(str), subset[label_col].astype(str))
            risks.append(risk)
            
        plt.plot(coverages, risks, marker='o', label=model)
        csv_data[f"{model}_Risk"] = risks

    plt.gca().invert_xaxis()
    plt.xlabel("Coverage (%)")
    plt.ylabel("Risk (Error Rate)")
    plt.title("Risk-Coverage Curve")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(output_dir, "5_risk_coverage_curve.png"), bbox_inches='tight', dpi=300)
    plt.close()
    pd.DataFrame(csv_data).to_csv(os.path.join(output_dir, "5_risk_coverage_data.csv"), index=False)

def plot_iqa_global(df: pd.DataFrame, ai_prefixes: List[str], output_dir: str) -> None:
    if df['mean_iq'].isna().all(): 
        return
    
    fig, axes = plt.subplots(1, len(ai_prefixes), figsize=(6 * len(ai_prefixes), 6), sharey=True)
    if len(ai_prefixes) == 1: 
        axes = [axes]
    
    for ax, model in zip(axes, ai_prefixes):
        conf_col, label_col = f"{model}_conf", f"{model}_label"
        if conf_col not in df.columns or label_col not in df.columns: 
            continue
        
        valid_mask = df[label_col].notna() & df['ground_truth'].notna()
        df_val = df[valid_mask]
        if df_val.empty: 
            continue
        
        is_correct = df_val[label_col].astype(str) == df_val['ground_truth'].astype(str)
        
        ax.scatter(df_val.loc[~is_correct, 'mean_iq'], df_val.loc[~is_correct, conf_col], color='#f1948a', label='False', alpha=0.9, edgecolors='white', s=50)
        ax.scatter(df_val.loc[is_correct, 'mean_iq'], df_val.loc[is_correct, conf_col], color='#82e0aa', label='True', alpha=0.9, edgecolors='white', s=50)
        
        rho_iqa, _ = spearmanr(df_val['mean_iq'], df_val[conf_col]) if len(df_val) > 1 and df_val['mean_iq'].nunique() > 1 else (np.nan, 0)
        rho_calib, _ = spearmanr(df_val[conf_col], is_correct.astype(int)) if len(df_val) > 1 and df_val[conf_col].nunique() > 1 else (np.nan, 0)
        
        ax.set_title(f"{model.upper()}\nIQA correlation with Confidence: {rho_iqa:.2f} | Calibration: {rho_calib:.2f}")
        ax.set_xlabel("Image Quality (1-10)")
        if ax == axes[0]: ax.set_ylabel("Confidence")
        ax.legend(title='is_correct', loc='lower left')
        ax.set_xlim(1, 10)
        ax.set_ylim(0, 1)
        ax.grid(True, linestyle='--', alpha=0.3)
        
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "6_iqa_global.png"), bbox_inches='tight', dpi=300)
    plt.close()

def plot_iqa_per_class(df: pd.DataFrame, ai_prefixes: List[str], output_dir: str) -> None:
    if df['mean_iq'].isna().all(): 
        return
    classes = sorted(df['ground_truth'].dropna().unique())
    
    for model in ai_prefixes:
        conf_col, label_col = f"{model}_conf", f"{model}_label"
        if conf_col not in df.columns or label_col not in df.columns: 
            continue
        
        valid_mask = df[label_col].notna() & df['ground_truth'].notna()
        df_val = df[valid_mask]
        
        fig, axes = plt.subplots(1, len(classes), figsize=(5 * len(classes), 5), sharey=True)
        if len(classes) == 1: 
            axes = [axes]
        
        for ax, cls in zip(axes, classes):
            c_df = df_val[df_val['ground_truth'] == cls].copy()
            if c_df.empty: 
                continue
            
            is_correct = c_df[label_col].astype(str) == c_df['ground_truth'].astype(str)
            
            ax.scatter(c_df.loc[~is_correct, 'mean_iq'], c_df.loc[~is_correct, conf_col], color='#f1948a', label='False', alpha=0.9, edgecolors='white', s=50)
            ax.scatter(c_df.loc[is_correct, 'mean_iq'], c_df.loc[is_correct, conf_col], color='#82e0aa', label='True', alpha=0.9, edgecolors='white', s=50)
            
            rho_iqa, _ = spearmanr(c_df['mean_iq'], c_df[conf_col]) if len(c_df) > 1 and c_df['mean_iq'].nunique() > 1 else (np.nan, 0)
            rho_calib, _ = spearmanr(c_df[conf_col], is_correct.astype(int)) if len(c_df) > 1 and c_df[conf_col].nunique() > 1 else (np.nan, 0)
            
            ax.set_title(f"Class: {cls}\nIQA Corr: {rho_iqa:.2f} | Calib: {rho_calib:.2f}")
            ax.set_xlabel("Mean IQA Score (1-10)")
            if ax == axes[0]: ax.set_ylabel(f"{model.upper()} Confidence")
            ax.legend(title='is_correct', loc='upper left')
            ax.set_xlim(1, 10)
            ax.set_ylim(0, 1)
            ax.grid(True, linestyle='--', alpha=0.3)
            
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"6_iqa_{model}_per_class.png"), bbox_inches='tight', dpi=300)
        plt.close()

def plot_reliability_diagram(df: pd.DataFrame, ai_prefixes: List[str], output_dir: str, filename: str = "7_reliability_diagram_calibrated.png", title: str = "Reliability Diagram", num_bins: int = 10) -> None:
    for model in ai_prefixes:
        conf_col, label_col = f"{model}_conf", f"{model}_label"
        if label_col not in df.columns: 
            continue
        
        valid_mask = df[label_col].notna() & df['ground_truth'].notna()
        df_val = df[valid_mask]
        if df_val.empty: 
            continue
        
        confs = df_val[conf_col].values
        accs = (df_val[label_col].astype(str) == df_val['ground_truth'].astype(str)).astype(float).values
        
        avg_acc = np.mean(accs)
        avg_conf = np.mean(confs)
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6), gridspec_kw={'height_ratios': [1, 1.5]})
        
        weights = np.ones_like(confs) / len(confs)
        ax1.hist(confs, bins=num_bins, range=(0, 1), weights=weights, edgecolor='black')
        ax1.axvline(avg_acc, color='black', linestyle='--', label='Avg. Accuracy')
        ax1.axvline(avg_conf, color='gray', linestyle='--', label='Avg. Confidence')
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        ax1.set_ylabel("% of Samples")
        ax1.set_xlabel("Confidence")
        ax1.set_title("Confidence Histogram")
        
        handles, labels = ax1.get_legend_handles_labels()
        handles.append(mpatches.Patch(facecolor='tab:blue', edgecolor='black', label='Relative Amount of Samples'))
        ax1.legend(handles=handles, loc='upper right')
        
        ax2.plot([0, 1], [0, 1], linestyle='--', color='red', label='Perfect Calibration')
        
        bins = np.linspace(0, 1, num_bins + 1)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        width = 1.0 / num_bins
        
        bin_accs = np.zeros(num_bins)
        for i in range(num_bins):
            in_bin = (confs >= bins[i]) & (confs <= bins[i+1]) if i == 0 else (confs > bins[i]) & (confs <= bins[i+1])
            if np.sum(in_bin) > 0:
                bin_accs[i] = accs[in_bin].mean()
                
        gap_bottoms = np.minimum(bin_accs, bin_centers)
        gap_heights = np.abs(bin_accs - bin_centers)
        
        counts, _ = np.histogram(confs, bins=bins)
        valid = counts > 0
        
        ax2.bar(bin_centers[valid], bin_accs[valid], width=width, edgecolor='black', label='Output', color='tab:blue')
        ax2.bar(bin_centers[valid], gap_heights[valid], bottom=gap_bottoms[valid], width=width, color='#eb5c68', edgecolor='black', label='Gap')
        
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        ax2.set_ylabel("Accuracy")
        ax2.set_xlabel("Confidence")
        ax2.set_title(title)
        ax2.legend(loc='upper left')
        
        plt.tight_layout()
        save_name = filename if len(ai_prefixes) == 1 else f"{model}_{filename}"
        plt.savefig(os.path.join(output_dir, save_name), bbox_inches='tight', dpi=300)
        plt.close()

def generate_comprehensive_evaluation(df: pd.DataFrame, ai_prefixes: List[str], expert_prefixes: List[str],
                                      output_dir: str, num_classes: int, panel_method: str = "conf_weighted") -> None:
    os.makedirs(output_dir, exist_ok=True)
    iq_cols = [c for c in df.columns if c.endswith('_iq') or c.endswith('_iqa')]
    df['mean_iq'] = df[iq_cols].mean(axis=1) if iq_cols else np.nan

    run_global_analysis(df, ai_prefixes, expert_prefixes, output_dir, num_classes, panel_method)
    if expert_prefixes: 
        run_coverage_risk_analysis(df, ai_prefixes, expert_prefixes, output_dir, panel_method)
    run_class_specific_analysis(df, ai_prefixes, output_dir)
    if expert_prefixes: 
        run_agreement_matrix(df, expert_prefixes, ai_prefixes, output_dir, panel_method)
    
    plot_risk_coverage(df, ai_prefixes, expert_prefixes, output_dir, panel_method)
    plot_iqa_global(df, ai_prefixes, output_dir)
    plot_iqa_per_class(df, ai_prefixes, output_dir)
    
    if not df['mean_iq'].isna().all():
        export_cols = ['filename', 'ground_truth', 'mean_iq']
        for m in ai_prefixes:
            if f"{m}_conf" in df.columns and f"{m}_label" in df.columns:
                export_cols.extend([f"{m}_conf", f"{m}_label"])
        export_df = df[[c for c in export_cols if c in df.columns]]
        # Safely drop rows where ground truth doesn't exist before saving
        export_df = export_df.dropna(subset=['ground_truth'])
        export_df.to_csv(os.path.join(output_dir, "6_iqa_scatter_data.csv"), index=False)

    if len(ai_prefixes) == 1:
        plot_reliability_diagram(df, ai_prefixes, output_dir)