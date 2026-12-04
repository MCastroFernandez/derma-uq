"""Collect the per-experiment evaluation tables into summary tables.

For each of raw/calibrated, writes Global_Summaries/, By_Method/ and
By_Architecture/ (CSV + PNG) under the summary folder.

    python scripts/summarize_results.py --settings configs/default.yaml
    python scripts/summarize_results.py --input <evaluation_dir> --output <summary_dir>
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from uqderma.config import load_settings

CUSTOM_METHOD_ORDER = ['SingleModel', 'MCD', 'TTA', 'Ensemble', 'SWAG', 'SGLD']


def parse_folder_name(folder_name):
    parts = folder_name.split('_')
    if len(parts) >= 3:
        task = parts[0]
        architecture = parts[1]
        method = "_".join(parts[2:])
    else:
        task, architecture, method = "Unknown", folder_name, "Unknown"
    return task, architecture, method

def export_clean_csv(df, output_path):
    clean_df = df.copy()
    clean_df = clean_df.replace(['nan', 'NaN', 'None'], np.nan)
    clean_df.to_csv(output_path, index=False, na_rep='')

def render_table_as_image(df, output_path):
    if df.empty: 
        return
    fig_height = max(2, len(df) * 0.4 + 1.2)
    fig_width = max(10, len(df.columns) * 1.5)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis('tight')
    ax.axis('off')
    
    df_display = df.copy()
    for col in df_display.select_dtypes(include=['category']).columns:
        df_display[col] = df_display[col].astype(str)
    
    for col in df_display.select_dtypes(include=[np.number]).columns:
        df_display[col] = df_display[col].apply(lambda x: f"{x:.3f}" if pd.notna(x) else "")
        
    df_display = df_display.fillna("")
    df_display = df_display.replace(['nan', 'NaN', 'None', '<NA>'], '')
    
    table = ax.table(cellText=df_display.values, colLabels=df_display.columns, cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)
    
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight='bold', color='white')
            cell.set_facecolor('#4C72B0')
        elif row > 0:
            cell.set_edgecolor('#d3d3d3')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def apply_refined_structure(df, model_col, view_type):
    df_out = df.copy()
    
    is_experts = df_out[model_col].astype(str).str.upper().isin(['EXPERTS', 'E1', 'E2', 'E3', 'E4', 'E5', 'PANEL'])
    new_entity_values = np.where(is_experts, df_out[model_col], df_out['Architecture'])
    
    if 'Entity' in df_out.columns:
        df_out['Entity'] = new_entity_values
    else:
        df_out.insert(0, 'Entity', new_entity_values)
    
    cols_to_drop = ['Architecture', 'Task', model_col]
    if view_type == 'by_method': 
        cols_to_drop.append('Method')
    
    to_drop = [c for c in cols_to_drop if c in df_out.columns and c != 'Entity']
    df_out = df_out.drop(columns=to_drop, errors='ignore')
    
    cols = ['Entity']
    if 'Method' in df_out.columns: 
        cols.append('Method')
    cols += [c for c in df_out.columns if c not in cols]
    
    df_out = df_out[cols].reset_index(drop=True)
    
    # FIXED: Sort Coverage if it exists
    if 'Cov %' in df_out.columns:
        df_out['cov_num'] = df_out['Cov %'].astype(str).str.replace('%', '').str.strip().astype(float)
        df_out = df_out.sort_values(by=['Entity', 'cov_num'], ascending=[True, False]).drop(columns=['cov_num']).reset_index(drop=True)
        
    return df_out

def process_dataframe_group(df_list, target_files, file_name, mode_output_dir):
    master_df = pd.concat(df_list, ignore_index=True)
    model_col = target_files[file_name]
    
    master_df.loc[master_df['Method'] == 'Baseline', 'Architecture'] = '-' 
    master_df = master_df.drop_duplicates().copy()
    
    full_order = ['Baseline'] + CUSTOM_METHOD_ORDER
    master_df['Method'] = pd.Categorical(master_df['Method'], categories=full_order, ordered=True)
    
    base_name = file_name.replace('.csv', '')
    
    for task_name, task_group in master_df.groupby('Task'):
        task_group = task_group.copy()
        
        # 1. Global Summaries 
        global_refined = apply_refined_structure(task_group.sort_values(by=['Method']), model_col, 'global')
        export_clean_csv(global_refined, mode_output_dir / "Global_Summaries" / f"{task_name}_Global_{base_name}.csv")
        render_table_as_image(global_refined, mode_output_dir / "Global_Summaries" / f"{task_name}_Global_{base_name}.png")

        # 2. By Method Summaries 
        for method_name, method_group in task_group.groupby('Method'):
            if method_name == 'Baseline': 
                continue
            baselines = task_group[task_group['Method'] == 'Baseline']
            final_group = pd.concat([baselines, method_group]).reset_index(drop=True)
            refined = apply_refined_structure(final_group, model_col, 'by_method').sort_values(by='Entity')
            
            export_clean_csv(refined, mode_output_dir / "By_Method" / f"{task_name}_{method_name}_{base_name}.csv")
            render_table_as_image(refined, mode_output_dir / "By_Method" / f"{task_name}_{method_name}_{base_name}.png")
            
        # 3. By Architecture Summaries 
        for arch_name, arch_group in task_group.groupby('Architecture'):
            if arch_name == '-': 
                continue
            baselines = task_group[task_group['Method'] == 'Baseline']
            final_group = pd.concat([baselines, arch_group]).reset_index(drop=True)
            refined = apply_refined_structure(final_group, model_col, 'by_arch')
            
            refined['Method'] = pd.Categorical(refined['Method'], categories=full_order, ordered=True)
            refined = refined.sort_values(by='Method')
            
            export_clean_csv(refined, mode_output_dir / "By_Architecture" / f"{task_name}_{arch_name}_{base_name}.csv")
            render_table_as_image(refined, mode_output_dir / "By_Architecture" / f"{task_name}_{arch_name}_{base_name}.png")

def main(input_dir, output_dir):
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    if not input_path.exists():
        print(f"Error: Input path {input_dir} does not exist.")
        return

    target_files = {
        '1_global_calibration.csv': 'Entity', '2_coverage_risk_summary.csv': 'Model',
        '3_class_performance_table.csv': 'Model', '4_expert_panel_matrix.csv': 'Entity'
    }

    modes = [d.name for d in input_path.iterdir() if d.is_dir() and d.name in ['raw', 'calibrated']]
    if not modes: 
        modes = [None] 

    for mode in modes:
        search_path = input_path / mode if mode else input_path
        mode_label = mode if mode else "results"
        print(f"--- Processing Mode: {mode_label.upper()} ---")
        
        compiled_data = {fn: [] for fn in target_files.keys()}
        for csv_path in search_path.rglob('*.csv'):
            if csv_path.name in target_files:
                task, arch, method = parse_folder_name(csv_path.parent.name)
                df = pd.read_csv(csv_path)
                model_col = target_files[csv_path.name]
                
                df.insert(0, 'Method', method)
                df.insert(0, 'Architecture', arch)
                df.insert(0, 'Task', task)
                
                is_baseline = df[model_col].astype(str).str.upper().isin(['EXPERTS', 'E1', 'E2', 'E3', 'E4', 'E5', 'PANEL'])
                df.loc[is_baseline, 'Method'] = 'Baseline'
                compiled_data[csv_path.name].append(df)

        mode_out = output_path / mode_label
        for sub in ["Global_Summaries", "By_Method", "By_Architecture"]: 
            (mode_out / sub).mkdir(parents=True, exist_ok=True)

        for file_name, df_list in compiled_data.items():
            if df_list: 
                process_dataframe_group(df_list, target_files, file_name, mode_out)

def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--settings", default="configs/default.yaml",
                        help="Used for the default --input/--output folders")
    parser.add_argument("--input", default=None, help="Evaluation folder (default: paths.evaluation_dir)")
    parser.add_argument("--output", default=None, help="Summary folder (default: paths.summary_dir)")
    args = parser.parse_args(argv)
    if args.input is None or args.output is None:
        paths = load_settings(args.settings)["paths"]
        args.input = args.input or paths["evaluation_dir"]
        args.output = args.output or paths["summary_dir"]
    main(args.input, args.output)


if __name__ == "__main__":
    cli()
