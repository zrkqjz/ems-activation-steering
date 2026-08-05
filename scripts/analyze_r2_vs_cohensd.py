"""
分析每种 trait 的整体回归 R^2 与 Cohen's d 的相关性。
- 读取 `outputs/projection_analysis/overall_regression_layer20.csv` 获取各 trait 的 `r_squared`
- 读取 `outputs/projection_analysis/pos_neg_comparison.csv` 获取各 trait 的 `cohens_d`
- 按 trait 合并，绘制散点图（x=Cohen's d, y=R^2），并进行相关性分析（Pearson, Spearman, 线性回归与 R^2）
- 保存图与报告到 `outputs/projection_analysis/`
"""

import os
import sys
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

OUTPUT_DIR = os.path.join('outputs', 'projection_analysis')
R2_CSV = os.path.join(OUTPUT_DIR, 'overall_regression_layer20.csv')
COHEN_CSV = os.path.join(OUTPUT_DIR, 'pos_neg_comparison.csv')


def load_data(r2_csv=R2_CSV, d_csv=COHEN_CSV):
    if not os.path.exists(r2_csv):
        raise FileNotFoundError(f"R^2 CSV not found: {r2_csv}")
    if not os.path.exists(d_csv):
        raise FileNotFoundError(f"Cohen's d CSV not found: {d_csv}")
    
    df_r2 = pd.read_csv(r2_csv)
    df_d = pd.read_csv(d_csv)
    
    # 过滤掉 Overall 行
    df_r2 = df_r2[df_r2['trait'] != 'Overall']
    
    # 选择必要列
    df_r2_sel = df_r2[['trait', 'r_squared']].copy()
    df_d_sel = df_d[['trait', 'cohens_d']].copy()
    
    # 合并
    df = pd.merge(df_r2_sel, df_d_sel, on='trait', how='inner')
    
    # 删除 NaN
    df = df.dropna()
    
    return df


def analyze_and_plot(df, output_dir=OUTPUT_DIR):
    os.makedirs(output_dir, exist_ok=True)
    
    x = df['cohens_d'].values
    y = df['r_squared'].values
    traits = df['trait'].values
    
    # 相关性分析
    pearson_r, pearson_p = stats.pearsonr(x, y)
    spearman_r, spearman_p = stats.spearmanr(x, y)
    
    # 线性回归
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    r_squared_fit = r_value ** 2
    
    # 绘图
    fig, ax = plt.subplots(figsize=(14, 8))  # 稍微加宽以容纳图例
    
    # 定义18种颜色
    colors_18 = [
"#1f77b4", "#aec7e8",  # Blue (深蓝, 浅蓝)
    "#ff7f0e", "#ffbb78",  # Orange (深橙, 浅橙)
    "#2ca02c", "#98df8a",  # Green (深绿, 浅绿)
    "#d62728", "#ff9896",  # Red (深红, 浅红)
    "#9467bd", "#c5b0d5",  # Purple (深紫, 浅紫)
    "#8c564b", "#c49c94",  # Brown (深棕, 浅褐)
    "#e377c2", "#f7b6d2",  # Pink (深粉, 浅粉)
    "#7f7f7f", "#c7c7c7",  # Gray (深灰, 浅灰)
    "#bcbd22", "#dbdb8d",  # Olive (深橄榄, 浅橄榄)
    "#17becf", "#9edae5"   # Cyan (深青, 浅青)
]
    
    # 按Cohen's d从大到小排序traits
    sorted_indices = np.argsort(x)[::-1]  # 从大到小排序
    sorted_traits = traits[sorted_indices]
    sorted_x = x[sorted_indices]
    sorted_y = y[sorted_indices]
    
    # 绘制每个trait的散点，按排序后的顺序分配颜色
    for i, (xi, yi, trait_name) in enumerate(zip(sorted_x, sorted_y, sorted_traits)):
        ax.scatter(xi, yi, s=120, c=colors_18[i], edgecolors='white', linewidths=0.9, alpha=0.9, label=trait_name)
    
    # 回归线
    x_line = np.array([float(np.min(x)), float(np.max(x))])
    y_line = slope * x_line + intercept
    ax.plot(x_line, y_line, color='#1F2937', linestyle='-', linewidth=1.2, alpha=0.9)
    
    # 回归线
    x_line = np.array([float(np.min(x)), float(np.max(x))])
    y_line = slope * x_line + intercept
    ax.plot(x_line, y_line, color='#1F2937', linestyle='-', linewidth=1.2, alpha=0.9)
    
    # 只保留左边和底边的边框
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)
    ax.tick_params(axis='both', which='major', labelsize=13, direction='in', width=1.2)
    
    # 轴与标题
    ax.set_xlabel("Cohen's d", fontsize=16)
    ax.set_ylabel("R²", fontsize=16)
    #ax.set_title("Trait-level Relationship: R^2 vs Cohen's d", fontsize=16, fontweight='bold')
    
    # 在右下角添加统计信息（无边框，黑体字）
    stats_text = f'Pearson r = {pearson_r:.3f} (p = {pearson_p:.4f})\nSpearman ρ = {spearman_r:.3f} (p = {spearman_p:.4f})'
    ax.text(0.75, 0.02, stats_text, transform=ax.transAxes, fontsize=20, 
            fontweight='bold', ha='left', va='bottom')
    
    # 添加图例
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=14, 
              frameon=True, framealpha=0.9, edgecolor='black')
    
    plt.tight_layout(rect=[0, 0, 0.85, 1])  # 留出右侧空间给图例
    
    out_svg = os.path.join(output_dir, 'r2_vs_cohensd_layer20.pdf')
    out_png = os.path.join(output_dir, 'r2_vs_cohensd_layer20.png')
    fig.savefig(out_svg, format='pdf', dpi=300)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    
    # 报告
    report = {
        'n_traits': int(len(df)),
        'pearson_r': float(pearson_r),
        'pearson_p': float(pearson_p),
        'spearman_r': float(spearman_r),
        'spearman_p': float(spearman_p),
        'slope': float(slope),
        'intercept': float(intercept),
        'r_squared_fit': float(r_squared_fit)
    }
    
    # 保存报告
    with open(os.path.join(output_dir, 'r2_vs_cohensd_layer20.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    
    # 文本报告
    lines = []
    lines.append("="*80)
    lines.append("R^2 vs Cohen's d (Layer 20) Analysis")
    lines.append("="*80)
    lines.append("")
    lines.append(f"Number of traits: {report['n_traits']}")
    lines.append(f"Pearson r = {report['pearson_r']:.4f} (p = {report['pearson_p']:.3e})")
    lines.append(f"Spearman rho = {report['spearman_r']:.4f} (p = {report['spearman_p']:.3e})")
    lines.append(f"Linear fit: y = {report['slope']:.4f} x + {report['intercept']:.4f}")
    lines.append(f"R^2 of fit = {report['r_squared_fit']:.4f}")
    lines.append("")
    lines.append("Interpretation: If correlations are positive and significant, they tend to co-increase.")
    
    with open(os.path.join(output_dir, 'r2_vs_cohensd_layer20.txt'), 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))
    
    print("Analysis complete.")
    print("Results:")
    print("\n".join(lines))
    print(f"Saved plot to: {out_svg} and {out_png}")


def main(r2_csv=R2_CSV, d_csv=COHEN_CSV, output_dir=OUTPUT_DIR):
    df = load_data(r2_csv=r2_csv, d_csv=d_csv)
    analyze_and_plot(df, output_dir=output_dir)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="Analyze R-squared versus Cohen's d across EMS.")
    parser.add_argument("--r2-csv", default=R2_CSV)
    parser.add_argument("--d-csv", default=COHEN_CSV)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    args = parser.parse_args()
    main(r2_csv=args.r2_csv, d_csv=args.d_csv, output_dir=args.output_dir)
