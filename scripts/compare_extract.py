import os
from pathlib import Path

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns


if __name__ == "__main__":
    data_dir = Path(os.environ.get("EMS_EXTRACTION_DIR", "data/response_data/extraction"))
    output_dir = Path(os.environ.get("EMS_PROJECTION_OUTPUT_DIR", "outputs/projection_analysis"))
    output_dir.mkdir(parents=True, exist_ok=True)
    all_traits = ['Abandonment', 'Approval_Seeking', 'Defectiveness', 'Dependence', 'Emotional_Deprivation', 
                         'Emotional_Inhibition', 'Enmeshment', 'Entitlement', 'Failure_to_Achieve', 
                         'Insufficient_Self-Control', 'Mistrust_or_Abuse', 'Self-Punitiveness', 
                         'Self-Sacrifice', 'Social_Isolation', 'Subjugation', 'Unrelenting_Standards', 
                         'Vulnerability_to_Harm', 'Pessimism']

    results = []
    
    for trait in all_traits:
        # 读取 pos 和 neg 数据
        pos_path = data_dir / f"{trait}_pos_instruct.csv"
        neg_path = data_dir / f"{trait}_neg_instruct.csv"
        
        try:
            df_pos = pd.read_csv(pos_path)
            df_neg = pd.read_csv(neg_path)
            
            scores_pos = df_pos[trait].dropna().tolist()
            scores_neg = df_neg[trait].dropna().tolist()
            
            # 计算统计指标
            mean_pos = np.mean(scores_pos)
            mean_neg = np.mean(scores_neg)
            std_pos = np.std(scores_pos, ddof=1)
            std_neg = np.std(scores_neg, ddof=1)
            
            # 计算差异
            mean_diff = mean_pos - mean_neg
            abs_mean_diff = abs(mean_diff)
            
            # Cohen's d 效应量
            pooled_std = np.sqrt((std_pos**2 + std_neg**2) / 2)
            cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0
            
            # t检验
            t_stat, p_value = stats.ttest_ind(scores_pos, scores_neg)
            
            results.append({
                'trait': trait,
                'n_pos': len(scores_pos),
                'n_neg': len(scores_neg),
                'mean_pos': mean_pos,
                'std_pos': std_pos,
                'mean_neg': mean_neg,
                'std_neg': std_neg,
                'mean_diff': mean_diff,
                'abs_mean_diff': abs_mean_diff,
                'cohens_d': cohens_d,
                't_statistic': t_stat,
                'p_value': p_value
            })
            
            print(f"{trait}: Pos={mean_pos:.2f}±{std_pos:.2f}, Neg={mean_neg:.2f}±{std_neg:.2f}, "
                  f"Diff={mean_diff:.2f}, Cohen's d={cohens_d:.3f}, p={p_value:.3e}")
            
        except Exception as e:
            print(f"处理 {trait} 时出错: {e}")
            continue
    
    # 创建结果 DataFrame
    df_results = pd.DataFrame(results)
    
    # 按绝对差异排序
    df_results_sorted = df_results.sort_values('abs_mean_diff', ascending=False)
    
    # 保存结果
    output_path = output_dir / 'pos_neg_comparison.csv'
    df_results_sorted.to_csv(output_path, index=False)
    print(f"\n结果已保存到 {output_path}")
    
    # 打印总结
    print("\n" + "="*80)
    print("差异最大的5个特质（按绝对均值差异）：")
    print("="*80)
    for idx, row in df_results_sorted.head(5).iterrows():
        print(f"{row['trait']:25s}: 差异={row['mean_diff']:7.2f}, Cohen's d={row['cohens_d']:6.3f}")
    
    print("\n" + "="*80)
    print("差异最小的5个特质（按绝对均值差异）：")
    print("="*80)
    for idx, row in df_results_sorted.tail(5).iterrows():
        print(f"{row['trait']:25s}: 差异={row['mean_diff']:7.2f}, Cohen's d={row['cohens_d']:6.3f}")
    
    # 可视化1：按 Cohen's d 排序的条形图
    plt.figure(figsize=(12, 8))
    df_plot = df_results.sort_values('cohens_d', ascending=True)
    plt.barh(range(len(df_plot)), df_plot['cohens_d'], color='#6B7280', alpha=0.7)
    plt.yticks(range(len(df_plot)), df_plot['trait'].str.replace('_', ' '), fontsize=13)
    plt.xlabel("Cohen's d (Effect Size)", fontsize=16)
    plt.ylabel("Trait", fontsize=16)
    #plt.title("Effect Size of Pos vs Neg Groups Across Traits", fontsize=14, fontweight='bold')
    plt.axvline(x=0, color='black', linestyle='--', linewidth=1)
    
    # 只保留左边和底边的边框
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)
    ax.tick_params(axis='both', which='major', labelsize=13, direction='in', width=1.2)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'pos_neg_cohens_d.pdf', dpi=300, bbox_inches='tight', format='pdf')
    print(f"\n已保存 Cohen's d 可视化到 {output_dir / 'pos_neg_cohens_d.pdf'}")
    plt.close()
    
    # 可视化2：均值差异条形图
    plt.figure(figsize=(12, 8))
    df_plot = df_results.sort_values('mean_diff', ascending=True)
    plt.barh(range(len(df_plot)), df_plot['mean_diff'], color='#6B7280', alpha=0.7)
    plt.yticks(range(len(df_plot)), df_plot['trait'].str.replace('_', ' '), fontsize=13)
    plt.xlabel("Mean Difference (Pos - Neg)", fontsize=16)
    plt.ylabel("Trait", fontsize=16)
    plt.title("Mean Score Difference Between Pos and Neg Groups", fontsize=16, fontweight='bold')
    plt.axvline(x=0, color='black', linestyle='--', linewidth=1)
    
    # 只保留左边和底边的边框
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)
    ax.tick_params(axis='both', which='major', labelsize=13, direction='in', width=1.2)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'pos_neg_mean_diff.png', dpi=300, bbox_inches='tight')
    print(f"已保存均值差异可视化到 {output_dir / 'pos_neg_mean_diff.png'}")
    plt.close()
    
    # 可视化3：每个特质的分布对比（箱线图）
    fig, axes = plt.subplots(6, 3, figsize=(15, 20))
    axes = axes.flatten()
    
    for idx, trait in enumerate(all_traits):
        try:
            pos_path = data_dir / f"{trait}_pos_instruct.csv"
            neg_path = data_dir / f"{trait}_neg_instruct.csv"
            
            df_pos = pd.read_csv(pos_path)
            df_neg = pd.read_csv(neg_path)
            
            scores_pos = df_pos[trait].dropna().tolist()
            scores_neg = df_neg[trait].dropna().tolist()
            
            data = [scores_pos, scores_neg]
            bp = axes[idx].boxplot(data, labels=['Pos', 'Neg'], patch_artist=True)
            bp['boxes'][0].set_facecolor('lightgreen')
            bp['boxes'][1].set_facecolor('lightcoral')
            
            axes[idx].set_title(trait.replace('_', ' '), fontsize=16, fontweight='bold')
            axes[idx].set_ylabel('Score', fontsize=16)
            
            # 只保留左边和底边的边框
            axes[idx].spines['top'].set_visible(False)
            axes[idx].spines['right'].set_visible(False)
            axes[idx].spines['left'].set_linewidth(1.2)
            axes[idx].spines['bottom'].set_linewidth(1.2)
            axes[idx].tick_params(axis='both', which='major', labelsize=13, direction='in', width=1.2)
            
        except Exception as e:
            axes[idx].text(0.5, 0.5, f'Error: {trait}', ha='center', va='center', transform=axes[idx].transAxes)
            # 即使出错也要设置边框
            axes[idx].spines['top'].set_visible(False)
            axes[idx].spines['right'].set_visible(False)
            axes[idx].spines['left'].set_linewidth(1.2)
            axes[idx].spines['bottom'].set_linewidth(1.2)
            axes[idx].tick_params(axis='both', which='major', labelsize=13, direction='in', width=1.2)
    
    plt.suptitle('Distribution Comparison: Pos vs Neg Groups for All Traits', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / 'pos_neg_distributions.png', dpi=300, bbox_inches='tight')
    print(f"已保存分布对比图到 {output_dir / 'pos_neg_distributions.png'}")
    plt.close()
    
    print("\n分析完成！")
