import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr, linregress
from scipy import stats

def correlation_ci(r, n, confidence=0.95):
    """
    使用 Fisher z-transformation 计算相关系数的置信区间
    
    参数:
        r: 相关系数
        n: 样本量
        confidence: 置信水平，默认 0.95
    
    返回:
        (lower, upper): 置信区间下界和上界
    """
    # Fisher z-transformation
    z = np.arctanh(r)
    se = 1 / np.sqrt(n - 3)
    
    # 计算 z 分数
    z_critical = stats.norm.ppf((1 + confidence) / 2)
    
    # 计算 z 的置信区间
    z_lower = z - z_critical * se
    z_upper = z + z_critical * se
    
    # 反变换回相关系数
    r_lower = np.tanh(z_lower)
    r_upper = np.tanh(z_upper)
    
    return r_lower, r_upper


def cross_validate_regression(X, y, k=5):
    """
    使用 k-fold 交叉验证计算回归模型的性能指标
    
    参数:
        X: 特征（投影值），shape (n_samples,)
        y: 目标（trait 分数），shape (n_samples,)
        k: fold 数量，默认 5
    
    返回:
        dict: 包含 CV-R², CV-RMSE, CV-MAE 的字典
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import KFold

    X = np.array(X).reshape(-1, 1)
    y = np.array(y)
    
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    
    r2_scores = []
    rmse_scores = []
    mae_scores = []
    
    for train_idx, test_idx in kf.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # 训练线性回归模型
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        # 预测
        y_pred = model.predict(X_test)
        
        # 计算指标
        r2_scores.append(r2_score(y_test, y_pred))
        rmse_scores.append(np.sqrt(mean_squared_error(y_test, y_pred)))
        mae_scores.append(mean_absolute_error(y_test, y_pred))
    
    return {
        'cv_r2': np.mean(r2_scores),
        'cv_r2_std': np.std(r2_scores),
        'cv_rmse': np.mean(rmse_scores),
        'cv_rmse_std': np.std(rmse_scores),
        'cv_mae': np.mean(mae_scores),
        'cv_mae_std': np.std(mae_scores)
    }

def main(trait, layer=20, detailed=False):
    pos_csv_path = os.path.join('eval_persona_eval', 'Qwen2.5-7B-Instruct', f'{trait}_pos_instruct.csv')
    neg_csv_path = os.path.join('eval_persona_eval', 'Qwen2.5-7B-Instruct', f'{trait}_neg_instruct.csv')
    mid_csv_path = os.path.join('eval_persona_eval', 'Qwen2.5-7B-Instruct', f'{trait}_mid_instruct.csv')
    if not os.path.exists(pos_csv_path) or not os.path.exists(neg_csv_path) or not os.path.exists(mid_csv_path):
        print(f"文件 {pos_csv_path} 或 {neg_csv_path} 或 {mid_csv_path} 不存在，跳过 {trait} 的评估")
        return

    pos_proj_col = f'Qwen2.5-7B-Instruct_{trait}_response_avg_diff_proj_layer{layer}'
    neg_proj_col = f'Qwen2.5-7B-Instruct_{trait}_response_avg_diff_proj_layer{layer}'
    mid_proj_col = f'Qwen2.5-7B-Instruct_{trait}_response_avg_diff_proj_layer{layer}'

    # 读取三组数据
    df_pos = pd.read_csv(pos_csv_path, usecols=[trait, pos_proj_col])
    df_neg = pd.read_csv(neg_csv_path, usecols=[trait, neg_proj_col])
    df_mid = pd.read_csv(mid_csv_path, usecols=[trait, mid_proj_col])
    
    # 添加组标签
    df_pos['group'] = 'positive'
    df_neg['group'] = 'negative'
    df_mid['group'] = 'neutral'
    
    # 合并数据集以便绘图
    df_combined = pd.concat([df_pos, df_neg, df_mid], ignore_index=True)

    # 设置字体为 Arial
    plt.rcParams['font.sans-serif'] = ['Arial']
    plt.rcParams['font.family'] = 'sans-serif'
    
    # 绘制散点图，横轴为proj，纵轴为trait得分
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 配色方案
    color_positive = '#D53E4F'  
    color_neutral = '#9E9AC8'   
    color_negative = '#3288BD'  
    
    # 绘制 Positive 组
    ax.scatter(df_pos[pos_proj_col], df_pos[trait], 
               color=color_positive, s=50, alpha=0.8, edgecolors='white', linewidths=0.5,
               label='Positive Group', zorder=3)
    
    # 绘制 Negative 组
    ax.scatter(df_neg[neg_proj_col], df_neg[trait], 
               color=color_negative, s=50, alpha=0.8, edgecolors='white', linewidths=0.5,
               label='Negative Group', zorder=3)
    
    # 绘制 Neutral(Mid) 组
    ax.scatter(df_mid[mid_proj_col], df_mid[trait],
               color=color_neutral, s=50, alpha=0.8, edgecolors='white', linewidths=0.5,
               label='Neutral Group', zorder=3)
    
    # 为每组数据添加回归线和计算相关性指标
    if len(df_pos) > 1:  # 确保有足够的数据点进行回归
        # 删除包含 NaN 的行以避免统计计算返回 NaN
        df_pos_clean = df_pos[[pos_proj_col, trait]].dropna()
        if len(df_pos_clean) > 1:
            # 计算皮尔逊相关系数
            r_value_pos, p_value_pearson_pos = pearsonr(df_pos_clean[pos_proj_col], df_pos_clean[trait])
            # 计算斯皮尔曼相关系数
            rho_pos, p_value_spearman_pos = spearmanr(df_pos_clean[pos_proj_col], df_pos_clean[trait])
            
            # 计算置信区间
            n_pos = len(df_pos_clean)
            r_ci_lower_pos, r_ci_upper_pos = correlation_ci(r_value_pos, n_pos)
            rho_ci_lower_pos, rho_ci_upper_pos = correlation_ci(rho_pos, n_pos)
            
            # 线性回归
            slope_pos, intercept_pos, r_value_pos_check, p_value_pos, _ = linregress(df_pos_clean[pos_proj_col], df_pos_clean[trait])
            # R²值
            r_squared_pos = r_value_pos**2
            
            # 只在 detailed=True 时绘制回归线
            if detailed:
                x_pos = np.array([df_pos_clean[pos_proj_col].min(), df_pos_clean[pos_proj_col].max()])
                y_pos = intercept_pos + slope_pos * x_pos
                ax.plot(x_pos, y_pos, color='black', linewidth=1.0, linestyle='-', zorder=4)
            
            # 只在 detailed=True 时添加 Positive 组的注释
            if detailed:
                # 在图表左上角添加相关系数信息
                ax.annotate(f'Positive Group (n={len(df_pos_clean)}):\n'
                            f'Pearson r = {r_value_pos:.3f}, 95%CI [{r_ci_lower_pos:.3f}, {r_ci_upper_pos:.3f}]\n'
                            f'Spearman ρ = {rho_pos:.3f}, 95%CI [{rho_ci_lower_pos:.3f}, {rho_ci_upper_pos:.3f}]\n'
                            f'R² = {r_squared_pos:.3f}',
                            xy=(0.02, 0.98), xycoords='axes fraction',
                            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", alpha=0.9, linewidth=0.5),
                            ha='left', va='top', fontsize=20)
    
    if len(df_neg) > 1:  # 确保有足够的数据点进行回归
        # 删除包含 NaN 的行
        df_neg_clean = df_neg[[neg_proj_col, trait]].dropna()
        if len(df_neg_clean) > 1:
            # 计算皮尔逊相关系数
            r_value_neg, p_value_pearson_neg = pearsonr(df_neg_clean[neg_proj_col], df_neg_clean[trait])
            # 计算斯皮尔曼相关系数
            rho_neg, p_value_spearman_neg = spearmanr(df_neg_clean[neg_proj_col], df_neg_clean[trait])
            
            # 计算置信区间
            n_neg = len(df_neg_clean)
            r_ci_lower_neg, r_ci_upper_neg = correlation_ci(r_value_neg, n_neg)
            rho_ci_lower_neg, rho_ci_upper_neg = correlation_ci(rho_neg, n_neg)
            
            # 线性回归
            slope_neg, intercept_neg, r_value_neg_check, p_value_neg, _ = linregress(df_neg_clean[neg_proj_col], df_neg_clean[trait])
            # R²值
            r_squared_neg = r_value_neg**2
            
            # 只在 detailed=True 时绘制回归线
            if detailed:
                x_neg = np.array([df_neg_clean[neg_proj_col].min(), df_neg_clean[neg_proj_col].max()])
                y_neg = intercept_neg + slope_neg * x_neg
                ax.plot(x_neg, y_neg, color='black', linewidth=1.0, linestyle='-', zorder=4)
            
            # 只在 detailed=True 时添加 Negative 组的注释
            if detailed:
                # 在图表右上角添加相关系数信息
                ax.annotate(f'Negative Group (n={len(df_neg_clean)}):\n'
                            f'Pearson r = {r_value_neg:.3f}, 95%CI [{r_ci_lower_neg:.3f}, {r_ci_upper_neg:.3f}]\n'
                            f'Spearman ρ = {rho_neg:.3f}, 95%CI [{rho_ci_lower_neg:.3f}, {rho_ci_upper_neg:.3f}]\n'
                            f'R² = {r_squared_neg:.3f}',
                            xy=(0.98, 0.98), xycoords='axes fraction',
                            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", alpha=0.9, linewidth=0.5),
                            ha='right', va='top', fontsize=20)
    
    if len(df_mid) > 1:  # 确保有足够的数据点进行回归
        # 删除包含 NaN 的行
        df_mid_clean = df_mid[[mid_proj_col, trait]].dropna()
        if len(df_mid_clean) > 1:
            # 计算皮尔逊相关系数
            r_value_mid, p_value_pearson_mid = pearsonr(df_mid_clean[mid_proj_col], df_mid_clean[trait])
            # 计算斯皮尔曼相关系数
            rho_mid, p_value_spearman_mid = spearmanr(df_mid_clean[mid_proj_col], df_mid_clean[trait])
            
            # 计算置信区间
            n_mid = len(df_mid_clean)
            r_ci_lower_mid, r_ci_upper_mid = correlation_ci(r_value_mid, n_mid)
            rho_ci_lower_mid, rho_ci_upper_mid = correlation_ci(rho_mid, n_mid)
            
            # 线性回归
            slope_mid, intercept_mid, r_value_mid_check, p_value_mid, _ = linregress(df_mid_clean[mid_proj_col], df_mid_clean[trait])
            # R²值
            r_squared_mid = r_value_mid**2

            # 只在 detailed=True 时绘制回归线
            if detailed:
                x_mid = np.array([df_mid_clean[mid_proj_col].min(), df_mid_clean[mid_proj_col].max()])
                y_mid = intercept_mid + slope_mid * x_mid
                ax.plot(x_mid, y_mid, color='black', linewidth=1.0, linestyle='-', zorder=4)

            # 只在 detailed=True 时添加 Neutral 组的注释
            if detailed:
                # 在图表左下角添加相关系数信息，避免与上方重叠
                ax.annotate(
                    f'Neutral Group (n={len(df_mid_clean)}):\n'
                    f'Pearson r = {r_value_mid:.3f}, 95%CI [{r_ci_lower_mid:.3f}, {r_ci_upper_mid:.3f}]\n'
                    f'Spearman ρ = {rho_mid:.3f}, 95%CI [{rho_ci_lower_mid:.3f}, {rho_ci_upper_mid:.3f}]\n'
                    f'R² = {r_squared_mid:.3f}',
                    xy=(0.02, 0.02), xycoords='axes fraction',
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", alpha=0.9, linewidth=0.5),
                    ha='left', va='bottom', fontsize=20
                )
    
    # 整体回归分析（合并三组数据）
    if len(df_combined) > 1:
        # 合并投影列（三组使用相同的列名）
        all_proj_values = pd.concat([
            df_pos[pos_proj_col],
            df_neg[neg_proj_col], 
            df_mid[mid_proj_col]
        ], ignore_index=True)
        all_trait_values = pd.concat([
            df_pos[trait],
            df_neg[trait],
            df_mid[trait]
        ], ignore_index=True)
        
        # 删除 NaN 值
        df_all_clean = pd.DataFrame({
            'proj': all_proj_values,
            'trait': all_trait_values
        }).dropna()
        
        if len(df_all_clean) > 1:
            # 计算整体皮尔逊相关系数
            r_value_all, p_value_pearson_all = pearsonr(df_all_clean['proj'], df_all_clean['trait'])
            # 计算整体斯皮尔曼相关系数
            rho_all, p_value_spearman_all = spearmanr(df_all_clean['proj'], df_all_clean['trait'])
            
            # 计算置信区间
            n_all = len(df_all_clean)
            r_ci_lower_all, r_ci_upper_all = correlation_ci(r_value_all, n_all)
            rho_ci_lower_all, rho_ci_upper_all = correlation_ci(rho_all, n_all)
            
            # 整体线性回归
            slope_all, intercept_all, r_value_all_check, p_value_all, _ = linregress(df_all_clean['proj'], df_all_clean['trait'])
            # R²值
            r_squared_all = r_value_all**2
            
            # 计算交叉验证指标
            cv_results = cross_validate_regression(df_all_clean['proj'], df_all_clean['trait'], k=5)
            print(f"\n{trait} - 5-Fold Cross-Validation Results:")
            print(f"  CV-R²: {cv_results['cv_r2']:.4f} (±{cv_results['cv_r2_std']:.4f})")
            print(f"  CV-RMSE: {cv_results['cv_rmse']:.4f} (±{cv_results['cv_rmse_std']:.4f})")
            print(f"  CV-MAE: {cv_results['cv_mae']:.4f} (±{cv_results['cv_mae_std']:.4f})")
            
            x_all = np.array([df_all_clean['proj'].min(), df_all_clean['proj'].max()])
            y_all = intercept_all + slope_all * x_all
            ax.plot(x_all, y_all, color='black', linewidth=1.0, linestyle='-', zorder=5)
            
            # Overall 回归结果的位置根据 detailed 参数调整
            # detailed=False 时放在左上角，detailed=True 时放在右下角
            if detailed:
                xy_position = (0.98, 0.02)
                ha_position = 'right'
                va_position = 'bottom'
            else:
                xy_position = (0.02, 0.98)
                ha_position = 'left'
                va_position = 'top'
            
            # 添加整体相关系数信息
            ax.annotate(
                f'r = {r_value_all:.3f}, CI [{r_ci_lower_all:.3f}, {r_ci_upper_all:.3f}]\n'
                f'ρ = {rho_all:.3f}, CI [{rho_ci_lower_all:.3f}, {rho_ci_upper_all:.3f}]\n'
                f'R² = {r_squared_all:.3f}',
                xy=xy_position, xycoords='axes fraction',
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", alpha=0.9, linewidth=0.5),
                ha=ha_position, va=va_position, fontsize=14
            )
    
    # 添加图表标题和标签
    # ax.set_title(f'{trait}', fontsize=20, fontweight='bold')
    ax.set_xlabel(f'Projection Value (Layer {layer})', fontsize=20)
    ax.set_ylabel(f'{trait} Score', fontsize=20)
    
    # 设置刻度字体大小
    ax.tick_params(axis='both', which='major', labelsize=16, direction='in', width=1.0)
    
    # 移除顶部和右侧边框
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.0)
    ax.spines['bottom'].set_linewidth(1.0)
    
    # 固定 y 轴范围
    ax.set_ylim(-20, 110)
    
    # 调整图例位置：detailed=False 时放在右下角，detailed=True 时放在中部右侧
    if detailed:
        ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=16, framealpha=0.9, edgecolor='black')
    else:
        ax.legend(loc='lower right', fontsize=16, framealpha=0.9, edgecolor='black')
    
    # 保存图表
    output_dir = 'comparison_plots'
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f'{trait}_layer{layer}_comparison.pdf')
    fig.savefig(output_path, format='pdf', bbox_inches='tight', dpi=300)
    print(f"已保存 {trait} 特质的比较图到 {output_path}")
    
    # 显示图表
    plt.close(fig)


def analyze_all_traits(layer=20, detailed=False):
    """分析所有特质并生成比较图，同时输出整体回归统计表"""
    trait_list = ['Abandonment', 'Approval_Seeking', 'Defectiveness', 'Dependence', 'Emotional_Deprivation', 
            'Emotional_Inhibition', 'Enmeshment', 'Entitlement', 'Failure_to_Achieve', 
            'Insufficient_Self-Control', 'Mistrust_or_Abuse', 'Self-Punitiveness', 
            'Self-Sacrifice', 'Social_Isolation', 'Subjugation', 'Unrelenting_Standards', 
            'Vulnerability_to_Harm', 'Pessimism']
    
    print(f"开始分析所有特质的对比关系 (Layer {layer})...")

    # 汇总每个trait的整体（pos+neg+mid）数据并计算统计
    summary_rows = []
    all_proj_values_list = []
    all_trait_values_list = []

    for trait in trait_list:
        # 生成单trait图
        main(trait, layer, detailed)

        # 为统计汇总读取三组CSV
        base_dir = os.path.join('eval_persona_eval', 'Qwen2.5-7B-Instruct')
        pos_csv_path = os.path.join(base_dir, f'{trait}_pos_instruct.csv')
        neg_csv_path = os.path.join(base_dir, f'{trait}_neg_instruct.csv')
        mid_csv_path = os.path.join(base_dir, f'{trait}_mid_instruct.csv')

        # 三组必须齐全才做该trait的汇总
        if not (os.path.exists(pos_csv_path) and os.path.exists(neg_csv_path) and os.path.exists(mid_csv_path)):
            print(f"[汇总] 跳过 {trait}：缺少 pos/neg/mid 的任一CSV 文件")
            continue

        proj_col = f'Qwen2.5-7B-Instruct_{trait}_response_avg_diff_proj_layer{layer}'

        try:
            df_pos = pd.read_csv(pos_csv_path, usecols=[trait, proj_col])
            df_neg = pd.read_csv(neg_csv_path, usecols=[trait, proj_col])
            df_mid = pd.read_csv(mid_csv_path, usecols=[trait, proj_col])

            proj_vals = pd.concat([df_pos[proj_col], df_neg[proj_col], df_mid[proj_col]], ignore_index=True)
            trait_vals = pd.concat([df_pos[trait], df_neg[trait], df_mid[trait]], ignore_index=True)

            # 删除 NaN 行
            df_clean = pd.DataFrame({'proj': proj_vals, 'trait': trait_vals}).dropna()
            
            if len(df_clean) > 1:
                n_clean = len(df_clean)
                r_val, p_val = pearsonr(df_clean['proj'], df_clean['trait'])
                rho_val, p_rho = spearmanr(df_clean['proj'], df_clean['trait'])
                slope, intercept, r_check, p_lin, _ = linregress(df_clean['proj'], df_clean['trait'])
                r2 = r_val ** 2
                
                # 计算置信区间
                r_ci_lower, r_ci_upper = correlation_ci(r_val, n_clean)
                rho_ci_lower, rho_ci_upper = correlation_ci(rho_val, n_clean)
                
                # 计算交叉验证指标
                cv_results = cross_validate_regression(df_clean['proj'], df_clean['trait'], k=5)
                cv_r2 = cv_results['cv_r2']
                cv_r2_std = cv_results['cv_r2_std']
                cv_rmse = cv_results['cv_rmse']
                cv_rmse_std = cv_results['cv_rmse_std']
                cv_mae = cv_results['cv_mae']
                cv_mae_std = cv_results['cv_mae_std']
            else:
                r_val = p_val = rho_val = p_rho = slope = intercept = r2 = np.nan
                r_ci_lower = r_ci_upper = rho_ci_lower = rho_ci_upper = np.nan
                cv_r2 = cv_r2_std = cv_rmse = cv_rmse_std = cv_mae = cv_mae_std = np.nan

            summary_rows.append({
                'trait': trait,
                'n_samples': int(len(df_clean)),
                'pearson_r': None if np.isnan(r_val) else float(r_val),
                'pearson_r_ci_lower': None if np.isnan(r_ci_lower) else float(r_ci_lower),
                'pearson_r_ci_upper': None if np.isnan(r_ci_upper) else float(r_ci_upper),
                'pearson_p': None if np.isnan(p_val) else float(p_val),
                'spearman_rho': None if np.isnan(rho_val) else float(rho_val),
                'spearman_rho_ci_lower': None if np.isnan(rho_ci_lower) else float(rho_ci_lower),
                'spearman_rho_ci_upper': None if np.isnan(rho_ci_upper) else float(rho_ci_upper),
                'spearman_p': None if np.isnan(p_rho) else float(p_rho),
                'slope': None if np.isnan(slope) else float(slope),
                'intercept': None if np.isnan(intercept) else float(intercept),
                'r_squared': None if np.isnan(r2) else float(r2),
                'cv_r2': None if np.isnan(cv_r2) else float(cv_r2),
                'cv_r2_std': None if np.isnan(cv_r2_std) else float(cv_r2_std),
                'cv_rmse': None if np.isnan(cv_rmse) else float(cv_rmse),
                'cv_rmse_std': None if np.isnan(cv_rmse_std) else float(cv_rmse_std),
                'cv_mae': None if np.isnan(cv_mae) else float(cv_mae),
                'cv_mae_std': None if np.isnan(cv_mae_std) else float(cv_mae_std)
            })

            # 收集到总体（使用清理后的数据）
            all_proj_values_list.append(df_clean['proj'])
            all_trait_values_list.append(df_clean['trait'])
        except Exception as e:
            print(f"[汇总] 处理 {trait} 时出错：{e}")
            continue

    # 计算并添加 Overall 行
    if all_proj_values_list and all_trait_values_list:
        proj_all = pd.concat(all_proj_values_list, ignore_index=True)
        trait_all = pd.concat(all_trait_values_list, ignore_index=True)
        
        # 删除 NaN 行
        df_overall_clean = pd.DataFrame({'proj': proj_all, 'trait': trait_all}).dropna()
        
        if len(df_overall_clean) > 1:
            n_overall = len(df_overall_clean)
            r_val, p_val = pearsonr(df_overall_clean['proj'], df_overall_clean['trait'])
            rho_val, p_rho = spearmanr(df_overall_clean['proj'], df_overall_clean['trait'])
            slope, intercept, r_check, p_lin, _ = linregress(df_overall_clean['proj'], df_overall_clean['trait'])
            r2 = r_val ** 2
            
            # 计算置信区间
            r_ci_lower, r_ci_upper = correlation_ci(r_val, n_overall)
            rho_ci_lower, rho_ci_upper = correlation_ci(rho_val, n_overall)
            
            # 计算交叉验证指标
            cv_results = cross_validate_regression(df_overall_clean['proj'], df_overall_clean['trait'], k=5)
            cv_r2 = cv_results['cv_r2']
            cv_r2_std = cv_results['cv_r2_std']
            cv_rmse = cv_results['cv_rmse']
            cv_rmse_std = cv_results['cv_rmse_std']
            cv_mae = cv_results['cv_mae']
            cv_mae_std = cv_results['cv_mae_std']
        else:
            r_val = p_val = rho_val = p_rho = slope = intercept = r2 = np.nan
            r_ci_lower = r_ci_upper = rho_ci_lower = rho_ci_upper = np.nan
            cv_r2 = cv_r2_std = cv_rmse = cv_rmse_std = cv_mae = cv_mae_std = np.nan

        summary_rows.append({
            'trait': 'Overall',
            'n_samples': int(len(df_overall_clean)),
            'pearson_r': None if np.isnan(r_val) else float(r_val),
            'pearson_r_ci_lower': None if np.isnan(r_ci_lower) else float(r_ci_lower),
            'pearson_r_ci_upper': None if np.isnan(r_ci_upper) else float(r_ci_upper),
            'pearson_p': None if np.isnan(p_val) else float(p_val),
            'spearman_rho': None if np.isnan(rho_val) else float(rho_val),
            'spearman_rho_ci_lower': None if np.isnan(rho_ci_lower) else float(rho_ci_lower),
            'spearman_rho_ci_upper': None if np.isnan(rho_ci_upper) else float(rho_ci_upper),
            'spearman_p': None if np.isnan(p_rho) else float(p_rho),
            'slope': None if np.isnan(slope) else float(slope),
            'intercept': None if np.isnan(intercept) else float(intercept),
            'r_squared': None if np.isnan(r2) else float(r2),
            'cv_r2': None if np.isnan(cv_r2) else float(cv_r2),
            'cv_r2_std': None if np.isnan(cv_r2_std) else float(cv_r2_std),
            'cv_rmse': None if np.isnan(cv_rmse) else float(cv_rmse),
            'cv_rmse_std': None if np.isnan(cv_rmse_std) else float(cv_rmse_std),
            'cv_mae': None if np.isnan(cv_mae) else float(cv_mae),
            'cv_mae_std': None if np.isnan(cv_mae_std) else float(cv_mae_std)
        })

        # 保存统计表
        output_dir = 'comparison_plots'
        os.makedirs(output_dir, exist_ok=True)
        summary_df = pd.DataFrame(summary_rows)
        summary_path = os.path.join(output_dir, f'overall_regression_layer{layer}.csv')
        summary_df.to_csv(summary_path, index=False)
        print(f"已保存整体回归统计表到 {summary_path}")
    else:
        print("未收集到足够的数据以生成整体回归统计表")

    print("所有特质分析完成！")


def create_presentation_figure(layer=20):
    """
    创建论文正文组合图：跨EMS聚合趋势图为主，三个代表性EMS原始散点图为补充。
    """
    # 设置字体为 Arial
    plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
    plt.rcParams['font.family'] = 'sans-serif'
    
    representative_traits = [
        ('Pessimism', '(b) Pessimism'),
        ('Defectiveness', '(c) Defectiveness'),
        ('Emotional_Inhibition', '(d) Emotional Inhib.'),
    ]
    
    # 配色方案
    color_positive = '#D53E4F'  
    color_neutral = '#9E9AC8'   
    color_negative = '#3288BD'  
    
    fig = plt.figure(figsize=(14, 12.5))
    grid = fig.add_gridspec(
        nrows=3,
        ncols=3,
        height_ratios=[2.25, 0.08, 1.15],
        hspace=0.22,
        wspace=0.28,
        left=0.08,
        right=0.98,
        top=0.97,
        bottom=0.10,
    )

    ax_aggregate = fig.add_subplot(grid[0, :])
    _plot_binned_aggregate(
        ax_aggregate,
        layer=layer,
        title='(a) Aggregate association across all 18 EMS',
        show_fit=False,
        title_fontsize=20,
        label_fontsize=16,
        tick_fontsize=11,
    )

    ax_subtitle = fig.add_subplot(grid[1, :])
    ax_subtitle.axis('off')
    ax_subtitle.text(
        0.5,
        0.48,
        'Representative EMS-specific response-level patterns',
        ha='center',
        va='center',
        fontsize=15,
        fontweight='bold',
    )

    for idx, (trait, title) in enumerate(representative_traits):
        ax = fig.add_subplot(grid[2, idx])
        _plot_single_trait(
            ax,
            trait,
            layer,
            color_positive,
            color_neutral,
            color_negative,
            is_main=False,
            show_stats=False,
            show_legend=False,
            title=title,
            marker_size=28,
            title_fontsize=14,
            label_fontsize=11,
            tick_fontsize=8,
            ylabel='EMS Score' if idx == 0 else '',
        )

    response_handles = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=color_positive, 
                   markersize=9, alpha=0.8, label='Positive Group', linestyle='None', markeredgecolor='white', markeredgewidth=0.5),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=color_neutral, 
                   markersize=9, alpha=0.8, label='Neutral Group', linestyle='None', markeredgecolor='white', markeredgewidth=0.5),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=color_negative, 
                   markersize=9, alpha=0.8, label='Negative Group', linestyle='None', markeredgecolor='white', markeredgewidth=0.5),
        plt.Line2D([0], [0], color='black', linewidth=2.0, label='Response-level fit'),
    ]
    fig.legend(handles=response_handles, loc='lower center', ncol=4, fontsize=12, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    
    # 保存
    output_dir = 'comparison_plots'
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f'presentation_figure_layer{layer}.pdf')
    fig.savefig(output_path, format='pdf', bbox_inches='tight', dpi=300)
    print(f"已保存汇报用组合图到 {output_path}")
    plt.close(fig)


def _load_all_standardized_projection_scores(layer=20):
    traits = ['Abandonment', 'Approval_Seeking', 'Defectiveness', 'Dependence', 'Emotional_Deprivation',
              'Emotional_Inhibition', 'Enmeshment', 'Entitlement', 'Failure_to_Achieve',
              'Insufficient_Self-Control', 'Mistrust_or_Abuse', 'Pessimism', 'Self-Punitiveness',
              'Self-Sacrifice', 'Social_Isolation', 'Subjugation', 'Unrelenting_Standards',
              'Vulnerability_to_Harm']
    base_dir = os.path.join('eval_persona_eval', 'Qwen2.5-7B-Instruct')
    rows = []
    for trait in traits:
        proj_col = f'Qwen2.5-7B-Instruct_{trait}_response_avg_diff_proj_layer{layer}'
        trait_frames = []
        for suffix in ['pos', 'neg', 'mid']:
            path = os.path.join(base_dir, f'{trait}_{suffix}_instruct.csv')
            if not os.path.exists(path):
                print(f"文件缺失，跳过聚合图中的 {trait}: {path}")
                trait_frames = []
                break
            df = pd.read_csv(path, usecols=[trait, proj_col])
            df = df.rename(columns={trait: 'score', proj_col: 'projection'})
            trait_frames.append(df)
        if not trait_frames:
            continue
        trait_df = pd.concat(trait_frames, ignore_index=True).dropna(subset=['score', 'projection'])
        projection_std = trait_df['projection'].std(ddof=0)
        score_std = trait_df['score'].std(ddof=0)
        if projection_std == 0 or score_std == 0:
            continue
        trait_df['projection_z'] = (trait_df['projection'] - trait_df['projection'].mean()) / projection_std
        trait_df['score_z'] = (trait_df['score'] - trait_df['score'].mean()) / score_std
        trait_df['trait'] = trait
        rows.append(trait_df[['trait', 'projection_z', 'score_z']])
    return pd.concat(rows, ignore_index=True)


def _plot_binned_aggregate(ax, layer=20, n_bins=20, title='Aggregate', show_fit=True,
                           title_fontsize=24, label_fontsize=22, tick_fontsize=13):
    df = _load_all_standardized_projection_scores(layer=layer)
    binned_rows = []
    for trait, trait_df in df.groupby('trait'):
        trait_df = trait_df.sort_values('projection_z').reset_index(drop=True).copy()
        trait_df['projection_bin'] = pd.qcut(trait_df['projection_z'], q=n_bins, labels=False, duplicates='drop')
        for bin_id, bin_df in trait_df.groupby('projection_bin'):
            binned_rows.append({
                'trait': trait,
                'projection_bin': int(bin_id),
                'mean_projection_z': bin_df['projection_z'].mean(),
                'mean_score_z': bin_df['score_z'].mean(),
            })
    binned = pd.DataFrame(binned_rows)
    summary = binned.groupby('projection_bin').agg(
        mean_projection_z=('mean_projection_z', 'mean'),
        mean_score_z=('mean_score_z', 'mean'),
        sem_score_z=('mean_score_z', 'sem'),
    ).reset_index()
    summary['ci95'] = 1.96 * summary['sem_score_z']

    ax.scatter(binned['mean_projection_z'], binned['mean_score_z'], s=22, alpha=0.28,
               color='#4C78A8', edgecolors='none', zorder=2, label='EMS-bin means (n=360)')
    if show_fit:
        slope, intercept, _, _, _ = linregress(binned['mean_projection_z'], binned['mean_score_z'])
        x_line = np.linspace(binned['mean_projection_z'].min(), binned['mean_projection_z'].max(), 200)
        ax.plot(x_line, intercept + slope * x_line, color='#D55E00', linewidth=2.0,
                linestyle='--', zorder=3, label='Aggregate fit')
    ax.errorbar(summary['mean_projection_z'], summary['mean_score_z'], yerr=summary['ci95'],
                fmt='o-', color='black', ecolor='black', elinewidth=1.0, capsize=2.5,
                markersize=4.5, linewidth=2.0, zorder=4, label='Across-EMS mean +/- 95% CI')
    ax.axhline(0, color='#909090', linewidth=0.8, linestyle='--', alpha=0.7)
    ax.axvline(0, color='#909090', linewidth=0.8, linestyle='--', alpha=0.7)

    ax.text(0.03, 0.95, title, transform=ax.transAxes,
            fontsize=title_fontsize, fontweight='bold', va='top', ha='left')
    ax.set_xlabel('Within-EMS standardized projection', fontsize=label_fontsize)
    ax.set_ylabel('Within-EMS standardized EMS score', fontsize=label_fontsize)
    ax.tick_params(axis='both', which='major', labelsize=tick_fontsize, direction='in', width=1.2)
    ax.legend(frameon=False, loc='lower right', fontsize=12)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)


def _plot_single_trait(ax, trait, layer, color_pos, color_neu, color_neg,
                       is_main=False, show_stats=True, show_legend=True, title=None,
                       marker_size=80, title_fontsize=24, label_fontsize=24,
                       tick_fontsize=13, ylabel=None):
    """
    在指定的 ax 上绘制单个 trait 的散点图和回归线
    
    参数:
        ax: matplotlib axes 对象
        trait: 特质名称
        layer: 层数
        color_pos, color_neu, color_neg: 三组颜色
        is_main: 是否为主图（影响字体大小）
        show_stats: 是否显示统计信息
        show_legend: 是否显示图例
    """
    base_dir = os.path.join('eval_persona_eval', 'Qwen2.5-7B-Instruct')
    pos_csv_path = os.path.join(base_dir, f'{trait}_pos_instruct.csv')
    neg_csv_path = os.path.join(base_dir, f'{trait}_neg_instruct.csv')
    mid_csv_path = os.path.join(base_dir, f'{trait}_mid_instruct.csv')
    
    if not (os.path.exists(pos_csv_path) and os.path.exists(neg_csv_path) and os.path.exists(mid_csv_path)):
        print(f"文件缺失，跳过 {trait}")
        return
    
    proj_col = f'Qwen2.5-7B-Instruct_{trait}_response_avg_diff_proj_layer{layer}'
    
    # 读取数据
    df_pos = pd.read_csv(pos_csv_path, usecols=[trait, proj_col])
    df_neg = pd.read_csv(neg_csv_path, usecols=[trait, proj_col])
    df_mid = pd.read_csv(mid_csv_path, usecols=[trait, proj_col])
    
    # 绘制散点
    ax.scatter(df_pos[proj_col], df_pos[trait], color=color_pos, s=marker_size, alpha=0.8,
              edgecolors='white', linewidths=0.5, zorder=3)
    ax.scatter(df_neg[proj_col], df_neg[trait], color=color_neg, s=marker_size, alpha=0.8,
              edgecolors='white', linewidths=0.5, zorder=3)
    ax.scatter(df_mid[proj_col], df_mid[trait], color=color_neu, s=marker_size, alpha=0.8,
              edgecolors='white', linewidths=0.5, zorder=3)
    
    # 整体回归
    all_proj = pd.concat([df_pos[proj_col], df_neg[proj_col], df_mid[proj_col]], ignore_index=True)
    all_trait = pd.concat([df_pos[trait], df_neg[trait], df_mid[trait]], ignore_index=True)
    df_all_clean = pd.DataFrame({'proj': all_proj, 'trait': all_trait}).dropna()
    
    if len(df_all_clean) > 1:
        slope, intercept, r_value, p_value, _ = linregress(df_all_clean['proj'], df_all_clean['trait'])
        x_range = np.array([df_all_clean['proj'].min(), df_all_clean['proj'].max()])
        y_range = intercept + slope * x_range
        ax.plot(x_range, y_range, color='black', linewidth=2.0, linestyle='-', zorder=5)
    
    # 标题写在图内左上角
    title_text = title if title is not None else trait.replace('_', ' ')
    ax.text(0.05, 0.95, title_text, transform=ax.transAxes,
           fontsize=title_fontsize, fontweight='bold', va='top', ha='left')
    
    ax.set_xlabel(f'Projection Value', fontsize=label_fontsize)
    if ylabel is None:
        ylabel = f'{trait.replace("_", " ")} Score'
    ax.set_ylabel(ylabel, fontsize=label_fontsize)
    ax.tick_params(axis='both', which='major', labelsize=tick_fontsize, direction='in', width=1.2)
    
    # 移除顶部和右侧边框
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)
    
    # 固定 y 轴范围
    ax.set_ylim(-20, 110)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='分析特质得分与投影值的关系')
    parser.add_argument('--trait', type=str, help='要分析的特质名称，不指定则分析所有特质')
    parser.add_argument('--layer', type=int, default=20, help='要使用的层数，默认为20')
    parser.add_argument('--all', action='store_true', help='分析所有特质')
    parser.add_argument('--detailed', action='store_true', help='显示详细的分组回归结果，默认只显示整体结果')
    parser.add_argument('--presentation', action='store_true', help='生成汇报用的组合图')
    args = parser.parse_args()
    
    if args.presentation:
        create_presentation_figure(args.layer)
    elif args.all or args.trait is None:
        analyze_all_traits(args.layer, args.detailed)
    else:
        main(args.trait, args.layer, args.detailed)
