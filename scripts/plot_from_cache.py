"""
从缓存的trend_data中绘制趋势图
不需要重新生成数据，直接读取已保存的JSON文件进行绘图
"""

import os
import json
import logging
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Dict, Optional

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 18种traits
TRAITS = [
    'Abandonment', 'Approval_Seeking', 'Defectiveness', 'Dependence', 
    'Emotional_Deprivation', 'Emotional_Inhibition', 'Enmeshment', 'Entitlement', 
    'Failure_to_Achieve', 'Insufficient_Self-Control', 'Mistrust_or_Abuse', 
    'Self-Punitiveness', 'Self-Sacrifice', 'Social_Isolation', 'Subjugation', 
    'Unrelenting_Standards', 'Vulnerability_to_Harm', 'Pessimism'
]


def load_trait_data(trait: str, cache_dir: str = "trend_data") -> Optional[Dict]:
    """
    从缓存目录加载指定特质的数据
    
    参数:
        trait: 特质名称
        cache_dir: 缓存目录路径
        
    返回:
        包含特质评估结果的字典，如果文件不存在则返回None
    """
    cache_file = os.path.join(cache_dir, f"{trait}_data.json")
    
    if not os.path.exists(cache_file):
        logger.warning(f"Cache file not found for trait '{trait}': {cache_file}")
        return None
    
    try:
        with open(cache_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        logger.info(f"Loaded cached data for trait '{trait}'")
        return data
    except Exception as e:
        logger.error(f"Error loading cache file for trait '{trait}': {e}")
        return None


def plot_trend_line(
    data: Dict, 
    output_dir: str = "trend_graphs",
    show_plots: bool = False
) -> None:
    """
    根据评估结果绘制趋势图
    
    参数:
        data: 包含评估结果的字典
        output_dir: 输出图表的目录
        show_plots: 是否显示图表
    """
    # 设置全局字体为 Arial
    plt.rcParams['font.sans-serif'] = ['Arial']
    plt.rcParams['font.family'] = 'sans-serif'
    
    trait = data["trait"]
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建一个新的图形
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # 设置颜色映射
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2']
    markers = ['o', 's', '^', 'D', '*', 'x', '+']
    
    # 解析层和系数值
    coef_values = sorted([float(c) for c in data["scores"].keys()])
    layer_values = []
    for coef in data["scores"]:
        for layer in data["scores"][coef]:
            if int(layer) not in layer_values:
                layer_values.append(int(layer))
    layer_values.sort()
    
    # 为每个系数绘制一条趋势线
    for i, coef in enumerate(coef_values):
        coef_str = str(coef)
        scores = []
        valid_layers = []
        
        # 收集有效的分数数据（从完整结果中提取 avg_score）
        for layer in layer_values:
            layer_str = str(layer)
            if layer_str in data["scores"][coef_str]:
                result = data["scores"][coef_str][layer_str]
                # 检查是否为字典（新格式）或直接的分数（旧格式兼容）
                if isinstance(result, dict) and result is not None and "avg_score" in result:
                    scores.append(result["avg_score"])
                    valid_layers.append(layer)
                elif isinstance(result, (int, float)) and result is not None:
                    # 向后兼容旧格式
                    scores.append(result)
                    valid_layers.append(layer)
        
        # 如果有有效数据，则绘制趋势线
        if valid_layers and scores:
            ax.plot(valid_layers, scores, marker=markers[i % len(markers)], 
                    color=colors[i % len(colors)], label=f"coef = {coef}", 
                    linewidth=2, markersize=6)
    
    # 移除顶部和右侧边框
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # 添加图表元素
    # ax.set_title(f"{trait} Score Trends Across Different Parameters", fontsize=16)
    ax.set_xlabel("Layer", fontsize=24)
    ax.set_ylabel("YSQ Score", fontsize=24)
    ax.legend(loc='upper right', fontsize=20)
    
    # 设置x轴刻度为整数
    ax.set_xticks(layer_values)
    ax.tick_params(axis='both', which='major', labelsize=16)
    
    # 保存图表
    output_path = os.path.join(output_dir, f"{trait}_trend.pdf")
    fig.tight_layout()
    fig.savefig(output_path, format='pdf')
    logger.info(f"Saved trend graph to {output_path}")
    plt.close(fig)
    
    # 创建热图，展示参数组合的结果
    fig2, ax2 = plt.subplots(figsize=(12, 8))
    
    # 准备热图数据
    heatmap_data = np.zeros((len(coef_values), len(layer_values)))
    for i, coef in enumerate(coef_values):
        coef_str = str(coef)
        for j, layer in enumerate(layer_values):
            layer_str = str(layer)
            if layer_str in data["scores"][coef_str]:
                result = data["scores"][coef_str][layer_str]
                # 从完整结果中提取 avg_score
                if isinstance(result, dict) and result is not None and "avg_score" in result:
                    heatmap_data[i, j] = result["avg_score"]
                elif isinstance(result, (int, float)) and result is not None:
                    heatmap_data[i, j] = result
                else:
                    heatmap_data[i, j] = np.nan
            else:
                heatmap_data[i, j] = np.nan
    
    # 绘制热图
    im = ax2.imshow(heatmap_data, cmap='viridis', interpolation='nearest', aspect='auto')
    plt.colorbar(im, ax=ax2, label='Score')
    
    # 设置坐标轴标签
    ax2.set_xlabel('Layer', fontsize=24)
    ax2.set_ylabel('Coefficient', fontsize=24)
    ax2.set_title(f"{trait} Score Heatmap", fontsize=16)
    
    # 设置刻度标签
    ax2.set_xticks(np.arange(len(layer_values)))
    ax2.set_xticklabels(layer_values)
    ax2.set_yticks(np.arange(len(coef_values)))
    ax2.set_yticklabels([f"{c}" for c in coef_values])
    ax2.tick_params(axis='both', which='major', labelsize=16)
    
    # 添加数值标签
    for i in range(len(coef_values)):
        for j in range(len(layer_values)):
            if not np.isnan(heatmap_data[i, j]):
                ax2.text(j, i, f"{heatmap_data[i, j]:.2f}", 
                         ha="center", va="center", 
                         color="white" if heatmap_data[i, j] > 3 else "black")
    
    # 保存热图
    heatmap_path = os.path.join(output_dir, f"{trait}_data_heatmap.png")
    fig2.tight_layout()
    fig2.savefig(heatmap_path, dpi=300)
    logger.info(f"Saved heatmap to {heatmap_path}")
    plt.close(fig2)
    
    # 绘制参数趋势图
    fig3, ax3 = plt.subplots(figsize=(12, 8))
    
    # 绘制每层的系数变化曲线
    for i, layer in enumerate(layer_values):
        layer_str = str(layer)
        scores = []
        valid_coefs = []
        
        for coef in coef_values:
            coef_str = str(coef)
            if (coef_str in data["scores"] and 
                layer_str in data["scores"][coef_str]):
                result = data["scores"][coef_str][layer_str]
                # 从完整结果中提取 avg_score
                if isinstance(result, dict) and result is not None and "avg_score" in result:
                    scores.append(result["avg_score"])
                    valid_coefs.append(coef)
                elif isinstance(result, (int, float)) and result is not None:
                    scores.append(result)
                    valid_coefs.append(coef)
        
        if valid_coefs and scores:
            ax3.plot(valid_coefs, scores, marker=markers[i % len(markers)], 
                    color=colors[i % len(colors)], label=f"layer = {layer}",
                    linewidth=2, markersize=6)
    
    # 移除顶部和右侧边框
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    
    # 添加图表元素
    ax3.set_title(f"{trait} Score Trends With Coefficient Changes", fontsize=16)
    ax3.set_xlabel("Coefficient", fontsize=24)
    ax3.set_ylabel("Score", fontsize=24)
    ax3.legend(loc='upper right', fontsize=20)
    ax3.tick_params(axis='both', which='major', labelsize=16)
    
    # 保存图表
    lineplot_path = os.path.join(output_dir, f"{trait}_data_lineplot.pdf")
    fig3.tight_layout()
    fig3.savefig(lineplot_path, format='pdf')
    logger.info(f"Saved coefficient line plot to {lineplot_path}")
    plt.close(fig3)
    
    if show_plots:
        plt.show()
    else:
        plt.close('all')


def plot_presentation_figure(
    cache_dir: str = "trend_data",
    output_dir: str = "trend_graphs"
) -> None:
    """
    绘制汇报用的四合一趋势图
    
    参数:
        cache_dir: 缓存数据目录
        output_dir: 输出图表的目录
    """
    # 设置全局字体为 Arial
    plt.rcParams['font.sans-serif'] = ['Arial']
    plt.rcParams['font.family'] = 'sans-serif'
    
    # 四个特质
    traits = ['Approval_Seeking', 'Enmeshment', 'Entitlement', 'Failure_to_Achieve']
    
    # 设置颜色映射
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2']
    markers = ['o', 's', '^', 'D', '*', 'x', '+']
    
    # 创建 2x2 子图
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    for idx, trait in enumerate(traits):
        ax = axes[idx]
        
        # 加载数据
        data = load_trait_data(trait, cache_dir)
        if data is None:
            logger.warning(f"Skipping trait '{trait}' in presentation figure")
            continue
        
        # 解析层和系数值
        coef_values = sorted([float(c) for c in data["scores"].keys()])
        layer_values = []
        for coef in data["scores"]:
            for layer in data["scores"][coef]:
                if int(layer) not in layer_values:
                    layer_values.append(int(layer))
        layer_values.sort()
        
        # 为每个系数绘制一条趋势线
        for i, coef in enumerate(coef_values):
            coef_str = str(coef)
            scores = []
            valid_layers = []
            
            for layer in layer_values:
                layer_str = str(layer)
                if layer_str in data["scores"][coef_str]:
                    result = data["scores"][coef_str][layer_str]
                    if isinstance(result, dict) and result is not None and "avg_score" in result:
                        scores.append(result["avg_score"])
                        valid_layers.append(layer)
                    elif isinstance(result, (int, float)) and result is not None:
                        scores.append(result)
                        valid_layers.append(layer)
            
            if valid_layers and scores:
                ax.plot(valid_layers, scores, marker=markers[i % len(markers)], 
                       color=colors[i % len(colors)], label=f"coef = {coef}", 
                       linewidth=2, markersize=6)
        
        # 移除顶部和右侧边框
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # 标题放在图内左上角
        ax.text(0.05, 0.95, trait.replace('_', ' '), transform=ax.transAxes,
               fontsize=24, fontweight='bold', va='top', ha='left')
        
        # 设置标签
        ax.set_xlabel("Layer", fontsize=24)
        ax.set_ylabel("Score", fontsize=24)
        ax.set_xticks(layer_values)
        ax.tick_params(axis='both', which='major', labelsize=16)
    
    # 创建统一图例（无边框）
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.02),
              ncol=len(coef_values), fontsize=24, frameon=False)
    
    # 保存图表
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "presentation_four_traits.pdf")
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.12)
    fig.savefig(output_path, format='pdf', bbox_inches='tight')
    logger.info(f"Saved presentation figure to {output_path}")
    plt.close(fig)


def main(
    cache_dir: str = "trend_data",
    output_dir: str = "trend_graphs",
    trait_list: Optional[List[str]] = None,
    show_plots: bool = False,
    presentation: bool = False
):
    """
    主函数：从缓存数据绘制趋势图
    
    参数:
        cache_dir: 缓存数据目录，默认为 "trend_data"
        output_dir: 输出图表目录，默认为 "trend_graphs"
        trait_list: 要绘制的特质列表，如果为None则绘制所有特质
        show_plots: 是否显示图表
        presentation: 是否生成汇报用的四合一图
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 如果要生成汇报图
    if presentation:
        logger.info("Generating presentation figure (4 traits)")
        plot_presentation_figure(cache_dir, output_dir)
        return
    
    # 如果未指定trait_list，则使用所有traits
    if trait_list is None:
        trait_list = TRAITS
    
    logger.info(f"Starting to plot trends from cache directory: {cache_dir}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Processing {len(trait_list)} traits")
    print()
    
    # 统计成功和失败的数量
    success_count = 0
    fail_count = 0
    
    # 为每个特质绘图
    for trait in trait_list:
        logger.info(f"Processing trait: {trait}")
        
        try:
            # 加载缓存数据
            data = load_trait_data(trait, cache_dir)
            
            if data is None:
                logger.warning(f"Skipping trait '{trait}' due to missing data")
                fail_count += 1
                continue
            
            # 绘制趋势图
            plot_trend_line(data, output_dir=output_dir, show_plots=show_plots)
            success_count += 1
            
        except Exception as e:
            logger.error(f"Error processing trait '{trait}': {e}")
            fail_count += 1
        
        print()
    
    # 打印总结
    logger.info("=" * 60)
    logger.info(f"Plotting completed!")
    logger.info(f"Successfully plotted: {success_count} traits")
    logger.info(f"Failed: {fail_count} traits")
    logger.info(f"All plots saved to: {output_dir}")
    logger.info("=" * 60)


if __name__ == "__main__":
    import fire
    
    # 使用Fire库支持命令行参数
    # 用法示例：
    # python plot_from_cache.py
    # python plot_from_cache.py --cache_dir=trend_data --output_dir=trend_graphs
    # python plot_from_cache.py --cache_dir=trend_data_res --output_dir=trend_graphs_res
    # python plot_from_cache.py --cache_dir=trend_data_coef --output_dir=trend_graphs_coef
    # python plot_from_cache.py --trait_list="['Abandonment','Pessimism']"
    # python plot_from_cache.py --presentation=True
    fire.Fire(main)
