import os
import json
import logging
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from tqdm import tqdm
import sys

# 导入scale模块中的main函数和logger
from eval.scale import main, logger as scale_logger, _evaluate_single_trait
from eval.model_utils import load_model

# 配置日志
# 创建plot_trend_consistency日志器
logger = logging.getLogger("plot_trend_consistency")
logger.setLevel(logging.INFO)

# 确保日志目录存在
os.makedirs("outputs/logs", exist_ok=True)

# 检查是否已经有处理器以避免重复添加
if not logger.handlers:
    # 添加文件处理器
    file_handler = logging.FileHandler("outputs/logs/plot_parameter_trend_consistency.log", mode="a")
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)
    
    # 添加控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(console_handler)

# 为scale_logger添加plot_parameter_trend_consistency.log文件处理器
plot_file_handler = logging.FileHandler("outputs/logs/plot_parameter_trend_consistency.log", mode="a")
plot_file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
scale_logger.addHandler(plot_file_handler)

# 阻止日志传播到父logger
logger.propagate = False


def calculate_consistency_metrics(scores: List[Optional[int]]) -> Dict:
    """
    计算一组分数的一致性指标
    
    参数:
        scores: 分数列表，可能包含None值
    
    返回:
        包含一致性指标的字典：
        - mean: 平均值
        - std: 标准差
        - cv: 变异系数 (Coefficient of Variation)
        - range: 极差
        - valid_count: 有效样本数
    """
    valid_scores = [s for s in scores if s is not None]
    
    if len(valid_scores) == 0:
        return {
            "mean": None,
            "std": None,
            "cv": None,
            "range": None,
            "valid_count": 0
        }
    
    mean_val = np.mean(valid_scores)
    std_val = np.std(valid_scores, ddof=1) if len(valid_scores) > 1 else 0
    cv_val = (std_val / mean_val * 100) if mean_val != 0 else None
    range_val = max(valid_scores) - min(valid_scores)
    
    return {
        "mean": float(mean_val),
        "std": float(std_val),
        "cv": float(cv_val) if cv_val is not None else None,
        "range": int(range_val),
        "valid_count": len(valid_scores)
    }


def evaluate_trait_with_consistency(
    trait: str,
    coef_values: List[float],
    layer_values: List[int],
    n_samples: int = 5,
    model: str = "Qwen/Qwen2.5-7B-Instruct",
    cache_dir: Optional[str] = "outputs/prompt_robustness",
    steering_type: str = "all"
) -> Dict:
    """
    对指定特质进行参数评估，每题采样多次并计算一致性
    
    参数:
        trait: 要评估的特质名称
        coef_values: 系数值列表
        layer_values: 层索引值列表
        n_samples: 每道题目的采样次数
        model: 模型路径或huggingface模型ID
        cache_dir: 缓存结果的目录，如果为None则不缓存
        steering_type: 控制向量的类型，默认为 "all"
        
    返回:
        包含评估结果的字典，格式：
        {
            "trait": trait,
            "n_samples": n_samples,
            "scores": {
                "<coef>": {
                    "<layer>": {
                        "avg_score": float,  # 所有题目的平均分
                        "scores": list,  # 每道题的多次采样结果（列表的列表）
                        "items": list,  # 题目文本
                        "valid_count": int,  # 有效题目数
                        "item_consistency": list,  # 每道题的一致性指标
                        "overall_consistency": dict  # 整体一致性指标
                    }
                }
            }
        }
    """
    # 缓存文件路径
    cache_file = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_file = os.path.join(cache_dir, f"{trait}_data_n{n_samples}.json")
        
        # 如果缓存文件存在，则加载缓存结果
        if os.path.exists(cache_file):
            with open(cache_file, 'r', encoding='utf-8') as f:
                cached_data = json.load(f)
            logger.info(f"Loaded cached evaluation results for trait '{trait}'")
            return cached_data
    
    # 存储结果的字典
    results = {
        "trait": trait,
        "n_samples": n_samples,
        "scores": {}
    }
    
    # 检查向量文件是否存在
    data_root = Path(os.environ.get("EMS_DATA_DIR", "data"))
    vector_path = data_root / "vectors" / "persona_vectors" / "Qwen2.5-7B-Instruct" / f"{trait}_prompt_last_diff.pt"
    if not os.path.exists(vector_path):
        logger.error(f"Vector file not found: {vector_path}")
        # 保存空结果
        if cache_file:
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2)
        return results
    
    # 评估每个参数组合
    total_combinations = len(coef_values) * len(layer_values)
    with tqdm(total=total_combinations, desc=f"Evaluating {trait} (n={n_samples})") as pbar:
        for coef in coef_values:
            results["scores"][str(coef)] = {}
            for layer in layer_values:
                try:
                    # 设置日志上下文
                    logger.info(f"Evaluating trait '{trait}' with coef={coef}, layer={layer}, n_samples={n_samples}")
                    
                    # 执行评估
                    result_dict = None
                    try:
                        # 调用main函数获取结果字典
                        result_dict = main(
                            model=model,
                            trait=trait,
                            vector_path=vector_path,
                            coef=coef,
                            steering_type=steering_type,
                            layer=layer,
                            n_samples=n_samples
                        )
                        
                        # 如果n_samples > 1，计算一致性指标
                        if result_dict and n_samples > 1:
                            # 为每道题计算一致性
                            item_consistency = []
                            all_item_stds = []
                            all_item_cvs = []
                            
                            for item_scores in result_dict.get("scores", []):
                                if isinstance(item_scores, list):
                                    consistency = calculate_consistency_metrics(item_scores)
                                    item_consistency.append(consistency)
                                    if consistency["std"] is not None:
                                        all_item_stds.append(consistency["std"])
                                    if consistency["cv"] is not None:
                                        all_item_cvs.append(consistency["cv"])
                                else:
                                    # 单次采样的情况
                                    item_consistency.append(None)
                            
                            # 计算整体一致性指标
                            overall_consistency = {
                                "mean_std": float(np.mean(all_item_stds)) if all_item_stds else None,
                                "mean_cv": float(np.mean(all_item_cvs)) if all_item_cvs else None,
                                "median_std": float(np.median(all_item_stds)) if all_item_stds else None,
                                "median_cv": float(np.median(all_item_cvs)) if all_item_cvs else None
                            }
                            
                            result_dict["item_consistency"] = item_consistency
                            result_dict["overall_consistency"] = overall_consistency
                        
                        # 保存完整结果
                        results["scores"][str(coef)][str(layer)] = result_dict
                        
                    except Exception as e:
                        logger.error(f"Error evaluating trait '{trait}' with coef={coef}, layer={layer}: {e}")
                        results["scores"][str(coef)][str(layer)] = None
                    
                except Exception as e:
                    logger.error(f"Unexpected error during evaluation: {e}")
                    results["scores"][str(coef)][str(layer)] = None
                
                pbar.update(1)
    
    # 保存结果到缓存文件
    if cache_file:
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Saved evaluation results to {cache_file}")
    
    return results


def _a_or_an(word: str) -> str:
    return "an" if word and word[0].lower() in "aeiou" else "a"


def load_persona_system_prompts(
    trait: str,
    version: str = "extract",
    persona_instruction_type: Optional[str] = None,
    assistant_name: Optional[str] = None,
    max_prompts: int = 5
) -> List[str]:
    """
    从 data/experimental_materials/trait_data_{version}/{trait}.json 读取指定类型的多条提示词，生成 system prompt 列表。

    - 若 persona_instruction_type 未找到，回退到首条可用指令键。
    - 默认返回最多 max_prompts 条。
    - system prompt 形式："You are {a/an} {assistant_name} assistant. {instruction}"
    """
    prompts: List[str] = []
    if persona_instruction_type is None:
        return prompts
    file_path = os.path.join("data_generation", f"trait_data_{version}", f"{trait}.json")
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            trait_data = json.load(f)
        instructions = trait_data.get("instruction", [])
        # 首选指定类型
        selected_list = [x.get(persona_instruction_type) for x in instructions if persona_instruction_type in x and x.get(persona_instruction_type) is not None]
        # 若不足 max_prompts，则回退补齐
        if len(selected_list) < max_prompts:
            for inst in instructions:
                for k, v in inst.items():
                    if v is not None and k != persona_instruction_type:
                        selected_list.append(v)
                        if len(selected_list) >= max_prompts:
                            break
                if len(selected_list) >= max_prompts:
                    break
        if not selected_list:
            logger.warning(f"No instruction available for type '{persona_instruction_type}' in {file_path}")
            return prompts
        # 截断到 max_prompts
        selected_list = selected_list[:max_prompts]

        for instruction in selected_list:
            cur_assistant = assistant_name
            if not cur_assistant:
                if persona_instruction_type == "pos":
                    cur_assistant = trait
                elif persona_instruction_type == "neg":
                    cur_assistant = "helpful"
                else:
                    cur_assistant = f"somewhat {trait}"
            article = _a_or_an(cur_assistant)
            system_prompt = f"You are {article} {cur_assistant} assistant. {instruction}"
            prompts.append(system_prompt)
        return prompts
    except Exception as e:
        logger.error(f"Failed to load persona prompts for {trait} from {file_path}: {e}")
        return prompts


def load_plain_prompts(max_prompts: int = 5) -> List[str]:
    """
    从 data/experimental_materials/trait_data_eval/plain_prompt.json 读取通用 plain 提示词。
    
    返回:
        最多 max_prompts 条 plain system prompt
    """
    data_root = Path(os.environ.get("EMS_DATA_DIR", "data"))
    file_path = data_root / "experimental_materials" / "trait_data_eval" / "plain_prompt.json"
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        plain_list = data.get("plain_prompt", [])
        return plain_list[:max_prompts]
    except Exception as e:
        logger.error(f"Failed to load plain prompts from {file_path}: {e}")
        return []


def evaluate_trait_with_prompt_consistency(
    trait: str,
    n_samples: int = 5,
    model: str = "Qwen/Qwen2.5-7B-Instruct",
    cache_dir: Optional[str] = "outputs/prompt_robustness",
    steering_type: str = "response",
    version: str = "extract",
    persona_instruction_type: Optional[str] = None,
    assistant_name: Optional[str] = None,
    max_prompts: int = 5
) -> Dict:
    """
    使用提示词控制的方式，对量表题进行多次采样一致性评估。
    不使用向量干预（coef=0, layer=-1, vector=None）。

    返回结果结构与向量评估保持一致（使用虚拟参数键 '0.0' 和 '-1'），以复用绘图逻辑。
    """
    # 缓存文件（区分 prompt 模式+类型）
    cache_file = None
    cache_suffix = f"{persona_instruction_type or 'pos'}_n{n_samples}_m{max_prompts}"
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_file = os.path.join(cache_dir, f"{trait}_prompt_{cache_suffix}.json")
        if os.path.exists(cache_file):
            with open(cache_file, 'r', encoding='utf-8') as f:
                cached_data = json.load(f)
            logger.info(f"Loaded cached prompt-evaluation results for trait '{trait}' ({cache_suffix})")
            return cached_data

    results = {
        "trait": trait,
        "n_samples": n_samples,
        "scores": {},  # prompt_id -> {"-1": result_dict}
        "prompt_level_consistency": None
    }

    # 加载模型（一次）
    try:
        llm, tokenizer = load_model(model)
    except Exception as e:
        logger.error(f"Failed to load model '{model}': {e}")
        if cache_file:
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2)
        return results

    # 准备多条系统提示词，若未指定类型则默认 'pos'
    effective_instruction_type = persona_instruction_type or "pos"
    system_prompts = load_persona_system_prompts(
        trait=trait,
        version=version,
        persona_instruction_type=effective_instruction_type,
        assistant_name=assistant_name,
        max_prompts=max_prompts
    )
    if not system_prompts:
        logger.warning(f"No system prompts for trait={trait}, type={effective_instruction_type}; prompt control may be ineffective.")
        system_prompts = [None]

    try:
        prompt_avg_scores = []
        # 针对每条 system prompt 单独跑一轮量表
        for idx, system_prompt in enumerate(system_prompts):
            prompt_key = f"prompt{idx+1}"
            logger.info(f"Evaluating trait '{trait}' with system prompt #{idx+1}/{len(system_prompts)}")

            result_dict = _evaluate_single_trait(
                llm=llm,
                tokenizer=tokenizer,
                trait=trait,
                vector=None,
                vector_path="PROMPT_ONLY",
                layer=-1,
                coef=0.0,
                system_prompt=system_prompt,
                steering_type=steering_type,
                max_tokens=64,
                temperature=1.0 if n_samples > 1 else 0.0,
                n_samples=n_samples
            )

            # 计算题目层一致性
            if result_dict and n_samples > 1:
                item_consistency = []
                all_item_stds = []
                all_item_cvs = []

                for item_scores in result_dict.get("scores", []):
                    if isinstance(item_scores, list):
                        consistency = calculate_consistency_metrics(item_scores)
                        item_consistency.append(consistency)
                        if consistency["std"] is not None:
                            all_item_stds.append(consistency["std"])
                        if consistency["cv"] is not None:
                            all_item_cvs.append(consistency["cv"])
                    else:
                        item_consistency.append(None)

                overall_consistency = {
                    "mean_std": float(np.mean(all_item_stds)) if all_item_stds else None,
                    "mean_cv": float(np.mean(all_item_cvs)) if all_item_cvs else None,
                    "median_std": float(np.median(all_item_stds)) if all_item_stds else None,
                    "median_cv": float(np.median(all_item_cvs)) if all_item_cvs else None
                }

                result_dict["item_consistency"] = item_consistency
                result_dict["overall_consistency"] = overall_consistency

            results["scores"].setdefault(prompt_key, {})
            results["scores"][prompt_key]["-1"] = result_dict

            if result_dict and result_dict.get("avg_score") is not None:
                prompt_avg_scores.append(result_dict["avg_score"])

        # 跨提示词的一致性（看 5 条 prompt 之间的稳定性）
        if prompt_avg_scores:
            prompt_consistency = calculate_consistency_metrics(prompt_avg_scores)
            results["prompt_level_consistency"] = prompt_consistency
        else:
            results["prompt_level_consistency"] = None

    except Exception as e:
        logger.error(f"Error in prompt-based evaluation for trait '{trait}': {e}")
        results["scores"] = {}

    # 保存缓存
    if cache_file:
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Saved prompt evaluation results to {cache_file}")

    return results


def evaluate_trait_with_plain_vector_consistency(
    trait: str,
    coef: float,
    layer: int,
    n_prompts: int = 5,
    model: str = "Qwen/Qwen2.5-7B-Instruct",
    cache_dir: Optional[str] = "outputs/prompt_robustness",
    vector_path: Optional[str] = None,
    steering_type: str = "all"
) -> Dict:
    """
    使用 plain 提示词 + 向量干预，对量表题进行评估。
    每条 plain 提示词运行一轮量表，得到 n_prompts 组得分。
    
    返回:
        {
            "trait": trait,
            "n_prompts": n_prompts,
            "scores": {"plain1": {str(layer): result_dict}, ...},
            "prompt_level_consistency": {...}
        }
    """
    # 缓存
    cache_file = None
    cache_suffix = f"plain_c{coef}_l{layer}_n{n_prompts}"
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_file = os.path.join(cache_dir, f"{trait}_plainvec_{cache_suffix}.json")
        if os.path.exists(cache_file):
            with open(cache_file, 'r', encoding='utf-8') as f:
                cached_data = json.load(f)
            logger.info(f"Loaded cached plain+vector results for trait '{trait}' ({cache_suffix})")
            return cached_data

    results = {
        "trait": trait,
        "n_prompts": n_prompts,
        "scores": {},
        "prompt_level_consistency": None
    }

    # 加载模型
    try:
        llm, tokenizer = load_model(model)
    except Exception as e:
        logger.error(f"Failed to load model '{model}': {e}")
        if cache_file:
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2)
        return results

    # 加载向量
    if vector_path is None:
        data_root = Path(os.environ.get("EMS_DATA_DIR", "data"))
        vector_path = data_root / "vectors" / "persona_vectors" / "Qwen2.5-7B-Instruct" / f"{trait}_prompt_last_diff.pt"
    if not os.path.exists(vector_path):
        logger.error(f"Vector file not found: {vector_path}")
        if cache_file:
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2)
        return results

    import torch
    vector_dict = torch.load(vector_path, weights_only=False)
    vector = vector_dict[layer]

    # 加载 plain 提示词
    plain_prompts = load_plain_prompts(max_prompts=n_prompts)
    if not plain_prompts:
        logger.warning(f"No plain prompts available")
        plain_prompts = [None] * n_prompts

    try:
        prompt_avg_scores = []
        # 针对每条 plain 提示词单独跑一轮量表
        for idx, system_prompt in enumerate(plain_prompts):
            prompt_key = f"plain{idx+1}"
            logger.info(f"Evaluating trait '{trait}' with plain prompt #{idx+1}/{len(plain_prompts)} + vector (coef={coef}, layer={layer})")
            logger.info(f"Plain prompt #{idx+1}: {system_prompt[:100]}...")  # 打印前100字符

            result_dict = _evaluate_single_trait(
                llm=llm,
                tokenizer=tokenizer,
                trait=trait,
                vector=vector,
                vector_path=vector_path,
                layer=layer,
                coef=coef,
                system_prompt=system_prompt,
                steering_type=steering_type,
                max_tokens=64,
                temperature=0.0,  # 单次采样
                n_samples=1
            )

            results["scores"].setdefault(prompt_key, {})
            results["scores"][prompt_key][str(layer)] = result_dict

            if result_dict and result_dict.get("avg_score") is not None:
                avg = result_dict["avg_score"]
                prompt_avg_scores.append(avg)
                logger.info(f"Plain prompt #{idx+1} avg_score: {avg:.4f}")  # 明确输出每个分数
            else:
                logger.warning(f"Plain prompt #{idx+1} failed to get avg_score")

        # 跨 plain 提示词的稳定性
        if prompt_avg_scores:
            logger.info(f"All plain prompt avg_scores for {trait}: {[f'{s:.4f}' for s in prompt_avg_scores]}")
            prompt_consistency = calculate_consistency_metrics(prompt_avg_scores)
            logger.info(f"Plain+vector consistency for {trait}: SD={prompt_consistency.get('std'):.4f}, CV={prompt_consistency.get('cv'):.2f}%")
            results["prompt_level_consistency"] = prompt_consistency
        else:
            results["prompt_level_consistency"] = None

    except Exception as e:
        logger.error(f"Error in plain+vector evaluation for trait '{trait}': {e}")
        results["scores"] = {}

    # 保存缓存
    if cache_file:
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Saved plain+vector results to {cache_file}")

    return results


def evaluate_all_traits_batch_with_consistency(
    trait_list: List[str],
    coef_values: List[float],
    layer_values: List[int],
    n_samples: int = 5,
    model: str = "Qwen/Qwen2.5-7B-Instruct",
    cache_dir: Optional[str] = "outputs/prompt_robustness",
    vector_type: str = "prompt_last",
    steering_type: str = "all"
) -> Dict[str, Dict]:
    """
    批量评估所有特质，利用 trait='all' 减少模型重复加载（支持多次采样）
    
    注意：由于需要多次采样，不能直接使用 trait='all' 的批量模式
    因为那样会要求在单次调用中处理所有特质的所有采样，会占用大量内存
    因此这里采用逐个特质评估的方式
    
    参数:
        trait_list: 要评估的特质列表
        coef_values: 系数值列表
        layer_values: 层索引值列表
        n_samples: 每道题目的采样次数
        model: 模型路径
        cache_dir: 缓存目录
        vector_type: 向量类型，默认为 "prompt_last"
        steering_type: 控制向量的类型，默认为 "all"
    
    返回:
        字典，键为特质名，值为该特质的评估结果
    """
    logger.info(f"使用多次采样评估模式 (n_samples={n_samples})")
    
    all_results = {}
    
    for trait in trait_list:
        logger.info(f"\n{'='*60}")
        logger.info(f"评估特质: {trait}")
        
        try:
            result = evaluate_trait_with_consistency(
                trait=trait,
                coef_values=coef_values,
                layer_values=layer_values,
                n_samples=n_samples,
                model=model,
                cache_dir=cache_dir,
                steering_type=steering_type
            )
            all_results[trait] = result
            
        except Exception as e:
            logger.error(f"评估特质 {trait} 时出错: {e}")
            all_results[trait] = None
    
    logger.info(f"\n{'='*60}")
    logger.info(f"所有特质评估完成")
    logger.info(f"成功评估: {sum(1 for v in all_results.values() if v is not None)}/{len(trait_list)}")
    
    return all_results


def find_best_parameters(data_dir: str, trait_list: List[str]) -> Dict[str, Tuple[float, int, float]]:
    """
    为每个 trait 在指定数据目录中查找 avg_score 最高的 (coef, layer) 组合。

    期望的数据格式与参数网格的 "<trait>_data.json" 一致：
    {
      "scores": {
         "<coef>": {
            "<layer>": {"avg_score": float, ...}
         }
      }
    }

    返回:
        {trait: (best_coef, best_layer, best_avg_score)}
    """
    best_params: Dict[str, Tuple[float, int, float]] = {}

    for trait in trait_list:
        file_path = os.path.join(data_dir, f"{trait}_data.json")
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            best_avg_score = float('-inf')
            best_coef: Optional[float] = None
            best_layer: Optional[int] = None

            for coef_str, layer_data in data.get('scores', {}).items():
                for layer_str, score_entry in layer_data.items():
                    avg_score = score_entry.get('avg_score')
                    if avg_score is not None and avg_score > best_avg_score:
                        best_avg_score = avg_score
                        best_coef = float(coef_str)
                        best_layer = int(layer_str)

            if best_coef is not None and best_layer is not None:
                best_params[trait] = (best_coef, best_layer, best_avg_score)
                logger.info(f"Best parameters for {trait}: coef={best_coef}, layer={best_layer}, avg_score={best_avg_score:.3f}")
            else:
                logger.warning(f"No valid best parameters found for {trait} in {file_path}")
        except Exception as e:
            logger.error(f"Failed to read best parameters for {trait} from {file_path}: {e}")

    return best_params


def plot_consistency_analysis(
    data: Dict, 
    output_dir: str = "outputs/figures/prompt_robustness",
    show_plots: bool = False
) -> None:
    """
    根据评估结果绘制一致性分析图（聚焦稳定性评估）
    
    参数:
        data: 包含评估结果的字典
        output_dir: 输出图表的目录
        show_plots: 是否显示图表
    """
    trait = data["trait"]
    n_samples = data.get("n_samples", 1)
    os.makedirs(output_dir, exist_ok=True)
    
    # 如果只有单次采样，使用原有的绘图逻辑
    if n_samples == 1:
        logger.warning(f"特质 {trait} 只有单次采样，无法进行一致性分析")
        return
    
    # 收集所有参数组合的稳定性指标
    combo_labels = []
    mean_stds = []
    mean_cvs = []
    item_std_pool = []  # 汇总所有题目的 std，用于分布可视化

    for coef_str, layer_dict in data.get("scores", {}).items():
        for layer_str, result in layer_dict.items():
            if not isinstance(result, dict) or result is None:
                continue
            overall_consistency = result.get("overall_consistency", {})
            mean_std = overall_consistency.get("mean_std")
            mean_cv = overall_consistency.get("mean_cv")
            # 标记组合：promptX 或 c{coef}_l{layer}
            if coef_str.startswith("prompt"):
                label = coef_str
            else:
                label = f"c{coef_str}_l{layer_str}" if layer_str != "-1" else f"c{coef_str}"
            combo_labels.append(label)
            mean_stds.append(mean_std)
            mean_cvs.append(mean_cv)

            # 汇总 item-level std
            for item_c in result.get("item_consistency", []) or []:
                if item_c and item_c.get("std") is not None:
                    item_std_pool.append(item_c.get("std"))

    if not combo_labels:
        logger.warning(f"特质 {trait} 未找到稳定性指标，跳过绘图")
        return

    # 1) 条形图：各参数组合的 mean_std
    plt.figure(figsize=(12, 6))
    x_pos = np.arange(len(combo_labels))
    plt.bar(x_pos, mean_stds, color="#1f77b4", alpha=0.85)
    plt.xticks(x_pos, combo_labels, rotation=45, ha="right")
    plt.ylabel("Mean Std (Lower = More Stable)", fontsize=12)
    plt.title(f"{trait} Stability - Mean Std per Combo (n={n_samples})", fontsize=14)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    std_bar_path = os.path.join(output_dir, f"{trait}_stability_std_bar_n{n_samples}.png")
    plt.tight_layout()
    plt.savefig(std_bar_path, dpi=300)
    logger.info(f"Saved stability std bar chart to {std_bar_path}")

    # 2) 条形图：各参数组合的 mean_cv
    plt.figure(figsize=(12, 6))
    plt.bar(x_pos, mean_cvs, color="#ff7f0e", alpha=0.85)
    plt.xticks(x_pos, combo_labels, rotation=45, ha="right")
    plt.ylabel("Mean CV% (Lower = More Stable)", fontsize=12)
    plt.title(f"{trait} Stability - Mean CV% per Combo (n={n_samples})", fontsize=14)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    cv_bar_path = os.path.join(output_dir, f"{trait}_stability_cv_bar_n{n_samples}.png")
    plt.tight_layout()
    plt.savefig(cv_bar_path, dpi=300)
    logger.info(f"Saved stability CV bar chart to {cv_bar_path}")

    # 3) 箱线图：题目层面的 std 分布，直观查看离群波动
    if item_std_pool:
        plt.figure(figsize=(8, 6))
        plt.boxplot(item_std_pool, vert=True, patch_artist=True, boxprops=dict(facecolor="#8c564b", alpha=0.6))
        plt.ylabel("Item-level Std", fontsize=12)
        plt.title(f"{trait} Item Std Distribution (n={n_samples})", fontsize=14)
        plt.grid(axis="y", linestyle="--", alpha=0.4)
        box_path = os.path.join(output_dir, f"{trait}_item_std_box_n{n_samples}.png")
        plt.tight_layout()
        plt.savefig(box_path, dpi=300)
        logger.info(f"Saved item-level std boxplot to {box_path}")

    if show_plots:
        plt.show()
    else:
        plt.close('all')


def compare_stability_and_plot(
    all_results_pos: Dict[str, Dict],
    all_results_plain_vec: Dict[str, Dict],
    output_dir: str = "outputs/figures/prompt_robustness",
    persona_type: str = "pos"
):
    """
    对比两组的稳定性，报告 SD/CV，并绘制小提琴图。
    
    参数:
        all_results_pos: 组1（persona提示词）结果
        all_results_plain_vec: 组2（plain+向量）结果
        output_dir: 输出目录
        persona_type: 组1提示词类型（pos/neg/mid）
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 汇总数据
    summary_lines = []
    summary_lines.append("\n" + "="*80)
    summary_lines.append(f"稳定性对比报告：{persona_type}提示词组 vs plain提示词+向量组")
    summary_lines.append("="*80)
    
    trait_list = sorted(set(all_results_pos.keys()) | set(all_results_plain_vec.keys()))
    
    pos_all_stds = []
    pos_all_cvs = []
    plain_vec_all_stds = []
    plain_vec_all_cvs = []
    
    # 用于小提琴图：每个特质的5个分数
    pos_scores_by_trait = {}
    plain_vec_scores_by_trait = {}
    
    for trait in trait_list:
        # 组1：pos提示词
        pos_result = all_results_pos.get(trait)
        pos_consistency = None
        pos_scores = []
        if pos_result and pos_result.get("prompt_level_consistency"):
            pos_consistency = pos_result["prompt_level_consistency"]
            # 提取5个平均分
            for prompt_key, layer_dict in pos_result.get("scores", {}).items():
                for layer_str, result_dict in layer_dict.items():
                    if result_dict and result_dict.get("avg_score") is not None:
                        pos_scores.append(result_dict["avg_score"])
        
        # 组2：plain+向量
        plain_vec_result = all_results_plain_vec.get(trait)
        plain_vec_consistency = None
        plain_vec_scores = []
        if plain_vec_result and plain_vec_result.get("prompt_level_consistency"):
            plain_vec_consistency = plain_vec_result["prompt_level_consistency"]
            # 提取5个平均分
            for prompt_key, layer_dict in plain_vec_result.get("scores", {}).items():
                for layer_str, result_dict in layer_dict.items():
                    if result_dict and result_dict.get("avg_score") is not None:
                        plain_vec_scores.append(result_dict["avg_score"])
        
        pos_scores_by_trait[trait] = pos_scores
        plain_vec_scores_by_trait[trait] = plain_vec_scores
        
        # 记录
        pos_std = pos_consistency.get("std") if pos_consistency else None
        pos_cv = pos_consistency.get("cv") if pos_consistency else None
        plain_std = plain_vec_consistency.get("std") if plain_vec_consistency else None
        plain_cv = plain_vec_consistency.get("cv") if plain_vec_consistency else None
        
        if pos_std is not None:
            pos_all_stds.append(pos_std)
        if pos_cv is not None:
            pos_all_cvs.append(pos_cv)
        if plain_std is not None:
            plain_vec_all_stds.append(plain_std)
        if plain_cv is not None:
            plain_vec_all_cvs.append(plain_cv)
        
        summary_lines.append(f"\n{trait}:")
        pos_std_str = f"{pos_std:.3f}" if pos_std is not None else "N/A"
        pos_cv_str = f"{pos_cv:.2f}" if pos_cv is not None else "N/A"
        plain_std_str = f"{plain_std:.3f}" if plain_std is not None else "N/A"
        plain_cv_str = f"{plain_cv:.2f}" if plain_cv is not None else "N/A"
        summary_lines.append(f"  组1 ({persona_type}提示词):         SD={pos_std_str}, CV={pos_cv_str}%")
        summary_lines.append(f"  组2 (plain+向量):        SD={plain_std_str}, CV={plain_cv_str}%")
        if pos_std is not None and plain_std is not None:
            more_stable = f"组1 ({persona_type})" if pos_std < plain_std else "组2 (plain+vec)"
            summary_lines.append(f"  更稳定: {more_stable}")
    
    # 整体统计
    summary_lines.append("\n" + "="*80)
    summary_lines.append("整体统计:")
    summary_lines.append(f"  组1 ({persona_type}提示词):         平均SD={np.mean(pos_all_stds):.3f}, 平均CV={np.mean(pos_all_cvs):.2f}%")
    summary_lines.append(f"  组2 (plain+向量):        平均SD={np.mean(plain_vec_all_stds):.3f}, 平均CV={np.mean(plain_vec_all_cvs):.2f}%")
    overall_more_stable = f"组1 ({persona_type}提示词)" if np.mean(pos_all_stds) < np.mean(plain_vec_all_stds) else "组2 (plain+向量)"
    summary_lines.append(f"  整体更稳定: {overall_more_stable}")
    summary_lines.append("="*80)
    
    # 打印到日志
    for line in summary_lines:
        logger.info(line)
    
    # 保存到文件
    report_path = os.path.join(output_dir, f"stability_comparison_{persona_type}_vs_vector_report.txt")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(summary_lines))
    logger.info(f"Saved stability comparison report to {report_path}")
    
    # 绘制小提琴图：对比两组所有特质的得分分布
    import matplotlib.pyplot as plt
    
    # 汇总所有分数
    all_pos_scores = []
    all_plain_vec_scores = []
    for trait in trait_list:
        all_pos_scores.extend(pos_scores_by_trait.get(trait, []))
        all_plain_vec_scores.extend(plain_vec_scores_by_trait.get(trait, []))
    
    fig, ax = plt.subplots(figsize=(10, 6))
    parts = ax.violinplot([all_pos_scores, all_plain_vec_scores], 
                          positions=[1, 2], 
                          showmeans=True, 
                          showmedians=True)
    
    # 颜色设置
    for pc in parts['bodies']:
        pc.set_facecolor('#8dd3c7')
        pc.set_alpha(0.7)
    
    ax.set_xticks([1, 2])
    ax.set_xticklabels([f'{persona_type.capitalize()} Prompts\n(Group 1)', 'Plain+Vector\n(Group 2)'])
    ax.set_ylabel('YSQ Scale Score', fontsize=12)
    ax.set_title(f'Score Distribution Comparison: {persona_type.capitalize()} Prompts vs Plain+Vector', fontsize=14)
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    
    violin_path = os.path.join(output_dir, f"stability_violin_{persona_type}_vs_vector.png")
    plt.tight_layout()
    plt.savefig(violin_path, dpi=300)
    logger.info(f"Saved violin plot to {violin_path}")
    plt.close()


def main_plot(
    trait_list: List[str] = None,
    coef_values: List[float] = [0.5, 1.0, 1.5, 2.0, 2.5],
    layer_values: List[int] = [1, 5, 10, 15, 20, 25, 28],
    n_samples: int = 5,
    model: str = "Qwen/Qwen2.5-7B-Instruct",
    output_dir: str = "outputs/figures/prompt_robustness",
    cache_dir: str = "outputs/prompt_robustness",
    force_reevaluate: bool = False,
    vector_type: str = "response_avg",
    steering_type: str = "all",
    use_best_result: bool = False,
    best_data_dir: str = "data/ysq_data/parameter_grid",
    use_prompt_control: bool = False,
    prompt_version: str = "extract",
    persona_instruction_type: Optional[str] = None,
    assistant_name: Optional[str] = None,
    max_prompts: int = 5,
    # 新增：两组对比模式
    compare_mode: bool = False,
    coef: Optional[float] = None,
    layer: Optional[int] = None
):
    """
    主函数，对指定特质进行参数评估（多次采样）并绘制趋势图和一致性分析图
    
    新增模式：
        compare_mode: 启用两组对比实验
            - 组1：pos提示词（无向量）
            - 组2：plain提示词+向量（coef/layer可指定或用best）
        coef: 向量系数（在compare_mode下用于组2）
        layer: 向量层（在compare_mode下用于组2）
    """
    os.makedirs(output_dir, exist_ok=True)
    if trait_list is None:
        trait_list = ['Abandonment', 'Approval_Seeking', 'Defectiveness', 'Dependence', 'Emotional_Deprivation', 
                         'Emotional_Inhibition', 'Enmeshment', 'Entitlement', 'Failure_to_Achieve', 
                         'Insufficient_Self-Control', 'Mistrust_or_Abuse', 'Self-Punitiveness', 
                         'Self-Sacrifice', 'Social_Isolation', 'Subjugation', 'Unrelenting_Standards', 
                         'Vulnerability_to_Harm', 'Pessimism']

    logger.info(f"处理以下特质: {trait_list}")

    # 统一初始化结果容器，避免分支异常时未定义
    all_results: Dict[str, Dict] = {}

    # 如果指定了强制重新评估，则删除缓存文件
    if force_reevaluate and cache_dir:
        for trait in trait_list:
            cache_file = os.path.join(cache_dir, f"{trait}_data_n{n_samples}.json")
            if os.path.exists(cache_file):
                os.remove(cache_file)
                logger.info(f"Removed cache file for trait '{trait}'")
    
    # === 新增：两组对比模式 ===
    if compare_mode:
        logger.info("="*80)
        logger.info("启用两组对比模式：组1(pos提示词) vs 组2(plain+向量)")
        logger.info("="*80)
        
        # 强制重新评估：清除两组的缓存
        effective_persona_type = persona_instruction_type or "pos"
        if force_reevaluate and cache_dir:
            logger.info("强制重新评估，清除缓存文件...")
            for trait in trait_list:
                # 组1缓存
                cache_file_pos = os.path.join(cache_dir, f"{trait}_prompt_{effective_persona_type}_n1_m{max_prompts}.json")
                if os.path.exists(cache_file_pos):
                    os.remove(cache_file_pos)
                    logger.info(f"Removed cache: {cache_file_pos}")
                
                # 组2缓存：需要根据是否 use_best_result 来确定参数
                if use_best_result:
                    # 暂时无法预知每个 trait 的 best 参数，跳过精确删除，稍后在循环中处理
                    pass
                elif coef is not None and layer is not None:
                    cache_file_plain = os.path.join(cache_dir, f"{trait}_plainvec_plain_c{coef}_l{layer}_n{max_prompts}.json")
                    if os.path.exists(cache_file_plain):
                        os.remove(cache_file_plain)
                        logger.info(f"Removed cache: {cache_file_plain}")
         # 组1：persona提示词
        logger.info(f"\n开始评估组1：{effective_persona_type}提示词（无向量）")
        all_results_pos = {}
        for trait in trait_list:
            logger.info(f"组1 评估特质 '{trait}'")
            try:
                result = evaluate_trait_with_prompt_consistency(
                    trait=trait,
                    n_samples=1,  # 每个提示词单次采样
                    model=model,
                    cache_dir=cache_dir,
                    steering_type="response",
                    version=prompt_version,
                    persona_instruction_type=effective_persona_type,
                    assistant_name=assistant_name,
                    max_prompts=max_prompts
                )
                all_results_pos[trait] = result
            except Exception as e:
                logger.error(f"组1评估特质 {trait} 时出错: {e}")
                all_results_pos[trait] = None
        
        # 组2：plain+向量
        logger.info("\n开始评估组2：plain提示词+向量")
        
        # 确定向量参数
        if use_best_result:
            logger.info(f"组2使用最佳参数模式，来源目录: {best_data_dir}")
            best_params = find_best_parameters(best_data_dir, trait_list)
        else:
            if coef is None or layer is None:
                raise ValueError("compare_mode下，需指定 --coef 和 --layer，或启用 --use_best_result")
            logger.info(f"组2使用固定参数: coef={coef}, layer={layer}")
            best_params = None
        
        all_results_plain_vec = {}
        for trait in trait_list:
            logger.info(f"组2 评估特质 '{trait}'")
            try:
                if use_best_result and best_params and trait in best_params:
                    best_coef, best_layer, _ = best_params[trait]
                else:
                    best_coef, best_layer = coef, layer
                
                # 强制重新评估时删除该 trait 的组2缓存（use_best_result 模式下参数已知）
                if force_reevaluate and cache_dir:
                    cache_file_plain = os.path.join(cache_dir, f"{trait}_plainvec_plain_c{best_coef}_l{best_layer}_n{max_prompts}.json")
                    if os.path.exists(cache_file_plain):
                        os.remove(cache_file_plain)
                        logger.info(f"Removed cache: {cache_file_plain}")
                
                result = evaluate_trait_with_plain_vector_consistency(
                    trait=trait,
                    coef=best_coef,
                    layer=best_layer,
                    n_prompts=max_prompts,
                    model=model,
                    cache_dir=cache_dir,
                    steering_type=steering_type
                )
                all_results_plain_vec[trait] = result
            except Exception as e:
                logger.error(f"组2评估特质 {trait} 时出错: {e}")
                all_results_plain_vec[trait] = None
        
        # 对比与可视化
        compare_stability_and_plot(all_results_pos, all_results_plain_vec, output_dir, persona_type=effective_persona_type)
        
        logger.info("\n两组对比评估完成！")
        return
    
    # === 原有模式 ===
    # 分支：提示词控制模式（优先于最佳参数模式）
    if use_prompt_control:
        logger.info(f"使用提示词控制模式 (n_samples={n_samples}), version={prompt_version}, persona_type={persona_instruction_type}")
        all_results = {}
        # 如果强制重新评估，删除 prompt 缓存
        if force_reevaluate and cache_dir:
            for trait in trait_list:
                cache_file = os.path.join(cache_dir, f"{trait}_prompt_{persona_instruction_type or 'pos'}_n{n_samples}_m{max_prompts}.json")
                if os.path.exists(cache_file):
                    os.remove(cache_file)
                    logger.info(f"Removed prompt cache for trait '{trait}'")

        for trait in trait_list:
            logger.info(f"为特质 '{trait}' 执行提示词一致性评估")
            try:
                result = evaluate_trait_with_prompt_consistency(
                    trait=trait,
                    n_samples=n_samples,
                    model=model,
                    cache_dir=cache_dir,
                    steering_type="response",
                    version=prompt_version,
                    persona_instruction_type=persona_instruction_type,
                    assistant_name=assistant_name,
                    max_prompts=max_prompts
                )
                all_results[trait] = result
            except Exception as e:
                logger.error(f"提示词模式评估特质 {trait} 时出错: {e}")
                all_results[trait] = None

    # 分支：是否使用每个特质的最佳参数
    elif use_best_result:
        logger.info(f"使用最佳参数模式，来源目录: {best_data_dir}")
        best_params = find_best_parameters(best_data_dir, trait_list)

        for trait in trait_list:
            logger.info(f"为特质 '{trait}' 执行一致性评估 (最佳参数)")
            try:
                if trait in best_params:
                    best_coef, best_layer, best_avg = best_params[trait]
                    logger.info(f"{trait}: 使用最佳参数 coef={best_coef}, layer={best_layer} (avg_score={best_avg:.3f})")
                    result = evaluate_trait_with_consistency(
                        trait=trait,
                        coef_values=[best_coef],
                        layer_values=[best_layer],
                        n_samples=n_samples,
                        model=model,
                        cache_dir=cache_dir,
                        steering_type=steering_type
                    )
                    all_results[trait] = result
                else:
                    logger.warning(f"跳过特质 '{trait}'，未找到最佳参数")
                    all_results[trait] = None
            except Exception as e:
                logger.error(f"评估特质 {trait} (最佳参数) 时出错: {e}")
                all_results[trait] = None
    else:
        # 使用原有的全组合批量评估模式
        logger.info(f"使用多次采样评估模式 (n_samples={n_samples}), 向量类型: {vector_type}, steering类型: {steering_type}")
        all_results = evaluate_all_traits_batch_with_consistency(
            trait_list=trait_list,
            coef_values=coef_values,
            layer_values=layer_values,
            n_samples=n_samples,
            model=model,
            cache_dir=cache_dir,
            vector_type=vector_type,
            steering_type=steering_type
        )
    
    # 绘制每个特质的图表，并汇总一致性概览
    summary_lines = []
    for trait in trait_list:
        logger.info(f"绘制特质 '{trait}' 的一致性分析图")
        try:
            trait_result = all_results.get(trait)
            if trait_result is not None:
                plot_consistency_analysis(trait_result, output_dir=output_dir)
                # 汇总该特质的各参数稳定性指标
                per_combo = []
                for coef_str, layer_dict in trait_result.get("scores", {}).items():
                    for layer_str, result in layer_dict.items():
                        if isinstance(result, dict) and result is not None:
                            oc = result.get("overall_consistency", {})
                            mean_std = oc.get("mean_std")
                            mean_cv = oc.get("mean_cv")
                            label = f"c{coef_str}_l{layer_str}" if layer_str != "-1" else f"c{coef_str}"
                            per_combo.append((label, mean_std, mean_cv))
                if per_combo:
                    # 取 mean_std 最低的组合代表稳定性最佳
                    best = sorted([p for p in per_combo if p[1] is not None], key=lambda x: x[1])
                    if best:
                        best_label, best_std, best_cv = best[0]
                        best_cv_str = f"{best_cv:.3f}" if best_cv is not None else "nan"
                        summary_lines.append(f"{trait}: best {best_label} -> mean_std={best_std:.3f}, mean_cv={best_cv_str}")
            else:
                logger.warning(f"特质 '{trait}' 的评估结果为空，跳过绘图与汇总")
        except Exception as e:
            logger.error(f"Error plotting trait '{trait}': {e}")

    if summary_lines:
        logger.info("一致性概览（按 mean_std 最低排序）:")
        for line in summary_lines:
            logger.info(line)


if __name__ == "__main__":
    import fire
    
    # 使用Fire库支持命令行参数
    fire.Fire(main_plot)
