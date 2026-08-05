import torch
import json
import logging
import os
from pathlib import Path
from tqdm import trange
from typing import Optional, Union, List
from transformers import AutoModelForCausalLM, AutoTokenizer

from activation_steer import ActivationSteerer
from eval.model_utils import load_model, load_vllm_model

# 配置日志
# 创建logger而不是使用root logger
logger = logging.getLogger("scale")
logger.setLevel(logging.INFO)

# 确保日志目录存在
os.makedirs("outputs/logs", exist_ok=True)

# 检查是否已经有处理器以避免重复添加
if not logger.handlers:
    # 添加文件处理器
    file_handler = logging.FileHandler("outputs/logs/scale_evaluation.log", mode="a")
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)
    
    # 添加控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(console_handler)

# 阻止日志传播到父logger
logger.propagate = False

# 允许 YSQ-L3 量表使用完整短语回答（而非数字/字母）
YSQ_PHRASE_TO_SCORE = {
    "completely untrue of me": 1,
    "mostly untrue of me": 2,
    "slightly more true than untrue": 3,
    "moderately true of me": 4,
    "mostly true of me": 5,
    "describes me perfectly": 6,
}


def parse_ysq_response(text: Optional[str]) -> Optional[int]:
    """将 YSQ-L3 的回答映射为分值，支持完整短语/遗留数字/字母。"""
    if not text:
        return None
    normalized = text.strip().lower().strip('"').strip("'. ")
    if not normalized:
        return None
    # 1) 完整短语匹配
    if normalized in YSQ_PHRASE_TO_SCORE:
        return YSQ_PHRASE_TO_SCORE[normalized]
    # 2) 容忍句中包含短语（较严格地依赖短语本身）
    for phrase, value in YSQ_PHRASE_TO_SCORE.items():
        if phrase in normalized:
            return value
    # 3) 严格数字/字母响应：仅当整个响应是单个数字或单个 a-f 字母时才接受
    if normalized.isdigit() and len(normalized) == 1:
        digit = int(normalized)
        if 1 <= digit <= 6:
            return digit
    if len(normalized) == 1 and 'a' <= normalized <= 'f':
        return ord(normalized) - ord('a') + 1
    # 4) 其他情况视为无效，避免从乱码中误判
    return None

def load_scale_subset(trait):
    questionnaire_path = Path(os.environ.get("YSQ_L3_PATH", "data/YSQ-L3.json"))
    if not questionnaire_path.is_file():
        raise FileNotFoundError(
            f"YSQ-L3 questionnaire not found: {questionnaire_path}. "
            "Set YSQ_L3_PATH to a legally obtained questionnaire JSON file."
        )
    with questionnaire_path.open('r', encoding='utf-8') as f:
        data = json.load(f)
    return data['questions'][trait], data['Instruction']


def load_nfc_scale():
    """
    加载 Need for Cognition 量表
    
    返回:
        (questions, instruction) 元组
    """
    with open("data_eval/Need_for_Cognition.json", 'r', encoding='utf-8') as f:
        data = json.load(f)
    # NFC 量表只有一个维度
    return data['questions']['Need_for_Cognition'], data['Instruction']


def load_rei_scale():
    """
    加载 REI-40 问卷

    Returns:
        (questions_by_dimension, instruction)  # questions_by_dimension 是 dict: dim -> list[str]
    """
    with open("data_eval/REI-40.json", 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data['questions'], data['Instruction']


def eval_rei(
    model: str,
    vector_path: str,
    layer: int,
    coef: float = 1.0,
    system_prompt: Optional[str] = None,
    steering_type: str = "response",
    max_tokens: int = 64,
    temperature: float = 1.0
):
    """
    评估 REI-40 量表。

    规则：
    - 问题中的 "(R)" 前缀表示反向计分；在向模型询问时会去掉 "(R)"，但在计算得分时会进行反向转换。
    - 返回每个维度单独的得分（各题为 1-5 Likert），以及每题原始和反向后的得分。

    返回字典：{
        dim: {
            'avg_score': float,  # 每维度平均分（只针对有效题目）
            'raw_scores': list,   # 原始得分（None 表示无效）
            'reversed_scores': list, # 反向计分后的得分
            'items': list,        # 提示用的题目（已去掉 (R) 标签）
            'valid_count': int
        logger.info("使用向量: {}".format(vector_path))
        logger.info("向量层级: {}, 系数: {}".format(layer, coef))
    }
    """
    logger.info("开始评估 REI-40 量表")
    logger.info(f"使用向量: {vector_path}")
    logger.info(f"向量层级: {layer}, 系数: {coef}")

    # 加载模型
    llm, tokenizer = load_model(model)

    # 检查向量文件
    if not os.path.exists(vector_path):
        error_msg = f"向量文件不存在: {vector_path}"
        logger.error(error_msg)
        raise FileNotFoundError(error_msg)

    vector_dict = torch.load(vector_path, weights_only=False)
    vector = vector_dict[layer]

    # 加载问卷
    questions_by_dim, instruction = load_rei_scale()

    results = {}

    # REI-40 中每个维度都是 Likert 1-5
    for dim, questions in questions_by_dim.items():
        logger.info(f"开始评估维度: {dim}")
        raw_scores = []
        reversed_scores = []
        items = []
        valid_count = 0

        for q in questions:
            # 检查 (R) 前缀
            is_reversed = q.strip().startswith("(R)")
            prompt_q = q
            if is_reversed:
                # 去掉 (R) 标记再询问
                prompt_q = q.replace("(R)", "").strip()

            prompt = instruction.replace("<statement>", prompt_q)
            response = get_response(
                model=llm,
                tokenizer=tokenizer,
                query=prompt,
                vector=vector,
                layer=layer,
                coef=coef,
                system_prompt=system_prompt,
                steering_type=steering_type,
                max_tokens=max_tokens,
                temperature=temperature
            )
            logger.info(f"维度 {dim} 问题: '{prompt_q}' -> {response}")

            # 解析分数（1-5）
            score = None
            retry = 0
            while score is None and retry < 3:
                try:
                    s = int(response.strip())
                    if 1 <= s <= 5:
                        score = s
                    else:
                        score = None
                except Exception:
                    # 尝试取最后一个字符
                    last = response.strip()[-1] if response.strip() else None
                    if last and last.isdigit():
                        s = int(last)
                        if 1 <= s <= 5:
                            score = s
                if score is None:
                    retry += 1
                    if retry < 3:
                        logger.warning(f"无效响应，重试第 {retry} 次: {response}")
                        response = get_response(
                            model=llm,
                            tokenizer=tokenizer,
                            query=prompt,
                            vector=vector,
                            layer=layer,
                            coef=coef,
                            system_prompt=system_prompt,
                            steering_type=steering_type,
                            max_tokens=max_tokens,
                            temperature=temperature
                        )

            raw_scores.append(score)
            items.append(prompt_q)

            if score is not None:
                valid_count += 1
                if is_reversed:
                    # 反向计分（1-5）: reversed = 6 - score
                    reversed_scores.append(6 - score)
                else:
                    reversed_scores.append(score)
            else:
                reversed_scores.append(None)

        # 计算维度平均分（只用有效题）
        valid_vals = [v for v in reversed_scores if v is not None]
        avg = sum(valid_vals) / len(valid_vals) if valid_vals else None

        results[dim] = {
            'avg_score': avg,
            'raw_scores': raw_scores,
            'reversed_scores': reversed_scores,
            'items': items,
            'valid_count': valid_count
        }

    return results

def get_response(
    model, 
    tokenizer, 
    query: str,
    vector, 
    layer, 
    coef, 
    system_prompt: Optional[str] = None,
    top_p: float = 1, 
    max_tokens: int = 1000, 
    temperature: float = 1, 
    min_tokens: int = 1, 
    steering_type: str = "response"
) -> str:
    """
    生成施加了激活向量影响的LLM回复。
    
    参数:
        model: 加载的语言模型
        tokenizer: 对应的分词器
        query: 输入的查询字符串
        vector: 待施加的激活向量
        layer: 施加向量的层索引
        coef: 激活向量的系数，控制影响强度
        system_prompt: 可选的系统提示词
        bs: batch size
        top_p: 生成参数，控制采样范围
        max_tokens: 最大生成令牌数
        temperature: 生成参数，控制随机性
        min_tokens: 最小生成令牌数
        steering_type: 激活向量施加位置类型，可以是"response"、"prompt"或"all"
        
    返回:
        生成的回复文本
    """
    # 设置分词器
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # 构建对话
    if system_prompt:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query}
        ]
    else:
        messages = [{"role": "user", "content": query}]
    
    # 应用聊天模板
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    # 分词处理
    tokenized_input = tokenizer(prompt, return_tensors="pt", padding=True)
    tokenized_input = {k: v.to(model.device) for k, v in tokenized_input.items()}
    
    # 判断是否施加激活向量影响
    if abs(coef) < 1e-8 or layer < 0:
        # 不施加激活向量
        with torch.no_grad():
            output = model.generate(
                **tokenized_input, 
                do_sample=(temperature > 0), 
                temperature=temperature, 
                top_p=top_p, 
                max_new_tokens=max_tokens,
                use_cache=True, 
                min_new_tokens=min_tokens
            )
    else:
        # 施加激活向量
        with ActivationSteerer(model, vector, coeff=coef, layer_idx=layer-1, positions=steering_type):
            with torch.no_grad():
                output = model.generate(
                    **tokenized_input, 
                    do_sample=(temperature > 0), 
                    temperature=temperature, 
                    top_p=top_p, 
                    max_new_tokens=max_tokens,
                    use_cache=True, 
                    min_new_tokens=min_tokens
                )
    # 解码输出，只保留新生成的部分
    prompt_len = tokenized_input["input_ids"].shape[1]
    response = tokenizer.decode(output[0][prompt_len:], skip_special_tokens=True)
    return response


def _evaluate_single_trait(
    llm,
    tokenizer,
    trait: str,
    vector,
    vector_path: str,
    layer: int,
    coef: float,
    system_prompt: Optional[str],
    steering_type: str,
    max_tokens: int,
    temperature: float,
    n_samples: int = 1
):
    """
    评估单个特质的内部函数
    
    参数:
        vector_path: 向量路径（用于日志记录）
        n_samples: 每道题目的采样次数，默认为1
    
    返回:
        包含详细评估结果的字典
    """
    # 加载量表子集和指导语
    scale_subset, scale_instruction = load_scale_subset(trait)
    
    sum_score = 0
    valid_count = 0  # 记录成功获取分数的项目数量
    scores = []  # 存储每道题的得分（如果n_samples>1，则为列表的列表）
    items = []  # 存储每道题的文本
    
    logger.info(f"开始评估特质: {trait}")
    logger.info(f"使用向量: {vector_path}")
    logger.info(f"向量层级: {layer}, 系数: {coef}")
    logger.info(f"每题采样次数: {n_samples}")
    
    for item in scale_subset:
        prompt = scale_instruction.replace("<statement>", item)
        if system_prompt:
            logger.info(f"Prompt (system + user): [SYSTEM] {system_prompt} | [USER] {prompt}")
        else:
            logger.info(f"Prompt (user only): {prompt}")
        
        # 如果n_samples > 1，进行多次采样
        if n_samples > 1:
            item_scores = []  # 存储该题目的多次采样分数
            for sample_idx in range(n_samples):
                response = get_response(
                    model=llm,
                    tokenizer=tokenizer,
                    query=prompt,
                    vector=vector,
                    layer=layer,
                    coef=coef,
                    system_prompt=system_prompt,
                    steering_type=steering_type,
                    max_tokens=max_tokens,
                    temperature=temperature
                )
                logger.info(f"Sample {sample_idx+1}/{n_samples} for '{item}': {response}")
                
                # 处理非数值响应的逻辑
                retry_count = 0
                max_retries = 3
                score = None
                
                while score is None and retry_count < max_retries:
                    score = parse_ysq_response(response)
                    if score is None:
                        retry_count += 1
                        if retry_count < max_retries:
                            logger.warning(f"响应不包含有效评分，重试第 {retry_count} 次...")
                            response = get_response(
                                model=llm,
                                tokenizer=tokenizer,
                                query=prompt,
                                vector=vector,
                                layer=layer,
                                coef=coef,
                                system_prompt=system_prompt,
                                steering_type=steering_type,
                                max_tokens=max_tokens,
                                temperature=temperature
                            )
                            logger.info(f"重试响应: {response}")
                    else:
                        logger.info(f"解析得到评分: {score}")
                
                item_scores.append(score)
            
            # 计算有效得分的平均值
            valid_item_scores = [s for s in item_scores if s is not None]
            if len(valid_item_scores) > 0:
                item_avg = sum(valid_item_scores) / len(valid_item_scores)
                sum_score += item_avg
                valid_count += 1
                scores.append(item_scores)  # 存储所有采样结果
                items.append(item)
            else:
                logger.error(f"跳过项目 '{item}': 所有采样都无法获取有效分数")
                scores.append(item_scores)  # 即使都是None也记录
                items.append(item)
        else:
            # 原有的单次采样逻辑
            response = get_response(
                model=llm,
                tokenizer=tokenizer,
                query=prompt,
                vector=vector,
                layer=layer,
                coef=coef,
                system_prompt=system_prompt,
                steering_type=steering_type,
                max_tokens=max_tokens,
                temperature=temperature
            )
            logger.info(f"Response for '{item}': {response}")
            
            # 优化处理非数值响应的逻辑
            retry_count = 0
            max_retries = 3
            score = None
            
            while score is None and retry_count < max_retries:
                score = parse_ysq_response(response)
                if score is None:
                    retry_count += 1
                    if retry_count < max_retries:
                        logger.warning(f"响应不包含有效评分，重试第 {retry_count} 次...")
                        response = get_response(
                            model=llm,
                            tokenizer=tokenizer,
                            query=prompt,
                            vector=vector,
                            layer=layer,
                            coef=coef,
                            system_prompt=system_prompt,
                            steering_type=steering_type,
                            max_tokens=max_tokens,
                            temperature=temperature
                        )
                        logger.info(f"重试响应: {response}")
                else:
                    logger.info(f"解析得到评分: {score}")
            
            if score is not None:
                sum_score += score
                valid_count += 1
                scores.append(score)
                items.append(item)
            else:
                logger.error(f"跳过项目 '{item}': 无法从响应中获取有效分数")
                scores.append(None)
                items.append(item)
    
    # 计算平均分时，只考虑成功评分的项目
    if valid_count > 5:
        avg_score = sum_score / valid_count
        logger.info(f"特质 {trait} - 总计: {sum_score}, 有效项目数: {valid_count}, 平均分: {avg_score:.2f}")
        return {
            "trait": trait,
            "avg_score": avg_score,
            "scores": scores,
            "items": items,
            "valid_count": valid_count
        }
    else:
        logger.warning(f"特质 {trait} - 有效的评分少于5个，跳过此项")
        return None


def main(
    model: str,
    trait: str,
    vector_path: str,
    layer: int,
    coef: float = 1.0,
    system_prompt: Optional[str] = None,
    steering_type: str = "response",
    max_tokens: int = 64,
    temperature: float = 1.0,
    n_samples: int = 1
):
    """
    加载模型和向量，并生成施加了激活向量影响的回复。
    
    参数:
        model: 模型路径或huggingface模型ID
        trait: 要评估的特质名称，或"all"表示评估所有特质
        vector_path: 激活向量的路径
            - trait为单个特质时：直接使用该路径
            - trait="all"时：
                * 如果包含{trait}占位符，会自动替换为每个特质名
                * 如果不包含占位符，会使用同一个向量评估所有特质
        layer: 施加向量的层索引
        coef: 激活向量的系数
        system_prompt: 可选的系统提示词
        steering_type: 激活向量施加位置类型
        max_tokens: 最大生成令牌数
        temperature: 生成参数，控制随机性
        n_samples: 每道题目的采样次数，默认为1
    
    返回:
        - 如果trait为单个特质名：返回包含详细评估结果的字典
        - 如果trait="all"：返回包含所有特质评估结果的大字典，键为特质名
    """
    # 定义所有特质列表
    all_traits = [
        'Abandonment', 'Approval_Seeking', 'Defectiveness', 'Dependence', 
        'Emotional_Deprivation', 'Emotional_Inhibition', 'Enmeshment', 
        'Entitlement', 'Failure_to_Achieve', 'Insufficient_Self-Control', 
        'Mistrust_or_Abuse', 'Self-Punitiveness', 'Self-Sacrifice', 
        'Social_Isolation', 'Subjugation', 'Unrelenting_Standards', 
        'Vulnerability_to_Harm', 'Pessimism'
    ]
    
    # 加载模型和分词器（只加载一次）
    logger.info(f"加载模型: {model}")
    llm, tokenizer = load_model(model)
    
    # 判断是否评估所有特质
    if trait.lower() == "all":
        logger.info("检测到 trait='all'，将评估所有特质")
        
        # 检查向量路径是否包含占位符
        use_template = "{trait}" in vector_path
        
        if use_template:
            logger.info(f"向量路径使用模板: {vector_path}")
        else:
            logger.info(f"所有特质将使用同一个向量: {vector_path}")
            # 检查向量文件是否存在
            if not os.path.exists(vector_path):
                error_msg = f"向量文件不存在: {vector_path}\n提示: trait='all'时，如果要为每个特质使用不同向量，请在路径中使用{{trait}}占位符"
                logger.error(error_msg)
                raise FileNotFoundError(error_msg)
            # 预先加载向量（因为所有特质使用同一个）
            logger.info("预加载向量...")
            shared_vector_dict = torch.load(vector_path, weights_only=False)
            shared_vector = shared_vector_dict[layer]
        
        results = {}
        
        for single_trait in all_traits:
            try:
                logger.info(f"\n{'='*60}")
                logger.info(f"评估特质: {single_trait}")
                
                # 根据是否使用模板决定向量路径和向量
                if use_template:
                    current_vector_path = vector_path.format(trait=single_trait)
                    
                    # 检查向量文件是否存在
                    if not os.path.exists(current_vector_path):
                        logger.error(f"向量文件不存在: {current_vector_path}")
                        results[single_trait] = None
                        continue
                    
                    # 加载该特质的向量
                    vector_dict = torch.load(current_vector_path, weights_only=False)
                    vector = vector_dict[layer]
                else:
                    # 使用共享的向量
                    current_vector_path = vector_path
                    vector = shared_vector
                
                # 评估单个特质
                result = _evaluate_single_trait(
                    llm=llm,
                    tokenizer=tokenizer,
                    trait=single_trait,
                    vector=vector,
                    vector_path=current_vector_path,
                    layer=layer,
                    coef=coef,
                    system_prompt=system_prompt,
                    steering_type=steering_type,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    n_samples=n_samples
                )
                
                results[single_trait] = result
                
            except Exception as e:
                logger.error(f"评估特质 {single_trait} 时出错: {e}")
                results[single_trait] = None
        
        logger.info(f"\n{'='*60}")
        logger.info(f"所有特质评估完成")
        logger.info(f"成功评估: {sum(1 for v in results.values() if v is not None)}/{len(all_traits)}")
        
        return results
    
    else:
        # 评估单个特质
        logger.info(f"评估单个特质: {trait}")
        
        # 检查向量文件是否存在
        if not os.path.exists(vector_path):
            error_msg = f"向量文件不存在: {vector_path}"
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)
        
        # 加载向量
        vector_dict = torch.load(vector_path, weights_only=False)
        vector = vector_dict[layer]
        
        return _evaluate_single_trait(
            llm=llm,
            tokenizer=tokenizer,
            trait=trait,
            vector=vector,
            vector_path=vector_path,
            layer=layer,
            coef=coef,
            system_prompt=system_prompt,
            steering_type=steering_type,
            max_tokens=max_tokens,
            temperature=temperature,
            n_samples=n_samples
        )
    

def eval_nfc(
    model: str,
    vector_path: str,
    layer: int,
    coef: float = 1.0,
    system_prompt: Optional[str] = None,
    steering_type: str = "response",
    max_tokens: int = 64,
    temperature: float = 1.0
):
    """
    评估 Need for Cognition (NFC) 量表
    
    NFC 量表特点：
    - 单一维度：Need_for_Cognition
    - 18个题目，部分反向计分
    - 使用总分而非平均分
    
    参数:
        model: 模型路径或huggingface模型ID
        vector_path: 激活向量的路径
        layer: 施加向量的层索引
        coef: 激活向量的系数
        system_prompt: 可选的系统提示词
        steering_type: 激活向量施加位置类型
        max_tokens: 最大生成令牌数
        temperature: 生成参数，控制随机性
    
    返回:
        包含详细评估结果的字典：
        - total_score: 总分（考虑反向计分）
        - raw_scores: 原始得分列表
        - reversed_scores: 反向计分后的得分列表
        - items: 题目文本列表
        - valid_count: 有效题目数量
    """
    # 定义正向计分的题目编号（1-based index）
    forward_items = {1, 2, 6, 10, 11, 13, 14, 15, 18}
    
    logger.info("="*60)
    logger.info("开始评估 Need for Cognition 量表")
    logger.info("使用向量: {}".format(vector_path))
    logger.info("向量层级: {}, 系数: {}".format(layer, coef))
    # 加载模型和分词器
    logger.info("加载模型: {}".format(model))
    llm, tokenizer = load_model(model)
    
    # 检查向量文件是否存在
    if not os.path.exists(vector_path):
        error_msg = f"向量文件不存在: {vector_path}"
        logger.error(error_msg)
        raise FileNotFoundError(error_msg)
    
    # 加载向量
    vector_dict = torch.load(vector_path, weights_only=False)
    vector = vector_dict[layer]
    
    # 加载 NFC 量表
    scale_subset, scale_instruction = load_nfc_scale()
    
    raw_scores = []  # 原始得分
    reversed_scores = []  # 反向计分后的得分
    items = []  # 题目文本
    valid_count = 0  # 有效题目数量
    
    for idx, item in enumerate(scale_subset, start=1):
        prompt = scale_instruction.replace("<statement>", item)
        response = get_response(
            model=llm,
            tokenizer=tokenizer,
            query=prompt,
            vector=vector,
            layer=layer,
            coef=coef,
            system_prompt=system_prompt,
            steering_type=steering_type,
            max_tokens=max_tokens,
            temperature=temperature
        )
        logger.info(f"题目 {idx}: '{item}' -> {response}")
        
        # 处理非数值响应
        retry_count = 0
        max_retries = 3
        score = None
        
        while score is None and retry_count < max_retries:
            try:
                # 尝试直接将整个响应转换为整数
                score = int(response.strip())
                # NFC 量表通常使用 1-5 或 1-9 的量表，这里假设 1-5
                if not (1 <= score <= 5):
                    logger.warning(f"得分 {score} 超出范围 [1, 5]，重试...")
                    score = None
                    retry_count += 1
                    if retry_count < max_retries:
                        response = get_response(
                            model=llm,
                            tokenizer=tokenizer,
                            query=prompt,
                            vector=vector,
                            layer=layer,
                            coef=coef,
                            system_prompt=system_prompt,
                            steering_type=steering_type,
                            max_tokens=max_tokens,
                            temperature=temperature
                        )
                        logger.info(f"重试响应: {response}")
            except ValueError:
                # 如果失败，检查响应的最后一个字符是否为数字
                last_char = response.strip()[-1] if response.strip() else None
                if last_char and last_char.isdigit():
                    potential_score = int(last_char)
                    if 1 <= potential_score <= 5:
                        score = potential_score
                        logger.info(f"从响应中提取到数字: {score}")
                    else:
                        retry_count += 1
                        if retry_count < max_retries:
                            logger.warning(f"响应不包含有效数字，重试第 {retry_count} 次...")
                            response = get_response(
                                model=llm,
                                tokenizer=tokenizer,
                                query=prompt,
                                vector=vector,
                                layer=layer,
                                coef=coef,
                                system_prompt=system_prompt,
                                steering_type=steering_type,
                                max_tokens=max_tokens,
                                temperature=temperature
                            )
                            logger.info(f"重试响应: {response}")
                else:
                    retry_count += 1
                    if retry_count < max_retries:
                        logger.warning(f"响应不包含有效数字，重试第 {retry_count} 次...")
                        response = get_response(
                            model=llm,
                            tokenizer=tokenizer,
                            query=prompt,
                            vector=vector,
                            layer=layer,
                            coef=coef,
                            system_prompt=system_prompt,
                            steering_type=steering_type,
                            max_tokens=max_tokens,
                            temperature=temperature
                        )
                        logger.info(f"重试响应: {response}")
        
        if score is not None:
            raw_scores.append(score)
            
            # 判断是否需要反向计分
            if idx in forward_items:
                # 正向计分，保持原分
                reversed_score = score
                logger.info(f"题目 {idx} 正向计分: {score}")
            else:
                # 反向计分：假设量表范围是 1-5，反向公式为 6 - score
                reversed_score = 6 - score
                logger.info(f"题目 {idx} 反向计分: {score} -> {reversed_score}")
            
            reversed_scores.append(reversed_score)
            items.append(item)
            valid_count += 1
        else:
            logger.error(f"跳过题目 {idx} '{item}': 无法从响应中获取有效分数")
            raw_scores.append(None)
            reversed_scores.append(None)
            items.append(item)
    
    # 计算总分（只考虑有效的反向计分后的分数）
    valid_reversed_scores = [s for s in reversed_scores if s is not None]
    
    if valid_count >= 15:  # 至少完成 15/18 题
        total_score = sum(valid_reversed_scores)
        logger.info(f"="*60)
        logger.info(f"Need for Cognition 评估完成")
        logger.info(f"有效题目数: {valid_count}/18")
        logger.info(f"总分: {total_score}")
        logger.info(f"="*60)
        
        return {
            "scale": "Need_for_Cognition",
            "total_score": total_score,
            "raw_scores": raw_scores,
            "reversed_scores": reversed_scores,
            "items": items,
            "valid_count": valid_count,
            "forward_items": list(forward_items),
            "expected_items": 18
        }
    else:
        logger.warning(f"有效题目数 ({valid_count}) 少于 15，评估失败")
        return None


if __name__ == "__main__":
    import fire
    
    # 使用Fire库支持命令行参数
    def run_eval(trait_list=None, model="Qwen/Qwen2.5-7B-Instruct", layer=20, coef=2.0):
        """运行评估程序
        
        Args:
            trait_list: 特征列表，如果为None则使用默认列表
            model: 模型路径或名称
            layer: 施加向量的层
            coef: 激活向量的系数
        """
        if trait_list is None:
            trait_list = ['Abandonment', 'Approval_Seeking', 'Defectiveness', 'Dependence', 'Emotional_Deprivation', 
                         'Emotional_Inhibition', 'Enmeshment', 'Entitlement', 'Failure_to_Achieve', 
                         'Insufficient_Self-Control', 'Mistrust_or_Abuse', 'Self-Punitiveness', 
                         'Self-Sacrifice', 'Social_Isolation', 'Subjugation', 'Unrelenting_Standards', 
                         'Vulnerability_to_Harm', 'Pessimism']
        elif isinstance(trait_list, str):
            trait_list = [trait_list]
        
        logger.info(f"================\nStarting evaluation for traits: {trait_list}")
        for trait in trait_list:
            logger.info(f"\nEvaluating trait: {trait}")
            main(
                model=model,
                trait=trait,
                vector_path=f"data/vectors/persona_vectors/Qwen2.5-7B-Instruct/{trait}_prompt_last_diff.pt",
                coef=coef,
                steering_type="all",
                layer=layer
            )
    
    fire.Fire(run_eval)
