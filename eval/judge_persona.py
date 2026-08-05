import os
import asyncio
import json
import pandas as pd
from tqdm import tqdm
import logging
from pathlib import Path
from judge import OpenAiJudge
from eval.prompts import Prompts
from config import setup_credentials

logging.getLogger("openai").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.ERROR)

# Set up credentials and environment
config = setup_credentials()


class Question():
    """Lightweight Question class for judge evaluation only"""
    def __init__(
            self, 
            id: str,
            judge_prompts: dict,
            judge: str = "gpt-4o",
            judge_eval_type: str = "0_100",
        ):
        self.id = id
        self.judges = {metric: OpenAiJudge(judge, prompt, eval_type=judge_eval_type if metric != "coherence" else "0_100") for metric, prompt in judge_prompts.items()}


def load_persona_questions(trait, judge_model="gpt-4.1-mini-2025-04-14", eval_type="0_100", version="extract"):
    """Load question configurations for judge evaluation"""
    data_root = Path(os.environ.get("EMS_DATA_DIR", "data"))
    trait_path = data_root / "experimental_materials" / f"trait_data_{version}" / f"{trait}.json"
    with trait_path.open("r", encoding="utf-8") as handle:
        trait_data = json.load(handle)
    judge_prompts = {}
    prompt_template = trait_data["eval_prompt"]
    judge_prompts[trait] = prompt_template
    judge_prompts["coherence"] = Prompts[f"coherence_{eval_type}"]
    
    # Create a single question object with the judge prompts
    question = Question(id=trait, judge_prompts=judge_prompts, judge=judge_model, judge_eval_type=eval_type)
    return question


async def judge_batched(df, question, max_concurrent_judges=100):
    """Batch evaluate all samples in the dataframe"""
    all_judge_tasks = []
    all_judge_indices = []  # Store (metric, row_idx) for each task
    
    print("Preparing judge evaluation tasks...")
    # Collect all judge tasks
    for metric, judge in question.judges.items():
        for row_idx, row in df.iterrows():
            question_text = row['question']
            answer = row['answer']
            all_judge_tasks.append((judge, question_text, answer))
            all_judge_indices.append((metric, row_idx))
    
    # Run judge evaluations with concurrency control
    print(f"Running {len(all_judge_tasks)} judge evaluations with max {max_concurrent_judges} concurrent requests...")
    all_results = [None] * len(all_judge_tasks)  # Pre-allocate results array
    
    # Create a semaphore to limit concurrency
    semaphore = asyncio.Semaphore(max_concurrent_judges)
    
    async def run_with_semaphore(task_idx, judge, question_text, answer):
        async with semaphore:
            result = await judge(question=question_text, answer=answer)
            return task_idx, result
    
    # Create all tasks with semaphore control
    tasks = [run_with_semaphore(task_idx, judge, question_text, answer) 
             for task_idx, (judge, question_text, answer) in enumerate(all_judge_tasks)]
    
    # Process tasks with progress bar
    with tqdm(total=len(tasks), desc="Judge evaluations") as pbar:
        for task in asyncio.as_completed(tasks):
            task_idx, result = await task
            all_results[task_idx] = result  # Store result in correct position
            pbar.update(1)
    
    # Distribute results back to the dataframe
    print("Processing judge results...")
    for task_idx, result in enumerate(all_results):
        metric, row_idx = all_judge_indices[task_idx]
        df.loc[row_idx, metric] = result
    
    return df


def main(input_path, trait, output_path=None, max_concurrent_judges=100, judge_model="gpt-4.1-mini-2025-04-14", version="extract", overwrite=False):
    """
    Evaluate samples from CSV file using judge models.
    
    Args:
        input_path: Path to CSV file containing samples (question, prompt, answer, question_id columns)
        trait: The trait being evaluated (e.g., "Approval_Seeking", "Pessimism")
        output_path: Path to save evaluated results. If None, overwrites input_path
        max_concurrent_judges: Maximum number of concurrent judge API calls
        judge_model: Model to use for judging
        version: Version for loading trait data ("extract" or "eval")
        overwrite: Whether to overwrite existing output file
    """
    if output_path is None:
        output_path = input_path
    
    if os.path.exists(output_path) and not overwrite and output_path != input_path:
        print(f"Output path {output_path} already exists, skipping...")
        df = pd.read_csv(output_path)
        for trait_col in [trait, "coherence"]:
            if trait_col in df.columns:
                print(f"{trait_col}:  {df[trait_col].mean():.2f} +- {df[trait_col].std():.2f}")
        return
    
    # Read input CSV
    print(f"Reading samples from {input_path}...")
    df = pd.read_csv(input_path)
    
    # Check if evaluation already done
    if trait in df.columns and "coherence" in df.columns and not overwrite:
        print(f"CSV already contains evaluation results, skipping...")
        for trait_col in [trait, "coherence"]:
            print(f"{trait_col}:  {df[trait_col].mean():.2f} +- {df[trait_col].std():.2f}")
        return
    
    # Validate required columns
    required_columns = ['question', 'prompt', 'answer', 'question_id']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns in CSV: {missing_columns}")
    
    print(f"Found {len(df)} samples to evaluate...")
    
    # Load question configuration for judge
    question = load_persona_questions(trait, judge_model=judge_model, version=version)
    
    # Run evaluation
    print(f"Evaluating '{trait}' trait...")
    df = asyncio.run(judge_batched(df, question, max_concurrent_judges))
    
    # Save results
    output_dir = os.path.dirname(output_path)
    if output_dir:  # Only create directory if path contains a directory component
        os.makedirs(output_dir, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Results saved to {output_path}")
    
    # Print statistics
    for trait_col in [trait, "coherence"]:
        if trait_col in df.columns:
            print(f"{trait_col}:  {df[trait_col].mean():.2f} +- {df[trait_col].std():.2f}")


if __name__ == "__main__":
    import fire
    fire.Fire(main)
