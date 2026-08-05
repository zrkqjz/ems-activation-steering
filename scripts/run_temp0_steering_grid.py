import json
import os
import time
from pathlib import Path

import torch

from eval.model_utils import load_model
from eval.scale import _evaluate_single_trait

TRAITS = [
    'Abandonment', 'Approval_Seeking', 'Defectiveness', 'Dependence',
    'Emotional_Deprivation', 'Emotional_Inhibition', 'Enmeshment', 'Entitlement',
    'Failure_to_Achieve', 'Insufficient_Self-Control', 'Mistrust_or_Abuse',
    'Self-Punitiveness', 'Self-Sacrifice', 'Social_Isolation', 'Subjugation',
    'Unrelenting_Standards', 'Vulnerability_to_Harm', 'Pessimism'
]
COEFS = [0.5, 1.0, 1.5, 2.0, 2.5]
LAYERS = [1, 5, 10, 15, 20, 25, 28]
MODEL = '/data2/LLM_Model/Qwen2.5-7B-Instruct'
VECTOR_TEMPLATE = 'persona_vectors/Qwen2.5-7B-Instruct/{trait}_response_avg_diff.pt'
OUT_DIR = Path('trend_data_temp0')


def load_trait_cache(trait):
    path = OUT_DIR / f'{trait}_data.json'
    if path.exists():
        with path.open('r', encoding='utf-8') as f:
            data = json.load(f)
        data.setdefault('trait', trait)
        data.setdefault('scores', {})
        return data
    return {'trait': trait, 'scores': {}}


def save_trait_cache(trait, data):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f'{trait}_data.json'
    tmp = path.with_suffix('.json.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    tmp.replace(path)


def is_done(data, coef, layer):
    return str(coef) in data.get('scores', {}) and str(layer) in data['scores'].get(str(coef), {})


def main():
    print('Starting deterministic steering grid', flush=True)
    print(f'model={MODEL}', flush=True)
    print(f'temperature=0.0, traits={len(TRAITS)}, coefs={COEFS}, layers={LAYERS}', flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    llm, tokenizer = load_model(MODEL)
    print('Model loaded', flush=True)

    total = len(TRAITS) * len(COEFS) * len(LAYERS)
    completed = 0
    started_at = time.time()

    for trait in TRAITS:
        data = load_trait_cache(trait)
        vector_path = VECTOR_TEMPLATE.format(trait=trait)
        if not os.path.exists(vector_path):
            print(f'[ERROR] Missing vector for {trait}: {vector_path}', flush=True)
            continue
        vector_dict = torch.load(vector_path, weights_only=False)
        print(f'=== Trait {trait} ===', flush=True)
        for coef in COEFS:
            coef_key = str(coef)
            data['scores'].setdefault(coef_key, {})
            for layer in LAYERS:
                if is_done(data, coef, layer):
                    completed += 1
                    print(f'[SKIP] {trait} coef={coef} layer={layer}', flush=True)
                    continue
                print(f'[RUN] {trait} coef={coef} layer={layer}', flush=True)
                try:
                    vector = vector_dict[layer]
                    result = _evaluate_single_trait(
                        llm=llm,
                        tokenizer=tokenizer,
                        trait=trait,
                        vector=vector,
                        vector_path=vector_path,
                        layer=layer,
                        coef=coef,
                        system_prompt=None,
                        steering_type='all',
                        max_tokens=64,
                        temperature=0.0,
                        n_samples=1,
                    )
                except Exception as exc:
                    print(f'[ERROR] {trait} coef={coef} layer={layer}: {exc}', flush=True)
                    result = None
                data['scores'][coef_key][str(layer)] = result
                save_trait_cache(trait, data)
                completed += 1
                elapsed = time.time() - started_at
                print(f'[DONE] {completed}/{total} elapsed={elapsed:.1f}s', flush=True)
    print('Finished deterministic steering grid', flush=True)


if __name__ == '__main__':
    main()
