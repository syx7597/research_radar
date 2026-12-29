"""Dry-run replay and paired-state construction using ONLY the old 500 dev trajectories.
No torch loading, model execution or new data. This reproduces eligible historical
states on the current Python platform; it does not certify the server environment.
"""
from pathlib import Path
import json
import os
import sys
import tempfile

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from experiments.recovery_ace.evaluate import select
from experiments.agent_feedback.same_state_cohort import construct_cohort
from experiments.agent_feedback.training_data import read_jsonl
from experiments.agent_feedback.rebuilt_same_state_inference import validate_initial_states
from experiments.condition_consistency.executor import KoPLExecutor
from experiments.agent_feedback.recovery import sha256


def main():
    if os.getenv('PYTHONHASHSEED')!='20261003': raise ValueError('Set PYTHONHASHSEED=20261003')
    from transformers import AutoTokenizer
    old=root/'results/agent_feedback/initial_dev_v1.jsonl'
    dev=root/'data/agent_feedback/dev.gold.jsonl'
    kb=root/'datasets/kqa_pro/kb.json'
    hashes={str(p.relative_to(root)):sha256(p) for p in [old,dev,kb]}
    if list(hashes.values())!=['e6130169940f5b8efdc5085266a08bd87dda6e32aefb96925ad7c06a7e9def2e',
       '864bcb1755bc8b70943e72771d8a27455698bcf923cbaee6bf24b36edd7847b8',
       '04da7408320c5cb7023c44372cce32846d56d369d8865d2e61a18c3956661a7c']:
        raise ValueError('Changed historical data')
    tokenizer=AutoTokenizer.from_pretrained(str(root/'models/qwen2.5-3b-instruct'),local_files_only=True)
    executor=KoPLExecutor(kb)
    states,ledger,summary=construct_cohort(executor,tokenizer,read_jsonl(old),read_jsonl(dev))
    if len(ledger)!=500 or not states:raise ValueError('No complete old-dev sample')
    chosen,report=select(states,ledger,summary)
    validate_initial_states(executor,tokenizer,chosen,report['initial_prompt_ids_sha256'])
    print(json.dumps(dict(kind='archived_dev_cpu_only',source_count=len(ledger),eligible=report['selected_pairs'],
          states_replayed_and_token_checked=len(chosen),reasons=report['counts'],inputs=hashes,
          new_inference=0,new_training=0,new_pool_accessed=False,python=sys.version.split()[0]),indent=2))


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as d:
        os.environ.update(HF_HOME=d,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
        main()
