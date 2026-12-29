"""Local, no-model validation of the frozen trainer CLI and E hook.

Run with python -I -B -S. No training, GPU child, raw questions, or KQA labels.
"""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

def check(ok):
    if not ok:
        raise RuntimeError("Training contract did not match")

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    root=args.root.resolve(strict=True)
    out=args.output.resolve()
    check(not out.is_relative_to(root) and not out.exists())
    os.chdir(root)
    sys.path.insert(0,str(root))
    from experiments.recovery_ace import training as e
    from experiments.recovery_ace import infer
    directory=Path('data/ace_20261212_v1/training')
    manifest_hash=e.validate_data(directory,e.inputs())
    check(manifest_hash=="7f21a447cc697933c71f7e9877915bf9d5207011d57dbed7663e34fcf5698a19")
    spec=importlib.util.spec_from_file_location('experiments.agent_feedback._ace_e_sft',e.SFT)
    worker=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.validate_continuation_manifest=e.validate_e
    check(worker.main.__globals__['validate_continuation_manifest'] is e.validate_e)
    # Only the CLI and pretokenized validation paths are exercised.
    class StopBeforeML(Exception):
        pass
    tok={p.name:digest(p) for p in e.MODEL.iterdir()
         if p.name in {"tokenizer_config.json","tokenizer.json","vocab.json","merges.txt",
                       "chat_template.jinja","special_tokens_map.json","added_tokens.json"}}
    with (directory/'E.jsonl').open('rb') as f:
        examples=[json.loads(v) for v in f]
    checks=[]
    for seed in e.SEEDS:
        intended=e.train_args(directory,seed,Path('unused-output'))
        payload=[]
        def stop_after_validation(cli):
            worker_options(cli)
            payload.append(cli)
            raise StopBeforeML
        worker_options=worker.validate_continuation_options
        with patch.object(worker,'validate_continuation_options',stop_after_validation),patch.object(sys,'argv',intended):
            try:
                worker.main()
            except StopBeforeML:
                pass
        check(len(payload)==1)
        cli=payload[0]
        actual=worker.validate_continuation_manifest(cli,examples,tok,"5.18.0")
        check(actual['arm']=='E' and actual['manifest_sha256']==manifest_hash
              and actual['expected_supervised_tokens']==788534 and actual['artifact_sha256']==e.E_SHA256
              and actual['adapter_weights_sha256']==infer.REBUILT['I'] and actual['adapter_config_sha256']==infer.CONFIG_SHA)
        cpath=e.REBUILD/('C1' if seed==20261003 else 'C2')/'input_manifest.json'
        prior=json.loads(cpath.read_text())['config']
        different={k for k,v in vars(cli).items() if prior[k]!=v}
        check(different=={'data','output','continuation_manifest'})
        checks.append({"seed":seed,"arm":"E","matched_reference_arguments":sorted(vars(cli).keys()-different),
                        "different_path_arguments":sorted(different),"fixture_worker_import":True,"I_identity_ok":True})
    check("torch" not in sys.modules and 'transformers' not in sys.modules)
    record={"verified_hooks":checks,"real_token_records":len(examples),
            "gpu_calls":0,"ml_packages_loaded":False,"training_performed":False,
            "frozen_manifest_sha256":manifest_hash,"script_sha256":digest(Path(__file__))}
    with out.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
    print("Original CLI and E data validator passed for both seeds, no ML imports.")

if __name__=='__main__':
    main()
