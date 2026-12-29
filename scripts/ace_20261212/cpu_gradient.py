"""Single-record CPU smoke check of real E labels against frozen reconstructed I.
Uses sharded base weights in FP32 layer by layer and VJP checkpointing on disk.
No test questions, scoring, GPU, checkpoint writes, or updates to the source files.
This is a technical probe, not a replacement for actual registered Linux training.
"""
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import tempfile
import time


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(p):
    with Path(p).open('rb') as f:
        digest=hashlib.sha256()
        for block in iter(lambda:f.read(2**22),b''):
            digest.update(block)
        return digest.hexdigest()


def main(tmp):
    tic=time.monotonic()
    import torch
    from torch.nn import functional as F
    import peft
    import transformers
    from transformers import Qwen2Config,Qwen2ForCausalLM
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
    from safetensors import safe_open
    from peft import PeftConfig,get_peft_model
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261003)
    project=Path(__file__).resolve().parents[2]
    os.chdir(project)
    sys.path.insert(0,str(project))
    from experiments.recovery_ace import training
    from experiments.recovery_ace.protocol import ROOT as DATA
    training.validate_data(DATA/'training',training.inputs())
    pins=training.model_hashes()
    training.checked(pins)
    model_dir=training.MODEL
    adapter_dir=training.ADAPTER
    def first(path):
        with Path(path).open('rb') as handle:
            return json.loads(handle.readline())
    row=first(DATA/'training/E.jsonl')
    original=first(training.C)
    training.match(original,row)
    require(row['kind']=='paired_suffix' and row['id']=='continuation:0000000'
            and row['input_ids']!=original['input_ids'],'Use the first E intervention')
    c=Qwen2Config.from_pretrained(str(model_dir),local_files_only=True)
    c._attn_implementation='sdpa'
    c.use_cache=False
    c._name_or_path=str(model_dir)
    a=PeftConfig.from_pretrained(str(adapter_dir),local_files_only=True)
    a.inference_mode=False
    require(c.tie_word_embeddings and set(c.layer_types)=={'full_attention'},'Unexpected architecture')
    with torch.device('meta'):
        m=get_peft_model(Qwen2ForCausalLM(c),a)
    model=m.base_model.model.model
    m.train()
    index=json.loads((model_dir/'model.safetensors.index.json').read_text())['weight_map']
    loaded=set()
    adapter_path=adapter_dir/'adapter_model.safetensors'
    def place(parent,key,tensor,grad):
        module,attr=key.rsplit('.',1)
        setattr(parent.get_submodule(module),attr,torch.nn.Parameter(tensor,requires_grad=grad))
    with safe_open(str(adapter_path),framework='pt',device='cpu') as stream:
        names=set()
        for key,param in list(m.named_parameters()):
            if not param.requires_grad:
                continue
            saved=key.replace('.default.', '.')
            z=stream.get_tensor(saved)
            require(z.shape==param.shape and torch.isfinite(z).all(),'Bad trainable weights')
            place(m,key,z.clone().float(),True)
            names.add(saved)
        require(names==set(stream.keys()),'Incomplete LoRA load')
    params=[p for p in m.parameters() if p.requires_grad]
    require(len(params)==504 and sum(p.numel() for p in params)==29933568,'LoRA layout')
    print('Loaded 504 tensors into an isolated CPU-only adapter',file=sys.stderr,flush=True)

    def base(name):
        with safe_open(str(model_dir/index[name]),framework='pt',device='cpu') as s:
            loaded.add(name)
            return s.get_tensor(name).float().clone()
    embedding='model.embed_tokens.weight'
    ids=torch.tensor(row['input_ids'],dtype=torch.long)
    where=torch.tensor([n-1 for n,v in enumerate(row['labels']) if v!=-100])
    gold=torch.tensor([v for v in row['labels'] if v!=-100])
    require(int(where.min())>=0 and torch.equal(ids[where+1],gold) and len(where)==81,'Causal mask')
    with safe_open(str(model_dir/index[embedding]),framework='pt',device='cpu') as s:
        matrix=s.get_tensor(embedding)
        hidden=F.embedding(ids,matrix).float().unsqueeze(0)
        loaded.add(embedding)
        del matrix
    pos=torch.arange(len(ids)).unsqueeze(0)
    rotary=Qwen2RotaryEmbedding(config=c,device='cpu')
    rope=rotary(hidden,pos)
    require(not hidden.requires_grad,'Base weights must be frozen')
    def run_layer(i,x):
        torch.manual_seed(20261003+i)
        return model.layers[i](x,attention_mask=None,position_ids=pos,position_embeddings=rope,use_cache=False)
    def load_layer(i):
        layer=model.layers[i]
        for key,param in list(layer.named_parameters()):
            if param.requires_grad:continue
            name=f'model.layers.{i}.'+key.replace('.base_layer.','.')
            tensor=base(name)
            require(tensor.shape==param.shape,'Unexpected base shape')
            place(layer,key,tensor,False)
    def release(i):
        layer=model.layers[i]
        for key,param in list(layer.named_parameters()):
            if not param.requires_grad:
                place(layer,key,torch.empty_like(param,device='meta'),False)
    def checkpoint(i):
        return tmp/f'layer_{i}.pt'
    with torch.no_grad():
        torch.save(hidden,checkpoint(0))
        for i in range(len(model.layers)):
            load_layer(i)
            hidden=run_layer(i,hidden)
            require(torch.isfinite(hidden).all(),'Nonfinite activations')
            torch.save(hidden,checkpoint(i+1))
            release(i)
            if i%6==5: print('forward',i+1,flush=True,file=sys.stderr)
    model.norm.weight=torch.nn.Parameter(base('model.norm.weight'),requires_grad=False)
    require(loaded==set(index),'Missing frozen base weights')
    last=hidden[0,where].detach().requires_grad_(True)
    final=model.norm(last)
    # Full-vocabulary softmax at loss positions only. Stream tied output weights.
    def project(y,back=False):
        with safe_open(str(model_dir/index[embedding]),framework='pt',device='cpu') as s:
            block=s.get_slice(embedding)
            result=torch.zeros_like(final) if back else torch.empty(len(where),c.vocab_size)
            for k in range(0,c.vocab_size,8192):
                w=block[k:k+8192].float()
                if back:
                    result+=y[:,k:k+len(w)]@w
                else:
                    result[:,k:k+len(w)]=F.linear(y,w)
            return result
    logits=project(final.detach()).requires_grad_(True)
    loss=F.cross_entropy(logits,gold)
    require(math.isfinite(loss.item()),'Nonfinite masked loss')
    final.backward(project(torch.autograd.grad(loss,logits)[0],True))
    grad=torch.zeros_like(hidden)
    grad[0,where]=last.grad
    del logits,final,hidden,last
    for i in reversed(range(len(model.layers))):
        x=torch.load(checkpoint(i),map_location='cpu',weights_only=True).requires_grad_(True)
        load_layer(i)
        out=run_layer(i,x)
        expected=torch.load(checkpoint(i+1),map_location='cpu',weights_only=True)
        require(torch.allclose(out.detach(),expected,atol=1e-5,rtol=1e-5),'Checkpoint recomputation mismatch')
        out.backward(grad)
        grad=x.grad
        del out,x,expected
        release(i)
        if i%6==0: print('backward',i,flush=True,file=sys.stderr)
    gc.collect()
    require(all(p.grad is not None and torch.isfinite(p.grad).all() for p in params),'Gradient gap')
    nonzero=sum(int(bool(torch.count_nonzero(p.grad))) for p in params)
    gnorm=torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True).item()
    require(gnorm>0 and nonzero>0,'No trainable gradient')
    # Use a nonzero learning rate only to test update propagation; discard all changes.
    opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=0,foreach=False)
    opt.step()
    changed=set()
    with safe_open(str(adapter_path),framework='pt',device='cpu') as stream:
        for key,param in m.named_parameters():
            if not param.requires_grad:continue
            saved=key.replace('.default.','.')
            require(torch.isfinite(param).all(),'Nonfinite update')
            if not torch.equal(param.detach(),stream.get_tensor(saved)):
                changed.add(saved)
    require(changed and sha(adapter_path)==pins[str(adapter_path)],'Source adapter altered or no update')
    return dict(kind='E_first_record_CPU_gradient_probe_only',source_adapter='reconstructed I',
          record_index=0,seq_length=len(ids),target_tokens=len(gold),hidden_layers=len(model.layers),
          frozen_tensors=len(index),adapter_tensors=len(params),adapter_parameter_count=sum(p.numel() for p in params),
          gradient_norm_before_clip=gnorm,masked_mean_loss=loss.item(),nonzero_gradient_tensors=nonzero,
          changed_tensors_after_ephemeral_step=len(changed),cpu_checkpoint_recomputation='checked for every layer',
          device='cpu',dtype='float32',torch=torch.__version__,transformers=transformers.__version__,peft=peft.__version__,
          optimizer='single in-memory AdamW at 1e-4; no warmup or accumulation, discarded',
          main_protocol_training=False,new_pool_accessed=False,gpu_seconds=0,saved_checkpoints=0,
          source_checkpoint_hash_unchanged=True,elapsed_seconds=time.monotonic()-tic,
          maxrss_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,platform=sys.platform,
          source_adapter_sha256=pins[str(adapter_path)],E_sha256=training.E_SHA256,script_sha256=sha(Path(__file__)))


if __name__=='__main__':
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
                      OMP_NUM_THREADS='2',VECLIB_MAXIMUM_THREADS='2',CUDA_VISIBLE_DEVICES='')
    with tempfile.TemporaryDirectory(prefix='ace-scratch-') as t:
        os.environ['HF_HOME']=t
        result=main(Path(t))
    print(json.dumps(result,indent=2))
