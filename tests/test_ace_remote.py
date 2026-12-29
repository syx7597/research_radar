"""Offline mirror tests, never contact an SSH endpoint or use project credentials."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from scripts.ace_20261212 import remote


class MirrorTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base=Path(temp.name)

    def call_pull(self,fail=False):
        def fake_call(cmd,**kwargs):
            if fail and cmd[0]=='rsync':
                raise subprocess.TimeoutExpired('fixture',3)
            return subprocess.CompletedProcess(cmd,0,stdout='fixture')
        text=io.StringIO()
        with patch.object(remote,'ROOT',self.base),patch.object(remote,'target',return_value='user@example.invalid'), \
                patch('sys.argv',['remote','pull']),patch.object(remote.subprocess,'run',side_effect=fake_call), \
                contextlib.redirect_stdout(text):
            remote.main()
        return json.loads(text.getvalue().splitlines()[-1])

    def test_time_is_available_and_each_snapshot_is_new(self):
        first=self.call_pull()
        second=self.call_pull()
        self.assertNotEqual(first['snapshot'],second['snapshot'])
        self.assertEqual(second['state'],'partial_or_running')
        self.assertTrue(Path(first['snapshot']).is_dir())

    def test_disconnect_does_not_relaunch_or_discard(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            self.call_pull(True)
        self.assertEqual(len(list((self.base/remote.DATA/'mirrors').iterdir())),1)
        self.assertFalse((self.base/remote.DATA/'launch.json').exists())

    def test_missing_or_extra_records_do_not_verify(self):
        p=self.base/remote.RESULTS/'final.json'
        p.parent.mkdir(parents=True)
        for hashes in [{}, {'../../other':'untrusted'}]:
            p.write_text(json.dumps(dict(status='complete',all_six_replayed=True,questions=17,
                                         continuations=204,source_hashes=hashes)))
            with self.assertRaisesRegex(ValueError,'inventory'):
                remote.verify_snapshot(self.base)

    def fixture(self,n=2):
        files={}
        def write(name,data,include=True):
            p=self.base/name
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_text(json.dumps(data))
            h=remote.sha(p)
            if include:files[name]=h
            return h
        d=remote.DATA
        for name in ['runtime.json','cohort.json','accepted.states.jsonl','selected_prompts.json',
                     'eligibility.jsonl','outcomes.private.jsonl']:
            write(d+'/'+name,{})
        for name in ['probe','collector_0','collector_1','E_20261003','E_20261004']+[
                f'{a}_{s}_part{i}' for a in 'ACE' for s in (20261003,20261004) for i in range(1 if n==1 else 2)]:
            write(f'{remote.LEDGER}/ace_20261212_v1_{name}.json',{})
            if name in ('E_20261003','E_20261004'):
                output={item:write(f'{d}/{name}/{item}',{},False) for item in ('model/adapter_config.json',
                               'model/adapter_model.safetensors','input_manifest.json','run_result.json')}
                write(f'{d}/{name}/complete.json',dict(arm='E',status='completed',seed=int(name[2:]),files_sha256=output))
            else:
                h=write(f'{d}/outputs/{name}.jsonl',{},False)
                write(f'{d}/outputs/{name}.runtime.json',dict(predictions_sha256=h,status='completed',gold_opened=False))
        write(remote.RESULTS+'/final.json',dict(status='complete',all_six_replayed=True,questions=n,
                                                 continuations=12*n,source_hashes=files),False)
        return len(files)

    def test_complete_copy_and_modified_prediction(self):
        count=self.fixture()
        self.assertEqual(remote.verify_snapshot(self.base)['bound_files_verified'],count)
        (self.base/remote.DATA/'outputs/E_20261003_part1.jsonl').write_text('bad')
        with self.assertRaisesRegex(ValueError,'altered'):
            remote.verify_snapshot(self.base)

    def test_one_pair_has_one_segment_and_checks_e_weights(self):
        self.fixture(1)
        self.assertEqual(remote.verify_snapshot(self.base)['state'],'verified_copy_pending_recount')
        (self.base/remote.DATA/'E_20261004/model/adapter_model.safetensors').unlink()
        with self.assertRaisesRegex(ValueError,'altered'):
            remote.verify_snapshot(self.base)
