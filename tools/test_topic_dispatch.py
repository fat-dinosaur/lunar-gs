"""离线自测。人工 JSONL、临时目录与假 CLI，不访问桌面会话和真实登记。"""
import contextlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from uuid import uuid4

sys.path.insert(0,str(Path(__file__).resolve().parent))
import topic_dispatch as td


def line(kind, **fields):
    if kind in ('session_meta','world_state','turn_context','token_usage_record'):
        tag = kind
    elif kind in ('user','assistant','developer'):
        mode = 'input_text' if kind=='user' else 'output_text'
        fields.update(type='message',role=kind,content=[dict(type=mode,text=fields.pop('text'))])
        tag='response_item'
    else:
        tag='event_msg'
        fields['type']=kind
    return (json.dumps(dict(type=tag,payload=fields),ensure_ascii=False)+'\n').encode()


class Offline(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent,suffix='.tmp')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.local = self.root/'local'
        self.reg = self.local/'05_私人记录/会话登记.md'
        self.reg.parent.mkdir(parents=True)
        self.log = self.root/'sessions/2030/04/05'
        self.log.mkdir(parents=True)
        self.cli = self.root/'codex.exe'
        self.cli.touch()  # 占位文件，不可执行，不从 PATH 查找。
        (self.root/'AGENTS.md').write_text('## 当前状态\n自主科研暂停',encoding='utf8')
        self.clock = datetime(2030,4,5,12,tzinfo=timezone.utc)
        self.calls = []
        self.store = td.Dispatch(self.root,self.root/'sessions',lambda cmd:self.calls.append(cmd) or 0,
                                 lambda:self.clock)
        self.q, self.path, self.session = self.fixture('05')
        self.task = self.q['task']
        self.turn = str(uuid4())
        self.wire = '【'+self.task+'】'+self.q['message']
        run = patch.object(subprocess,'run',side_effect=AssertionError('unexpected external process'))
        run.start()
        self.addCleanup(run.stop)
        self.proof = self.store.submit(self.path)['preflight_sha256']

    def fixture(self, topic):
        q = dict(task='TEST-'+topic, topic=topic, thread=str(uuid4()), name=topic+'｜合成测试',
                 project=str(self.root.parent), cwd=str(self.root), turn=str(uuid4()),
                 idle=True, loaded=True, no_interruption=True, authorized=True, free_pct=50,
                 phase='ops', checked_at=self.clock.isoformat(),
                 deadline=(self.clock+timedelta(hours=1)).isoformat(), cli=str(self.cli),
                 message='只读 "空格" $(echo fake) | ; &\n第二行')
        p = self.local/(topic+'.json')
        p.write_text(json.dumps(q),encoding='utf-8-sig')
        with self.reg.open('a',encoding='utf8') as f:
            f.write('| '+q['name']+' | `'+q['thread']+'` | 已载入 |\n')
        log = self.log/('rollout-synthetic-'+q['thread']+'.jsonl')
        log.write_bytes(line('session_meta',id=q['thread'],cwd=q['cwd'])+
                        line('task_started',turn_id=q['turn'])+
                        line('task_complete',turn_id=q['turn'],last_agent_message='旧回复'))
        return q,p,log

    def cli_call(self, *args):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = td.main(list(map(str,args)),self.store)
        return code,json.loads(buf.getvalue())

    def append(self, *chunks):
        with self.session.open('ab') as f:
            f.writelines(chunks)

    def send(self):
        return self.cli_call('send',self.path,'--confirm',self.task,'--preflight',self.proof)[1]['state']

    def start(self):
        return line('task_started',turn_id=self.turn)

    def match(self):
        return line('user_message',message=self.wire)

    def end(self,answer='完成'):
        return line('task_complete',turn_id=self.turn,last_agent_message=answer)

    def final(self):
        return line('assistant',phase='final_answer',text='完成')

    def test_lifecycle(self):
        self.assertEqual(self.cli_call('preflight',self.path)[1]['state'],'ready')
        self.assertFalse(self.store.db.exists())
        self.assertEqual(self.cli_call('send',self.path,'--confirm','WRONG','--preflight',self.proof)[0],1)
        self.assertEqual(self.send(),'queued')
        self.assertEqual(self.calls,[[str(self.cli),'queue','--thread',self.q['thread'],'--message',self.wire]])
        self.assertEqual(self.store.recover()[0]['state'],'queued')
        self.assertEqual(self.send(),'refused')
        self.append(self.start(),line('user',text=self.wire),self.match())
        self.assertEqual(self.store.review(self.task)['state'],'running')
        self.append(line('assistant',phase='commentary',text='中途'))
        self.assertNotIn('excerpt',self.store.review(self.task,'collect'))
        ans='$(fake)\n中文\x1b[31m'+'文'*510
        self.append(line('assistant',phase='final_answer',text=ans))
        self.assertEqual(self.store.review(self.task)['state'],'running')
        self.append(self.end(ans))
        code,r = self.cli_call('collect',self.task,'--limit',9)
        self.assertEqual((code,r['state'],len(r['excerpt']),r['truncated']),(0,'replied',9,True))
        self.assertNotIn('\x1b',r['excerpt'])
        self.assertEqual((self.store.folder/r['answer']).read_bytes(),ans.encode())
        self.assertEqual(self.cli_call('verify',self.task,'--sha256','bad')[0],1)
        self.assertEqual(self.cli_call('verify',self.task,'--sha256',r['sha256'])[1]['state'],'verified')
        self.assertEqual(self.store.recover(),[])
        self.assertEqual(self.store.recover(self.task)[0]['state'],'verified')
        self.assertEqual(len(self.calls),1)

    def test_evidence_and_00(self):
        for field in self.q:
            q = self.q.copy()
            del q[field]
            self.path.write_text(json.dumps(q))
            with self.subTest(missing=field):
                self.assertEqual(self.cli_call('preflight',self.path)[0],1)
        for key,bad in [('idle',False),('authorized',1),('loaded','true'),('free_pct',3.),
                        ('free_pct',float('nan')),('free_pct',True),('free_pct',101),
                        ('name','不同'),('topic','5'),('topic','00'),('topic','17'),
                        ('phase','research'),('no_interruption',False),('turn',self.turn),
                        ('thread',self.turn),('thread',self.q['thread'][:8]),
                        ('cwd',str(self.root.parent)),('project',str(self.log)),
                        ('task','../BAD'),('cli',str(self.path)),('deadline',self.clock.isoformat()),
                        ('checked_at',(self.clock-timedelta(seconds=121)).isoformat()),
                        ('checked_at',(self.clock+timedelta(seconds=1)).isoformat())]:
            self.path.write_text(json.dumps(dict(self.q,**{key:bad})))
            with self.subTest(field=key):
                self.assertEqual(self.cli_call('preflight',self.path)[0],1)
        for topic in ('00','17'):
            q,p,_=self.fixture(topic)
            self.assertEqual(self.cli_call('preflight',p)[0],1)
        self.assertFalse(self.calls)

    def test_private_location_mapping_and_session(self):
        outside = self.root/'outside.json'
        shutil.copyfile(self.path,outside)
        self.assertEqual(self.cli_call('preflight',outside)[0],1)
        reg = self.reg.read_text(encoding='utf8')
        for extra in [reg, '|00|总控|'+self.q['thread']+'|\n','|05|另一个|'+self.turn+'|\n']:
            self.reg.write_text(reg+extra,encoding='utf8')
            self.assertEqual(self.send(),'refused')
        self.reg.write_text(reg,encoding='utf8')
        data = self.session.read_bytes()
        self.session.unlink()
        self.assertEqual(self.send(),'refused')
        self.session.write_bytes(data)
        dup = self.log/('rollout-duplicate-'+self.q['thread']+'.jsonl')
        dup.write_bytes(data)
        self.assertEqual(self.send(),'refused')
        dup.unlink()
        for change in [data.replace(self.q['thread'].encode(),self.turn.encode()),
                       line('session_meta',id=self.q['thread'],cwd=str(self.log))+data.split(b'\n',1)[1],
                       data+self.start(),data+line('user',text='插话'),data+line('turn_aborted'),
                       data+b'{"type":','中文'.encode()]:
            self.session.write_bytes(change)
            self.assertEqual(self.send(),'refused')
        self.assertFalse(self.calls)

    def test_unknown_no_retry_and_release(self):
        def timeout(cmd):
            self.calls.append(cmd)
            raise subprocess.TimeoutExpired('fake',1)
        self.store.runner=timeout
        self.assertEqual(self.send(),'unknown')
        self.assertEqual(self.send(),'refused')
        self.assertEqual(self.store.recover(self.task)[0]['state'],'unknown')
        self.path.write_text(json.dumps(dict(self.q,task='TASK-NEXT')))
        with self.assertRaisesRegex(td.Refusal,'target_busy'):
            self.store.submit(self.path,'TASK-NEXT')
        self.assertEqual(self.cli_call('close',self.task,'--idle-no-pending',self.task)[1]['state'],'closed')
        self.path.write_text(json.dumps(self.q))
        self.assertEqual(self.send(),'refused')
        self.assertEqual(len(self.calls),1)

    def test_interrupted_sender_and_late_ack(self):
        def crash(cmd):
            self.calls.append(cmd)
            raise KeyboardInterrupt
        self.store.runner=crash
        with self.assertRaises(KeyboardInterrupt):
            self.store.submit(self.path,self.task,self.proof)
        self.assertEqual(self.store.recover()[0]['state'],'unknown')
        self.append(self.start(),self.match(),self.final(),self.end())
        self.assertEqual(self.store.recover()[0]['state'],'replied')
        self.assertEqual(self.send(),'refused')
        self.assertEqual(len(self.calls),1)

    def test_concurrency(self):
        barrier = threading.Barrier(2)
        def submit(n):
            barrier.wait()
            try:
                return self.store.submit(self.path,self.task,self.proof)['state']
            except td.Refusal:
                return 'blocked'
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertCountEqual(pool.map(submit,range(2)),['queued','blocked'])
        self.assertEqual(len(self.calls),1)
        for topic in ('01','02','03'):
            q,p,_=self.fixture(topic)
            self.store.submit(p,q['task'],self.store.submit(p)['preflight_sha256'])
        q,p,_=self.fixture('04')
        with self.assertRaisesRegex(td.Refusal,'concurrency_limit'):
            self.store.submit(p,q['task'])
        self.assertEqual(len(self.calls),4)

    def test_partial_utf8_then_resume(self):
        self.send()
        self.append(self.start(),self.match())
        self.assertEqual(self.store.review(self.task)['state'],'running')
        self.append(self.final())
        data = self.end()
        n = data.index('完'.encode())+1
        self.append(data[:n])
        self.assertEqual(self.store.recover()[0]['state'],'unknown')
        self.append(data[n:])
        self.assertEqual(self.store.recover()[0]['state'],'replied')
        self.assertEqual(len(self.calls),1)

    def test_rewritten_log(self):
        self.send()
        self.append(self.start(),self.match())
        self.assertEqual(self.store.review(self.task)['state'],'running')
        data = self.session.read_bytes().replace('第二'.encode(),'别的'.encode())
        self.session.write_bytes(data+self.end())
        self.assertEqual(self.store.review(self.task)['state'],'unknown')

    def rewrite_equal(self, data):
        stat = self.session.stat()
        self.assertEqual(len(data),stat.st_size)
        self.session.write_bytes(data)
        os.utime(self.session,ns=(stat.st_atime_ns,stat.st_mtime_ns))
        self.assertEqual(self.session.stat().st_mtime_ns,stat.st_mtime_ns)

    def test_back_65537(self):
        original = self.session.read_bytes().replace('旧回复'.encode(),b'a'*70000)
        self.session.write_bytes(original)
        self.proof = self.store.submit(self.path)['preflight_sha256']
        self.assertEqual(original[-65537],ord('a'))
        self.rewrite_equal(original[:-65537]+b'b'+original[-65536:])
        self.assertEqual(self.send(),'refused')
        self.assertFalse(self.calls)

    def test_full_prefix_and_legacy(self):
        class Bounded(io.BytesIO):
            def read(self, size=-1):
                if not 0 < size <= 256*1024:
                    raise AssertionError('unbounded read')
                return super().read(size)
        head,rest = self.session.read_bytes().split(b'\n',1)
        data = head+b'\n'+line('token_count',pad='x'*(td.TAIL+100))+rest
        self.session.write_bytes(data)
        expected = td.digest(data)
        self.assertEqual(td.prefix_hash(Bounded(data+b'extra'),len(data)).hexdigest(),expected)
        self.proof = self.store.submit(self.path)['preflight_sha256']
        self.assertEqual(self.send(),'queued')
        with self.store.lock() as db:
            ticket = self.store.get(db,self.task)
        self.assertEqual(ticket['point'].pop('prefix_sha256'),expected)
        ticket['point']['anchor'] = td.digest(data[-65536:])
        self.assertEqual(self.store.refresh(ticket)['reason'],'legacy_anchor_needs_review')
        self.rewrite_equal(data.replace(b'xxxxx',b'yxxxx',1))
        self.assertEqual(self.store.recover()[0]['state'],'unknown')

    def test_long_answer_rechecked(self):
        self.assertEqual(self.send(),'queued')
        answer = 'first'+'x'*300000
        self.append(self.start(),self.match(),line('assistant',phase='final_answer',text=answer),
                    self.end(answer))
        reply = self.store.review(self.task,'collect')
        data = self.session.read_bytes()
        self.assertEqual(data.count(b'first'),2)
        changed = data.replace(b'first',b'other')
        self.assertEqual(changed[-65536:],data[-65536:])
        self.rewrite_equal(changed)
        self.assertEqual(self.cli_call('verify',self.task,'--sha256',reply['sha256'])[0],1)
        self.assertEqual(self.store.review(self.task)['state'],'unknown')

    def test_delayed_usage(self):
        old = self.session.read_bytes()
        usage = lambda turn: line('token_usage_record',turn_id=turn)
        for tid,code in [(self.turn,1),(None,1),(self.q['turn'],0)]:
            self.session.write_bytes(old+usage(tid))
            self.assertEqual(self.cli_call('preflight',self.path)[0],code)
        self.proof = self.store.submit(self.path)['preflight_sha256']
        self.assertEqual(self.send(),'queued')
        self.append(usage(self.q['turn']),self.start(),self.match(),self.final(),self.end(),usage(self.turn))
        self.assertEqual(self.store.review(self.task)['state'],'replied')
        self.append(usage(self.q['turn']))
        self.assertEqual(self.store.review(self.task)['state'],'unknown')

    def test_foreign_and_aborted(self):
        for i,events in enumerate([
            [self.start(),self.match(),line('agent_message',phase='commentary',message='完成'),self.end()],
            [self.start(),line('exec_command_begin'),self.match()],
            [self.start(),self.match(),self.final(),self.end(),line('turn_aborted',turn_id=self.turn)],
            [self.start(),self.match(),self.final(),self.end('异文')],
            [self.start(),self.match(),self.final(),line('task_complete',turn_id=self.turn,status='aborted',
                                          last_agent_message='中断')],
            [self.start(),line('user',text='引用 '+self.wire)],
            [self.start(),line('user_message',message=self.wire+'a')],
            [self.start(),self.match(),line('user_message',message='中途插话')],
            [self.start(),self.match(),line('turn_aborted',turn_id=self.turn)],
            [self.start(),self.match(),line('task_complete',turn_id=self.q['turn'],last_agent_message='旧')],
            [self.start(),self.match(),self.start()],
            [self.start(),self.match(),line('assistant',phase='final_answer',text='冲突')],
            [self.start(),self.match(),self.match()],
            [self.start(),line('assistant',phase='final_answer',text=self.wire)],
        ]):
            with self.subTest(case=i):
                t = dict(state='queued',wire=self.wire,request=self.q)
                with self.assertRaises(td.Refusal):
                    td.follow(t,map(td.event,events+[self.final(),self.end()]))

    def test_second_turn_requires_review(self):
        self.send()
        self.append(self.start(),line('user',text=self.wire),
                    line('assistant',phase='final_answer',text='归属这条'),
                    line('task_complete',turn_id=self.turn),
                    line('task_started',turn_id=str(uuid4())),line('user',text='后续'),self.end('陌生回复'))
        self.assertEqual(self.store.review(self.task,'collect')['state'],'unknown')

    def test_late_interrupt(self):
        self.send()
        self.append(self.start(),self.match(),self.final(),self.end())
        result = self.store.review(self.task)
        self.assertEqual(result['state'],'replied')
        self.append(line('turn_aborted',turn_id=self.turn))
        self.assertEqual(self.store.review(self.task)['state'],'unknown')
        self.assertEqual(self.cli_call('verify',self.task,'--sha256',result['sha256'])[0],1)
        self.assertEqual(self.send(),'refused')

    def test_changed_at_reservation(self):
        inspect = self.store.inspect
        def changed(path):
            result = inspect(path)
            self.append(line('user',text='投递前插话'))
            return result
        with patch.object(self.store,'inspect',side_effect=changed):
            self.assertEqual(self.send(),'refused')
        self.assertFalse(self.calls)
        self.assertEqual(self.store.recover()[0]['state'],'unknown')

    def test_duplicate_key_and_moved_ticket(self):
        original = json.dumps(self.q)
        self.path.write_text(original[:-1]+',"idle":true}')
        self.assertEqual(self.send(),'refused')
        self.path.write_text(original,encoding='utf-8-sig')
        self.store.runner = lambda cmd:self.calls.append(cmd) or 5
        self.assertEqual(self.send(),'unknown')
        other,path,_=self.fixture('16')
        path.write_text(json.dumps(dict(other,task=self.task)))
        with self.assertRaisesRegex(td.Refusal,'ticket_used'):
            self.store.submit(path,self.task)
        self.assertEqual(len(self.calls),1)

    def test_only_queue_argv_no_execution_of_output(self):
        self.store.runner = td.invoke
        with patch.object(subprocess,'run') as fake:
            fake.return_value=subprocess.CompletedProcess([],0,b'run-me',b'--resume')
            self.assertEqual(self.send(),'queued')
            self.assertEqual(self.store.recover()[0]['state'],'queued')
            fake.assert_called_once_with(
                [str(self.cli),'queue','--thread',self.q['thread'],'--message',self.wire],
                stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                shell=False,timeout=15)

    def test_small_tail_and_truncation(self):
        header,rest = self.session.read_bytes().split(b'\n',1)
        self.session.write_bytes(header+b'\n'+b'not-parsed'*(td.TAIL//8)+b'\n'+rest)
        self.proof = self.store.submit(self.path)['preflight_sha256']
        self.assertEqual(self.send(),'queued')
        self.session.write_bytes(header+b'\n'+rest)
        self.assertEqual(self.store.recover()[0]['state'],'unknown')
        self.assertEqual(self.send(),'refused')

    def test_function_call_before_message(self):
        self.send()
        tool = b'{"type":"response_item","payload":{"type":"function_call"}}\n'
        self.append(self.start(),tool,self.match(),self.final(),self.end())
        self.assertEqual(self.store.recover()[0]['state'],'unknown')

    def test_bad_summary_limit_and_reply_copy(self):
        self.send()
        self.append(self.start(),self.match(),self.final(),self.end())
        self.assertEqual(self.cli_call('collect',self.task,'--limit','501')[0],1)
        result = self.store.review(self.task,'collect')
        path = self.store.folder/result['answer']
        path.write_bytes(b'changed')
        self.assertEqual(self.cli_call('collect',self.task)[0],1)
        self.assertEqual(self.cli_call('verify',self.task,'--sha256',result['sha256'])[0],1)
        self.assertEqual(path.read_bytes(),b'changed')

    def test_expiry_before_queue(self):
        inspect = self.store.inspect
        calls = []
        def slow(path):
            data = inspect(path)
            calls.append(1)
            if len(calls)==2:
                self.clock += timedelta(seconds=130)
            return data
        with patch.object(self.store,'inspect',side_effect=slow):
            self.assertEqual(self.send(),'refused')
        self.assertFalse(self.calls)
        self.assertEqual(self.store.recover()[0]['state'],'unknown')

    def test_split_registry_and_exact_user_event(self):
        self.reg.write_text('| 05 | '+self.q['name']+' | `'+self.q['thread']+'` | ok |',encoding='utf8')
        self.assertEqual(self.send(),'refused')  # 同目标、登记字节已变，旧预检作废
        self.proof = self.store.submit(self.path)['preflight_sha256']
        self.assertEqual(self.send(),'queued')
        self.append(self.start(),self.match(),line('agent_message',phase='final_answer',message='确认'),
                    self.end('确认'))
        self.assertEqual(self.store.review(self.task,'collect')['excerpt'],'确认')

    def test_bound_preflight(self):
        original = self.path.read_bytes()
        with self.assertRaisesRegex(td.Refusal,'repeat_preflight'):
            self.store.submit(self.path,self.task)
        other,_,_ = self.fixture('16')
        self.proof = self.store.submit(self.path)['preflight_sha256']
        for q in (dict(self.q,message='新正文'),dict(self.q,free_pct=45),dict(other,task=self.task)):
            self.path.write_text(json.dumps(q), encoding='utf-8-sig')
            self.assertNotEqual(self.store.submit(self.path)['preflight_sha256'],self.proof)
            self.assertEqual(self.send(),'refused')
        self.path.write_bytes(original)
        self.append(line('token_count'))
        self.assertEqual(self.send(),'refused')
        self.append(self.start(),self.final(),self.end())
        self.path.write_text(json.dumps(dict(self.q,turn=self.turn)),encoding='utf-8-sig')
        self.assertEqual(self.send(),'refused')
        self.assertFalse(self.calls)
        self.proof = self.cli_call('preflight',self.path)[1]['preflight_sha256']
        self.assertEqual(self.send(),'queued')

    def test_schedule_marker_only(self):
        path = self.root/'00_项目管理/科研任务调度.md'
        path.parent.mkdir()
        active = '<!-- research-state: active -->'
        paused = '<!-- research-state: paused -->'
        self.path.write_text(json.dumps(dict(self.q,phase='research')))
        self.assertEqual(self.cli_call('preflight',self.path)[0],1)
        for body in ['明确恢复自主科研',paused,' '+active,active+' ',active+'\n'+active,
                     active+'\n'+paused,paused+'\n'+active,active+'\n<!--research-state:paused-->']:
            path.write_text(body,encoding='utf8')
            self.assertEqual(self.cli_call('preflight',self.path)[0],1)
        path.write_text('说明\n'+active+'\n',encoding='utf-8-sig')
        self.proof = self.store.submit(self.path)['preflight_sha256']
        path.write_text(paused,encoding='utf8')
        self.assertEqual(self.send(),'refused')
        self.assertFalse(self.calls)

    def test_desktop_sequence(self):
        self.assertEqual(self.send(),'queued')
        self.append(self.start(),line('developer',text='上下文'),line('world_state'),
                    line('turn_context',turn_id=self.turn,cwd=self.q['cwd']),
                    line('user',text=self.wire),line('item_completed'),
                    line('assistant',phase='commentary',text='进度'),self.final(),
                    line('token_usage_record'),line('token_count'),self.end())
        self.assertEqual(self.store.review(self.task,'collect')['excerpt'],'完成')

    def test_repeat_after_collect_blocks_verify(self):
        self.send()
        self.append(self.start(),self.match(),self.final(),self.end())
        reply = self.store.review(self.task,'collect')
        self.turn = str(uuid4())
        self.append(self.start(),self.match(),self.final(),self.end())
        self.assertEqual(self.cli_call('verify',self.task,'--sha256',reply['sha256'])[0],1)
        self.assertEqual(self.store.recover()[0]['state'],'unknown')

    def test_completion_without_final(self):
        self.send()
        self.append(self.start(),self.match(),self.end())
        self.assertEqual(self.store.review(self.task)['state'],'unknown')

    def test_legacy_detached(self):
        prior = dict(state='replied',detached=True)
        self.assertEqual(self.store.refresh(prior)['state'],'unknown')
        self.assertTrue(prior['manual'])

    def test_unknown_role_never_ignored(self):
        for role in ({}, {'role':'unknown'}):
            msg = json.dumps(dict(type='response_item',payload=dict(type='message',**role))).encode()+b'\n'
            old = self.session.read_bytes()
            self.append(msg)
            self.assertEqual(self.cli_call('preflight',self.path)[0],1)
            self.session.write_bytes(old)
            with self.subTest(role=role), self.assertRaises(td.Refusal):
                td.follow(dict(state='queued',wire=self.wire,request=self.q),
                          map(td.event,[self.start(),self.match(),msg,self.final(),self.end()]))

    def test_orphan_repeat_cannot_erase_input(self):
        old = self.session.read_bytes()
        repeat = line('task_complete',turn_id=self.q['turn'])
        for item in (line('user_message',message='改动'),line('user',text='改动')):
            for padding in (b'',b'x'*td.TAIL+b'\n'):
                with self.subTest(tail=bool(padding),event=item[:32]):
                    self.session.write_bytes(old+padding+item+repeat)
                    self.assertEqual(self.cli_call('preflight',self.path)[0],1)
        self.assertFalse(self.calls)

    def test_archive_duplicate(self):
        archive = self.root/'archived_sessions'
        for folder in (archive,archive/'2030/04/05'):
            folder.mkdir(parents=True)
            dup = folder/self.session.name
            shutil.copyfile(self.session,dup)
            with self.subTest(folder=folder):
                self.assertEqual(self.cli_call('preflight',self.path)[0],1)
            dup.unlink()
        self.assertEqual(self.send(),'queued')
        shutil.copyfile(self.session,archive/self.session.name)
        self.append(self.start(),self.match(),self.final(),self.end())
        self.assertEqual(self.store.review(self.task)['state'],'unknown')

    def test_changed_mapping_and_project(self):
        reg = self.reg.read_text(encoding='utf8')
        self.reg.write_text(reg.replace(self.q['thread'],self.turn),encoding='utf8')
        self.assertEqual(self.cli_call('preflight',self.path)[0],1)
        self.reg.write_text(reg,encoding='utf8')
        self.path.write_text(json.dumps(dict(self.q,project=str(self.log))))
        self.assertEqual(self.cli_call('preflight',self.path)[0],1)

    @unittest.skipUnless(sys.platform=='win32','Windows extended path')
    def test_extended_session_cwd(self):
        rest = self.session.read_bytes().split(b'\n',1)[1]
        for path,code in ((self.root,0),(self.log,1),(self.root/'missing',1)):
            extended = '\\\\?\\'+str(path)
            self.session.write_bytes(line('session_meta',id=self.q['thread'],cwd=extended)+rest)
            self.assertEqual(self.cli_call('preflight',self.path)[0],code)


if __name__=='__main__':
    unittest.main(verbosity=2)
