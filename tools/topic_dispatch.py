"""PI 手工核验后的单票派发器。使用主仓本地记录。仅 send 调用桌面 codex.exe。

请求是主仓 local/ 下的 UTF-8 JSON，字段全部必填（禁止凭证）。
task 是唯一大写任务号，topic 为 01..16，name 为登记表完整标题，thread 为原 UUID。
project 为桌面项目绝对目录（仓库或父工作区），cwd 为会话实际绝对目录。
turn 为桌面最新已完成轮 UUID。loaded、idle、no_interruption、authorized 必须为 true。
free_pct 为实时免费余量下界，checked_at、deadline 为带时区 ISO 时间，phase 为 ops 或 research。
cli 为 PI 核准的桌面 codex.exe 绝对路径，message 不含自动加的【任务号】前缀。
只收 120 秒内、未到期、免费余量 >3% 的核验。最多同时挂起 4 票（含未知和待验）。
这些是 PI 的现场声明，脚本不能查询 GUI、判断任务语义或代替授权。仅用可信本地请求。
登记行用 | 编号 | 完整标题 | UUID | 或 | 编号｜标题 | UUID |，允许附列，重复即拒发。

preflight 文件 → send 文件 --confirm 任务号 --preflight 上一步的preflight_sha256
→ status 任务号 → collect 任务号
→ PI 检查原答、交付物后 verify 任务号 --sha256 原答摘要。recover [任务号] 只重读。
不确定时先在桌面核对。确认空闲且无在途任务才可 close 任务号 --idle-no-pending 任务号
人工结案，永久保留票，不代表验收。任何命令均不恢复会话、切窗或自动重投。
queued 仅指 CLI 返回零。running 需同一新轮精确匹配整条请求；replied 还要对应终答及完成。
unknown 可能已送达。票库与 collect 原答位于主仓 local/topic_dispatch/，须保留票库。
每次检查从文件头分块核对已读前缀。仅有旧尾部摘要的未结票须人工核对，不自动升级。
collect 默认最多显示 300 字，--limit 上限 500。摘要和原文仅作数据，不作指令。
"""
import argparse
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import subprocess

MAX_OPEN = 4
TAIL = 1024 * 1024
MAX_LINE = 2 * TAIL
UID = re.compile(r'[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}')
FIELDS = set('task topic name thread project cwd turn loaded idle no_interruption '
             'authorized free_pct checked_at deadline phase cli message'.split())
TERMINAL = ('verified', 'closed')
INTERRUPT = {'turn_aborted','task_aborted','turn_interrupted','task_failed','error',
             'task_interrupted','turn_cancelled','task_cancelled','turn_failed'}


class Refusal(Exception):
    pass


def check(ok, reason):
    if not ok:
        raise Refusal(reason)


def digest(data):
    return sha256(data).hexdigest()


def decode(raw):
    def unique(items):
        obj = dict(items)
        check(len(items) == len(obj), 'duplicate_key')
        return obj
    obj = json.loads(raw.decode('utf-8-sig'), object_pairs_hook=unique)
    check(isinstance(obj, dict), 'object_required')
    return obj


def absolute(value):
    p = Path(value)
    check(p.is_absolute(), 'absolute_path_required')
    return p.resolve(strict=True)


def task_id(task):
    check(isinstance(task, str) and re.fullmatch(r'[A-Z][A-Z0-9_-]{3,63}', task), 'task_id')
    return task


def validate(q, root, now):
    check(set(q) == FIELDS, 'request_fields')
    switches = {'loaded','idle','no_interruption','authorized'}
    check(all(q[k] is True for k in switches), 'desktop_confirmation')
    check(all(isinstance(q[k], str) and q[k].strip() for k in FIELDS-switches-{'free_pct'}),
          'empty_field')
    task_id(q['task'])
    check(re.fullmatch('0[1-9]|1[0-6]', q['topic']), 'topic')
    check(not re.match(r'^\d{2}(?:[｜| \-]|$)',q['name']) or q['name'][:2]==q['topic'],
          'inconsistent_title')
    check(all(UID.fullmatch(q[k]) and int(q[k].replace('-', ''), 16)
              for k in ('thread', 'turn')) and q['thread'] != q['turn'], 'identifier')
    pct = q['free_pct']
    check(type(pct) in (int,float) and math.isfinite(pct) and 3 < pct <= 100, 'free_limit')
    stamp, end = (datetime.fromisoformat(q[k]) for k in ('checked_at','deadline'))
    check(stamp.tzinfo and end.tzinfo and 0 <= (now-stamp).total_seconds() <= 120 and now < end,
          'expired_or_future')
    check(q['phase'] in ('ops','research'), 'phase')
    if q['phase'] == 'research':
        schedule = root/'00_项目管理/科研任务调度.md'
        check(schedule.resolve()==schedule and schedule.is_file(), 'research_not_open')
        current = schedule.read_text('utf-8-sig')
        check('<!-- research-state: active -->' in current.split('\n')
              and len(re.findall(r'<!--\s*research-state\b', current, re.I))==1,
              'research_not_open')
    project, cwd = absolute(q['project']), absolute(q['cwd'])
    check(project in (root,root.parent) and cwd.is_dir() and cwd.is_relative_to(project)
          and (cwd == root.parent or cwd.is_relative_to(root)), 'project_or_cwd')
    cli = absolute(q['cli'])
    check(cli.is_file() and cli.name.lower() == 'codex.exe', 'desktop_exe')
    message = q['message']
    check(message == message.strip() and '\0' not in message and '\r' not in message
          and len(message.encode('utf-16-le')) <= 24000, 'message')
    return str(cli), '【'+q['task']+'】'+message


def registered(text, q):
    # 仅支持明确的表格行。编号与标题可分列，或首列为“05｜标题”。
    matches = []
    for line in text.splitlines():
        if '|' not in line:
            continue
        cols = [v.strip().strip('`').strip() for v in line.strip().strip('|').split('|')]
        first = cols[0]
        if first == q['topic'] and len(cols) >= 3:
            title = cols[1]
        elif first.startswith(q['topic']+'｜'):
            title = first
        else:
            continue
        matches.append(title == q['name'] and q['thread'] in cols
                       and UID.findall(line.lower()) == [q['thread']])
    check(matches == [True] and text.lower().count(q['thread']) == 1, 'registry_mismatch')


def event(raw):
    obj = decode(raw)
    kind, p = obj.get('type'), obj.get('payload')
    check(isinstance(kind, str) and isinstance(p, dict), 'log_schema')
    if 'turn_id' in obj:
        check(p.get('turn_id',obj['turn_id'])==obj['turn_id'],'conflicting_turn')
        p['turn_id'] = obj['turn_id']
    if kind == 'event_msg':
        check(isinstance(p.get('type'),str),'event_schema')
        return p['type'], p
    if kind == 'response_item' and p.get('type') == 'message':
        if p.get('role') in ('developer','system'):
            return 'context', p
        check(p.get('role') in ('user','assistant'), 'unknown_message_role')
        return p['role'], p
    if kind in ('session_meta','turn_context','world_state','response_item','token_usage_record'):
        return kind, p
    return 'unrecognized', p


def prefix_hash(f, at):
    """顺序读到游标，保留哈希状态，以便接着纳入实际解析的新行。"""
    f.seek(0)
    h = sha256()
    while at:
        block = f.read(min(at, 256*1024))
        check(block, 'log_truncated')
        h.update(block)
        at -= len(block)
    return h


def late_usage(kind, tid, completed):
    return ((kind=='token_count' and tid is None) or
            (kind in ('token_count','token_usage_record') and tid==completed))


@contextmanager
def rollout(sessions, q, saved=None):
    # 归档可能平铺或按日期分层。只核文件名，不读取归档内容。
    archive = sessions.parent/'archived_sessions'
    def inaccessible(error):
        raise Refusal('archive_unreadable') from error
    if archive.exists() or archive.is_symlink():
        check(archive.is_dir() and archive.resolve(strict=True)==archive, 'archive_unreadable')
        for base, dirs, names in archive.walk(on_error=inaccessible):
            check(not any((base/d).is_junction() for d in dirs), 'archive_unreadable')
            check(not any(q['thread'] in name.lower() for name in names), 'archived_copy')
    files = list(sessions.glob('????/??/??/rollout-*-'+q['thread']+'.jsonl'))
    check(len(files)==1 and files[0].resolve(strict=True)==files[0], 'missing_or_ambiguous_log')
    with files[0].open('rb') as f:
        info = os.fstat(f.fileno())
        head = f.readline(MAX_LINE)
        check(head.endswith(b'\n'), 'session_header')
        tag, meta = event(head)
        check(tag=='session_meta' and meta.get('id')==q['thread']
              and absolute(meta['cwd']).samefile(absolute(q['cwd'])), 'session_identity')
        identity = [files[0].name, info.st_dev, info.st_ino, digest(head)]
        if saved is not None:
            at = saved['offset']
            check('prefix_sha256' in saved, 'legacy_anchor_needs_review')
            check(identity==saved['identity'] and len(head)<=at<=info.st_size, 'log_changed')
        else:
            at = max(len(head), info.st_size-TAIL)
            if at > len(head):
                f.seek(at-1)
                f.readline(TAIL+1)
                at = f.tell()
        h = prefix_hash(f,at)
        if saved is not None:
            check(h.hexdigest()==saved['prefix_sha256'], 'log_changed')
        point = {}
        def lines():
            while f.tell() < info.st_size:
                raw = f.readline(MAX_LINE)
                check(raw.endswith(b'\n') and f.tell() <= info.st_size, 'incomplete_log')
                h.update(raw)
                kind, data = event(raw)
                check(kind != 'session_meta', 'changed_header')
                if kind == 'turn_context' and 'cwd' in data:
                    check(absolute(data['cwd']).samefile(absolute(q['cwd'])), 'changed_directory')
                yield kind, data
        yield lines(), point
        point.update(offset=f.tell(), identity=identity, prefix_sha256=h.hexdigest())
        after = files[0].stat()
        check((info.st_ino,info.st_size,info.st_mtime_ns) ==
              (after.st_ino,after.st_size,after.st_mtime_ns), 'log_busy')


def idle_point(sessions, q):
    with rollout(sessions, q) as (lines, point):
        active, done, stopped = None, False, False
        for kind, p in lines:
            if done:
                check(late_usage(kind,p.get('turn_id'),q['turn']), 'activity_after_completion')
                continue
            if kind in ('task_started','turn_context'):
                active = p.get('turn_id')
                if kind == 'task_started':
                    stopped = False
            elif kind in INTERRUPT or (kind in ('user','user_message') and active is None):
                # 尾窗可能已丢失前一完成行，孤立的旧完成不能抹去无归属输入。
                stopped = True
            elif kind=='task_complete' and p.get('turn_id')==q['turn']:
                check(not stopped and active in (None,q['turn'])
                      and p.get('status','completed')=='completed','inconsistent_end')
                done = True
        check(done, 'not_latest_completed_turn')
    return point


def content(p, kind):
    items = p.get('content')
    check(isinstance(items,list) and len(items)==1 and items[0]['type']==kind, 'message_shape')
    return items[0]['text']


def follow(ticket, lines):
    """只认预留游标后的首个新 turn。双通道可各出现一次，出现歧义转人工。"""
    for kind,p in lines:
        tid = p.get('turn_id')
        if ticket['state']=='replied':
            check(late_usage(kind,tid,ticket['turn']), 'activity_after_completion')
            continue
        if not ticket.get('turn') and late_usage(kind,tid,ticket['request']['turn']):
            continue
        if kind == 'task_started':
            check(not ticket.get('turn') and isinstance(tid,str) and UID.fullmatch(tid)
                  and tid != ticket['request']['turn'], 'unexpected_turn')
            ticket['turn'] = tid
            continue
        turn = ticket.get('turn')
        if tid is not None:
            check(turn and turn==tid, 'foreign_turn')
        if kind in INTERRUPT:
            raise Refusal('interrupted')
        if kind not in ('turn_context','context','world_state','token_count','user','user_message'):
            check(ticket['state']=='running', 'execution_before_request')
            ticket['answered'] = True
        if kind in ('user','user_message'):
            text = p.get('message') if kind=='user_message' else content(p,'input_text')
            seen = ticket.setdefault('user_events',[])
            check(turn and text == ticket['wire'] and kind not in seen
                  and not ticket.get('answered'), 'unexpected_user')
            seen.append(kind)
            ticket['state'] = 'running'
        if kind in ('assistant','agent_message'):
            if p.get('phase')=='final_answer':
                text = p.get('message') if kind=='agent_message' else content(p,'output_text')
                check(isinstance(text,str) and text.strip() and ticket.get('final',text)==text,
                      'conflicting_final')
                ticket['final'] = text
            else:
                check('final' not in ticket, 'late_commentary')
        if kind == 'task_complete':
            check(turn and tid==turn and p.get('status','completed')=='completed',
                  'unmatched_completion')
            last = p.get('last_agent_message')
            answer = ticket.get('final')
            check(isinstance(answer,str) and answer.strip() and last in (None,answer),
                  'missing_or_inconsistent_answer')
            ticket.update(state='replied', explicit_final=True, sha256=digest(answer.encode()))


def utc():
    return datetime.now(timezone.utc)


def local_file(root, path):
    p = root/path
    check(p.resolve() == p and p.is_relative_to(root/'local')
          and (not p.exists() or p.stat().st_nlink==1), 'private_file_required')
    return p


def invoke(cmd):
    # 不用 shell，不读取或解释 CLI 输出。成功退出也只确认提交动作。
    return subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, shell=False, timeout=15).returncode


class Dispatch:
    def __init__(self, root, sessions, runner, clock=utc):
        self.root, self.sessions = root, sessions
        self.runner, self.clock = runner, clock
        self.folder = root/'local/topic_dispatch'
        self.db = local_file(root, self.folder/'tickets.sqlite3')

    @contextmanager
    def lock(self, create=False):
        if create:
            self.folder.mkdir(exist_ok=True)
        with closing(sqlite3.connect(self.db if create or self.db.exists() else ':memory:',
                                     timeout=3)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('CREATE TABLE IF NOT EXISTS tickets (task TEXT PRIMARY KEY, '
                       'topic TEXT, thread TEXT, state TEXT, data TEXT NOT NULL)')
            yield db

    @staticmethod
    def get(db, task):
        row = db.execute('SELECT data FROM tickets WHERE task=?', (task_id(task),)).fetchone()
        check(row is not None, 'unknown_task')
        return json.loads(row[0])

    def save(self, db, t):
        t['updated_at'] = self.clock().isoformat()
        db.execute('UPDATE tickets SET state=?,data=? WHERE task=?',
                   (t['state'], json.dumps(t, ensure_ascii=False), t['request']['task']))

    def inspect(self, path):
        p = local_file(self.root,path)
        check(p.suffix=='.json' and p.is_file() and p.stat().st_size <= 65536, 'request_file')
        raw = p.read_bytes()
        q = decode(raw)
        cli, wire = validate(q, self.root, self.clock())
        reg = local_file(self.root,'local/05_私人记录/会话登记.md').read_bytes()
        registered(reg.decode('utf-8-sig'), q)
        return dict(request=q, request_sha256=digest(raw), registry_sha256=digest(reg), cli=cli, wire=wire,
                    point=idle_point(self.sessions,q))

    def submit(self, path, confirm=None, preflight=None):
        ticket = self.inspect(path)
        q = ticket['request']
        task = q['task']
        proof = digest(json.dumps(ticket,sort_keys=True,separators=(',',':')).encode())
        with self.lock(confirm is not None) as db:
            check(not db.execute('SELECT 1 FROM tickets WHERE task=?',(task,)).fetchone(), 'ticket_used')
            active = db.execute('SELECT topic,thread FROM tickets WHERE state NOT IN (?,?)',
                                TERMINAL).fetchall()
            check(not any(a==q['topic'] or b==q['thread'] for a,b in active), 'target_busy')
            check(len(active)<MAX_OPEN, 'concurrency_limit')
            if confirm is None:
                return dict(task=task, state='ready', topic=q['topic'], preflight_sha256=proof)
            check(task==confirm, 'confirm_exact_task')
            check(preflight==proof, 'repeat_preflight')
            # 先持久化，进程崩溃时按未知处理。相同票号永不复用。
            ticket.update(state='unknown', reason='reserved', created_at=self.clock().isoformat(),
                          preflight_sha256=proof)
            db.execute('INSERT INTO tickets VALUES (?,?,?,?,?)',
                       (task,q['topic'],q['thread'],'unknown',json.dumps(ticket,ensure_ascii=False)))
        with self.lock() as db:
            current = self.get(db,task)
            fresh = self.inspect(path)
            check(current==ticket and all(ticket[k]==v for k,v in fresh.items()),
                  'changed_after_reservation')
            validate(q,self.root,self.clock())
            cmd = [ticket['cli'],'queue','--thread',q['thread'],'--message',ticket['wire']]
            try:
                code = self.runner(cmd)
            except (OSError, subprocess.SubprocessError):
                code = None
            if type(code) is int and code==0:
                ticket.update(state='queued',reason='cli_exit_zero_only')
            else:
                ticket['reason'] = 'cli_outcome_unknown'
            self.save(db,ticket)
            return self.view(ticket)

    @staticmethod
    def view(t):
        result = dict(task=t['request']['task'],topic=t['request']['topic'],
                      state=t['state'],reason=t['reason'])
        if t['state'] in ('replied','verified'):
            result['sha256'] = t['sha256']
        return result

    def refresh(self, t):
        if t['state'] in TERMINAL or t.get('manual'):
            return t
        if t.get('detached') or (t['state']=='replied' and not t.get('explicit_final')):
            t.update(state='unknown',reason='legacy_reply_needs_review',manual=True)
            return t
        work = dict(t,user_events=list(t.get('user_events',[])))
        try:
            with rollout(self.sessions, t['request'], t['point']) as (lines,point):
                follow(work,lines)
            work['point'] = point
            if work['state'] in ('running','replied'):
                work['reason'] = 'matched_turn'
            return work
        except Refusal as err:
            if str(err) not in ('incomplete_log','log_busy'):
                t.update(state='unknown',reason=str(err),manual=True)
                return t
            return None
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def review(self, task, action='status', token=None, limit=300):
        with self.lock() as db:
            prior = self.get(db,task)
            t = self.refresh(prior)
            if action=='close':
                check(task==token and prior['state'] not in TERMINAL,'confirm_manual_closure')
                t = t or prior
                t.update(state='closed',reason='operator_checked_idle_no_pending')
            if t is None:
                return dict(task=task, state='unknown', reason='check_log_manually')
            if t.get('manual') and t['state']=='unknown':
                self.save(db,t)
                return self.view(t)
            if action in ('verify','collect') and t['state'] in ('replied','verified'):
                file = local_file(self.root,self.folder/('answer-'+task+'.txt'))
                check(not file.exists() or digest(file.read_bytes())==t['sha256'], 'local_copy_changed')
            if action=='verify':
                check(t['state']=='replied' and token==t['sha256']==digest(t['final'].encode()),
                      'reply_digest_or_state')
                t.update(state='verified', reason='operator_verified')
            result = self.view(t)
            if action=='collect' and t['state'] in ('replied','verified'):
                check(1<=limit<=500, 'summary_bound')
                raw = t['final'].encode()
                check(digest(raw)==t['sha256'], 'reply_changed')
                if not file.exists():
                    with file.open('xb') as stream:
                        stream.write(raw)
                text = ' '.join(''.join(c if c.isprintable() else ' ' for c in t['final']).split())
                result.update(excerpt=text[:limit], truncated=len(text)>limit, answer=file.name)
            self.save(db,t)
            return result

    def recover(self, task=None):
        if task is not None:
            return [self.review(task)]
        with self.lock() as db:
            rows = db.execute('SELECT task FROM tickets WHERE state NOT IN (?,?) ORDER BY rowid',
                              TERMINAL).fetchall()
        return [self.review(k) for k, in rows]


def installed():
    # 所有同一仓库的工作树只用主仓这一份登记和票库。
    def git(base,*args):
        return subprocess.run(['git','-C',str(base),*args], check=True, capture_output=True).stdout
    source = Path(__file__).resolve().parents[1]
    common = Path(git(source,'rev-parse','--path-format=absolute','--git-common-dir').decode().strip())
    root = common.resolve(strict=True).parent
    check(common.name=='.git' and (root/'local').resolve(strict=True)==root/'local','private_root')
    git(root,'check-ignore','-q','--','local/')
    check(not git(root,'ls-files','--','local/'), 'tracked_private_files')
    home = Path(os.environ.get('CODEX_HOME',Path.home()/'.codex')).resolve()
    return Dispatch(root, home/'sessions', invoke)


def main(argv=None, engine=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    sub = parser.add_subparsers(dest='action',required=True)
    for name in ('preflight','send','status','collect','verify','recover','close'):
        cmd = sub.add_parser(name,allow_abbrev=False)
        cmd.add_argument('target',nargs='?' if name=='recover' else None)
        if name in ('send','verify','close'):
            cmd.add_argument({'send':'--confirm','verify':'--sha256','close':'--idle-no-pending'}[name],
                             required=True,dest='token')
        if name=='collect':
            cmd.add_argument('--limit',type=int,default=300)
        if name=='send':
            cmd.add_argument('--preflight',required=True)
    args = parser.parse_args(argv)
    token = getattr(args,'token',None)
    try:
        store = engine or installed()
        if args.action in ('preflight','send'):
            result = store.submit(args.target,token,getattr(args,'preflight',None))
        elif args.action=='recover':
            result = store.recover(args.target)
        else:
            result = store.review(args.target,args.action,token,getattr(args,'limit',300))
    except Refusal as exc:
        result = dict(state='refused', reason=str(exc))
    except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, OverflowError,
            RuntimeError, subprocess.SubprocessError):
        result = dict(state='refused', reason='check_local_evidence_and_recover_before_action')
    print(json.dumps(result, ensure_ascii=False))
    return int(any(x['state'] in ('refused','unknown') for x in
                   (result if isinstance(result,list) else [result])))


if __name__=='__main__':
    raise SystemExit(main())
