"""本地网络拓扑优化工作台。运行 python -m workbench.server。"""
import argparse
import json
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import random
from statistics import mean
from time import perf_counter

from topology_robustness.graphs import from_edgelist, watts_strogatz
from workbench.optimizers import METHODS, search
from topology_robustness.attacks import hda_order, random_order
from workbench.model_search import MODEL_METHODS, search as model_search
from topology_robustness.robustness import robustness_r, robustness_curve
from topology_robustness.llm_client import chat, have_key

STATIC = Path(__file__).with_name('static')
LIMIT = 250
MAX_SWAPS = 200


def validate_budget(budget):
    if type(budget) != int or not 1 <= budget <= MAX_SWAPS:
        raise ValueError(f'换边预算须为 1–{MAX_SWAPS} 的整数。')


def parse_graph(text, kind):
    rows = [re.split(r'[,\s]+', line.strip()) for line in text.lstrip('\ufeff').splitlines() if line.strip() and not line.lstrip().startswith('#')]
    if not rows:
        raise ValueError('文件为空。')
    if kind == 'matrix':
        n = len(rows)
        if n > LIMIT or any(len(row) != n or set(row)-{'0','1'} for row in rows):
            raise ValueError('邻接矩阵必须是 0/1 方阵，最多 250 个节点。')
        if any(rows[i][i] != '0' or any(rows[i][j] != rows[j][i] for j in range(i)) for i in range(n)):
            raise ValueError('无向简单图要求矩阵对称且对角线为 0。')
        return from_edgelist(n, [(i,j) for i in range(n) for j in range(i) if rows[i][j]=='1']), list(map(str,range(n)))
    if kind != 'edges' or any(len(row) not in (1,2) for row in rows):
        raise ValueError('每行填写两个节点名；单独一个节点名表示声明节点。')
    names = {x for row in rows for x in row}
    if len(names)>LIMIT or any(len(x)>64 for x in names):
        raise ValueError('最多 250 个节点，节点名限 64 字符。')
    labels = sorted(names, key=lambda x:(0,int(x),x) if x.isascii() and x.isdigit() else (1,0,x))
    ids = {v:i for i,v in enumerate(labels)}
    edges = [tuple(sorted(ids[x] for x in row)) for row in rows if len(row)==2]
    if any(i==j for i,j in edges) or len(set(edges))!=len(edges):
        raise ValueError('边表包含自环或重复边，请检查文件。')
    return from_edgelist(len(labels),edges), labels


def snapshot(g):
    order = hda_order(g)
    curve = robustness_curve(g,order)
    curve[0] = g.largest_component_size()
    return dict(edges=sorted(g.edge_list()), order=order, curve=curve, r=robustness_r(g,order))


def optimize(g, budget, method="greedy", objective=None):
    validate_budget(budget)
    if not g.is_connected():
        raise ValueError('请使用连通网络进行优化。')
    start = perf_counter()
    before = snapshot(g)
    if method in MODEL_METHODS:
        objective = 'random_failure' if objective is None else objective
        if objective not in ('hda', 'random_failure'):
            raise ValueError('请选择随机节点失效或动态最高度失效。')
        scenario = 0 if objective == 'hda' else 2
        if scenario == 2:
            rng = random.Random(44)
            orders = [random_order(g.n, seed) for seed in rng.sample(range(2**32), 88)]

            def average_score(graph, sequences):
                return mean(robustness_r(graph, order) for order in sequences)

            def evaluate(graph):
                return average_score(graph, orders[:24])
        else:
            def evaluate(graph):
                return robustness_r(graph, hda_order(graph))

        baseline = evaluate(g) if scenario == 2 else before['r']
        final_graph, moves, rounds, model = model_search(g, budget, baseline, method, scenario, evaluate)
        after = snapshot(final_graph)
        validation = None
        if scenario == 2:
            validation = dict(before=average_score(g, orders[24:]), after=average_score(final_graph, orders[24:]),
                              sequences=64)
        return dict(before=before, after=after, moves=moves, rounds=rounds, model=model, objective=objective,
                    objective_before=baseline, objective_after=baseline + sum(move['gain'] for move in moves),
                    validation=validation, evaluations=sum(len(row['evaluated']) for row in rounds),
                    budget=budget, method=method, method_name=MODEL_METHODS[method], seed=42,
                    seconds=perf_counter()-start)
    final_graph, moves, evaluations = search(g, budget, before['r'], method)
    return dict(before=before, after=snapshot(final_graph), moves=moves, evaluations=evaluations,
                budget=budget, method=method, method_name=METHODS[method], seed=42, seconds=perf_counter()-start)


def model_reply(instruction, text):
    if not have_key():
        raise ValueError('服务尚未配置 QWEN_API_KEY。可使用本地解析和运行摘要。')
    try:
        return chat([{'role':'system','content':instruction},{'role':'user','content':text}],model=os.environ.get('WORKBENCH_MODEL','qwen3.8-flash'),temperature=0,max_tokens=450,timeout=40,retries=0,extra={'enable_thinking':False})['text'].strip()
    except Exception:
        raise ValueError('模型服务未返回结果。请检查服务配置，或切换本地模式。') from None


def dispatch(route,p):
    if route=='/api/sample':
        family = p.get('family', 'ws')
        if family in ('ba', 'er'):
            path = Path(__file__).with_name('samples') / f'{family}.txt'
            return {'text': path.read_text(encoding='utf-8')}
        if family != 'ws':
            raise ValueError('请选择 WS、BA 或 ER 示例网络。')
        g=watts_strogatz(32,k=4,p=.12,seed=7)
        return {'text':'\n'.join(f'{u} {v}' for u,v in sorted(g.edge_list()))}
    if route in ('/api/import','/api/run'):
        g,labels=parse_graph(p['text'],p['kind'])
        if route=='/api/import':
            return dict(labels=labels,connected=g.is_connected(),parts=len(g.components()),view=snapshot(g),llm=have_key())
        return dict(labels=labels,**optimize(g,p['budget'],p.get('method','greedy'),p.get('objective')))
    if route=='/api/plan':
        text=p['request'][:2000]; match=re.search(r'(\d+)\s*(?:次|步)',text)
        if p.get('model'):
            raw=model_reply('从用户要求提取最多换边次数。系统支持保度双边交换，每个节点度数不变。失效过程用于评估，不计入换边次数。只输出 JSON 整数预算，例如 {"budget":3}。无次数时默认5。',text)
            obj=json.loads(raw.removeprefix('```json').removesuffix('```').strip()); budget=obj['budget']; note='请确认执行设置：动态最高度失效、保持度数与连通、最多换边 '+str(budget)+' 次。其他要求请核对后再运行。'
            explicit=re.search(r'(\d+)\s*(?:次|步|swaps?\b)',text,re.I)
            if explicit:
                budget=int(explicit[1]); note=f'已识别明确预算 {budget} 次。请核对失效方式与换边约束后运行。'
        else:
            budget=int(match[1]) if match else 5; note='本地解析仅提取阿拉伯数字的次数。请核对预算与固定约束。'
        validate_budget(budget)
        return dict(budget=budget,note=note)
    if route=='/api/explain':
        return {'answer':model_reply('用中文根据运行记录回答。区分测量与推断，不虚构因果解释。当前步是两张图各自攻击序列的相同步数。',json.dumps(p,ensure_ascii=False)[:20000])}
    raise ValueError('未知操作。')


class Handler(BaseHTTPRequestHandler):
    def send(self,status,data,mime):
        self.send_response(status); self.send_header('Content-Type',mime); self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        routes={'/':('index.html','text/html'),'/app.js':('app.js','text/javascript'),'/style.css':('style.css','text/css')}
        if self.path not in routes: return self.send_error(404)
        name,mime=routes[self.path]; self.send(200,(STATIC/name).read_bytes(),mime+'; charset=utf-8')

    def do_POST(self):
        try:
            if self.headers.get_content_type()!='application/json': raise ValueError('需要 JSON 请求。')
            length=int(self.headers.get('Content-Length',0))
            if not 0<length<=2_000_000: raise ValueError('文件过大或内容为空。')
            result=dispatch(self.path,json.loads(self.rfile.read(length))); status=200
        except (ValueError,TypeError,KeyError,AttributeError) as e:
            result={'error':str(e)}; status=400
        self.send(status,json.dumps(result,ensure_ascii=False).encode(),'application/json; charset=utf-8')


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--port',type=int,default=8765); port=ap.parse_args().port
    with ThreadingHTTPServer(('127.0.0.1',port),Handler) as server:
        print(f'http://127.0.0.1:{port}',flush=True); server.serve_forever()
