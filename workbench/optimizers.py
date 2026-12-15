"""Local, reproducible swap optimizers. Each candidate evaluation recomputes HDA."""
import random
from collections import namedtuple

from topology_robustness.attacks import hda_order
from topology_robustness.edits import Swap, SwapGenerator, apply_inplace, is_legal
from topology_robustness.robustness import robustness_r

METHODS = {
    'greedy': '抽样贪心搜索', 'degree': '度数同配启发式', 'genetic': '遗传搜索',
    'regression': '在线线性收益预测', 'q_learning': '表格 Q 学习',
    'smart': 'Smart Rewiring（论文适配）', 'forest': '随机森林收益预测',
}


def features(g, swap):
    """Degree similarity and shared-neighbor changes (bounded features)."""
    def stats(edges):
        similarity = overlap = 0.0
        for u, v in edges:
            a, b = g.adj[u], g.adj[v]
            similarity += min(len(a), len(b)) / max(len(a), len(b), 1)
            overlap += len(a & b) / max(len(a | b), 1)
        return similarity / 2, overlap / 2
    old, new = stats(swap.removed), stats(swap.added)
    return (1.0, new[0]-old[0], new[1]-old[1], new[0], new[1])


def smart_pool(g, rng):
    pool = []; seen = set()
    for _ in range(256):
        i = rng.randrange(g.n)
        ns = sorted(v for v in g.adj[i] if g.degree(v)>1)
        if len(ns)<2: continue
        rng.shuffle(ns); ns.sort(key=g.degree)
        j,k=ns[0],ns[-1]
        m=rng.choice(sorted(g.adj[j])); n=rng.choice(sorted(g.adj[k]))
        if len({i,j,k,m,n})!=5: continue
        removed=tuple(sorted(tuple(sorted(e)) for e in [(j,m),(k,n)]))
        added=tuple(sorted(tuple(sorted(e)) for e in [(j,k),(m,n)]))
        a=Swap(removed,added)
        if (removed,added) not in seen and is_legal(g,a):
            pool.append(a); seen.add((removed,added))
        if len(pool)==32: break
    return pool


def evaluate(g, swap):
    h = g.copy()
    apply_inplace(h, swap)
    return h, robustness_r(h, hda_order(h))


def entry(swap, score, previous):
    return dict(**swap.to_dict(), gain=score-previous)


def single_step(g, budget, current, method, evaluation_limit=None):
    generator = SwapGenerator(g, seed=42)
    if method == 'forest':
        try:
            from sklearn.ensemble import RandomForestRegressor
        except ImportError as exc:
            raise ValueError('Install scikit-learn to run the forest optimizer.') from exc
        forest = RandomForestRegressor(n_estimators=24, max_depth=5, min_samples_leaf=2, random_state=42, n_jobs=1)
        samples, targets = [], []
    weights = [0.0]*5
    moves = []
    count = 0
    for step in range(budget):
        if evaluation_limit is not None and count >= evaluation_limit:
            break
        pool = smart_pool(g, generator.rng) if method == 'smart' else generator.sample_many(32)
        if method == 'forest' and step and pool:
            forest.fit(samples, targets)
            predictions = forest.predict([features(g,a) for a in pool])
            pool = [a for _,a in sorted(zip(predictions,pool),key=lambda item:item[0],reverse=True)[:8]]
        if method == 'degree':
            pool = sorted(pool, key=lambda a: features(g,a)[1], reverse=True)[:8]
        if method == 'regression' and step:
            # Reserve two candidates for exploration; fit only after choosing the batch.
            ranked = sorted(pool, key=lambda a: sum(w*x for w,x in zip(weights,features(g,a))), reverse=True)
            pool = ranked[:6] + generator.rng.sample(ranked[6:], min(2,len(ranked[6:])))
        if evaluation_limit is not None:
            pool = pool[:evaluation_limit - count]
        best, best_r = None, current
        for a in pool:
            _, score = evaluate(g,a)
            count += 1
            if method == 'regression':
                x = features(g,a)
                residual = (score-current)*g.n - sum(w*v for w,v in zip(weights,x))
                for i,v in enumerate(x):
                    weights[i] += 0.08*residual*v
            if method == 'forest':
                samples.append(features(g,a)); targets.append(score-current)
            if score > best_r:
                best, best_r = a, score
        if best is None:
            break
        generator.apply(best)
        moves.append(entry(best,best_r,current))
        current = best_r
    return g,moves,count


def genetic(g,budget,current,evaluation_limit=None):
    """Rolling horizon of up to three swaps. Genes are deterministic proposal seeds."""
    try:
        from deap.tools import selBest
    except ImportError as exc:
        raise ValueError('Install deap to run genetic search.') from exc
    individual = namedtuple('Individual', 'genes fitness')
    rng=random.Random(42)
    moves=[]
    count=0
    while len(moves)<budget and (evaluation_limit is None or count < evaluation_limit):
        length=min(3,budget-len(moves))
        population=[tuple(rng.randrange(2**32) for _ in range(length)) for _ in range(8)]
        cache={}
        best=(current,g,[])
        for generation in range(3):
            for genes in population:
                if evaluation_limit is not None and count >= evaluation_limit:
                    break
                if genes in cache: continue
                h=g; score=current; path=[]
                for seed in genes:
                    if evaluation_limit is not None and count >= evaluation_limit:
                        break
                    a=SwapGenerator(h,seed=seed).sample()
                    if a is None: break
                    h,new=evaluate(h,a); count+=1
                    path.append(entry(a,new,score)); score=new
                    if score>best[0]: best=(score,h,list(path))
                cache[genes]=score
            if generation == 2 or (evaluation_limit is not None and count >= evaluation_limit):
                break
            elite=[item.genes for item in selBest([individual(genes,cache[genes]) for genes in population],4)]
            population=list(elite[:2])
            for _ in range(6):
                a,b=rng.choices(elite,k=2); cut=rng.randrange(length+1)
                child=list(a[:cut]+b[cut:]); child[rng.randrange(length)]=rng.randrange(2**32)
                population.append(tuple(child))
        if not best[2]: break
        current,g,path=best; moves.extend(path)
    return g,moves,count


def q_learning(g,budget,initial,evaluation_limit=None):
    """Finite-horizon episodes on this input. Actions choose a proposal rule."""
    rng=random.Random(42); table={}; count=0
    best=(initial,g,[])
    for episode in range(12):
        h=g; score=initial; path=[]
        for step in range(budget):
            if evaluation_limit is not None and count >= evaluation_limit:
                return best[1], best[2], count
            pool=SwapGenerator(h,seed=rng.randrange(2**32)).sample_many(12)
            if not pool: break
            state=(min(3,step*4//budget),round((score-initial)*20))
            values=table.setdefault(state,[0.0]*3)
            action=rng.randrange(3) if rng.random()<0.25 else rng.choice([i for i,v in enumerate(values) if v==max(values)])
            if action==0: a=rng.choice(pool)
            else: a=max(pool,key=lambda s:features(h,s)[action])
            h,new=evaluate(h,a); count+=1
            reward=new-score; path.append(entry(a,new,score)); score=new
            next_state=(min(3,(step+1)*4//budget),round((score-initial)*20))
            future=max(table.get(next_state,[0])) if step+1<budget else 0
            values[action]+=0.25*(reward+0.95*future-values[action])
            if score>best[0]: best=(score,h,list(path))
    return best[1],best[2],count


def search(g, budget, initial, method, *, evaluation_limit=None):
    if method not in METHODS:
        raise ValueError('未知优化算法。')
    if evaluation_limit is not None and evaluation_limit < 0:
        raise ValueError('评估上限不能为负数。')
    if evaluation_limit == 0:
        return g, [], 0
    if method == 'genetic':
        return genetic(g, budget, initial, evaluation_limit)
    if method == 'q_learning':
        return q_learning(g, budget, initial, evaluation_limit)
    return single_step(g, budget, initial, method, evaluation_limit)
