"""Run the trained swap ranker with optional cloud shortlist selection."""
import json
import os
import random
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from workbench.candidate_generation import (
    candidate_batch, degree_similarity_score, failure_snapshots, failure_split_score, swap_key,
)
from topology_robustness.edits import apply_inplace
from topology_robustness.llm_client import chat, have_key

MODEL_METHODS = {
    'graph_transformer': '图 Transformer 初筛',
    'graph_transformer_llm': '图 Transformer + 大模型复选',
}
CHECKPOINT = Path(__file__).resolve().parents[1] / 'results' / 'multi_attack_graph_transformer.pt'


@lru_cache(maxsize=1)
def load_ranker():
    try:
        import torch
        from topology_robustness.swap_ranker import GraphTransformer

        torch.set_num_threads(2)
        checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
        model = GraphTransformer()
        model.load_state_dict(checkpoint['model'])
        return model.eval()
    except (ImportError, OSError, RuntimeError, KeyError) as error:
        raise ValueError('图 Transformer 加载失败，请检查 PyTorch、NumPy 和模型权重。') from error


def request_selection(candidates, objective, model):
    prompt = (
        f'Select candidate double-edge swaps to maximize the area under the largest surviving '
        f'component curve: {objective}. Each candidate is legal and preserves all degrees. '
        'The HDA split feature describes dynamic highest-degree removal. '
        'Choose exactly 4 distinct candidate IDs for simulation. '
        'Return JSON only as {"selected":[...]}. '
        f'Candidate actions and structural summaries: {json.dumps(candidates)}'
    )
    reply = chat([{'role': 'user', 'content': prompt}], model=model, temperature=0,
                 max_tokens=128, timeout=15, retries=0,
                 extra={'enable_thinking': False, 'response_format': {'type': 'json_object'}})
    obj = json.loads(reply['text'])
    selected = obj.get('selected') if isinstance(obj, dict) else None
    if (not isinstance(selected, list) or len(selected) != 4
            or not all(isinstance(key, str) and key in candidates for key in selected)
            or len(set(selected)) != 4):
        raise ValueError('Invalid candidate selection')
    return selected


def search(graph, budget, initial, method, scenario, evaluate):
    model = load_ranker()
    import torch
    from topology_robustness.swap_ranker import predict, represent

    graph = graph.copy()
    rng = random.Random(42)
    presentation = random.Random(43)
    excluded = set()
    moves, rounds = [], []
    current = initial
    use_llm = method == 'graph_transformer_llm'
    model_name = os.environ.get('WORKBENCH_MODEL', 'qwen3.8-flash')
    objective = ('remove the highest remaining degree node at each step, breaking ties by lowest ID'
                 if scenario == 0 else 'average over uniform random node deletion orders')
    # Each round evaluates at most four actions and accepts at most one.
    for _ in range(budget):
        if graph.n < 4 or len(graph.edge_list()) < 2:
            break
        pool, _, _ = candidate_batch(graph, 'legal_random', rng, 64, 8192, excluded)
        if not pool:
            break
        degrees = graph.degrees()
        snapshots = failure_snapshots(graph)
        state = dict(edges=graph.edge_list(), candidates=[dict(
            swap=swap.to_dict(), degree_similarity=degree_similarity_score(degrees, swap),
            failure_split_hda=failure_split_score(snapshots, swap)) for swap in pool])
        data = represent(graph.n, state)
        with torch.no_grad():
            scores = predict(model, tuple(value.unsqueeze(0) for value in data))[0, :, scenario]
        shortlist = scores.argsort(descending=True, stable=True).tolist()[:16]
        selected = shortlist[:4]
        status = 'graph_transformer'
        llm_seconds = 0.0
        if use_llm:
            if len(shortlist) <= 4:
                status = 'shortlist_small'
            elif not have_key():
                status = 'no_key'
            else:
                shuffled = shortlist.copy()
                presentation.shuffle(shuffled)
                ids = {f'C{i:02d}': index for i, index in enumerate(shuffled, 1)}
                summaries = {}
                for key, index in ids.items():
                    swap = pool[index]
                    row = state['candidates'][index]
                    summaries[key] = dict(**row['swap'],
                        endpoint_degrees={n: degrees[n] for edge in swap.removed for n in edge},
                        degree_similarity_change=round(row['degree_similarity'], 5),
                        hda_split_score=row['failure_split_hda'],
                        shared_neighbors=[len(graph.adj[u] & graph.adj[v])
                                          for u, v in (*swap.removed, *swap.added)])
                started = perf_counter()
                try:
                    chosen_ids = request_selection(summaries, objective, model_name)
                except ValueError:
                    status = 'invalid_reply'
                except (RuntimeError, TypeError, KeyError):
                    status = 'service_error'
                else:
                    chosen_indices = {ids[key] for key in chosen_ids}
                    selected = [index for index in shortlist if index in chosen_indices]
                    status = 'llm'
                llm_seconds = perf_counter() - started

        best_score, best_index = current, None
        evaluated = []
        for index in selected:
            changed = graph.copy()
            apply_inplace(changed, pool[index])
            score = evaluate(changed)
            evaluated.append(dict(**pool[index].to_dict(), gain=score-current))
            if score > best_score + 1e-12:
                best_score, best_index = score, index
        excluded.update(swap_key(pool[index]) for index in selected)
        if best_index is not None:
            swap = pool[best_index]
            apply_inplace(graph, swap)
            moves.append(dict(**swap.to_dict(), gain=best_score-current))
            current = best_score
            excluded.clear()
        rounds.append(dict(pool_size=len(pool), shortlist_size=len(shortlist), selection=status,
                           llm_seconds=llm_seconds, evaluated=evaluated,
                           accepted=pool[best_index].to_dict() if best_index is not None else None))
    return graph, moves, rounds, model_name if use_llm else None
