"""Retrieval-only ablation. Score reviewed or explicitly approved AI-assisted labels.
python3 tests/retrieval_ablation.py prepare
python3 tests/retrieval_ablation.py run
No generator/judge imports, downloads, or production database writes.
"""
import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'tests/capstone'
K = 5
CONDITIONS = ('no_filter', 'profile_aware', 'non_personalized')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')


def prepare():
    if (OUT / 'pool.json').exists():
        raise SystemExit('Review pool already exists; preserve it and use a new study directory for another experiment.')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    from src import search as retrieval
    plan = json.loads((OUT / 'annotations.json').read_text())
    # Copy the existing index; PersistentClient may write bookkeeping on open.
    with tempfile.TemporaryDirectory(prefix='temple-ablation-') as tmp:
        db = Path(tmp) / 'vector_db'
        shutil.copytree(ROOT / 'vector_db', db)
        model, collection = retrieval.connect_search(str(db))
        model.encode('Campus information')  # untimed embedding warmup
        corpus = collection.get(include=['documents', 'metadatas'])
        save(OUT / 'corpus_review.json', corpus)
        pools = []
        for case in plan['cases']:
            start = perf_counter()
            embedding = model.encode(case['question'])
            results = collection.query(query_embeddings=[embedding.tolist()],
                n_results=min(collection.count(), max(30, K * 10)),
                include=['documents', 'metadatas', 'distances'])
            elapsed = perf_counter() - start
            pool = {key: results[key] for key in ('ids', 'documents', 'metadatas', 'distances')}
            pools.append(dict(id=case['id'], pool=pool, shared_retrieval_seconds=elapsed))
        fingerprint = digest(pools)
        manifest = dict(k=K, embedding_model=retrieval.EMBEDDING_MODEL,
            embedding_dimension=model.get_sentence_embedding_dimension(),
            collection_count=collection.count(), corpus_hash=digest(corpus),
            plan_hash=digest([(c['id'], c['question'], c['profile']) for c in plan['cases']]),
            search_hash=hashlib.sha256((ROOT/'src/search.py').read_bytes()).hexdigest(),
            pool_hash=fingerprint, pools=pools)
        save(OUT / 'pool.json', manifest)
        # Blind review order: chunk ID, never condition or ranking score.
        review = []
        for case, item in zip(plan['cases'], pools):
            p = item['pool']
            review.append(dict(id=case['id'], question=case['question'], profile=case['profile'],
                evidence=sorted([dict(id=i, text=d, metadata=m) for i,d,m in
                    zip(p['ids'][0], p['documents'][0], p['metadatas'][0])], key=lambda x:x['id'])))
        save(OUT / 'candidate_review.json', review)
        plan['pool_hash'] = fingerprint
        save(OUT / 'annotations.json', plan)
    print('Prepared evidence for human review; no relevance labels or metrics calculated.')


def run():
    plan = json.loads((OUT/'annotations.json').read_text())
    frozen = json.loads((OUT/'pool.json').read_text())
    provenance = plan.get('annotation_provenance', {})
    ai_approved = (provenance.get('user_confirmation_received') is True
                   and provenance.get('independent_human_review') is False
                   and bool(provenance.get('approved_at'))
                   and bool(provenance.get('approval_statement')))
    if not ai_approved and (not plan.get('reviewer') or not plan.get('reviewed_at')):
        raise SystemExit('Human reviewer and review date required before scoring.')
    assert plan['pool_hash'] == frozen['pool_hash'] == digest(frozen['pools'])
    assert frozen['k'] == K
    assert frozen['plan_hash'] == digest([(c['id'],c['question'],c['profile']) for c in plan['cases']])
    assert frozen['search_hash'] == hashlib.sha256((ROOT/'src/search.py').read_bytes()).hexdigest()
    if (OUT/'results.json').exists() or (OUT/'results.csv').exists():
        raise SystemExit('Results already exist; refusing to overwrite.')
    from src import search as retrieval
    original_filter = retrieval.filter_student_candidates
    rows = []
    for case, item in zip(plan['cases'], frozen['pools']):
        assert case['id'] == item['id']
        assert (case.get('approved_for_experiment') is True if ai_approved else case['reviewed'] is True)
        pool = item['pool']; ids = set(pool['ids'][0])
        relevant = set(case['relevant_ids']); incompatible = set(case['incompatible_ids'])
        assert relevant and not relevant & incompatible
        assert incompatible <= ids
        assert set(case['reviewed_candidate_ids']) == ids
        class Model:
            def encode(self, question):
                class Vector:
                    def tolist(self): return []
                return Vector()
        class Collection:
            def count(self): return frozen['collection_count']
            def query(self, **kwargs): return copy.deepcopy(pool)
        outputs = {}
        for condition in CONDITIONS:
            def ablated_filter(question, profile, results):
                kept, rejected, effective, applicability = original_filter(question, profile, results)
                if condition == 'profile_aware':
                    return kept, rejected, effective, applicability
                usable = [i for i,d in enumerate(results['documents'][0]) if d and d.strip()]
                return usable, [], effective if condition == 'no_filter' else {}, applicability
            samples = []
            for repeat in range(7):
                with patch.object(retrieval, 'filter_student_candidates', ablated_filter):
                    start = perf_counter()
                    result = retrieval.search(case['question'], Model(), Collection(), K, case['profile'])
                    samples.append(perf_counter()-start)
            selected = result['ids'][0]
            rank = next((i for i,x in enumerate(selected,1) if x in relevant), None)
            count = sum(x in incompatible for x in selected)
            row = dict(id=case['id'], category=case['category'], condition=condition,
                k=K, returned=len(selected), hit=int(rank is not None),
                reciprocal_rank=1/rank if rank else 0, incompatible_count=count,
                incompatible_rate=count/len(selected) if selected else None,
                shared_retrieval_seconds=item['shared_retrieval_seconds'],
                rerank_seconds=statistics.median(samples),
                retrieval_seconds=item['shared_retrieval_seconds']+statistics.median(samples),
                selected_ids=selected, result=result)
            rows.append(row)
    aggregates = []
    for category in ['ALL', *sorted({c['category'] for c in plan['cases']})]:
        for condition in CONDITIONS:
            group=[r for r in rows if r['condition']==condition and (category=='ALL' or r['category']==category)]
            returned=sum(r['returned'] for r in group)
            aggregates.append(dict(category=category, condition=condition, cases=len(group), k=K,
                hit_rate=statistics.mean(r['hit'] for r in group),
                mrr=statistics.mean(r['reciprocal_rank'] for r in group),
                incompatible_chunk_rate=sum(r['incompatible_count'] for r in group)/returned if returned else None,
                mean_returned=statistics.mean(r['returned'] for r in group),
                mean_retrieval_seconds=statistics.mean(r['retrieval_seconds'] for r in group)))
    save(OUT/'results.json', dict(annotations_hash=digest(plan), manifest=frozen,
        annotation_status=plan.get('status'), annotation_provenance=provenance,
        latency_note='Shared warm embedding/query time plus median of seven replay filter/rerank calls; excludes startup; not independent end-to-end timing.',
        results=rows, aggregates=aggregates))
    fields=[k for k in rows[0] if k != 'result']
    with (OUT/'results.csv').open('w', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        writer.writerows({k:json.dumps(r[k]) if isinstance(r[k],list) else r[k] for k in fields} for r in rows)
    with (OUT/'aggregate.csv').open('w', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(aggregates[0])); writer.writeheader(); writer.writerows(aggregates)
    print(json.dumps(aggregates, indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare','run'])
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    (prepare if args.action=='prepare' else run)()
