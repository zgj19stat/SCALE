"""Verify the public schema, coverage denominators and graph construction offline."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rows(name, folder='data'):
    with open(ROOT / folder / (name + '.csv'), encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def registry(name, column, n, folder='data'):
    values = list(rows(name, folder))
    reg = {v[column]: v for v in values}
    assert '' not in reg and len(values) == len(reg) == n
    return reg


def main():
    if not __debug__:
        raise RuntimeError('Run without -O')
    info = json.loads((ROOT / 'version.json').read_text())
    assert info['version'] == 'V2' and info['status'] == 'frozen'
    assert (info['frozen_on'], info['authors'], info['paper_authors']) == ('2026-12-29', 30045, 125305)
    assert info['remove_shared_from'] == 'citing'
    for folder in ('data', 'coverage'):
        assert info[folder + '_sha256'] == {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in (ROOT / folder).glob('*.csv')}
    people = registry('authors', 'author_id', info['authors'])
    venues = registry('venues', 'venue_id', info['venues'])
    papers = registry('papers', 'paper_id', info['papers'])
    assert all(x['name'].strip() for x in people.values())
    assert sum(v['field'] == 'Statistics' for v in venues.values()) == 16
    assert all(venues[x['venue_id']]['field'] == x['field']
               and 2005 <= int(x['year']) <= 2024 for x in papers.values())
    doi = [x['doi'].strip().casefold() for x in papers.values() if x['doi']]
    assert len(doi) == len(set(doi))
    stats = {p for p, x in papers.items() if x['field'] == 'Statistics'}
    assert len(stats) == info['statistics_papers']
    byline = {p: set() for p in papers}
    for v in rows('paper_authors'):
        a, p = v['author_id'], v['paper_id']
        assert a in people and a not in byline[p]
        byline[p].add(a)
    assert sum(map(len, byline.values())) == info['paper_authors']
    assert sum(not b for b in byline.values()) == info['zero_linked']
    assert sorted(set(people) - set().union(*byline.values())) == info['unlinked_ids']
    assert len(info['unlinked_ids']) == 6
    placed = defaultdict(set)
    positions = defaultdict(set)
    state = defaultdict(Counter)
    for v in rows('statistics_positions', 'coverage'):
        p, i, a = v['paper_id'], int(v['position']), v['author_id']
        assert p in stats and i > 0 and i not in positions[p]
        positions[p].add(i)
        state[p][v['status']] += 1
        if a:
            assert a in byline[p] and a not in placed[p] and v['status'] == 'linked'
            placed[p].add(a)
        else:
            assert v['status'] in ('provisional', 'unresolved')
    assert sum(map(len, positions.values())) == info['statistics_positions']
    coverage = registry('papers', 'paper_id', info['papers'], 'coverage')
    assert set(coverage) == set(papers)
    for p, v in coverage.items():
        n = len(byline[p])
        assert int(v['linked']) == n and 0 <= int(v['role_uncertain']) <= n
        if v['byline_n']:
            assert int(v['byline_n']) - n == int(v['gap']) >= 0
            assert v['byline_basis'] in ('compatible', 'reviewed', 'single')
        else:
            assert v['byline_basis'] == 'unknown' and v['gap'] == ''
        if p in stats:
            assert int(v['positions']) == len(positions[p])
            assert int(v['aligned']) == len(placed[p])
            for s in ['provisional', 'unresolved']:
                assert int(v[s]) == state[p][s]
        else:
            assert not any(v[s] for s in ('positions', 'aligned', 'provisional', 'unresolved'))
    co = Counter(tuple(sorted(t)) for t in byline.values() if 2 <= len(t) <= 10)
    flow = Counter()
    seen, neighbors = set(), set()
    for r in rows('citations'):
        p, q = r['citing_paper_id'], r['cited_paper_id']
        assert p != q and (p, q) not in seen
        seen.add((p, q))
        if p in stats:
            neighbors.add(q)
        if q in stats:
            neighbors.add(p)
        tail = byline[q]
        head = byline[p].difference(tail)
        if tail and head and max(len(tail), len(head)) <= 5:
            flow[tuple(sorted(tail)), tuple(sorted(head))] += 1
    assert len(seen) == info['citations'] and not papers.keys() - stats - neighbors
    for k, table in [('C', co), ('D', flow)]:
        edges = list(table) if k == 'C' else [a + b for a, b in table]
        layers = {len(e) if k == 'C' else tuple(map(len, e)) for e in table}
        check = dict(records=sum(table.values()), distinct=len(table),
                     active=len(set().union(*edges)), layers=len(layers))
        assert check == info['graphs'][k]
        print(k, check)
    print('PASS CSCN V2')


if __name__ == '__main__':
    main()
