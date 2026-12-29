"""Reproduce the three data analysis tables from the final result files."""
import argparse
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORDS = HERE.parent / 'results' / 'cscn'
TABLES = HERE / 'tables'

AUTHORS = r"""\begin{table}[!htbp]\centering
\caption[Authors with high citation counts and their three roles in the CSCN.]{Authors with high citation counts and their three roles in the CSCN. $R$ counts distinct citing papers and $h$ is the $h$-index within the CSCN. Codes refer to Figures~\ref{M-fig:cs-co} and~\ref{M-fig:cs-ci}. An asterisk marks a hub and a dash an inactive role. Contacts count distinct coauthors, citing authors and cited authors, respectively. Pct. ranks that count among active authors in the same role, with ties assigned the upper percentile.}\label{tab:cscn-authors}
\footnotesize\setlength{\tabcolsep}{4.2pt}\renewcommand{\arraystretch}{1.10}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrcrrcrrcrr@{}}\toprule
 & \multicolumn{2}{c}{Citations} & \multicolumn{3}{c}{Coauthor} & \multicolumn{3}{c}{Cited} & \multicolumn{3}{c}{Citing}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(l){10-12}
Author & $R$ & $h$ & Z & Contacts & Pct. & U & Contacts & Pct. & V & Contacts & Pct.\\ \midrule
{FIRST}
\bottomrule\end{tabular*}
\end{table}
\begin{table}[p]\centering
\ContinuedFloat\caption[]{Authors with high citation counts and their three roles in the CSCN (continued). $R$ counts distinct citing papers and $h$ is the $h$-index within the CSCN. Codes refer to Figures~\ref{M-fig:cs-co} and~\ref{M-fig:cs-ci}. An asterisk marks a hub and a dash an inactive role. Contacts count distinct coauthors, citing authors and cited authors, respectively. Pct. ranks that count among active authors in the same role, with ties assigned the upper percentile.}
\footnotesize\setlength{\tabcolsep}{4.2pt}\renewcommand{\arraystretch}{1.17}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrcrrcrrcrr@{}}\toprule
 & \multicolumn{2}{c}{Citations} & \multicolumn{3}{c}{Coauthor} & \multicolumn{3}{c}{Cited} & \multicolumn{3}{c}{Citing}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(l){10-12}
Author & $R$ & $h$ & Z & Contacts & Pct. & U & Contacts & Pct. & V & Contacts & Pct.\\ \midrule
{SECOND}
\bottomrule\end{tabular*}
\end{table}
"""
TIMING = r"""Table~\ref{tab:cs-time} separates preparation from the final fit. Both designs used the same perturbed spectral start per network. We used L-BFGS-B and checked the maximum absolute projected gradient of the penalized loss divided by the number of present hyperedges. All four fits met the projected gradient tolerance $3\times10^{-6}$. {B1} citation coordinates reached a bound under SCALE and {B2} under Uniform.

\begin{table}[!htbp]\centering
\caption[Retained hyperedges and fitting times.]{Retained possible hyperedges and fitting times (seconds). Preparation covers initialization, pilots and sampling. Uniform uses offsets. Some single-thread fits ran concurrently. Sums use unrounded times for one sample per design and exclude compilation and checks.}\label{tab:cs-time}
\small\setlength{\tabcolsep}{5pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrr@{}}\toprule
Hypergraph & Design & Retained & Preparation & Steps & Final fit & Sum\\\midrule
{ROWS}
\bottomrule\end{tabular*}
\end{table}

For citations, we continued optimization on the fixed retained set with zero relative loss tolerance. Before continuing we minimized the ridge penalty over $\boldsymbol{\xi}$ and $d$ with all $x_{ab}^\top\boldsymbol{\xi}+d_{ab}$ held fixed. SCALE and Uniform gave final projected gradient norms of ${G1}$ and ${G2}$, respectively.
"""
LOCAL = r"""\begin{table}[!htbp]\centering
\caption[Overlap of the five nearest neighbors.]{Overlap between Full and SCALE. Mean gives the average number of shared neighbors out of five. None counts disjoint lists. Both citation rows use the same team pairs.}\label{tab:cs-local}
\small\setlength{\tabcolsep}{5.1pt}\renewcommand{\arraystretch}{1.06}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr@{}}\toprule
& \multicolumn{2}{c}{Authors} & & \multicolumn{2}{c}{Neighbors in common} \\
\cmidrule(lr){2-3}\cmidrule(lr){5-6}
Role & Selected & Active & Hyperedges & Mean & None \\ \midrule
{ROWS}
\bottomrule\end{tabular*}
\end{table}

The selected Full fits took {CI} steps and {CM} minutes for coauthorship and {DI} steps and {DM} minutes for citations. The times include initialization and optimization on one thread for the selected start. They exclude preparation of the coauthorship arrays and independent verification. Some fits ran concurrently. Both starts met the projected gradient tolerance of $3\times10^{-6}$ in both networks. The tensor likelihood is nonconvex. The second principal component of the selected Full positions accounted for {UE}\% of the variance for cited authors and {VE}\% for citing authors. Across the two starts, the Spearman correlations of pairwise distances were {US} for cited authors and {VS} for citing authors. The networks differ in size and order limits, so the times compare different likelihoods.
"""


def read(src, key):
    with (src / (key + '.csv')).open(newline='', encoding='utf8') as f:
        return list(csv.DictReader(f))


def fill(dest, name, template, **values):
    for k, v in values.items():
        assert template.count('{'+k+'}') == 1
        template = template.replace('{'+k+'}', str(v))
    (dest / ('cscn-' + name + '.tex')).write_text(template, encoding='utf8')


def line(cells):
    return ' & '.join(cells) + r' \\'


def author_table(src, dest):
    records = [a for a in read(src, 'authors') if a['appendix'] == 'True']
    records.sort(key=lambda a: (-int(a['R']), -int(a['h']), a['author_id']))
    names = [a['display'].split(' [')[0] for a in records]
    assert len(set(names)) == len(records) == 59

    def body(first, last):
        rows = []
        for i in range(first, last):
            if i > first and (i-first) % 5 == 0:
                rows.append(r'\addlinespace[2pt]')
            a = records[i]
            cells = [r'\textit{' + names[i] + '}', f"{int(a['R']):,}", a['h']]
            for role in 'ZUV':
                if int(a[role+'_support']) == 0:
                    cells.extend(['--'] * 3)
                    continue
                group = a[role+'_group'] if a[role+'_shown'] == 'True' else role + '+'
                if a[role+'_hub'] == 'True':
                    group += r'$^{*}$'
                cells += [group, f"{int(a[role+'_distinct_peers']):,}", f"{100*float(a[role+'_percentile']):.1f}"]
            rows.append(line(cells))
        return '\n'.join(rows)

    fill(dest, 'authors', AUTHORS, FIRST=body(0, 26), SECOND=body(26, len(records)))


def timing_table(src, dest):
    def sci(x):
        a, b = format(float(x), '.2e').split('e')
        return a + r'\times10^{' + str(int(b)) + '}'
    rows = []
    for k, graph in zip('CD', ['Coauthorship', 'Citations']):
        if rows:
            rows.append(r'\addlinespace')
        data = read(src, k + '-timing')
        assert [t['method'] for t in data] == ['scale', 'uniform']
        for t, name in zip(data, ['SCALE', 'Uniform']):
            rows.append(line([graph if name == 'SCALE' else '', name,
                              f"{int(t['retained']):,}", f"{float(t['preparation']):.2f}",
                              f"{int(t['steps']):,}", f"{float(t['final_fit']):.2f}",
                              f"{float(t['seconds']):.2f}"]))
    assert [int(t['position_bounds']) for t in data] == [2, 1]
    fill(dest, 'timing', TIMING, ROWS='\n'.join(rows), G1=sci(data[0]['pg']),
         G2=sci(data[1]['pg']), B1='Two', B2='one')


def local_table(src, dest):
    rows, values = [], {}
    for a in read(src, 'balanced-fits'):
        values[a['network']+'I'] = a['iterations']
        values[a['network']+'M'] = f"{float(a['seconds'])/60:.1f}"
    for a in read(src, 'balanced-summary'):
        r = a['role']
        rows.append(line([dict(Z='Coauthor', U='Cited', V='Citing')[r],
                          a['n'], a['common'], f"{int(a['internal']):,}",
                          f"{float(a['full_large_nn5']):.2f}", a['none']]))
        if r in 'UV':
            values[r+'E'] = f"{100*float(a['full_minor_share']):.1f}"
            values[r+'S'] = f"{float(a['full_start_spearman']):.2f}"
    fill(dest, 'local', LOCAL, ROWS='\n'.join(rows), **values)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', type=Path, default=RECORDS)
    parser.add_argument('--dest', type=Path, default=TABLES)
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    for generate in (author_table, timing_table, local_table):
        generate(args.records, args.dest)
