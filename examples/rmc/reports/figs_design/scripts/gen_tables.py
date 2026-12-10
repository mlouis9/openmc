import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ledger import L, derived, PHASES, LATNAME, RNORM

def g(x, d=2):
    if x is None: return '--'
    if x == 0: return '0'
    from math import log10, floor
    if abs(x) >= 100: return f'{x:.0f}'
    p = d - 1 - int(floor(log10(abs(x))))
    p = max(p, 0)
    return f'{x:.{p}f}'

def noise_unit(e):
    return 'pcm' if e['q'] == 'k' else '\\%'

out = []
for ph in PHASES:
    ents = [e for e in L if e['phase'] == ph]
    if not ents: continue
    chunks = [ents[i:i + 4] for i in range(0, len(ents), 4)]
    for ci, ch in enumerate(chunks):
        n = len(ch)
        cols = 'l' + 'C' * n
        lines = []
        lines.append('\\begin{table}[!htbp]\\centering\\small')
        title, rng = PHASES[ph]
        part = f' ({ci + 1} of {len(chunks)})' if len(chunks) > 1 else ''
        lines.append(f'\\caption{{{title}, patches {rng}{part}. Each column compares a design with the configuration it was added to (definitions in Section~\\ref{{sec:predict}}, and $^r$ marks reports that gave relative figures of merit only).}}')
        lines.append(f'\\label{{tab:ph{ph}{ci + 1}}}')
        lines.append(f'\\begin{{tabularx}}{{\\textwidth}}{{@{{}}>{{\\raggedright\\arraybackslash}}p{{3.7cm}}*{{{n}}}{{>{{\\centering\\arraybackslash}}X}}@{{}}}}')
        lines.append('\\toprule')
        lines.append('quantity & ' + ' & '.join(f'\\textbf{{{e["id"]}}} {e["name"]}' for e in ch) + '\\\\')
        lines.append('\\midrule')
        rows = [
            ('compared with', [e['base'] for e in ch]),
            ('lattice, quantity', [f'{LATNAME[e["lat"]]}, {"$k$" if e["q"] == "k" else "pins"}' for e in ch]),
            ('patch, report', [f'{e["patch"]}, {e["src"]}' for e in ch]),
            ('bank weight $W$', [f'{g(e["Wp"],3)} $\\to$ {g(e["Wi"],3)}' for e in ch]),
            ('time per generation (s)', [f'{g(e["tp"],3)} $\\to$ {g(e["ti"],3)}' for e in ch]),
            ('noise per generation', [f'{e["sp"]} $\\to$ {e["si"]} {noise_unit(e)}' for e in ch]),
        ]
        D = [derived(e) for e in ch]
        rows += [
            ('weight factor $(W_p/W_i)^2$', [g(d['FW']) for d in D]),
            ('cost factor $t_p/t_i$', [g(d['Ft']) for d in D]),
            ('FOM ratio, bank-weight prediction', [g(d['pred']) for d in D]),
            ('FOM ratio, measured', [g(d['meas']) + ('' if e['abs'] else '$^r$') for d, e in zip(D, ch)]),
            ('realization $R$', [f'\\textbf{{{g(d["R"])}}}' for d in D]),
            ('FOM against analog, predicted', [g(d.get('Fpred')) for d in D]),
            ('FOM against analog, measured', [g(e['Fi']) if e['abs'] else '--' for e in ch]),
            ('ceiling $\\mathrm{FOM}\\,(W/\\Vert r\\Vert)^2$', [g(d.get('ceil')) for d in D]),
            ('verdict', [e['verdict'] for e in ch]),
        ]
        for lab, vals in rows:
            lines.append(lab + ' & ' + ' & '.join(vals) + '\\\\')
        lines.append('\\bottomrule\\end{tabularx}\\end{table}')
        out.append('\n'.join(lines))
    open(f'./tab_phase_{ph}.tex', 'w').write('\n\n'.join(out))
    out = []

# summary of R by class
import numpy as np
cls_names = {'weight': 'lowers bank or injected weight', 'clustering': 'spreads the injection over more states',
             'sampling': 'flight or bank sampling', 'tally': 'tally estimator', 'allocation': 'importance allocation',
             'field': 'low-order field', 'cost': 'cost per generation', 'structure': 'analog completion region',
             'exactness': 'exactness fix', 'correlation': 'amplitude persistence', 'estimator': 'eigenvalue estimators'}
rows = []
for c, nm in cls_names.items():
    R = [derived(e)['R'] for e in L if e['cls'] == c]
    if not R: continue
    lr = np.log(R)
    rows.append((nm, len(R), np.exp(np.median(lr)), min(R), max(R), sum(r < 0.8 for r in R), sum(r > 1.25 for r in R)))
lines = ['\\begin{table}[!htbp]\\centering\\small',
         '\\caption{Realization factor $R$ by lever class over the ledger of Appendix~\\ref{app:ledger}. $R<0.8$ means the figure of merit rose less than the bank weight and the cost predict, $R>1.25$ that it rose more.}\\label{tab:Rclass}',
         '\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{3.6cm}' + 'C' * len(rows) + '@{}}', '\\toprule',
         'quantity & ' + ' & '.join(r[0] for r in rows) + '\\\\', '\\midrule',
         'levers & ' + ' & '.join(str(r[1]) for r in rows) + '\\\\',
         'median $R$ & ' + ' & '.join(g(r[2]) for r in rows) + '\\\\',
         'range of $R$ & ' + ' & '.join(f'{g(r[3])}--{g(r[4])}' for r in rows) + '\\\\',
         'levers with $R<0.8$ & ' + ' & '.join(str(r[5]) for r in rows) + '\\\\',
         'levers with $R>1.25$ & ' + ' & '.join(str(r[6]) for r in rows) + '\\\\',
         '\\bottomrule\\end{tabularx}\\end{table}']
# too many columns for one table: split in two
half = (len(rows) + 1) // 2
def mk(rs, lab, cap):
    return '\n'.join(['\\begin{table}[!htbp]\\centering\\small', cap + f'\\label{{{lab}}}',
         '\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{3.3cm}' + '>{\\centering\\arraybackslash}X' * len(rs) + '@{}}', '\\toprule',
         'quantity & ' + ' & '.join(r[0] for r in rs) + '\\\\', '\\midrule',
         'levers & ' + ' & '.join(str(r[1]) for r in rs) + '\\\\',
         'median $R$ & ' + ' & '.join(g(r[2]) for r in rs) + '\\\\',
         'range of $R$ & ' + ' & '.join(f'{g(r[3])}--{g(r[4])}' for r in rs) + '\\\\',
         'levers with $R<0.8$ & ' + ' & '.join(str(r[5]) for r in rs) + '\\\\',
         'levers with $R>1.25$ & ' + ' & '.join(str(r[6]) for r in rs) + '\\\\',
         '\\bottomrule\\end{tabularx}\\end{table}'])
cap = '\\caption{Realization factor $R$ by lever class over the ledger of Appendix~\\ref{app:ledger}. $R<0.8$ means the figure of merit rose less than the bank weight and the cost predict, and $R>1.25$ that it rose more.}'
open('./tab_Rclass.tex', 'w').write(mk(rows[:half], 'tab:Rclass', cap) + '\n\n' +
     mk(rows[half:], 'tab:Rclass2', '\\caption{Realization factor $R$ by lever class (continued).}'))

# appendix ledger: designs as rows (a register)
lines = ['\\begin{longtable}{@{}>{\\raggedright\\arraybackslash}p{0.8cm}>{\\raggedright\\arraybackslash}p{3.6cm}>{\\raggedright\\arraybackslash}p{1.15cm}ccccccc@{}}',
         '\\caption{Ledger of the levers. $W$ and $t$ (s per generation) before and after, the measured and predicted figure-of-merit ratios, the realization factor, the figure of merit against analog after the change where the report gave one, and the residual-magnitude ceiling.}\\label{tab:ledger}\\\\',
         '\\toprule', 'id & design & lattice & $W_p\\to W_i$ & $t_p\\to t_i$ & meas. & pred. & $R$ & FOM & ceiling\\\\', '\\midrule', '\\endfirsthead',
         '\\toprule', 'id & design & lattice & $W_p\\to W_i$ & $t_p\\to t_i$ & meas. & pred. & $R$ & FOM & ceiling\\\\', '\\midrule', '\\endhead']
short = {'g126': 'g 1.26', 'g30': 'g 3.0', 'water': 'water', 'fast': 'fast'}
for e in L:
    d = derived(e)
    lines.append(f'{e["id"]} & {e["name"]} ({e["patch"]}) & {short[e["lat"]]}, {"$k$" if e["q"]=="k" else "pins"} & {g(e["Wp"],3)}$\\to${g(e["Wi"],3)} & {g(e["tp"],3)}$\\to${g(e["ti"],3)} & {g(d["meas"])} & {g(d["pred"])} & {g(d["R"])} & {g(e["Fi"]) if e["abs"] else "--"} & {g(d.get("ceil"))}\\\\')
lines += ['\\bottomrule', '\\end{longtable}']
open('./tab_ledger.tex', 'w').write('\n'.join(lines))
print('tables written')
