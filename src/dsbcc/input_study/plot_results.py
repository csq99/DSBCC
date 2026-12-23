"""Reproduce the fixed-budget comparison from the per-seed table."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from summarize import ROOT, MAIN, NAMES, read

labels = ['First + last', 'Last', 'Uniform', 'Frequent 8-gram filter',
          'TF-IDF blocks', 'SlimCode adaptation', 'Syntax anchor']
titles = ['CodeNet · CodeBERT', 'CodeNet · DeepSeek LoRA', 'BigCloneBench · CodeBERT']
rows = read('by_seed')
fig, axs = plt.subplots(1, 3, figsize=(12.7, 4.8))
fig.subplots_adjust(left=.165, right=.985, bottom=.18, top=.76, wspace=.135)
ink = '#162d45'
fig.text(.03, .932, 'Changing which code reaches the model', fontsize=17, weight='bold', color=ink)
fig.text(.03, .865, 'Change from prefix truncation in percentage points.  Diamonds show means and small circles show individual seeds.', fontsize=11, color='#41546d')
for j, (ax, key, title) in enumerate(zip(axs, MAIN, titles)):
    scores = {(r['policy'], int(r['seed'])): float(r['primary']) for r in rows
              if (r['dataset'], r['model']) == key}
    seeds = sorted(s for p,s in scores if p == 'prefix')
    assert len(seeds) == 3 and len(scores) == 24
    for i, p in enumerate(list(NAMES)[1:]):
        dif = np.array([100*(scores[p,s] - scores['prefix',s]) for s in seeds])
        m = dif.mean()
        color = '#007469' if m >= 0 else '#b84b22'
        ax.hlines(i,0,m,color=color,alpha=.27,lw=3)
        ax.scatter(dif, i+np.array([-.12,0,.12]), s=20, fc='white', ec=color, zorder=3)
        ax.scatter(m,i,marker='D', s=29, c=color, zorder=4)
        ax.text(8.0,i,f'{m:+.2f}',ha='left',va='center',color=color,fontsize=10,weight='bold')
    ax.set_title(title, fontsize=11.5, color=ink, pad=11, weight='bold')
    ax.set_xlim(-5.3,11.0)
    ax.set_ylim(6.6,-.6)
    ax.set_yticks(range(7), labels if j==0 else ['']*7)
    ax.set_xticks([-4,-2,0,2,4,6])
    ax.set_axisbelow(True)
    ax.grid(axis='x', lw=.7, color='#dce5eb')
    ax.axvline(0,color='#879aaa',lw=1)
    ax.tick_params(length=0, pad=5, labelcolor=ink)
    ax.spines[:].set_visible(False)
    base = np.mean([scores['prefix',s] for s in seeds])
    label = 'Problem-macro accuracy' if j<2 else 'Positive-class F1'
    ax.set_xlabel(f'{label}   ·   prefix {base:.2%}',fontsize=10,labelpad=10,color=ink)
for suffix in ['png','svg']:
    fig.savefig(ROOT / ('window_deltas.' + suffix), dpi=170, facecolor='white')
