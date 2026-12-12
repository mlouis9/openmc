import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
parts=['D','first flight (age 0)','age 1','ages 2-3','ages 4-7','age 8+']
lab=['$D$','first flight','age 1','ages 2–3','ages 4–7','age 8+']
col=['#7a7a7a','#c0392b','#08306b','#2171b5','#6baed6','#c6dbef']
sets=[('water',['base','ff','d4','e4ff'],['base','ff','d4','e4ff']),('g30',['base','ff','d4ff','e4ff'],['base','ff','d4ff','e4ff'])]
fig,axs=plt.subplots(1,2,figsize=(7.2,3.0))
for ax,(lat,ns,xl) in zip(axs,sets):
    d=json.load(open(f'{lat}_ana.json')); x=np.arange(len(ns))
    bot=np.zeros(len(ns))
    for p,l,c in zip(parts,lab,col):
        v=np.array([1e6*d[n]['parts'][p]['var'] for n in ns])
        ax.bar(x,v,0.62,bottom=bot,color=c,label=l,edgecolor='white',linewidth=1); bot+=v
    top=95 if lat=='g30' else 1e9
    for xi,n in zip(x,ns):
        t=f"FOM {d[n]['fom']:.2f}" + (f"\ntotal {bot[xi]:.0f} (clipped)" if bot[xi]>top else '')
        ax.text(xi,min(bot[xi],top-12 if bot[xi]>top else 1e9)+0.8,t,ha='center',va='bottom',fontsize=7,bbox=dict(fc='white',ec='none',pad=1) if bot[xi]>top else None)
    ax.set_xticks(x); ax.set_xticklabels(xl); ax.set_title('water' if lat=='water' else 'graphite, 3.0 cm',fontsize=9)
    ax.set_ylabel(r'pin-shape variance per generation ($10^{-6}$)'); ax.grid(axis='y',color='#e5e5e5',lw=0.6); ax.set_axisbelow(True)
axs[1].set_ylim(0,95)
axs[0].set_ylim(0,50)
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,fontsize=7.5,frameon=False,loc='lower center',ncol=6)
fig.tight_layout(rect=(0,0.07,1,1)); fig.savefig('/home/claude/ommc/examples/rmc/reports/figs_cond/cond_parts.pdf')

#print({lat:{n:list(json.load(open(f'{lat}_ana.json'))[n].keys()) for n in ['base']} for lat in ['water']})
