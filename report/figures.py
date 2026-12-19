"""Rebuild report graphics from committed aggregates. Run with uv run python report/figures.py."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)
ink, blue, teal, amber = '#142f46', '#236597', '#08776d', '#a84319'
plt.rcParams.update({'text.color':ink, 'axes.labelcolor':ink, 'xtick.color':ink,
                     'ytick.color':ink, 'font.size':11, 'axes.spines.top':False,
                     'axes.spines.right':False, 'axes.spines.left':False,
                     'axes.spines.bottom':False, 'axes.axisbelow':True})

def data(name):
    return json.loads((ROOT.parent/'reports'/name).read_text(encoding='utf-8'))

def save(fig, name):
    fig.savefig(OUT/(name+'.png'), dpi=300, bbox_inches='tight', pad_inches=.18)
    plt.close(fig)

def interval(name,title,labels,values,scale,limits,axis,precision):
    fig,ax=plt.subplots(figsize=(8,2.85))
    ax.set_title(title,loc='left',pad=16,fontweight='bold',fontsize=13)
    for i,d in enumerate(values):
        x=d.get('mean',d.get('probability'))*scale
        l,h=[v*scale for v in d['ci95']]
        c=teal if x>=0 else amber
        ax.plot([l,h],[i,i],color=c,lw=3)
        ax.scatter(x,i,color=c,s=62,edgecolor='white',zorder=3)
        ax.text(1.025,i,f'{x:.{precision}f}'.replace('.',','),transform=ax.get_yaxis_transform(),
                va='center',weight='bold')
    ax.set_yticks(range(len(labels)),labels)
    ax.set_ylim(len(labels)-.5,-.5)
    ax.set_xlim(*limits)
    ax.tick_params(length=0,pad=7)
    ax.grid(axis='x',color='#d9e3ea')
    if limits[0]<0: ax.axvline(0,color=ink,lw=1)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'.replace('.',',')))
    ax.set_xlabel(axis+'   •   95% ДИ',labelpad=9)
    save(fig,name)

a=data('rueda/risk_summary.json')['analyses']['outcomes_after_local']['estimates']
interval('01-rueda','Три года после локорегионарного рецидива',
         ['Отдалённый рецидив','Смерть до него','Жива без отдалённого\nрецидива'],
         [a[k] for k in ('distant','death','event_free')],100,(0,60),'Вероятность, %',2)
g=data('internal501.features.v2.json')['groups']
interval('02-volume','Ошибка измерения объёма на I-SPY 2',
         ['Все (196)','От 1 до <10 мл (96)','От 10 мл (100)'],
         [g[k]['signed_volume_error_ml'] for k in ('all','size/1-10ml','size/>=10ml')],
         1,(-11,4),'Средняя разность «модель − эталон», мл',2)

fig,ax=plt.subplots(figsize=(10,5.6))
ax.set(xlim=(0,10),ylim=(0,6))
ax.axis('off')
def box(x,y,w,label,color=ink):
    ax.add_patch(FancyBboxPatch((x-w/2,y-.38),w,.76,boxstyle='round,pad=.03,rounding_size=.09',
                                edgecolor=color,facecolor='#f4f8fa',lw=1.5))
    ax.text(x,y,label,ha='center',va='center',fontsize=11,color=color,weight='bold')
def arrow(x,y,u,v):
    ax.annotate('',xy=(u,v),xytext=(x,y),arrowprops=dict(arrowstyle='-|>',lw=1.4,color=ink))
box(1.36,5.45,2.53,'МРТ Duke\npre и post1')
box(5,5.45,3.35,'S2 Hard\nмаска опухоли')
box(8.64,5.45,2.53,'V2 на области\nопухоли',teal)
arrow(2.67,5.45,3.26,5.45)
arrow(6.72,5.45,7.31,5.45)
box(5,3.92,3.36,'Возраст и объём')
box(8.64,3.92,2.53,'PCA\n256 признаков → 2',teal)
arrow(5,5.02,5,4.36)
arrow(8.64,5.02,8.64,4.36)
box(2.48,2.3,4.48,'D3  ·  возраст и объём\nРиск за три года',blue)
box(7.52,2.3,4.48,'D5  ·  возраст, объём и 2 компоненты\nРиск за три года',teal)
arrow(4.2,3.48,2.48,2.74)
arrow(5.8,3.48,6.6,2.74)
arrow(8.64,3.48,8.64,2.74)
box(5,.62,6.5,'Дополнительный ансамбль\nСреднее вероятностей D3 и D5')
arrow(2.48,1.87,3.8,1.06)
arrow(7.52,1.87,6.2,1.06)
save(fig,'03-models')
