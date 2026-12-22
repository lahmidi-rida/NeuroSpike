"""Render the README figure from the two independent recorded experiments."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
jobs = json.loads((root/'recordings.js').read_text().split('=',1)[1].rstrip(';\n'))
def result(kind):
    return next(job['result'] for job in jobs if job['kind']==kind)
spikes = result('simulation')['frames'][56]['spikes']
runs = result('replication')['runs']
cyan,violet,white,muted = '#68e5ed','#b299ff','#f5f6f9','#b3b7c4'
svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 456" role="img"><title>NeuroSpike recorded network activity and paired MNIST results</title><rect width="1120" height="456" rx="14" fill="#0b0c10"/>']
def label(x,y,s,size=14,color=muted,weight=400,anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="Arial,sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>')
def path(d,color,opacity=1,w=1):
    svg.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{w}" opacity="{opacity}"/>')
def circle(x,y,r,fill,stroke):
    svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>')
label(30,40,'NeuroSpike',25,white,700)
label(1090,38,'RESEARCH OVERVIEW    /    RECORDED RUNS',13,cyan,600,'end')
for x,w in [(22,589),(626,472)]:
    svg.append(f'<rect x="{x}" y="63" width="{w}" height="370" rx="8" fill="#111216" stroke="#32353d"/>')
    path(f'M{x} 132h{w}','#32353d')
label(43,94,'Network activity',21,white,700)
label(43,117,'LIF   ·   Rate encoding   ·   Frame 57 of 100')
label(648,94,'Test accuracy',21,white,700)
label(648,117,'MNIST   ·   Five paired seeds   ·   10,000 test images')
def y(l,i):
    return 185+198*i/(len(spikes[l])-1)
for l,color in enumerate([cyan,violet]):
    x=100+l*215
    for i,active in enumerate(spikes[l]):
        for j in range(len(spikes[l+1])):
            path(f'M{x} {y(l,i)} C{x+85} {y(l,i)} {x+130} {y(l+1,j)} {x+215} {y(l+1,j)}',color,0.37 if active else 0.065,0.9)
for l,col in enumerate([cyan,violet,'#d6a7f4']):
    x=100+l*215
    label(x,162,['INPUT','HIDDEN 1','OUTPUT'][l],13,muted,600,'middle')
    label(x,415,f'{sum(spikes[l])} / {len(spikes[l])} firing',14,muted,400,'middle')
    for i,val in enumerate(spikes[l]):
        circle(x,y(l,i),4.7,col if val else '#16171c',col)
for i,(model,color) in enumerate([('ANN',cyan),('SNN',violet)]):
    x=650+225*i
    label(x,161,model,15,color,700)
    avg=sum(run['models'][model]['accuracy'] for run in runs)/len(runs)
    label(x,196,f'{avg:.3%}',30,white,700)
for tick in [97.4,97.5,97.6,97.7]:
    yy=366-(tick-97.4)*440
    label(648,yy+4,f'{tick:.1f}%')
    path(f'M703 {yy}H1078','#333640')
for i,run in enumerate(runs):
    x=730+80*i
    label(x,415,str(run['config']['seed']),14,muted,400,'middle')
    a,b=[366-(100*run['models'][k]['accuracy']-97.4)*440 for k in ('ANN','SNN')]
    path(f'M{x} {a}V{b}','#667080',1,2)
    circle(x,a,8,'#111216',cyan)
    svg.append(f'<path fill="{violet}" d="M{x} {b-6}l6 6-6 6-6-6Z"/>')
svg.append('</svg>')
(root/'overview.svg').write_text('\n'.join(svg),encoding='utf8')
