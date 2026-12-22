import csv
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
def render():
    with (root/'results.csv').open() as f:
        data = list(csv.DictReader(f))
    body = ''
    for noise in ('0','0.1','0.25'):
        for model in ('LIF','ALIF'):
            def group(policy):
                rows = sorted((r for r in data if r['model']==model and r['noise']==noise and r['policy']==policy),key=lambda r:r['seed'])
                assert [r['seed'] for r in rows]==list(map(str,range(42,47)))
                return np.array([[float(r[k]) for k in ('accuracy','steps','hidden_spikes')] for r in rows])
            full,early = group('full'),group('early')
            delta = 100*(early[:,0]-full[:,0])
            radius = 2.776*delta.std(ddof=1)/np.sqrt(5)
            cut = 1-early.mean(0)/full.mean(0)
            print(model,noise,full[:,0].mean(),early[:,0].mean(),cut[1:])
            body += f"""<tr><td>{model}<td>{float(noise):.0%}<td>{full[:,0].mean():.2%}<td>{early[:,0].mean():.2%}<td>{delta.mean():+.2f} [{delta.mean()-radius:+.2f}, {delta.mean()+radius:+.2f}]<td>{early[:,1].mean():.1f}<td>{cut[1]:.1%}<div style="width:{cut[1]:.1%}"></div><td>{cut[2]:.1%}"""
    (root/'Report.html').write_text("""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>NeuroSpike | Early exit</title>
<style>body{background:#101922;color:#eef4f6;font:16px/1.55 system-ui;margin:6% auto;width:min(94%,1120px)}h1{font-size:clamp(32px,5vw,58px);line-height:1.1;letter-spacing:-.04em;margin:20px 0}b,a{color:#62e1bc}p{max-width:780px;color:#becfdc}section{overflow:auto;margin:32px 0}table{width:100%;border-collapse:collapse;text-align:left;font-variant-numeric:tabular-nums;background:#192736}td,th{padding:14px;border-bottom:1px solid #324255;white-space:nowrap}th{font-size:13px;color:#adcae5}div{height:4px;background:#62e1bc}tr:hover{background:#263b50}</style>
<b>NEUROSPIKE &nbsp; / &nbsp; DIGITS &nbsp; • &nbsp; FIVE PAIRED SEEDS</b><h1>How early can we stop?</h1>
<p>Compare a fixed 24-step decision with an exit after two confident, matching predictions. Each row averages the same 360 held-out digits across five model seeds.</p>
<section><table><tr><th>Cell<th>Noise<th>Full accuracy<th>Early accuracy<th>Change in pp [95% CI]<th>Steps used<th>Steps saved<th>Spikes saved</tr>"""+body+"""</table></section>
<h2>Reading the trade-off</h2><p>Noise mixes pixel firing probabilities with a fair coin. Accuracy changes use paired t intervals across seeds, conditional on one split. The one-point tolerance applies to clean validation only. Inspect noisy test rows for degradation.</p>
<p>Steps and hidden spikes estimate activity under immediate stopping. This offline replay computes every step. It measures neither wall-clock speedup nor hardware energy.</p>
<a href="results.csv">Seed results</a> &nbsp; / &nbsp; <a href="predictions.csv">Individual predictions</a>""",encoding='utf8')
if __name__=='__main__':
    render()
