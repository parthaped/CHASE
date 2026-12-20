"""Read a frozen checkpoint and the specific demonstration held out at training time."""
import json,sys,os
from pathlib import Path
import numpy as np
from learn import build,image,tensor,OBS_STATE,IMAGE,torch,device

def evaluate(run):
    root=run.parent
    m=json.loads((run/'info.json').read_text())
    name=m['test']
    if not name.startswith('take-') or Path(name).name!=name or name in m['train']:raise ValueError('Invalid held-out take')
    p=root/name
    meta=json.loads((p/'meta.json').read_text())
    if meta['calibration']!=m['calibration'] or m['calibration']!=root.parent.name or meta['task']!=m['task']:raise ValueError('Mismatched take')
    rows=[json.loads(l) for l in (p/'frames.jsonl').read_text().splitlines()]
    ts=np.array([r['t'] for r in rows])
    if len(rows)!=meta['count'] or not np.all(np.diff(ts)>0):raise ValueError('Incomplete take')
    mu,sigma=np.array(m['mean']),np.array(m['scale'])
    model=build(False)
    model.load_state_dict(torch.load(run/'model.pt',map_location='cpu',weights_only=True))
    model.eval()
    # Predict the action twelve 40 ms samples ahead, as in the original training grid.
    idx=np.searchsorted(ts,np.arange(0,ts[-1],.04),side='right')-1
    horizon=12
    frames=[]
    starts=list(range(0,len(idx)-horizon,3))
    batch=8 if device=='cuda' else 2
    for offset in range(0,len(starts),batch):
        steps=starts[offset:offset+batch]
        inputs=[rows[idx[i]]['p'] for i in steps]
        imgs=[image((p/f'{idx[i]:04}.jpg').read_bytes()) for i in steps]
        data={OBS_STATE:tensor((np.array(inputs)-mu)/sigma),IMAGE:tensor(imgs)}
        preds=model.predict_action_chunk(data)[:,horizon].cpu().numpy()*sigma+mu
        if not np.isfinite(preds).all():raise ValueError('Nonfinite predictions')
        for i,a,x in zip(steps,preds,inputs):
            j=int(idx[i+horizon])
            r=rows[j]
            frames.append(dict(i=j,t=round(r['t'],3),goal=r['a'],actual=r['p'],pred=a.round(2).tolist(),hold=x))
        if offset%(batch*4)==0:print(f'{device.upper()} - Comparing {len(frames)} / {len(starts)}',flush=True)
    if not frames:raise ValueError('Too short')
    out=dict(run=run.name,task=m['task'],steps=m['steps'],take=name,frames=frames,horizon=horizon*.04)
    temp=run/'comparison.tmp'
    temp.write_text(json.dumps(out,allow_nan=False))
    os.replace(temp,run/'comparison.json')
    print('Comparison ready',flush=True)

if __name__=='__main__':evaluate(Path(sys.argv[1]))
