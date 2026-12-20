"""Standalone ACT worker. No serial port access. Inputs are local, accepted CHASE takes."""
import sys, json, base64, time, random, uuid, os
from pathlib import Path
import cv2
import numpy as np
import torch
from lerobot.configs.types import PolicyFeature,FeatureType
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import OBS_STATE,OBS_IMAGES,ACTION
IMAGE=OBS_IMAGES+'.front'
CHUNK=25
device='cuda' if torch.cuda.is_available() else 'cpu'
if device=='cpu':torch.set_num_threads(min(4,os.cpu_count() or 1))

def build(pretrain):
    opts={} if pretrain else {'pretrained_backbone_weights':None}
    cfg=ACTConfig(input_features={OBS_STATE:PolicyFeature(FeatureType.STATE,(6,)),
        IMAGE:PolicyFeature(FeatureType.VISUAL,(3,240,320))},
        output_features={ACTION:PolicyFeature(FeatureType.ACTION,(6,))},
        device=device,chunk_size=CHUNK,n_action_steps=1,**opts)
    return ACTPolicy(cfg).to(device)

def image(data):
    frame=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if frame is None:raise ValueError('Unreadable camera frame')
    rgb=cv2.resize(frame,(320,240),interpolation=cv2.INTER_AREA)[:,:,::-1]
    return ((rgb.astype(np.float32)/255.-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)).transpose(2,0,1)

def tensor(x):
    return torch.as_tensor(np.asarray(x),device=device,dtype=torch.float32)

def load(root,task):
    takes=[]
    for p in sorted(root.glob('take-*')):
        m=json.loads((p/'meta.json').read_text())
        if m['task']!=task or m['error'] or m['calibration']!=root.parent.name:continue
        rows=[json.loads(l) for l in (p/'frames.jsonl').read_text().splitlines()]
        ts=np.array([r['t'] for r in rows])
        if len(rows)!=m['count'] or np.any(np.diff(ts)<=0):raise ValueError('Invalid timestamps')
        grid=np.arange(0,ts[-1],.04)
        # Most recent sample at each grid time. No cross-episode windows.
        idx=np.searchsorted(ts,grid,side='right')-1
        takes.append((p,idx,np.array([r['p'] for r in rows])[idx],np.array([r['a'] for r in rows])[idx]))
    if len(takes)<2:raise ValueError('Two or more accepted episodes required')
    return takes

def train(root,task,steps):
    random.seed(42);torch.manual_seed(42)
    takes=load(root,task)
    test=takes.pop()
    print(f'{device.upper()} • {len(takes)} train / 1 held out • loading ACT',flush=True)
    model=build(steps>10)
    opt=torch.optim.AdamW(model.get_optim_params(),lr=1e-5,weight_decay=1e-4)
    raw=np.concatenate([t[2] for t in takes])
    mu=raw.mean(0);sigma=raw.std(0).clip(min=10)
    def example(t,i):
        p,idx,states,actions=t
        mask=np.arange(CHUNK)+i>=len(idx)
        y=actions[np.minimum(np.arange(CHUNK)+i,len(idx)-1)]
        return (image((p/f'{idx[i]:04}.jpg').read_bytes()),(states[i]-mu)/sigma,(y-mu)/sigma,mask)
    batch=4 if device=='cuda' else 2
    start=time.monotonic()
    for step in range(1,steps+1):
        samples=[]
        for _ in range(batch):
            t=random.choice(takes)
            samples.append(example(t,random.randrange(len(t[1]))))
        im,x,y,pad=zip(*samples)
        data={OBS_STATE:tensor(x),IMAGE:tensor(im),ACTION:tensor(y),'action_is_pad':tensor(pad).bool()}
        model.train()
        opt.zero_grad(set_to_none=True)
        loss,_=model(data)
        if not torch.isfinite(loss):raise RuntimeError('Non-finite loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step==1 or step%10==0:
            print(f'{device.upper()} · {step}/{steps} · loss {loss.item():.3f} · {(time.monotonic()-start)/step:.2f} s/step',flush=True)
    errors=[]
    for i in np.linspace(0,len(test[1])-1,12,dtype=int):
        im,x,y,pad=example(test,i)
        pred=model.predict_action_chunk({OBS_STATE:tensor(x[None]),IMAGE:tensor(im[None])})[0].cpu().numpy()
        errors.extend(np.abs((pred-y)*sigma)[~pad])
    mae=float(np.mean(errors))
    run=root/('run-'+time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:4])
    run.mkdir()
    meta=dict(task=task,steps=steps,calibration=root.parent.name,mean=mu.tolist(),scale=sigma.tolist(),
        train=[t[0].name for t in takes],test=test[0].name,mae_counts=mae)
    (run/'info.json').write_text(json.dumps(meta,indent=2))
    torch.save(model.state_dict(),run/'pending.pt')
    (run/'pending.pt').rename(run/'model.pt')
    print(f'Saved · held-out error {mae:.1f} counts · {steps} steps',flush=True)

@torch.inference_mode()
def shadow(run):
    m=json.loads((run/'info.json').read_text())
    if m['calibration']!=run.parent.parent.name:raise ValueError('Calibration mismatch')
    model=build(False)
    model.load_state_dict(torch.load(run/'model.pt',map_location='cpu',weights_only=True))
    model.eval()
    mu,sigma=np.array(m['mean']),np.array(m['scale'])
    for line in sys.stdin:
        p,j=json.loads(line)
        batch={OBS_STATE:tensor(((np.array(p)-mu)/sigma)[None]),IMAGE:tensor(image(base64.b64decode(j))[None])}
        a=model.predict_action_chunk(batch)[0,0].cpu().numpy()*sigma+mu
        print(json.dumps([round(float(x)) for x in a]),flush=True)

if __name__=='__main__':
    root=Path(sys.argv[1])
    if sys.argv[2]=='train':train(root,sys.argv[3],int(sys.argv[4]))
    elif sys.argv[2]=='shadow':shadow(root/sys.argv[3])
