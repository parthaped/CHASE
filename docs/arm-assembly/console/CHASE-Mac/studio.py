"""Only the controller thread samples motor state. Camera and disk IO run separately."""
import time, threading, json, os, subprocess, sys, uuid, traceback
from pathlib import Path
import numpy as np
import cv2
from driver import ORDER
from supervised import resolve_counts
now=time.monotonic

class Studio:
    def __init__(self,c,real_camera=False,root=None):
        self.c=c
        self.real=real_camera
        old=Path(__file__).resolve().parent.parent/'CHASE-V3'
        self.root=getattr(c,'offline',None) or (root or (old if old.is_dir() else Path(__file__).resolve().parent)/'sessions')/c.path.stem/('oak' if real_camera else 'synthetic')
        self.root.mkdir(parents=True,exist_ok=True)
        self.frame=None
        self.camera='Starting camera'
        self.rec=None
        self.busy=False
        self.review=None
        self.note='Ready'
        self.task='Pick up the cube'
        self.accepted=[]
        self.lock=threading.RLock()
        self.proc=None
        self.trial=None
        self.predicting=False
        self.master=False
        self.last_adjustment=''
        self.last_range=''
        self.pred=None
        self.progress='Idle'
        self.identity=c.path.stem
        for p in sorted(self.root.glob('take-*')):
            if (p/'meta.json').exists():
                self.accepted.append(json.loads((p/'meta.json').read_text()))
        if self.accepted:self.task=self.accepted[-1]['task']
        self.models=sorted([p.name for p in self.root.glob('run-*') if (p/'model.pt').exists()],reverse=True)
        self.powering=False
        self.running=True

    def image(self,img,t):
        ok,j=cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,90])
        if not ok:raise RuntimeError('JPEG encoding failed')
        self.frame=(t,j.tobytes())

    def camera_loop(self):
        try:
            if not self.real:
                self.camera='Synthetic • simulation'
                while self.running:
                    t=now()
                    im=np.full((480,640,3),(43,30,20),np.uint8)
                    cv2.putText(im,'SIMULATION   /   640 x 480',(42,64),0,.85,(210,230,230),2)
                    for i,v in enumerate(self.c.state['p']):
                        cv2.rectangle(im,(44,112+52*i),(44+int(v/8),132+52*i),(190,211,67),-1)
                    self.image(im,t)
                    time.sleep(.032)
                return
            import depthai as dai
            with dai.Pipeline() as pipeline:
                cam=pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
                q=cam.requestOutput(size=(640,480),type=dai.ImgFrame.Type.BGR888p,fps=30).createOutputQueue(maxSize=1,blocking=False)
                pipeline.start()
                self.camera='OAK-D Lite · RGB'
                while self.running:
                    m=q.tryGet()
                    if m is None:
                        time.sleep(.003);continue
                    age=(dai.Clock.now()-m.getTimestamp()).total_seconds()
                    self.image(m.getCvFrame(),now()-max(0,age))
        except Exception as ex:
            self.camera='Camera unavailable • '+str(ex)[:140]
            self.frame=None
            traceback.print_exc()

    def fresh(self):
        return self.frame is not None and 0<=now()-self.frame[0]<.15

    def sample(self,ts,pos,goals,sent):
        # No waiting for a lock, no GPU, serial, compression or file work here.
        r=self.rec
        if r is None:return
        f=self.frame
        if not f or not -.012<=ts-f[0]<=.100:
            r['miss']+=1
            if now()-r['last']>.35:r['error']='Camera feed lost'
            return
        if f[0]<=r['prev']:
            if now()-r['last']>.35:r['error']='Camera stopped'
            return
        if len(r['rows'])>=1500:return
        r['prev']=f[0];r['last']=ts
        r['rows'].append((ts,f[0],sent,[int(pos[j]) for j in ORDER],[int(goals[j]) for j in ORDER],f[1]))

    def invalidate(self,msg):
        r=self.rec
        if r is not None:r['error']=msg

    def finish(self):
        r=self.rec
        self.rec=None
        rows=list(r['rows'])
        if len(rows)<2:
            self.note=r['error'] or 'Too short • Record at least 2 seconds'
            return
        gaps=np.diff([x[0] for x in rows])
        seconds=rows[-1][0]-rows[0][0]
        issue=r['error']
        if not issue and (seconds<2 or len(rows)<40):issue='Too short'
        if not issue and (gaps.max()>.16 or (len(rows)-1)/seconds<18):issue='Frame gaps • Retry'
        if not issue and np.max(np.ptp([x[4] for x in rows],axis=0))<10:issue='No commanded movement'
        meta=dict(id='take-'+time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6],task=r['task'],
                  count=len(rows),seconds=round(seconds,3),fps=round((len(rows)-1)/seconds,2),
                  max_gap_ms=round(gaps.max()*1000),max_skew_ms=round(max(abs(x[0]-x[1]) for x in rows)*1000),
                  calibration=self.identity,joints=ORDER,missed=r['miss'],error=issue)
        self.review=(meta,rows)
        self.note=issue or 'Review the take before saving'

    def save(self,review):
        meta,rows=review
        folder=self.root/('.partial-'+uuid.uuid4().hex)
        try:
            folder.mkdir()
            t0=rows[0][0]
            with (folder/'frames.jsonl').open('w') as fp:
                for i,(t,cam,sent,p,a,jpeg) in enumerate(rows):
                    (folder/f'{i:04}.jpg').write_bytes(jpeg)
                    fp.write(json.dumps(dict(t=t-t0,cam=cam-t0,sent=sent-t0,p=p,a=a))+'\n')
            (folder/'meta.json').write_text(json.dumps(meta,indent=2))
            folder.rename(self.root/meta['id'])
            self.accepted.append(meta)
            self.review=None
            self.note='Saved on this computer'
        except Exception as e:self.note='Save failed • '+str(e)
        finally:self.busy=False

    def command(self,e):
        with self.lock:
            a=e['studio']
            if a=='report':
                if e['model'] not in self.models:raise ValueError('Select a saved model')
                path=self.root/e['model']/'comparison.json'
                return json.loads(path.read_text()) if path.exists() else {}
            if getattr(self.c,'offline',None) and a not in ('status','compare','cancelJob'):
                raise ValueError('Offline review only')
            if a=='record':
                if self.rec or self.busy or self.review or self.proc or self.c.mode!='on' or self.c.job or not self.fresh():
                    raise ValueError('Wait for fresh video, powered idle arm and an empty review tray')
                if self.c.hw and not self.real:raise ValueError('Real camera required')
                task=str(e['task']).strip()[:80]
                if not task:raise ValueError('Enter a task name')
                self.task=task
                self.rec=dict(rows=[],task=task,miss=0,error='',prev=0,last=now(),start=now())
                self.note='Recording'
            elif a=='finish' and self.rec:self.finish()
            elif a=='discard' and not self.busy and self.review:
                self.review=None;self.note='Unsaved take discarded'
            elif a=='accept' and not self.busy and self.review and not self.review[0]['error']:
                self.busy=True;self.note='Saving…'
                threading.Thread(target=self.save,args=(self.review,)).start()
            elif a in ('train','shadow','compare','trial'):
                trial=a=='trial'
                if trial:
                    from supervised import eligible
                    if self.c.job or self.c.thermal or self.c.mode!='on' or not self.fresh() or self.c.q.qsize():
                        raise ValueError('Power on, settle and check the camera first')
                    if e['model'] not in self.models:raise ValueError('Choose a model')
                    if self.c.hw and (not self.real or e.get('resolved') is not True):
                        raise ValueError('Resolve the previous thermal faults first')
                    eligible(self.root/e['model'],self.identity)
                if self.powering or self.proc or self.rec or self.review or self.busy or self.c.mode!=('on' if trial else 'off'):
                    raise ValueError('Finish review and switch torque off first')
                task=str(e['task']).strip()[:80]
                args=[sys.executable,'-u',str(Path(__file__).with_name('learn.py')),str(self.root)]
                if a=='compare':
                    if e['model'] not in self.models:raise ValueError('Select a model')
                    args=[sys.executable,'-u',str(Path(__file__).with_name('evaluate.py')),str(self.root/e['model'])]
                elif a=='train':
                    steps=int(e['steps'])
                    if steps not in (10,500,5000,20000):raise ValueError('Invalid step count')
                    if sum(m['task']==task for m in self.accepted)<2:raise ValueError('Save two or more takes of the same task')
                    args+=['train',task,str(steps)]
                else:
                    if e['model'] not in self.models or not self.fresh():raise ValueError('Select a model and check camera')
                    args+=['shadow',e['model']]
                self.pred=None
                self.last_adjustment=''
                self.last_range=''
                self.progress='Loading ACT…'
                self.predicting=a in ('shadow','trial')
                self.proc=subprocess.Popen(args,stdout=subprocess.PIPE,stdin=subprocess.PIPE,text=True,encoding='utf8',env={**os.environ,'PYTHONIOENCODING':'utf-8'})
                self.master=trial and e.get('master') is True
                self.trial=e['model'] if trial else None
                threading.Thread(target=self.worker,args=(self.proc,),daemon=True).start()
            elif (a=='cancelJob' or (a=='endTrial' and self.trial)) and self.proc:
                self.trial=None;self.pred=None
                self.proc.terminate()
            return self.status()

    def worker(self,proc):
        try:
            if self.predicting:
                import base64
                self.progress='Supervised ACT test' if self.trial else 'Read-only prediction'
                previous=None
                while self.running and proc.poll() is None:
                    if self.trial and self.c.mode!='on':
                        proc.terminate()
                        break
                    if not self.fresh():
                        self.pred=None;time.sleep(.1);continue
                    frame=self.frame
                    if frame is None:
                        self.pred=None
                        continue
                    t,jpg=frame
                    # No backlog. Only infer on a newer frame, preserving capture time.
                    if self.trial and previous is not None and t<=previous:
                        time.sleep(.003)
                        continue
                    previous=t
                    pos=self.c.state['p']
                    proc.stdin.write(json.dumps([pos,base64.b64encode(jpg).decode()])+'\n')
                    proc.stdin.flush()
                    line=proc.stdout.readline()
                    if not line:break
                    if not line.startswith('['):raise ValueError(line)
                    values=json.loads(line)
                    try:
                        _,change=resolve_counts(self.c,values,self.master)
                        if change:self.last_adjustment=change
                    except ValueError as error:self.last_range=str(error)
                    self.pred=(t,values,pos)
                    if not self.trial:time.sleep(.12)
            else:
                for line in proc.stdout:self.progress=line.strip()[:170]
            if proc.wait()!=0:self.progress='Stopped or failed • Check PowerShell'
            elif self.predicting:self.progress='Prediction stopped'
        except Exception as e:
            self.progress=str(e)[:150]
            if proc.poll() is None:proc.terminate()
        finally:
            self.models=sorted([p.name for p in self.root.glob('run-*') if (p/'model.pt').exists()],reverse=True)
            self.pred=None;self.trial=None;self.master=False;self.proc=None

    def status(self):
        with self.lock:
            r=self.rec
            if r and (r['error'] or now()-r['start']>=60 or self.c.mode!='on' or now()-self.c.last>.35):
                if self.c.mode!='on' or now()-self.c.last>.35:r['error']='Control interrupted'
                self.finish();r=None
            pred=self.pred
            return dict(lastRange=self.last_range,trial=self.trial,fresh=self.fresh(),camera=self.camera,recording=r is not None,
                frames=len(r['rows']) if r else 0,seconds=round(now()-r['start'],1) if r else 0,
                review=self.review[0] if self.review else None,busy=self.busy,note=self.note,
                task=self.task,takes=self.accepted,models=self.models,working=self.proc is not None,
                prediction=pred[1] if pred and now()-pred[0]<.6 else None,progress=self.progress)

    def picture(self,e):
        i=int(e.get('i',0))
        if not 0<=i<1500:return None
        name=e.get('take')
        if name=='review':
            review=self.review
            return review[1][i][-1] if review and i<len(review[1]) else None
        if name:
            if any(m['id']==name and i<m['count'] for m in self.accepted):
                return (self.root/name/f'{i:04}.jpg').read_bytes()
            return None
        f=self.frame
        return f[1] if f and self.fresh() else None
