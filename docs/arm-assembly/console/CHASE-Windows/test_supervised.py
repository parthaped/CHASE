import json,unittest,queue
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from chase import Console,Simulator,ORDER,CLOCK
from supervised import eligible,target
class Supervised(unittest.TestCase):
    def setUp(self):
        t=TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root=Path(t.name)
        self.c=c=Console(Simulator(),preset_dir=self.root)
        c.studio=SimpleNamespace(trial='trial',predicting=True,proc=SimpleNamespace(poll=lambda:None),rec=None,
            review=None,busy=False,fresh=lambda:True,real=False,invalidate=lambda *a:None,sample=lambda *a:None)
        self.src=[c.pos[j] for j in ORDER]
        self.pred()
    def pred(self,delta=30,age=0):
        p=[self.c.pos[j] for j in ORDER]
        self.c.studio.pred=(CLOCK()-age,[p[0]+delta]+p[1:],p)
    def send(self,action,**kw):
        c=self.c
        d=dict(action=action,epoch=c.epoch,received=CLOCK(),stamp=CLOCK(),press=100,run='trial')
        d.update(kw)
        c.event(d)
    def step(self):
        self.c.measured=CLOCK()
        self.c.drive(.04)
        self.c.pos=self.c.io.positions()
    def test_live_only(self):
        self.step()
        self.assertEqual(list(self.c.cmd.values()),self.src)
        self.send('act_start',target=[3000]*6)
        self.step()
        self.assertEqual(self.c.pos[ORDER[0]],self.src[0]+2)
        self.send('act_end')
        prev=self.c.pos.copy()
        self.send('act_tick')
        self.step()
        self.assertEqual(prev,self.c.pos)
        self.assertIsNone(self.c.job)
    def test_faults(self):
        for key,val in [('fresh',lambda:False),('proc',None),('trial',None),('predicting',False),('rec',{'a':1})]:
            old=getattr(self.c.studio,key)
            self.send('act_start')
            setattr(self.c.studio,key,val)
            self.step()
            self.assertIsNone(self.c.job)
            setattr(self.c.studio,key,old)
        self.assertEqual(list(self.c.pos.values()),self.src)
    def test_no_setup_or_bad_model(self):
        run=self.root/'poses-example/oak/run-test'
        run.mkdir(parents=True)
        m=dict(calibration='poses-example',steps=10,task='trial',train=['take-1'],test='take-2')
        (run/'info.json').write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError,'Setup'):eligible(run,'poses-example')
        m['steps']=500
        (run/'info.json').write_text(json.dumps(m))
        (run/'model.pt').touch()
        frame=dict(pred=[100]*6,hold=[1]*6,goal=[0]*6)
        data=dict(run=run.name,task='trial',steps=500,take='take-2',frames=[frame]*20,horizon=.48)
        (run/'comparison.json').write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,'Hold'):eligible(run,'poses-example')
        frame['pred']=[0]*6
        (run/'comparison.json').write_text(json.dumps(data))
        self.assertEqual(eligible(run,'poses-example'),'trial')
    def test_travel_limit(self):
        self.send('act_start')
        for i in range(40):
            self.pred()
            self.send('act_tick')
            self.step()
            if not self.c.job:break
        self.assertIsNone(self.c.job)
        self.assertIn('5°',self.c.msg)
        self.assertLessEqual(abs(self.c.pos[ORDER[0]]-self.src[0]),56)
    def test_timeouts(self):
        for key in ('until','trial_start'):
            self.send('act_start')
            setattr(self.c,key,CLOCK()-4)
            self.step()
            self.assertIsNone(self.c.job)
    def test_rejected(self):
        for delta,age in [(100,0),(0,1),(float('nan'),0),(1,-1)]:
            self.pred(delta,age)
            with self.assertRaises(ValueError):self.send('act_start')
        self.pred()
        self.c.thermal={'shoulder':{}}
        with self.assertRaises(ValueError):self.send('act_start')
        self.assertIsNone(self.c.job)
    def test_stale_press_and_stop(self):
        self.send('act_start')
        self.send('act_end')
        self.send('act_start',epoch=0)
        self.assertIsNone(self.c.job)
        self.send('act_start')
        self.send('off')
        self.assertEqual(self.c.mode,'off')
        self.assertIsNone(self.c.job)

    def test_margin_and_rejection(self):
        from supervised import range_issue
        from driver import EDGE
        c=self.c
        for i,j in enumerate(ORDER):
            for edge,sign in [(c.lo[j]+EDGE,-1),(c.hi[j]-EDGE,1)]:
                vals=self.src.copy()
                vals[i]=edge
                self.assertFalse(range_issue(c,vals))
                vals[i]+=sign
                self.assertIn(str(vals[i]),range_issue(c,vals))
                c.studio.pred=(CLOCK(),vals,self.src)
                with self.assertRaisesRegex(ValueError,'requested'):
                    self.send('act_start')
                self.assertIsNone(c.job)
                self.assertEqual(c.cmd,c.pos)

    def test_master_edges(self):
        from supervised import resolve_counts
        from driver import EDGE
        c=self.c
        c.studio.master=True
        for i,j in enumerate(ORDER):
            for edge,sign in [(c.lo[j]+EDGE,-1),(c.hi[j]-EDGE,1)]:
                pos=self.src.copy()
                pos[i]=edge-sign*10
                c.pos=dict(zip(ORDER,pos))
                c.cmd=c.pos.copy()
                for gap in range(22):
                    vals=pos.copy()
                    vals[i]=edge+gap*sign
                    c.studio.pred=(CLOCK(),vals,pos)
                    if gap>20:
                        with self.assertRaises(ValueError):target(c,CLOCK())
                    else:
                        self.assertEqual(target(c,CLOCK())[j],edge)
                        self.assertEqual(vals[i],edge+gap*sign)
                        self.assertEqual(bool(resolve_counts(c,vals,True)[1]),bool(gap))
        for bad in [None,[],[True]*6,[float('nan')]*6]:
            with self.assertRaises(ValueError):resolve_counts(c,bad,True)

    def test_master_combined(self):
        from supervised import resolve_counts
        c=self.c
        c.studio.master=True
        vals=[2048,809,3115,2360,2048,2530]
        adjusted,notice=resolve_counts(c,vals,True)
        self.assertEqual(adjusted,[2048,813,3109,2360,2048,2530])
        self.assertIn('Shoulder 809 → 813',notice)
        self.assertIn('Elbow 3115 → 3109',notice)
        c.pos=dict(zip(ORDER,[2048,830,3090,2360,2048,2530]))
        c.cmd=c.pos.copy()
        src=list(c.pos.values())
        c.studio.pred=(CLOCK(),vals,src)
        self.send('act_start')
        self.step()
        self.assertTrue(813<c.pos[ORDER[1]]<830)
        self.assertTrue(3090<c.pos[ORDER[2]]<3109)
        c.studio.pred=(CLOCK()-1,vals,src)
        self.step()
        self.assertIsNone(c.job)
        vals[-1]=c.hi[ORDER[-1]]+13
        with self.assertRaises(ValueError):resolve_counts(c,vals,True)
