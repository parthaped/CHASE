import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from chase import Console, Simulator, ORDER, CLOCK, np, xyz

class Tests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)
        self.c=Console(Simulator(),preset_dir=self.folder)

    def send(self,action,**kw):
        c=self.c
        c.event(dict(action=action,received=CLOCK(),epoch=c.epoch,**kw))

    def move(self,i):
        c=self.c
        self.send('jog',index=i,sign=1,speed=20,fine=False)
        c.drive(.04)
        c.pos=c.io.positions()

    def test_controls(self):
        for i,j in enumerate(ORDER):
            old=self.c.pos.copy()
            self.move(i)
            self.assertEqual([k for k in ORDER if self.c.pos[k]!=old[k]],[j])
            self.send('release')
            self.assertIsNone(self.c.job)

    def test_expiry(self):
        c=self.c
        self.move(2)
        before=c.epoch
        c.until=0
        c.drive(.04)
        c.event(dict(action='jog',epoch=before,received=CLOCK()))
        self.assertIsNone(c.job)
        self.move(2)
        self.send('off')
        self.assertEqual(c.mode,'off')
        self.assertIsNone(c.job)

    def test_xyz(self):
        c=self.c
        for i in range(3):
            p=xyz(c.radians(c.cmd))
            self.move(i+6)
            d=xyz(c.radians(c.cmd))-p
            self.assertGreater(d[i],.9*np.linalg.norm(d))

    def test_save_and_home(self):
        c=self.c
        self.move(0)
        self.send('release')
        self.send('save',slot=0,name='Desk')
        self.assertEqual(c.slots,Console(Simulator(),preset_dir=self.folder).slots)
        self.send('home')
        for _ in range(10):c.drive(.04)
        self.assertEqual(c.cmd,c.home)
        self.send('recall',slot=0)
        self.send('hold')
        self.assertIsNone(c.job)
        with self.assertRaises(ValueError):c.checked([0]*6)

    def test_block_power(self):
        self.send('off')
        self.c.pos[ORDER[2]]=3122
        self.send('power')
        self.assertEqual(self.c.mode,'off')
        self.assertTrue(self.c.blockers())

    def test_slow_joint_continuous_hold(self):
        for idx in (1,2):
            for direction in (-1,1):
                c=Console(Simulator(),preset_dir=self.folder)
                j=ORDER[idx]
                start=c.pos[j]
                for _ in range(80):
                    c.last=CLOCK()
                    c.event(dict(action='jog',epoch=0,received=CLOCK(),index=idx,sign=direction,speed=60,fine=False))
                    c.drive(.04)
                    self.assertEqual(c.job,'jog')
                    self.assertLessEqual(abs(c.cmd[j]-c.pos[j]),52.001)
                    c.pos[j]+=direction*4
                self.assertEqual(abs(c.pos[j]-start),320)
                c.event(dict(action='release'))
                self.assertEqual(c.cmd[j],c.pos[j])
                self.assertIsNone(c.job)

    def test_frozen_joint_and_stale_input(self):
        c=self.c
        for _ in range(40):
            c.event(dict(action='jog',epoch=0,received=CLOCK(),index=2,sign=-1,speed=60,fine=False))
            c.drive(.04)
        self.assertIsNone(c.job)
        self.assertIn('stalled',c.msg)
        self.assertEqual(c.cmd,c.pos)

    def test_other_joint_sags(self):
        for diff,cycles in ((126,1),(65,10)):
            c=Console(Simulator(),preset_dir=self.folder)
            c.pos[ORDER[1]]-=diff
            c.event(dict(action='jog',epoch=0,received=CLOCK(),index=2,sign=1,speed=1,fine=False))
            for _ in range(cycles):c.drive(.04)
            self.assertIsNone(c.job)
            self.assertIn('shoulder_lift tracking error',c.msg)
