import time, tempfile, unittest
from pathlib import Path
import numpy as np
from chase import Console,Simulator,ORDER,CLOCK
from studio import Studio

class StudioTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder=Path(tmp.name)
        self.c=Console(Simulator(),preset_dir=folder)
        self.s=self.c.studio=Studio(self.c,root=folder)
        self.s.image(np.zeros((480,640,3),dtype=np.uint8),CLOCK())

    def take(self,error=''):
        s=self.s
        s.command(dict(studio='record',task='test'))
        t=CLOCK()-2.4
        for i in range(60):
            x=t+i*.04
            s.frame=x-.015,s.frame[1]
            goals=self.c.pos.copy()
            goals[ORDER[1]]+=i
            s.sample(x,self.c.pos,goals,x+.005)
        if error:s.invalidate(error)
        return s.command(dict(studio='finish'))['review']

    def test_valid(self):
        m=self.take()
        self.assertEqual(m['count'],60)
        self.assertEqual(m['max_skew_ms'],15)
        self.assertFalse(m['error'])
        self.assertTrue(self.s.picture({'take':'review','i':30}))
        self.s.command({'studio':'accept'})
        for _ in range(200):
            if not self.s.busy:break
            time.sleep(.02)
        self.assertEqual(len(self.s.accepted),1)
        self.assertTrue(self.s.picture({'take':m['id'],'i':1}))
        self.assertIsNone(self.s.picture({'take':'../'}))

    def test_fault(self):
        self.assertTrue(self.take('Tracking error')['error'])
        self.s.command({'studio':'accept'})
        self.assertFalse(self.s.accepted)
        self.s.command({'studio':'discard'})
        self.assertIsNone(self.s.review)

    def test_interlock(self):
        with self.assertRaises(ValueError):self.s.command(dict(studio='train',steps=10,task='test'))
        self.c._off('Off')
        with self.assertRaises(ValueError):self.s.command(dict(studio='record',task='test'))
        self.s.proc=True
        self.c.event(dict(action='power',received=CLOCK(),epoch=self.c.epoch))
        self.assertEqual(self.c.mode,'off')

    def test_missing_camera(self):
        self.s.frame=None
        with self.assertRaises(ValueError):self.s.command(dict(studio='record',task='test'))
