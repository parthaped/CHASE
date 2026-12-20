import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from chase import Console,Simulator,ORDER,CLOCK,COUNTS_PER_DEG

class Motion(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.c=Console(Simulator(),preset_dir=Path(tmp.name))

    def send(self,action,**args):
        c=self.c
        c.last=CLOCK()
        c.event(dict(action=action,epoch=c.epoch,received=CLOCK(),**args))

    def jog(self,*indices):
        self.send('jog',moves=[[i,1] for i in indices],speed=90,fine=False)

    def test_release(self):
        c=self.c
        self.jog(*range(6))
        c.drive(.04)
        for j in ORDER:self.assertAlmostEqual(c.cmd[j]-c.pos[j],90*.04*COUNTS_PER_DEG)
        c.pos=c.io.positions()
        self.jog(2)
        c.drive(.04)
        self.assertEqual([j for j in ORDER if c.pos[j]!=c.cmd[j]],[ORDER[2]])
        self.send('release')
        self.assertEqual(c.cmd,c.pos)

    def test_stall(self):
        c=self.c
        for i in range(12):
            self.jog(1,2)
            c.drive(.04)
            if not c.job:break
            c.pos[ORDER[1]]=round(c.cmd[ORDER[1]])
        self.assertIn('stalled',c.msg)
        self.assertEqual(c.cmd,c.pos)

    def test_speed(self):
        c=self.c
        c.slots[0]=dict(name='test',p=[2048+500,1616+250,2628,2360,2048,2530])
        self.send('recall',slot=0,speed=90)
        for rate in (90,10,35,90):
            self.send('pose_speed',speed=rate)
            before=c.cmd.copy()
            c.drive(.04)
            c.pos=c.io.positions()
            for j,f in zip(ORDER,[1,.5]):
                self.assertAlmostEqual(c.cmd[j]-before[j],rate*.04*COUNTS_PER_DEG*f)
        self.send('hold')
        self.assertIsNone(c.job)

    def test_pose_stall(self):
        c=self.c
        c.home[ORDER[0]]+=400
        self.send('home',speed=90)
        for _ in range(14):
            c.drive(.04)
            self.assertLessEqual(c.cmd[ORDER[0]]-c.pos[ORDER[0]],52.001)
        self.assertIsNone(c.job)
        self.assertIn('stalled',c.msg)

    def test_conflict(self):
        for moves in ([[1,1],[1,-1]],[[0,1],[6,1]],[[0,0]],[]):
            with self.assertRaises(ValueError):self.send('jog',moves=moves,speed=90,fine=False)
