from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from chase import Console,Simulator,ORDER
import queue

class Thermal(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.io=Simulator()
        self.c=Console(self.io,preset_dir=Path(tmp.name))
        self.c.report=queue.Queue()
        self.j=ORDER[1]
        self.temp=108
        self.actions=[]
        self.io.torque=lambda on:self.actions.append(on)
        def read(j,k):
            self.actions.append(k)
            return {'Present_Temperature':self.temp,'Present_Voltage':124,'Status':4}.get(k,0)
        self.io.get=read

    def cycle(self,temp):
        self.temp=temp
        self.c._status(self.j)
        self.c.check_thermal(self.j)

    def test_spike(self):
        c=self.c
        with patch('chase.CLOCK',return_value=20.) as clock:
            self.cycle(108)
            self.assertEqual(self.actions[:3],['Present_Voltage','Present_Temperature',False])
            self.assertEqual(c.mode,'off')
            self.assertIn('108',c.history[0])
            for i in range(1,17):
                clock.return_value=20+i*.25
                self.cycle(34)
            self.assertIn('Inconsistent',c.msg)
            self.assertEqual(c.thermal[self.j]['flags'],4)
            c.event(dict(action='power',epoch=c.epoch,received=24.))
            self.assertEqual(c.mode,'off')
            self.assertNotIn(True,self.actions)
            self.assertIn('108',c.report.queue[1][1])

    def test_sustained(self):
        with patch('chase.CLOCK',return_value=10.) as clock:
            for i in range(17):
                clock.return_value=10+i*.25
                self.cycle(70)
                self.assertEqual(self.c.thermal[self.j]['done'],i==16)
            self.assertIn('persisted',self.c.msg)
            self.assertEqual(self.actions.count(False),1)

    def test_invalid(self):
        self.cycle(0)
        self.assertEqual(self.c.mode,'off')
        self.assertIn(self.j,self.c.thermal)

    def test_failed_release(self):
        def fail(on):raise OSError('USB')
        self.io.torque=fail
        self.cycle(150)
        self.assertEqual(self.c.mode,'fault')
        self.assertIn('COULD NOT',self.c.msg)
        self.assertNotIn('Status',self.actions)
