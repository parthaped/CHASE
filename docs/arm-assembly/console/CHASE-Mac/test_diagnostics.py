import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from chase import Console,Simulator,ORDER,CLOCK

class Trips(unittest.TestCase):
    def trip(self,reg='',value=0,expired=False):
        io=Simulator()
        with TemporaryDirectory() as root:
            c=Console(io,preset_dir=Path(root))
            c.hw=True
            c.last=CLOCK()-(4 if expired else 0)
            io.on=True
            def torque(on):io.on=on
            io.torque=torque
            def read(j,k):
                if k==reg and io.on:
                    if isinstance(value,Exception):raise value
                    return value
                return {'Torque_Enable':int(io.on),'Present_Temperature':33,'Present_Voltage':125}.get(k,0)
            io.get=read
            def once():
                c.alive=False
                return io.pos.copy()
            io.positions=once
            c.run()
            self.assertFalse(io.on)
            return c.state

    def test_power_button_returns(self):
        for reg,v,reason in [('Present_Voltage',102,'10.2 V'),('Status',8,'status 8'),('Torque_Enable',0,'lost torque'),('Present_Temperature',71,'71 C'),('Present_Current',ValueError('read failed'),'read failed')]:
            s=self.trip(reg,v)
            self.assertEqual(s['mode'],'off')
            self.assertIn(reason,s['history'][0])

    def test_console_timeout(self):
        s=self.trip(expired=True)
        self.assertEqual(s['mode'],'off')
        self.assertIn('Console disconnected',s['history'][0])

    def test_failed_read(self):
        s=self.trip('Present_Current',OSError('USB unavailable'))
        self.assertEqual(s['mode'],'fault')
        self.assertIn('USB unavailable',s['history'][0])
