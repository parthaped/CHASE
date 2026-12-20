import supervised
"""CHASE laptop console. Default is a local simulation with no serial access."""
from datetime import datetime
from driver import TOO_HOT_C,ArmCore,RealArm,verify,ORDER,EDGE,COUNTS_PER_DEG,clamp,BASE
from kinematics import np,increment,xyz
from pathlib import Path
import time, threading, queue, json, secrets, webbrowser, argparse,sys,os,hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from dataclasses import asdict

HERE=Path(__file__).resolve().parent
CLOCK=time.monotonic
LIMITS=[(779,3375),(805,3199),(913,3117),(792,2814),(0,4095),(2037,3103)]
class Simulator:
    def __init__(self):
        self.pos=dict(zip(ORDER,[2048,1616,2628,2360,2048,2530]))
    def limits(self):return dict(zip(ORDER,LIMITS))
    def positions(self):return self.pos.copy()
    def goals(self,q):self.pos=q.copy()
    def torque(self,*args):pass
    def get(self,j,r):return 0
    def close(self):pass

class Console(ArmCore):
    def __init__(self,io,hardware=False,xyz_enabled=True,preset_dir=HERE):
        super().__init__(io,io.limits(),600)
        self.thermal={}
        self.act_owner=None
        self.log_error=''
        self.history=[]
        self.report=None
        self.studio=None
        self.hw=hardware
        self.xyz_enabled=xyz_enabled
        self.pos=io.positions()
        self.target=self.pos.copy()
        self.cmd=self.pos.copy()
        self.job=None
        self.last=CLOCK()
        self.lastseq=0
        self.tickstamp=0
        self.watch={}
        self.axes={}
        self.msg='Torque off. Check the arm before powering.' if hardware else 'Simulation • No motors connected'
        self.epoch=0
        self.lag=[0]*6
        self.state={}
        self.precision=False
        self.speed=5 if hardware else 22
        self.mode='off' if hardware else 'on'
        if not hardware: self.home=self.pos.copy()
        ident=hashlib.sha256(json.dumps({k:asdict(v) for k,v in io.calibration.items()},sort_keys=True).encode()).hexdigest()[:16] if hardware else 'demo'
        self.path=preset_dir/f'poses-{ident}.json'
        self.slots=[None]*3
        if self.path.exists():
            items=json.loads(self.path.read_text())
            if not isinstance(items,list) or len(items)!=3: raise ValueError("Invalid pose file")
            for s in items:
                if s: self.checked(s['p'])
            self.slots=items
        for j in ORDER:self.stat[j]['current']=0
        self.publish()

    def checked(self,p):
        if len(p)!=6 or not all(type(v)==int and self.inside(j,v)==v for j,v in zip(ORDER,p)):
            raise ValueError('Pose outside calibrated range')
        return dict(zip(ORDER,p))

    def radians(self,d):
        return np.array([(d[j]-2048)*np.pi/2048 for j in ORDER])

    def record_event(self,reason):
        gap=max(0,CLOCK()-self.last)
        line=f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {self.mode} | {str(reason)[:400]} | browser gap {gap:.2f}s"
        self.history=(self.history+[line])[-15:]
        if self.report is not None:
            try:self.report.put_nowait(line)
            except queue.Full:pass

    def temperature_sample(self,j,temp):
        # No blocking file I/O or verification reads before the torque cutoff.
        now=CLOCK()
        stamp=datetime.now().astimezone().isoformat(timespec='milliseconds')
        mode=self.mode
        bad=temp>=TOO_HOT_C or temp<=0
        if bad and j not in self.thermal:
            self.thermal[j]=dict(first=temp,start=now,last=now,continuous=temp>=TOO_HOT_C,
                                 checks=0,flags=0,done=False,low=temp,high=temp)
            if mode=='on':
                self._off(f'{j} reached {temp} C • Thermal lock')
                if self.mode!='fault':self.msg=f'{j} {temp} C • Torque off • Checking for 4 s'
            else:self.record_event(f'{j} {temp} C while off • Thermal lock')
        if self.report is not None:
            row=f'{stamp},{j},{temp},{self.stat[j]["volts"]:.1f},{mode}'
            try:self.report.put_nowait(('temperature',row))
            except queue.Full:self.log_error='Temperature log queue full • Missing samples'

    def check_thermal(self,j):
        # Separate bus transactions, only after torque has been released.
        t=self.thermal.get(j)
        if not t or t['done'] or self.mode!='off':return
        value=self.io.get(j,'Present_Temperature')
        self.temperature_sample(j,value)
        flag=self.io.get(j,'Status')
        now=CLOCK()
        t['checks']+=1
        t['flags']|=flag
        t['continuous'] &= min(value,self.stat[j]['temp'])>=TOO_HOT_C and now-t['last']<=.65
        t['last']=now
        t['low']=min(t['low'],value,self.stat[j]['temp'])
        t['high']=max(t['high'],value,self.stat[j]['temp'])
        if now-t['start']<4:return
        t['done']=True
        if t['continuous']:result='High readings persisted for 4 s'
        elif t['low']<=0:result='Invalid temperature data'
        elif t['high']>=TOO_HOT_C and t['low']<TOO_HOT_C:result='Inconsistent readings'
        else:result='Inconclusive timing'
        self.msg=f"{j} • {result} • {t['low']}–{t['high']} C • Status bits {t['flags']} • Locked"
        self.record_event(self.msg)

    def publish(self):
        vals=lambda d:[d[j] for j in ORDER] if d else None
        reason='';dest=None
        trial=getattr(self.studio,'trial',None)
        if trial and self.mode=='on':
            try:dest=vals(supervised.target(self,CLOCK()))
            except ValueError as ex:reason=str(ex)
        sample=getattr(self.studio,'pred',None) if trial else None
        age=round(1000*(CLOCK()-sample[0])) if sample else None
        self.state=dict(stamp=CLOCK(),actAge=age,
            master=bool(trial and getattr(self.studio,'master',False)),
            lastAdjustment=getattr(self.studio,'last_adjustment','') if trial else '',
            lastRange=getattr(self.studio,'last_range','') if trial else '',trial=trial,actTarget=dest,actReason=reason,thermal=bool(self.thermal),log_error=self.log_error,history=self.history,offline=bool(getattr(self,"offline",None)),hw=self.hw,xyz=self.xyz_enabled,mode=self.mode,msg=self.msg,blocked=self.blockers(),
            p=vals(self.pos),cmd=vals(self.cmd),home=vals(self.home),lo=vals(self.lo),hi=vals(self.hi),
            tip=(xyz(self.radians(self.pos))*1000).round(1).tolist(),stat=[v.copy() for v in self.stat.values()],
            slots=list(self.slots),job=self.job,epoch=self.epoch,seq=self.lastseq)
    def cancel(self,msg):
        if msg!='Holding current pose':self.record_event(msg)
        if self.studio and msg not in ('Holding current pose',):
            self.studio.invalidate(msg)
        self.watch={}
        self.axes={}
        self.job=None
        if self.mode=='on':self._hold(msg)
        else:self.msg=msg
        self.epoch+=1

    def _off(self,msg,quiet=False):
        if self.studio and msg not in ('Holding current pose',):
            self.studio.invalidate(msg)
        self.watch={}
        self.axes={}
        self.job=None
        self.epoch+=1
        super()._off(msg,False)
        self.record_event(msg)
        if self.msg!=msg:self.record_event(self.msg)
        self.home={}
        self.cmd=self.pos.copy()
        self.target=self.pos.copy()
        self.lag=[0]*6

    def _still(self,j,ref,seconds):
        end=CLOCK()+seconds
        while CLOCK()<end:
            self.pos=self.io.positions()
            self.publish()
            if self.blockers() or self.stop_now.is_set() or any(abs(self.pos[k]-self.starting_pose[k])>40 for k in ORDER) or CLOCK()-self.last>.75:return False
            time.sleep(.015)
        return True

    def event(self,e):
        what=e['action']
        if what=='off':
            self._off("Torque off. Support the arm.")
            return
        if what=='hold':
            if self.mode=='on':
                cause={'focus':'Browser lost focus','hidden':'Tab hidden','video':'Camera frame stale in Training','manual':'Hold requested'}.get(e.get('cause'),'Hold requested')
                if self.job:self.record_event(cause)
                self.cancel("Holding current pose")
            return
        if what=='act_end':
            if self.job=='act':self.cancel('ACT released • Holding')
            elif self.mode=='on' and not self.job:self.epoch+=1
            return
        if what=='release':
            if self.job=='jog':self.cancel("Holding current pose")
            return
        if e.get('epoch')!=self.epoch or CLOCK()-e['received']>.4:return
        if what=='power' and self.mode=='off':
            if self.thermal:return
            self.epoch+=1
            if self.studio:
                with self.studio.lock:
                    if self.studio.proc:self.msg='Stop ACT before powering';return
                    self.studio.powering=True
            if self.blockers():
                if self.studio:self.studio.powering=False
                self.msg='Outside calibrated range';return
            if self.hw:
                self.starting_pose=self.pos.copy()
                self.mode='starting';self.publish()
                self.mode='off'
                self._power_on()
            else:
                self.mode='on';self.msg='Simulation ready';self.home=self.pos.copy()
                self.cmd=self.pos.copy();self.target=self.pos.copy()
            if self.studio:self.studio.powering=False
            self.epoch+=1
            return
        if self.mode!='on':return
        if what in ('act_start','act_tick'):
            if self.job not in (None,'act'):return
            now=CLOCK()
            if not 0<=now-e.get('stamp',-1)<.22:raise ValueError('ACT input expired')
            if not self.studio or not self.studio.trial or self.studio.trial!=e.get('run'):
                raise ValueError('Model unavailable')
            if what=='act_start':
                if self.job:return
                supervised.target(self,now)
                self.anchor=self.pos.copy()
                self.trial_start=now
                self.act_owner=e['press']
                self.job='act'
                self.msg='Supervised ACT • Release to hold'
            elif self.job!='act' or self.act_owner!=e.get('press'):return
            elif now>=self.until:raise ValueError('ACT input expired')
            self.until=e['received']+.20
            return
        if self.job=='act' or getattr(self.studio,'trial',None):return
        if what=='save' and not self.job:
            n=int(e['slot'])
            if n not in range(3):return
            p=[int(self.pos[j]) for j in ORDER]
            self.checked(p)
            slots=self.slots.copy()
            slots[n]=dict(p=p,name=str(e['name']).strip()[:22] or f'Pose {n+1}')
            tmp=self.path.with_suffix('.tmp')
            tmp.write_text(json.dumps(slots,indent=2))
            os.replace(tmp,self.path)
            self.slots=slots
            self.msg='Saved '+slots[n]['name']
            return
        if what=='pose_speed' and self.job=='pose':
            self.speed=clamp(int(e['speed']),1,90)
            return
        if what in ('recall','home') and not self.job:
            dest=self.home if what=='home' else self.checked(self.slots[int(e['slot'])]['p'])
            if not dest: return
            self.speed=clamp(int(e.get('speed',5)),1,90)
            self.target=dest.copy()
            self.job='pose'
            self.msg='Moving to pose • Space to hold'
            self.epoch+=1
        if what=='jog' and self.job!='pose':
            moves=e['moves'] if 'moves' in e else [[e['index'],e['sign']]]
            if not isinstance(moves,list) or not 1<=len(moves)<=6:
                raise ValueError('Invalid joint selection')
            axes={}
            for n,sign in moves:
                if type(n)!=int or n not in range(9) or type(sign)!=int or sign not in (-1,1) or n in axes:
                    raise ValueError('Invalid joint command')
                axes[n]=sign
            cart=max(axes)>=6
            if cart and (len(axes)!=1 or not self.xyz_enabled):
                raise ValueError('Cartesian requires one verified axis')
            if self.axes and cart!=(max(self.axes)>=6):
                raise ValueError('Release before switching modes')
            for i,direction in self.axes.items():
                if i<6 and axes.get(i)!=direction:
                    j=ORDER[i]
                    self.cmd[j]=self.inside(j,self.pos[j])
                    self.watch.pop(j,None)
            self.speed=clamp(int(e['speed']),1,30 if cart else 90)
            self.precision=bool(e['fine'])
            self.axes=axes
            self.until=e['received']+.22
            self.job='jog'
            self.msg='Precision movement' if self.precision else 'Moving • Release to hold'
    def allowance(self,j,sign,step,elapsed):
        # Pace each servo against feedback. A stall cancels the whole group.
        x=self.pos[j]
        lead=(self.cmd[j]-x)*sign
        allowed=min(step,max(0.,52.-lead))
        if allowed<step:
            self.msg=f'{j} • Pacing to feedback • {lead:.0f} counts behind'
        if lead>=20:
            ref,age=self.watch.get(j,(x,0.))
            if (x-ref)*sign>=2:
                ref,age=x,0.
            else:
                age+=elapsed
            self.watch[j]=(ref,age)
            if age>=.35:
                self.cancel(f'{j} stalled • Read {x}, goal {round(self.cmd[j])} • Check load')
                return 0.
        else:
            self.watch.pop(j,None)
        return allowed

    def drive(self,dt,elapsed=None):
        if elapsed is None:elapsed=dt
        if self.job and (CLOCK()-self.last>.35 or self.job=='jog' and CLOCK()>self.until):
            self.cancel('Input expired • Holding')
        if self.job=='jog' and self.studio and (self.studio.review or (self.studio.rec and self.studio.rec['error'])):
            self.cancel('Review pending • Holding')
        if self.job=='act':
            try:supervised.advance(self,CLOCK(),dt)
            except ValueError as ex:self.cancel(str(ex))
        elif self.job=='jog':
            rate=self.speed*(.2 if self.precision else 1)
            if max(self.axes)<6:
                for i,sign in self.axes.items():
                    j=ORDER[i]
                    allowed=self.allowance(j,sign,rate*dt*COUNTS_PER_DEG,elapsed)
                    if not self.job:break
                    t=self.cmd[j]+sign*allowed
                    self.cmd[j]=self.inside(j,t)
                    if abs(t-self.cmd[j])>.001:self.msg='Calibrated travel limit'
            else:
                axis,sign=next(iter(self.axes.items()))
                v=np.eye(3)[axis-6]*sign*min(30,rate)*.001*dt
                q=increment(self.radians(self.cmd),v,np.deg2rad(min(rate*2,18)*dt))
                nxt=dict(zip(ORDER,2048+q*2048/np.pi))
                if any(abs(self.inside(j,t)-t)>.001 for j,t in nxt.items()):raise ValueError('Calibrated travel limit')
                self.cmd=nxt
            self.target=self.cmd.copy()
        elif self.job=='pose':
            delta={j:self.target[j]-self.cmd[j] for j in ORDER}
            length=max(map(abs,delta.values()))
            f=min(1.,self.speed*dt*COUNTS_PER_DEG/max(.001,length))
            # Slow the whole path together if any moving joint falls behind.
            for j,distance in delta.items():
                if abs(distance)<1e-8:continue
                allowed=self.allowance(j,1 if distance>0 else -1,abs(distance),elapsed)
                if not self.job:break
                f=min(f,allowed/abs(distance))
            if self.job:
                for j in ORDER:self.cmd[j]+=f*delta[j]
                if f>=1:
                    self.watch.clear()
                    self.job=None;self.msg='Pose commanded • Holding'
        for i,j in enumerate(ORDER):
            err=abs(self.pos[j]-self.cmd[j])
            self.lag[i]=self.lag[i]+elapsed if err>60 else 0
            if err>125 or self.lag[i]>.35:
                self.cancel(f'{j} tracking error • Read {self.pos[j]}, goal {round(self.cmd[j])} • Check load')
                self.lag=[0]*6
                break
        if not self.stop_now.is_set():
            goals={j:round(self.inside(j,x)) for j,x in self.cmd.items()}
            self.io.goals(goals)
            if self.studio:self.studio.sample(self.measured,self.pos,goals,CLOCK())

    def run(self):
        k=0
        while self.alive:
            t=CLOCK()
            try:
                if self.mode=='fault':break
                if self.stop_now.is_set():
                    self._off(getattr(self,'stop_reason','Stop requested • Torque off'))
                    while not self.q.empty():self.q.get_nowait()
                self.pos=self.io.positions()
                self.measured=CLOCK()
                if self.mode=='on' and self.blockers():
                    self._off('Outside calibrated range • '+', '.join(self.blockers())+' • Torque off')
                if self.hw and self.mode=='on' and t-self.last>3:
                    self._off('Console disconnected • Torque off')
                if self.job and t-self.tickstamp>.2:self.cancel("Control delay • Holding")
                elapsed=t-self.tickstamp if self.tickstamp else .04
                self.tickstamp=t
                while not self.q.empty() and not self.stop_now.is_set():
                    e=self.q.get_nowait()
                    if e['seq']<=self.lastseq:continue
                    self.lastseq=e['seq']
                    try:self.event(e)
                    except (ValueError,IndexError,KeyError,TypeError) as ex:
                        if self.mode=='starting':raise
                        self.cancel(str(ex))
                if self.mode=='on' and not self.stop_now.is_set():
                    try:self.drive(min(.04,elapsed),elapsed)
                    except ValueError as ex:self.cancel(str(ex))
                elif self.mode=='off':self.cmd=self.pos.copy()
                if self.hw:
                    j=ORDER[k%6];k+=1
                    self._status(j)
                    if self.mode=='fault':
                        self.publish()
                        return
                    self.check_thermal(j)
                    self.stat[j]['current']=self.io.get(j,'Present_Current')
                    if self.mode=='on':
                        status=self.io.get(j,'Status')
                        v=self.stat[j]['volts']
                        if status:
                            self._off(f'{j} servo status {status} at {v:.1f} V • Torque off')
                        elif not self.io.get(j,'Torque_Enable'):
                            self._off(f'{j} unexpectedly lost torque at {v:.1f} V • Torque off')
                        elif not 10.5<=v<=13:
                            self._off(f'{j} supply {v:.1f} V outside 10.5–13 V • Torque off')
            except ValueError as ex:
                if self.hw:self._off('Controller ValueError: '+str(ex))
                else:self.cancel(str(ex))
            except Exception as ex:
                import traceback
                frame=traceback.extract_tb(ex.__traceback__)[-1]
                self._off(f'Controller error {type(ex).__name__} in {frame.name}: {ex}')
                self.mode='fault'
                self.publish()
                return
            self.publish()
            time.sleep(max(0,.04-(CLOCK()-t)))

def serve(c):
    from studio import Studio
    studio=c.studio=Studio(c,args.hardware or args.camera)
    camera=threading.Thread(target=studio.camera_loop,daemon=True)
    if not args.review:camera.start()
    else:studio.camera='Recorded video'
    token=secrets.token_urlsafe(24)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def reply(self,data,mime):
            self.send_response(200)
            self.send_header("Content-Type",mime)
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Frame-Options","DENY")
            self.send_header("Referrer-Policy","no-referrer")
            self.send_header("Content-Security-Policy","default-src 'self'; img-src 'self' blob:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
            self.send_header('Content-Length',str(len(data)));self.end_headers()
            try:self.wfile.write(data)
            except OSError:pass
        def do_GET(self):
            if self.headers.get('Host')!=host:return self.send_error(403)
            f=self.path.split('?')[0].lstrip('/') or 'index.html'
            if f not in ('index.html','style.css','app.js','three.js','orbit.js','model.json','parts.bin'):return self.send_error(404)
            self.reply((HERE/'ui'/f).read_bytes(),dict(html='text/html; charset=utf-8',css='text/css',js='text/javascript',json='application/json',bin='application/octet-stream')[f.split('.')[-1]])
        def do_POST(self):
            if self.headers.get('Host')!=host or self.headers.get('Origin')!=url or self.path!='/api' or self.headers.get('X-Session')!=token:return self.send_error(403)
            n=int(self.headers.get('Content-Length',0))
            if n>2048:return self.send_error(400)
            e=json.loads(self.rfile.read(n))
            if 'studio' in e:
                try:
                    if e['studio']=='picture':
                        jpg=studio.picture(e)
                        return self.reply(jpg or b'','image/jpeg')
                    result=studio.command(e)
                except Exception as ex:result={'error':str(ex)}
                return self.reply(json.dumps(result).encode(),'application/json')
            c.last=CLOCK()
            if args.review:return self.reply(json.dumps(c.state).encode(),'application/json')
            if e.get('action')=='off' or (e.get('action')=='hold' and c.state['mode']=='starting'):
                c.stop_reason={'page':'Page closed or reloaded','escape':'Esc pressed','stop':'Stop button'}.get(e.get('cause'),'Stop requested')+' • Torque off'
                c.stop_now.set()
            elif e.get('action') and type(e.get('seq'))==int:
                e['received']=CLOCK()
                c.q.put(e)
            self.reply(json.dumps(c.state,allow_nan=False).encode(),'application/json')
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    host='127.0.0.1:'+str(server.server_port)
    url='http://'+host
    link=url+'/#'+token
    # Keep terminal and filesystem writes off the motor-control thread.
    c.report=queue.Queue(maxsize=4096)
    def logger():
        while True:
            line=c.report.get()
            if line is None:return
            if isinstance(line,tuple):
                try:
                    with (HERE/'temperatures.csv').open('a',encoding='utf-8') as f:
                        if not f.tell():print('local_time,joint,temperature_C,voltage_V,mode',file=f)
                        print(line[1],file=f)
                except OSError:c.log_error='Unable to save temperatures.csv'
                continue
            try:
                with (HERE/'connection.log').open('a',encoding='utf-8') as file:
                    print(line,file=file)
            except OSError:pass
            try:print(line,flush=True)
            except (OSError,UnicodeError):pass
    writer=threading.Thread(target=logger,daemon=True)
    writer.start()
    runner=threading.Thread(target=c.run,daemon=True)
    runner.start()
    print('Open one tab:',link,flush=True)
    if not args.no_browser:webbrowser.open(link)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:
        c.stop_now.set();c.alive=False;runner.join(timeout=3)
        studio.running=False
        if studio.proc and studio.predicting:studio.proc.terminate()
        if not runner.is_alive():
            if c.mode!='off':c._off('Closing')
            c.io.close()
        if runner.is_alive() or c.mode=='fault': print('Check the 12 V switch. Torque off unconfirmed.')
        try:c.report.put_nowait(None)
        except queue.Full:pass
        writer.join(timeout=.5)
        server.server_close()
        if camera.is_alive():camera.join(timeout=1)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--review',action='store_true')
    ap.add_argument('--camera',action='store_true')
    ap.add_argument('--hardware',action='store_true')
    ap.add_argument('--dry',action='store_true')
    ap.add_argument('--xyz-verified',action='store_true')
    ap.add_argument('--no-browser',action='store_true')
    ap.add_argument('--port',default=os.environ.get('CHASE_PORT'))
    args=ap.parse_args()
    if (args.hardware or args.dry) and not args.port:ap.error('Specify the verified arm port with --port')
    if args.review and (args.camera or args.hardware or args.dry):ap.error('Use --review alone')
    if args.hardware or args.dry:
        io=RealArm(args.port,'chase_arm')
        io.open()
        try:verify(io,monitor=not args.dry)
        except BaseException:
            io.close();raise
        if args.dry:
            io.close();print('Read-only check passed');sys.exit()
    else:io=Simulator()
    previous=HERE.parent/'CHASE-Console'
    c=Console(io,args.hardware,not args.hardware or args.xyz_verified,previous if previous.is_dir() else HERE)
    if args.review:
        old=HERE.parent/'CHASE-V3'
        folder=(old if old.is_dir() else HERE)/'sessions'
        models=list(folder.glob('poses-*/oak/run-*/model.pt'))
        if not models:ap.error('No OAK checkpoint found. Check the CHASE-V3 sessions folder.')
        c.offline=max(models,key=lambda p:p.stat().st_mtime).parent.parent
        c.mode='off';c.msg='Offline review • No hardware connected';c.publish()
    serve(c)
