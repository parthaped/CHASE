"""Supervised, short ACT jogs. No access to serial or browser-supplied targets."""
import json, math
from driver import ORDER, COUNTS_PER_DEG, EDGE

def eligible(run,identity):
    if run.parent.parent.name!=identity:raise ValueError('Wrong calibration group')
    meta=json.loads((run/'info.json').read_text())
    if meta['calibration']!=identity:raise ValueError('Wrong calibration')
    if meta['steps'] not in (500,5000,20000):raise ValueError('Setup runs are preview only. Train for at least 500 steps.')
    report=run/'comparison.json'
    if not report.exists() or report.stat().st_mtime < (run/'model.pt').stat().st_mtime:
        raise ValueError('Run Analyze take for this checkpoint first')
    data=json.loads(report.read_text())
    if (data['run']!=run.name or data['steps']!=meta['steps'] or data['take']!=meta['test']
        or data['task']!=meta['task'] or data['take'] in meta['train'] or data['horizon']!=.48):
        raise ValueError('Checkpoint and evaluation do not match')
    frames=data['frames']
    if len(frames)<10:raise ValueError('Insufficient evaluation samples')
    errors=dict(pred=[],hold=[])
    for f in frames:
        for key in ['goal','hold','pred']:
            if len(f[key])!=6 or not all(math.isfinite(x) for x in f[key]):raise ValueError('Invalid comparison')
        for key in errors:
            errors[key].extend(abs(x-y) for x,y in zip(f[key],f['goal']))
    if sum(errors['pred'])>=sum(errors['hold']):raise ValueError('ACT must beat Hold on the held-out take first')
    return meta['task']

MASTER_MAX_COUNTS = 20

def resolve_counts(c,values,master=False):
    """Return a new target and audit text, or reject the whole six-axis sample."""
    if not isinstance(values,(tuple,list)) or len(values)!=6 or any(type(v)!=int for v in values):
        raise ValueError('Invalid ACT output')
    out=[]
    changes=[]
    for name,j,v in zip(('Base','Shoulder','Elbow','Wrist flex','Wrist roll','Gripper'),ORDER,values):
        lo,hi=c.lo[j]+EDGE,c.hi[j]-EDGE
        bounded=c.inside(j,v)
        if v!=bounded:
            if master is not True or abs(v-bounded)>MASTER_MAX_COUNTS:
                raise ValueError(f'{name} requested {v} • allowed {lo}–{hi} counts')
            changes.append(f'{name} {v} → {bounded}')
        out.append(bounded)
    return out,', '.join(changes)

def range_issue(c,values):
    try:resolve_counts(c,values)
    except ValueError as error:return str(error)
    return ''

def target(c,now):
    st=c.studio
    if c.thermal or c.blockers() or c.stop_now.is_set():raise ValueError('Arm unavailable')
    if not st or not st.trial or not st.predicting or not st.proc or st.proc.poll() is not None:
        raise ValueError('Load a test model')
    if st.rec or st.review or st.busy or not st.fresh() or (c.hw and not st.real):
        raise ValueError('Need a fresh live camera frame')
    if c.hw and any(not (0<s['temp']<60 and 10.5<=s['volts']<=13) for s in c.stat.values()):
        raise ValueError('Check temperature and voltage')
    sample=st.pred
    if not sample or not 0<=now-sample[0]<=.25:raise ValueError('Waiting for fresh ACT output')
    _,values,source=sample
    if len(source)!=6:raise ValueError('Missing joint state')
    adjusted,_=resolve_counts(c,values,getattr(st,'master',False))
    dest=c.checked(adjusted)
    for j,original,raw in zip(ORDER,source,values):
        if abs(original-c.pos[j])>2*COUNTS_PER_DEG:raise ValueError('Stale joint input')
        if abs(c.pos[j]-c.cmd[j])>2*COUNTS_PER_DEG:raise ValueError('Tracking error')
        if max(abs(raw-c.pos[j]),abs(dest[j]-c.pos[j]))>8*COUNTS_PER_DEG:raise ValueError(j+' prediction exceeds 8°')
    return dest

def advance(c,now,dt):
    if now>=c.until or now-c.trial_start>=2:raise ValueError('Test ended • Release before retrying')
    dest=target(c,now)
    # One common scale preserves relative joint changes. No extrapolation.
    diff={j:dest[j]-c.cmd[j] for j in ORDER}
    frac=min(1.,5*COUNTS_PER_DEG*min(.04,dt)/max(.001,max(map(abs,diff.values()))))
    nxt={j:c.cmd[j]+frac*diff[j] for j in ORDER}
    for j in ORDER:
        if max(abs(round(nxt[j])-c.anchor[j]),abs(c.pos[j]-c.anchor[j]))>5*COUNTS_PER_DEG:
            raise ValueError('5° test limit • Release before retrying')
    c.cmd=nxt
    c.target=nxt.copy()
