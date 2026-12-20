"""SO-101 URDF joint chain and damped differential IK. SI units."""
from pathlib import Path
import json, numpy as np
from math import sin,cos
model=json.loads((Path(__file__).parent/'ui/model.json').read_text())
def transform(a):
    x,y,z,r,p,w=a
    A,B,C,D,E,F=cos(r),sin(r),cos(p),sin(p),cos(w),sin(w)
    return np.array([[C*E,B*D*E-A*F,A*D*E+B*F,x],[C*F,B*D*F+A*E,A*D*F-B*E,y],[-D,B*C,A*C,z],[0,0,0,1]])
orig=[transform(d['origin']) for d in model]
def frames(q):
    T=[orig[0]]
    for i in range(1,8):
        m=T[model[i]['parent']]@orig[i]
        if i<7: m=m@transform([0,0,0,0,0,q[i-1]])
        T.append(m)
    return T
def xyz(q):
    return frames(q)[7][:3,3]
def increment(q,v,maxstep):
    t=frames(q)
    p=t[7][:3,3]
    J=np.stack([np.cross(m[:3,2],p-m[:3,3]) for m in t[1:6]],axis=1)
    # Use minimum joint motion. No prescribed end effector orientation.
    dq=J.T@np.linalg.solve(J@J.T+0.00012*np.eye(3),v)
    dq*=min(1,maxstep/max(1e-10,np.max(np.abs(dq))))
    out=q.copy()
    out[:5]+=dq
    delta=xyz(out)-p
    if np.linalg.norm(delta)<1e-8 or delta@v<.90*np.linalg.norm(delta)*np.linalg.norm(v):
        raise ValueError("Near a singularity. Change pose in Joint mode.")
    for i in range(5):
        l,h=model[i+1]['bounds']
        if not l<=out[i]<=h: raise ValueError("Model limit. Use Joint mode.")
    if min(m[2,3] for m in frames(out)[3:])<.022:
        raise ValueError("Close to base plane. Use Joint mode.")
    return out
