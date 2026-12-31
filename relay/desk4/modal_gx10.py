#!/usr/bin/env python3
"""modal_gx10.py - RECIP by layer modes per (frequency, k_y), no time stepping (desk 4, G15). CPU only, numpy + scipy.

  python modal_gx10.py selftest                                   (< 1 min, 1 core)
  python modal_gx10.py run OUT [--law Q20] [--nproc 20] [--tmax 1200] [--fmax 10] [--T 60] [--xs -100] [--force z]
  python modal_gx10.py cmp OUT JOBDIR [--law Q20] [--dt DT] [--dt-out 0.01]      JOBDIR e.g. runs/jobs/recip_s1b_ref_60

run : displacement spectra at 721 surface receivers (x -400 ... 1400 m, y 6000 m) for a unit surface force at (xs, 0, 0); one file per
      frequency, can be restarted; prints core-ms per (f, k_y) and the extrapolation to 20 Hz / T 120 s / 3 forces.
cmp : FD traces (dg_traces.npy, fine/*_setup.npz) against the modal velocities with the FD source, bands 2-4, 4-6, 6-9.5 Hz -> OUT/cmp.json
Frame: x along the profile, z down. LAW must be the Q law of the FD run (Q20, Q40, Q20f)."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
import sys, glob, json, time, argparse, warnings; warnings.filterwarnings('ignore')
import numpy as np, scipy.linalg as sl
from multiprocessing import Pool
from numpy.polynomial import legendre as Lg
def gll(p):
    c=np.zeros(p+1); c[p]=1; return np.r_[-1,np.sort(Lg.legroots(Lg.legder(c)).real),1]
def ref(p):
    x=gll(p); q,w=Lg.leggauss(p+2); C=np.linalg.inv(np.vander(x,p+1)); N=np.vander(q,p+1)@C
    dC=np.array([C[i]*(p-i) for i in range(p)]); return x,q,w,N,np.vander(q,p)@dC
def assemble(edges,p,stretch):
    x,q,w,N,dN=ref(p); ne=len(edges)-1; n=ne*p+1; nodes=np.zeros(n); E=[]
    for e in range(ne):
        a,b=edges[e:e+2]; J=(b-a)/2; nodes[e*p:e*p+p+1]=a+(x+1)*J; s=stretch(a+(q+1)*J)
        E.append(((N.T*(w*J*s))@N,(N.T*w)@dN,(dN.T*(w/J/s))@dN))
    def mat(c,k):
        A=np.zeros((n,n),complex)
        for e in range(ne): A[e*p:e*p+p+1,e*p:e*p+p+1]+=c[e]*E[e][k]
        return A
    return nodes,mat,ne
SILT=dict(vs=200.,vp=500.,rho=1900.,qs=20.,qp=40.); ROCK=dict(vs=1000.,vp=2000.,rho=2500.,qs=100.,qp=200.)
def mod(m,law,f):
    """Q as in RECIP; velocities at 1 Hz, causal power-law dispersion"""
    qs,qp=m['qs'],m['qp']; fr=max(f,.05)
    if qs<60:
        if law=='Q20f': qs=20*max(fr,1)**.5; qp=2*qs; gs=(1/20/np.pi*2*(1-fr**-.5)) if fr>1 else np.log(fr)/np.pi/20; gp=gs/2
        else:
            if law=='Q40': qs,qp=40.,80.
            gs,gp=np.log(fr)/np.pi/qs,np.log(fr)/np.pi/qp
    else: gs,gp=np.log(fr)/np.pi/qs,np.log(fr)/np.pi/qp
    vs,vp=m['vs']*(1+gs),m['vp']*(1+gp); mu=m['rho']*vs**2*(1-1j/qs); P=m['rho']*vp**2*(1-1j/qp); return mu,P-2*mu,P,m['rho']

def zgrid(f,lay=.7,Lpf=1.8,amp=6,dens=1.,p=6):
    f=max(f,.3); ls,lr=200/f,1000/f; ns=max(1,int(np.ceil(25/ls/dens))); hr=lr*.8*dens
    e=list(np.linspace(0,25,ns+1)); h=25/ns; z=25.; top=25+max(lay*lr,40)
    while z<top: h=min(h*2,hr); z+=h; e.append(z)
    zp=z; Lp=Lpf*lr; nn=max(2,int(np.ceil(Lpf/.6/dens)))
    for i in range(nn): z+=Lp/nn; e.append(z)
    e=np.array(e); return e,assemble(e,p,lambda x:1+np.where(x>zp,(1+1j)*amp*((x-zp)/Lp)**2,0)),ns
class Side:
    def __init__(s,mats,z,om):
        nod,mat,ne=z; g=lambda i:[m[i] for m in mats]; mu,la,P,rh=g(0),g(1),g(2),g(3)
        s.Mm,s.Ml,s.MP,s.Mr=mat(mu,0),mat(la,0),mat(P,0),mat(rh,0); s.Dm,s.Dl=mat(mu,1),mat(la,1); s.Km,s.KP=mat(mu,2),mat(P,2)
        n=len(nod); s.n=n; w2=om**2; B=s.Dm.T-s.Dl; Cx=s.Km-w2*s.Mr; Cz=s.KP-w2*s.Mr; Z=np.zeros((n,n))
        l,v=sl.eig(np.block([[Cx,B],[Z,Cz]]),-np.block([[s.MP,Z],[B.T,s.Mm]])); k=np.sqrt(l); k[k.imag<0]*=-1
        s.k=k; s.px=v[:n]; s.pz=-1j*v[n:]/k; l2,v2=sl.eig(Cx,-s.Mm); k2=np.sqrt(l2); k2[k2.imag<0]*=-1; s.k2=k2; s.py=v2
    def S(s,ky,sg):
        def b(k):
            q=np.sqrt(k**2-ky**2+0j); return sg*np.where(q.imag<0,-q,q)
        kx,kh=b(s.k),b(s.k2); ux=np.hstack([s.px*kx/s.k,-s.py*ky/s.k2]); uy=np.hstack([s.px*ky/s.k,s.py*kh/s.k2]); uz=np.hstack([s.pz,0*s.py]); K=np.r_[kx,kh]
        U=np.vstack([ux,uy,uz]); T=np.vstack([1j*(s.MP@ux)*K+1j*ky*s.Ml@uy+s.Dl@uz,1j*ky*s.Mm@ux+1j*(s.Mm@uy)*K,s.Dm@ux+1j*(s.Mm@uz)*K])
        nr=np.linalg.norm(U,axis=0); return U/nr,T/nr,K
def sides(f,law,eps,**kw):
    om=2*np.pi*f+1j*eps; e,z,ns=zgrid(f,**kw); a,b=mod(SILT,law,f),mod(ROCK,law,f); ne=z[2]
    return Side([b]*ne,z,om),Side([a if i<ns else b for i in range(ne)],z,om)
def grid(f,Lf,Ls):
    kc=2*np.pi*f/750+2e-3; ke=2*(2*np.pi*f/180)+.02; w=.15*kc+1e-3
    dens=lambda q:(Ls+(Lf-Ls)*.5*(1-np.tanh((q-kc)/w)))/(2*np.pi)
    q=np.linspace(0,ke,20001); c=np.r_[0,np.cumsum((dens(q[1:])+dens(q[:-1]))/2*np.diff(q))]; k=np.interp(np.arange(int(c[-1])+1),c,q)
    tp=.5*(1+np.cos(np.pi*np.clip((k/ke-.55)/.45,0,1))); return k,tp/dens(k)
PAR=np.array([[1,-1,1],[-1,1,-1],[1,-1,1]])[None,:,None,:]
PAR=np.array([[1,-1,1],[-1,1,-1],[1,-1,1]])[None,:,None,:]

ZG=dict(lay=1.,Lpf=3.)                                  # 61 nodes, absorber 3 rock S wavelengths (<= 0.6 % at 12 / 20 Hz)
XR=np.arange(721)*2.5-400.
def field(Us,K,d,c):
    """sum over modes: Us (3,m), K (m,), distances d (nd,), c (m,nf) -> (nd,3,nf); two-step phases if d is uniform"""
    nd=len(d); g=np.diff(d)
    if nd>40 and np.allclose(g,g[0]):
        q=int(np.ceil(nd**.5)); a=np.exp(1j*np.outer(g[0]*np.arange(q),K)); b=np.exp(1j*np.outer(d[0]+g[0]*q*np.arange(-(-nd//q)),K))
        A=(Us[:,None]*a[None]).reshape(3*q,-1); B=(c[:,None]*b.T[:,:,None]).reshape(len(K),-1)
        return (A@B).reshape(3,q,b.shape[0],-1).transpose(2,1,0,3).reshape(-1,3,c.shape[1])[:nd]
    return np.einsum('im,dm,mf->dif',Us,np.exp(1j*np.outer(d,K)),c)
def point(L,R,ky,xs,xr,jf):
    """displacement (len(xr),3,len(jf)) of surface forces at xs (either side of the wall x = 0; xr sorted)"""
    n=L.n; s=[0,n,2*n]; D=np.r_[-np.ones(n),np.ones(2*n)]; F=np.zeros((3*n,len(jf)),complex); F[[s[j] for j in jf],range(len(jf))]=1
    Up,Tp,Kp=R.S(ky,1); Ul,Tl,Kl=L.S(ky,-1); kw=dict(check_finite=False)
    lp=sl.lu_factor(Up.T,**kw); Sp=sl.lu_solve(lp,Tp.T,**kw).T; ll=sl.lu_factor(Ul.T,**kw); Sl=sl.lu_solve(ll,Tl.T,**kw).T
    right=xs>=0; U,K,S,lu,So=(Up,Kp,Sp,lp,Sl) if right else (Ul,Kl,Sl,ll,Sp)         # source side, other side So
    Sb=-(D[:,None]*S)*D; sg=1 if right else -1                                       # Sb: waves of the source side toward the wall
    us=np.linalg.solve(sg*(Sb-S),F); c1=sl.lu_solve(lu,us,trans=1,**kw); c2=sl.lu_solve(lu,D[:,None]*us,trans=1,**kw)
    ui=D[:,None]*(U@(c2*np.exp(1j*K*xs)[:,None])); ur=np.linalg.solve(S-So,(So-Sb)@ui)
    b=sl.lu_solve(lu,ur,trans=1,**kw); lo,Uo,Ko=(ll,Ul,Kl) if right else (lp,Up,Kp); bo=sl.lu_solve(lo,ur+ui,trans=1,**kw)
    xr=np.asarray(xr,float); out=np.zeros((len(xr),3,len(jf)),complex); same=(xr>=0) if right else (xr<0); away=same&((xr>=xs) if right else (xr<=xs)); tow=same&~away
    if (~same).any(): out[~same]=field(Uo[s],Ko,xr[~same],bo)
    if same.any(): out[same]=field(U[s],K,xr[same],b)
    if away.any(): out[away]+=field(U[s],K,xr[away]-xs,c1)
    if tow.any(): out[tow]+=field(D[s][:,None]*U[s],K,xs-xr[tow],c2)
    return out
def spectrum(f,law,eps,xs,xr,jf,y=6000.,Lf=48e3,Ls=16e3):
    t=time.process_time(); L,R=sides(f,law,eps,**ZG); k,w=grid(f,Lf,Ls); w[0]*=.5; te=time.process_time()-t; u=0; P=PAR[0,:,0][jf].T[None]
    for ky,wi in zip(k,w):
        g=point(L,R,ky,xs,xr,jf); e=np.exp(1j*ky*y); u=u+wi*(g*e+P*g*np.conj(e))
    return u/(2*np.pi),len(k),te,time.process_time()-t-te
def job(a):
    i,o=a; fn=f"{o['out']}/{i:05d}.npy"
    if os.path.exists(fn) or time.time()>o['stop']: return i,0,0.,0.
    u,n,te,tk=spectrum(i/o['T'],o['law'],o['eps'],o['xs'],XR,['xyz'.index(c) for c in o['force']]); np.save(fn+'.tmp.npy',u.astype(np.complex64)); os.replace(fn+'.tmp.npy',fn); return i,n,te,tk
def run(a):
    os.makedirs(a.out,exist_ok=True); eps=np.log(100.)/a.T; i0,i1=int(np.ceil(.2*a.T)),int(round(a.fmax*a.T))
    par=dict(T=a.T,law=a.law,xs=a.xs,force=a.force,fmax=a.fmax,eps=eps,i0=i0,i1=i1); pf=a.out+'/par.json'
    if os.path.exists(pf): assert json.load(open(pf))==par,'OUT holds a run with other parameters'
    json.dump(par,open(pf,'w')); o=dict(par,out=a.out,stop=time.time()+a.tmax); ids=list(range(i1,i0-1,-1)); t=time.time(); N=0; E=K=0.; done=0   # high frequencies first: even load at the end
    with Pool(a.nproc) as p:
        for i,n,te,tk in p.imap_unordered(job,[(i,o) for i in ids]):
            N+=n; E+=te; K+=tk; done+=n>0
            if n and done%20==0: print(f'{done} of {len(ids)} frequencies, {time.time()-t:.0f} s',flush=True)
    W=time.time()-t; have=len(glob.glob(a.out+'/[0-9]*[0-9].npy')); print(f'frequencies on disk {have} of {len(ids)}; this call: {done} frequencies, {N} (f,k_y) pairs, wall {W:.0f} s, {a.nproc} processes')
    if N:
        ck,ce=1e3*K/N,E/done; per=(E+K)/max(W*a.nproc,1e-9); f=np.arange(int(.2*120),int(20*120)+1)/120.; nk=sum(len(grid(q,48e3,16e3)[0]) for q in f)
        L,R=sides(5.,a.law,eps,**ZG); r=[]
        for jf in ([2],[0,1,2]):
            q=time.process_time(); [point(L,R,.02+.0001*j,a.xs,XR,jf) for j in range(40)]; r.append(time.process_time()-q)
        h=(nk*ck*1e-3+len(f)*ce)/3600; s=dict(core_ms_per_pair=ck,core_s_eig_per_frequency=ce,cpu_use=per,wall_s=W,pairs=N,pairs_20Hz_120s=nk,core_h_station_20Hz_120s_this_force_set=h,ratio_3_forces=r[1]/r[0])
        if len(a.force)==1: s['core_h_station_20Hz_120s_3_forces']=h*r[1]/r[0]
        json.dump(s,open(a.out+'/timing.json','w'),indent=1); print(json.dumps(s,indent=1))
        print('divide core hours by the processes and by cpu_use for the wall time; the CPU cores of the GX10 are not all equally fast')

def stf(t,fp,gam=2.):
    ts=.45*gam/fp; u=t-ts; s=lambda u: np.exp(-(2*np.pi*fp*u/gam)**2)*np.cos(2*np.pi*fp*u); return np.where(t<0,0,np.where(t<=2*ts,s(u),s(ts)))
def stfspec(om,fp,T):                                    # int_0^T s(t) exp(i om t) dt, complex om
    t=np.linspace(0,4*.45/fp,4001); w=np.full(t.size,t[1]); w[[0,-1]]*=.5; t1=t[-1]
    return np.exp(1j*np.outer(om,t))@(w*stf(t,fp))+stf(t1+1e-9,fp)*(np.exp(1j*om*T)-np.exp(1j*om*t1))/(1j*om)
def window(f,a,b,w=.5): r=lambda q: .5*(1-np.cos(np.pi*np.clip(q,0,1))); return r((f-a)/w+.5)*r((b-f)/w+.5)
BANDS=((2.,4.),(4.,6.),(6.,9.5))
def loadfd(p,dt,dto):
    g=glob.glob(p+'/fine/*_setup.npz')+glob.glob(p+'/**/*_setup.npz',recursive=True); assert g,'no *_setup.npz under '+p
    z=np.load(g[0],allow_pickle=True); pick=lambda *k: next((float(z[q]) for q in k if q in z.files and np.size(z[q])==1),None)
    dt=dt or pick('dt'); dto=dto or pick('dt_out') or .01; assert dt,f'dt not in the setup file, give --dt; keys: {z.files}'
    rec=np.asarray(z['rec_coords'],float); r=np.load(p+'/dg_traces.npy'); n=r.shape[0]; assert r.ndim==3 and r.shape[1]==3 and r.shape[2]==len(rec),f'traces {r.shape}, receivers {rec.shape}'
    r=np.concatenate([np.zeros((2,)+r.shape[1:]),r]).astype(float); t=np.arange(int((n-6)*dt/dto))*dto; u=t/dt-.5; m=np.floor(u+1e-9).astype(int); q=u-m   # 4-point rule of band_merge.py (desk 5)
    w=(-q*(q-1)*(q-2)/6,(q+1)*(q-1)*(q-2)/2,-(q+1)*q*(q-2)/2,(q+1)*q*(q-1)/6)
    return t,sum(w[j][:,None,None]*r[np.maximum(m+1+j,0)] for j in range(4)).transpose(1,2,0),rec,dt
def compare(U,ids,T,eps,fp,t,fd,xm,law):
    """U (nf,nx,3) unit-force displacement spectra; fd (3,nx,nt) velocities"""
    f=ids/T; om=2*np.pi*f+1j*eps; V=(-1j*om*stfspec(om,fp,T))[:,None,None]*U; dt=t[1]-t[0]; q=t<T-1e-9; t=t[q]; fd=fd[...,q]
    E=np.exp(1j*np.outer(om,t))*dt; Vf=np.einsum('ft,cxt->fxc',E,fd,optimize=True); I=2/T*np.exp(-1j*np.outer(t,om)); res={}; mid=(t>=.1)&(t<=T-1.5)     # the FD trace stops at T: its last 1.5 s are left out
    for a,b in BANDS:
        W=window(f,a,b)[:,None,None]; A=np.einsum('tf,fxc->txc',I,W*V,optimize=True).real; B=np.einsum('tf,fxc->txc',I,W*Vf,optimize=True).real
        A,B=A[mid],B[mid]; rms=lambda x: np.sqrt((x**2).mean(0)); e=rms(A-B)/rms(B); sc=(A*B).sum(0)/(A*A).sum(0); ov=np.sqrt(((A-B)**2).mean((0,2))/(B**2).mean((0,2)))
        nn=2*len(A); X=np.fft.rfft(A,nn,axis=0); Y=np.fft.rfft(B,nn,axis=0); up=4; cc=np.fft.irfft(Y*np.conj(X),nn*up,axis=0); m=int(.1/dt*up); cc=np.concatenate([cc[-m:],cc[:m+1]])
        k=np.clip(cc.argmax(0),1,2*m-1)[None]; c0,c1,c2=(np.take_along_axis(cc,k+j,0)[0] for j in (-1,0,1)); lag=(k[0]-m+.5*(c0-c2)/(c0-2*c1+c2))*dt/up*1e3
        cor=(A*B).sum(0)/np.sqrt((A*A).sum(0)*(B*B).sum(0)); sil=xm>=0
        res[f'{a:g}-{b:g} Hz']=dict(misfit_all=ov.round(4).tolist(),misfit_vx_vy_vz=e.round(4).tolist(),scale=sc.round(4).tolist(),correlation=cor.round(4).tolist(),lag_ms_fd_later_positive=lag.round(3).tolist(),
            median_misfit_silt=float(np.median(ov[sil])) if sil.any() else None,median_misfit_rock=float(np.median(ov[~sil])) if (~sil).any() else None,rms_fd=rms(B).tolist())
    return res
def cmp(a):
    par=json.load(open(a.out+'/par.json')); T,eps=par['T'],par['eps']; assert len(par['force'])==1 and par['law']==a.law,(par,a.law)
    ids=np.arange(par['i0'],par['i1']+1); miss=[i for i in ids if not os.path.exists(f'{a.out}/{i:05d}.npy')]; assert not miss,f'{len(miss)} frequencies missing: repeat run'
    t,fd,rec,dt=loadfd(a.jobdir,a.dt,a.dt_out); assert t[-1]>T-1,f'FD run is only {t[-1]:.1f} s long, modal T {T}'
    d=np.abs(rec[:,None,0]-XR[None]); j=d.argmin(1); ok=(d[np.arange(len(rec)),j]<1e-2)&(np.abs(rec[:,1]-6000)<1e-2); assert ok.any(),f'no common receivers; first FD receivers {rec[:3].tolist()}'
    U=np.stack([np.load(f'{a.out}/{i:05d}.npy')[j[ok],:,0] for i in ids]); r=compare(U.astype(complex),ids,T,eps,a.fp,t,fd[:,ok],rec[ok,0],a.law)
    json.dump(dict(par=par,dt=dt,fp=a.fp,x=rec[ok,0].tolist(),bands=r),open(a.out+'/cmp.json','w')); print(f'{ok.sum()} receivers, dt {dt:g} s')
    for b,v in r.items():
        q=np.array(v['misfit_all']); s=np.median(np.array(v['scale']),0); l=np.median(np.array(v['lag_ms_fd_later_positive']),0); print(f"{b}: misfit median silt {v['median_misfit_silt']:.3f}, rock {v['median_misfit_rock']:.3f}, max {q.max():.3f}; scale vx vy vz {s.round(3)}; lag ms {l.round(2)}")
    print('limits: FD_Q_CB2 is fitted to 6-24 Hz, so the FD run itself is off below about 7 Hz; bottom CPML error about 1.8 % at 1000 m (desk 1 D6)')

def selftest():
    f,eps=5.,.05; L,R=sides(f,'Q20',eps,**ZG); bad=0
    def chk(nm,e,tol):
        nonlocal bad; bad+=not e<tol; print(f'{nm}: {e:.1e} (limit {tol:g})',flush=True)
    rel=lambda a,b: abs(a-b).max()/abs(b).max(); J=[0,1,2]
    for ky in (.004,.03,.12):
        for xa,xb in ((-100.,50.),(-100.,-30.),(20.,300.)):   # reciprocity G_ij(b<-a; ky) = G_ji(a<-b; -ky)
            g=point(L,R,ky,xa,[xb],J)[0]; h=point(L,R,ky,xb,[xa],J)[0].T*PAR[0,:,0]; chk(f'reciprocity ky {ky} {xa:g} <-> {xb:g}',rel(g,h),1e-6)
    H=(L,L); g=point(*H,.02,-100.,[-60.],J); h=point(*H,.02,40.,[80.],J); chk('same medium on both sides: no wall seen',rel(g,h),1e-6)
    x=XR; a=point(L,R,.03,-100.,x,[2]); b=np.concatenate([point(L,R,.03,-100.,x[i:i+30],[2]) for i in range(0,721,30)]); chk('fast phases against direct',rel(a,b),1e-10)
    T=20.; ids=np.arange(20,201); ep=np.log(100.)/T; om=2*np.pi*ids/T+1j*ep; U=np.zeros((len(ids),2,3),complex); d0=np.array([[3.,4.,5.],[6.,7.,8.]]); U[:]=np.exp(1j*om[:,None,None]*d0)/(-1j*om[:,None,None]); t=np.arange(2500)*.01
    fd=stf(t[None,None]-d0.T[...,None],5.); r=compare(U,ids,T,ep,5.,t,fd,np.array([-1.,1.]),''); chk('source, transforms and bands on delayed pulses',max(max(v['misfit_all']) for v in r.values()),5e-3)
    print('FAILED' if bad else 'OK'); sys.exit(bool(bad))
if __name__=='__main__':
    p=argparse.ArgumentParser(); s=p.add_subparsers(dest='mode',required=True); s.add_parser('selftest')
    q=s.add_parser('run'); q.add_argument('out'); q.add_argument('--law',default='Q20'); q.add_argument('--nproc',type=int,default=20); q.add_argument('--tmax',type=float,default=1200.); q.add_argument('--fmax',type=float,default=10.); q.add_argument('--T',type=float,default=60.); q.add_argument('--xs',type=float,default=-100.); q.add_argument('--force',default='z')
    q=s.add_parser('cmp'); q.add_argument('out'); q.add_argument('jobdir'); q.add_argument('--law',default='Q20'); q.add_argument('--dt',type=float); q.add_argument('--dt-out',type=float); q.add_argument('--fp',type=float,default=5.)
    a=p.parse_args(); {'selftest':lambda a: selftest(),'run':run,'cmp':cmp}[a.mode](a)
