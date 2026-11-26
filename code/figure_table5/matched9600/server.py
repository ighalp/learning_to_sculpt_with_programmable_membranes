#!/usr/bin/env python3
"""Local browser UI and C++ engine launcher. Python standard library only."""
import ctypes as C, copy, hashlib, json, os, platform, secrets, subprocess, sys, threading, time, webbrowser
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
ROOT=Path(__file__).resolve().parent
KEYS=['area','tension','gas','exterior','bulk','mobility','gasGamma','dt','temperature','kappa','epsilon','meshTangentialDrag','meshFlipRate']
def build():
    lib=ROOT/('libfbp.dylib' if sys.platform=='darwin' else 'libfbp.so')
    if not lib.exists() or lib.stat().st_mtime<max((ROOT/name).stat().st_mtime for name in ('engine.cpp', 'graph.inc', 'memory.inc')):
        cmd=[os.environ.get('CXX','c++'),'-O3','-pthread','-std=c++17','-fPIC','-dynamiclib' if sys.platform=='darwin' else '-shared',str(ROOT/'engine.cpp'),'-o',str(lib)+'.'+str(os.getpid())+'.tmp']
        try:
            subprocess.run(cmd,check=True)
            os.replace(cmd[-1],lib)
        except (OSError,subprocess.CalledProcessError):
            raise SystemExit('A C++17 compiler is required. On macOS run: xcode-select --install, then rerun python3 server.py')
    return lib
class Engine:
    def __init__(self):
        self.lib=C.CDLL(str(build()));self.source_hash=hashlib.sha256((ROOT/'engine.cpp').read_bytes()).hexdigest();D=C.POINTER(C.c_double);I=C.POINTER(C.c_int)
        self.lib.fbp_init.argtypes=[C.c_int]*4+[D,I,D,D,D,D,C.c_uint]
        self.lib.fbp_step.argtypes=[C.c_int];self.lib.fbp_output.argtypes=[D,D,I,D,D,D,D,D]
        self.lib.fbp_surface_options.argtypes=[C.c_int,C.c_double]
        self.lib.fbp_surface_steps.restype=C.c_double
        self.lib.fbp_bending_mode.argtypes=[C.c_int]
        self.lib.fbp_checkpoint.restype=C.c_char_p
        self.lib.fbp_restore.argtypes=[C.c_char_p]
        self.lib.fbp_error.restype=C.c_char_p
        self.lib.fbp_configure.argtypes=[C.c_double,C.c_double,C.c_int,C.c_int,C.c_int]
        self.lib.fbp_physical.argtypes=[D];self.lib.fbp_diagnostics.argtypes=[D]
        self.lib.fbp_mesh_status.restype=C.c_char_p
        self.lib.fbp_mesh_options.argtypes=[C.c_int]+[C.c_double]*5
        self.lib.fbp_mesh_diagnostics.argtypes=[D]
        self.lib.fbp_tether.argtypes=[C.c_double]*4
        self.lib.fbp_flip_options.argtypes=[C.c_double,C.c_ulonglong]
        self.lib.fbp_flip_stats.argtypes=[D];self.lib.fbp_flip_error.restype=C.c_char_p
        self.mesh_diag=(C.c_double*10)()
        self.ready=False
    def check(self,r):
        if r: raise ValueError(self.lib.fbp_error().decode())
    def initialize(self,data):
        self.config=copy.deepcopy(data)
        p=data['params'];m=p['membrane'];options=data.get('scenarioSettings',{});X=data['vertices'];R=data['reference'];F=data['faces'];u=data['positions'];W=data['phi'];self.nv=len(X);self.nf=len(F);self.n=len(u)
        if not(4<=self.nv<=10242 and 1<=self.n<=2000 and len(R)==self.nv and len(W)==self.n and all(len(row)==self.n for row in W)):raise ValueError('Invalid array sizes')
        for arr,count in [(X,self.nv),(R,self.nv),(F,self.nf),(u,self.n)]:
            if len(arr)!=count or any(len(row)!=3 for row in arr):raise ValueError('Expected triples')
        flat=lambda a:[v for row in a for v in row]
        ds=lambda a:(C.c_double*len(a))(*a)
        par=[p['temperature'] if k=='temperature' else m[k] for k in KEYS]
        self.check(self.lib.fbp_init(self.nv,self.nf,self.n,int(m['meshPortals']),ds(flat(R)),(C.c_int*(3*self.nf))(*flat(F)),ds(flat(X)),ds(flat(u)),ds(flat(W)),ds(par),int(m['seed'])&0xffffffff))
        self.check(self.lib.fbp_bending_mode(int(options.get('bending_discretization',m.get('bendingDiscretization','steiner'))=='steiner')))
        self.check(self.lib.fbp_configure(float(options.get('absolute_tolerance',.002)),float(options.get('relative_tolerance',.02)),int(options.get('max_subdivisions',14)),int(options.get('surface','membrane')=='rigid-sphere'),int(options.get('adaptive',0))))
        self.check(self.lib.fbp_mesh_options(int(options.get('remesh_interval',m.get('remeshInterval',10))),float(options.get('remesh_relaxation',m.get('remeshRelaxation',.2))),float(options.get('remesh_max_shift',.03)),float(options.get('remesh_mapping_tolerance',m.get('remeshMappingTolerance',.005))),float(options.get('remesh_area_tolerance',.001)),float(options.get('remesh_energy_tolerance',.002))))
        self.check(self.lib.fbp_surface_options(int(options.get('surface_substeps',m.get('surfaceSubsteps',0))),float(options.get('surface_cfl',m.get('surfaceCFL',.2)))))
        if data.get('nativeCheckpoint'):
            if data.get('engineSHA256')!=self.source_hash:raise ValueError('Checkpoint was produced by a different engine source; use the matching source to resume exactly')
            self.check(self.lib.fbp_restore(data['nativeCheckpoint'].encode()))
        self.physical_array=(C.c_double*(3*self.n))();self.diagnostics_array=(C.c_double*4)()
        self.record=max(1,int(p.get('recordInterval',20)));self.ready=True
        self.arrays=[(C.c_double*(3*self.nv))(),(C.c_double*(3*self.n))(),(C.c_int*(3*self.nf))(),(C.c_double*(3*self.n))(),(C.c_double*(3*self.nv))(),(C.c_double*(3*self.n))(),(C.c_double*self.n)(),(C.c_double*15)()]
        return self.output()
    def set_gompper_kroll(self,flip_rate,flip_seed=1,ratio=1.67,stiffness=1000.,lmin=None,lmax=None):
        """Gompper-Kroll dynamic triangulation: tether-and-bead walls plus Metropolis bond flips.

        Bonds are kept in [lmin, lmax] with lmax/lmin = ratio (< sqrt(3) for self-avoidance), centred
        geometrically on the current mean edge length; non-bonded vertices keep distance >= lmin.
        flip_rate counts proposals per edge per unit time. Numerical redistribution is switched off.
        """
        import math
        out=self.output();X=out['vertices'];F=out['faces']
        edges={tuple(sorted((f[i],f[(i+1)%3]))) for f in F for i in range(3)}
        mean=sum(math.dist(X[a],X[b]) for a,b in edges)/len(edges)
        if lmin is None or lmax is None:lmin=mean/math.sqrt(ratio);lmax=mean*math.sqrt(ratio)
        self.check(self.lib.fbp_mesh_options(0,.2,.03,.005,.001,.002))
        self.check(self.lib.fbp_tether(lmin,lmax,float(stiffness),lmin))
        self.check(self.lib.fbp_flip_options(float(flip_rate),int(flip_seed)))
        return dict(lmin=lmin,lmax=lmax,mean_edge=mean,stiffness=stiffness,flip_rate=flip_rate,flip_seed=flip_seed)
    def flip_stats(self):
        a=(C.c_double*6)();self.check(self.lib.fbp_flip_stats(a))
        return dict(proposed=int(a[0]),passed_surface_stage=int(a[1]),accepted=int(a[2]),invalid=int(a[3]),errors=int(a[4]),tether_energy=a[5],last_error=self.lib.fbp_flip_error().decode())
    def output(self):
        self.check(self.lib.fbp_output(*self.arrays));X,u,F,gu,gx,vel,per,stats=self.arrays
        triples=lambda a:[list(a[i:i+3]) for i in range(0,len(a),3)]
        self.check(self.lib.fbp_physical(self.physical_array));self.check(self.lib.fbp_diagnostics(self.diagnostics_array))
        self.check(self.lib.fbp_mesh_diagnostics(self.mesh_diag))
        return dict(surfaceSubsteps=self.lib.fbp_surface_steps(),meshStatus=self.lib.fbp_mesh_status().decode(),remeshing=list(self.mesh_diag),physical=triples(self.physical_array),integration=list(self.diagnostics_array),vertices=triples(X),positions=triples(u),faces=triples(F),gradU=triples(gu),gradX=triples(gx),velocities=triples(vel),per=list(per),stats=list(stats))
    def checkpoint(self):
        out=self.output();config=copy.deepcopy(self.config);config.update(vertices=out['vertices'],positions=out['positions'],faces=out['faces'],nativeCheckpoint=self.lib.fbp_checkpoint().decode(),engineSHA256=self.source_hash)
        return config
    def advance(self,count):
        if not self.ready:raise ValueError('Initialize first')
        records=[];start=time.perf_counter();count=max(1,min(100,int(count)));done=0
        for _ in range(count):
            self.check(self.lib.fbp_step(1));done+=1;out=self.output()
            if int(out['stats'][1])%self.record==0:records.append(out)
            if time.perf_counter()-start>=.06:break
        return dict(state=out,records=records,count=done,wallSeconds=time.perf_counter()-start)
def main():
    engine=Engine();lock=threading.Lock();token=secrets.token_urlsafe(32)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def send(self,data,status=200,kind='application/json'):
            self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(data)
        def do_GET(self):
            if self.headers.get('Host') not in (f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'):
                self.send(b'Invalid host',403,'text/plain');return
            if self.path not in ('/','/index.html'):self.send(b'Not found',404,'text/plain');return
            self.send((ROOT/'index.html').read_text().replace('__NATIVE_TOKEN__',token).encode(),kind='text/html; charset=utf-8')
        def do_POST(self):
            if self.headers.get('X-FBP-Token')!=token:self.send(b'{"error":"Unauthorized"}',403);return
            try:
                size=int(self.headers.get('Content-Length','0'))
                if size<1 or size>100000000:raise ValueError('Invalid request size')
                data=json.loads(self.rfile.read(size))
                with lock:
                    if self.path=='/api/init':out=engine.initialize(data)
                    elif self.path=='/api/step':out=engine.advance(data.get('count',1))
                    else:raise ValueError('Unknown endpoint')
                self.send(json.dumps(out,allow_nan=False).encode())
            except Exception as e:self.send(json.dumps({'error':str(e)}).encode(),400)
    http=ThreadingHTTPServer(('127.0.0.1',0),Handler);url=f'http://127.0.0.1:{http.server_port}/'
    print('FBP native C++ simulator:',url,flush=True);print('Leave this terminal open. Ctrl+C stops the server. Use one browser tab per server.',flush=True)
    if '--no-browser' not in sys.argv:webbrowser.open(url)
    try:http.serve_forever()
    except KeyboardInterrupt:pass
    finally:http.server_close()
if __name__=='__main__':main()
