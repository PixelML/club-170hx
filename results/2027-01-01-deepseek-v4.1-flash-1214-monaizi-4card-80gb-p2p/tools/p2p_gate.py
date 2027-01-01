#!/usr/bin/env python3
"""P2P gate: must pass before any model uses P2P. Needs only libcuda.
1. Fills host memory with a known pattern (canary).
2. On every card takes one buffer over almost all free memory.
3. For all ordered pairs copies a keyed 1 MiB pattern to offsets below and above 64 GiB, reads it back, compares all bytes.
4. Repeats with 64 MiB blocks. Checks the canary and the kernel log after every pair. Stops at the first fault."""
import ctypes as C,faulthandler,hashlib,sys
faulthandler.enable(all_threads=False)
from concurrent.futures import ThreadPoolExecutor
X=ThreadPoolExecutor(24);can=[]
_k=C.CDLL('libc.so.6')
GB=1<<30;MB=1<<20;CAN=int(sys.argv[1]) if len(sys.argv)>1 else 64
def pat(seed,n): return hashlib.shake_256(seed.encode()).digest(n)
def bad_log():
    # Read the kernel log in this process: a child process (fork) next to open CUDA contexts is not supported.
    n=_k.klogctl(10,None,0); q=C.create_string_buffer(n+1); m=_k.klogctl(3,q,n); d=q.raw[:max(0,m)].decode(errors="replace")
    if "Command line" not in d and "nvidia" not in d: print("P2P GATE FAIL: cannot read the kernel log"); sys.exit(1)
    return [l for l in d.splitlines() if any(k in l for k in ("Assertion failed","Xid","Oops","] BUG:","list_del corruption","CMP_P2P_GUARD","DMAR: [DMA","handling fault status")) or ("WARNING:" in l and "ignoring tunable" not in l)]
def changed(): return [i for i,x in enumerate(X.map(lambda b: libc.memcmp(b,ref,64*MB),can)) if x]
def stop(m):
    print("P2P GATE FAIL:",m,flush=True)
    if can: b=changed(); print("host canary after the fault:","CHANGED blocks "+str(b[:20]) if b else f"{CAN} GiB unchanged",flush=True)
    sys.exit(1)
if bad_log(): stop("log is not clean before the test: "+bad_log()[0])
cu=C.CDLL("libcuda.so.1")
def ck(r,w):
    if r: stop(f"{w}: CUDA error {r}")
SZ=C.c_size_t;P=C.c_ulonglong;V=C.c_void_p
for n,a in {"cuInit":[C.c_uint],"cuDeviceGet":[V,C.c_int],"cuCtxCreate_v2":[V,C.c_uint,C.c_int],"cuCtxSetCurrent":[V],"cuMemGetInfo_v2":[V,V],"cuMemAlloc_v2":[V,SZ],
 "cuCtxEnablePeerAccess":[V,C.c_uint],"cuMemcpyHtoD_v2":[P,V,SZ],"cuMemcpyDtoH_v2":[V,P,SZ],"cuMemcpyPeer":[P,V,P,V,SZ],"cuCtxSynchronize":[],"cuMemsetD8_v2":[P,C.c_ubyte,SZ]}.items(): getattr(cu,n).argtypes=a
ck(cu.cuInit(0),"init"); n=C.c_int(); cu.cuDeviceGetCount(C.byref(n))
if n.value!=4: stop(f"{n.value} cards, expected 4")
blk=pat("canary",64*MB);
libc=C.CDLL("libc.so.6"); libc.memcmp.argtypes=[V,V,SZ]; ref=C.create_string_buffer(blk,64*MB)
libc.mmap.restype=V; libc.mmap.argtypes=[V,SZ,C.c_int,C.c_int,C.c_int,C.c_long]; libc.memcpy.argtypes=[V,V,SZ]
_b=libc.mmap(None,CAN*GB,3,0x22,-1,0)
if _b in (None,C.c_void_p(-1).value): stop("no canary memory")
_c=[_b+i*64*MB for i in range(CAN*16)]; list(X.map(lambda p: libc.memcpy(p,ref,64*MB),_c)); can=_c
def canary():
    b=changed()
    if b: stop(f"HOST MEMORY CHANGED in canary blocks {b[:20]}")
ctx=[];buf=[];size=[]
for i in range(4):
    d=C.c_int();ck(cu.cuDeviceGet(C.byref(d),i),"dev");c=V();ck(cu.cuCtxCreate_v2(C.byref(c),0,d),"ctx");f=SZ();t=SZ();ck(cu.cuMemGetInfo_v2(C.byref(f),C.byref(t)),"info")
    s=(f.value-2*GB)//(2*MB)*(2*MB); p=P(); ck(cu.cuMemAlloc_v2(C.byref(p),s),f"alloc {s/GB:.1f} GiB on {i}")
    if s<74*GB: stop(f"card {i}: only {s/GB:.1f} GiB free")
    ctx.append(c);buf.append(p.value);size.append(s)
for i in range(4):
    cu.cuCtxSetCurrent(ctx[i])
    for j in range(4):
        if i!=j: ck(cu.cuCtxEnablePeerAccess(ctx[j],0),f"peer access {i}->{j}")
if bad_log(): stop("after peer setup: "+bad_log()[0])
canary(); print("peer setup clean",flush=True)
for n_ in (MB,64*MB):
    for i in range(4):
        for j in range(4):
            if i==j: continue
            for off in (0,32*GB,62*GB,66*GB,min(size)-n_):
                w=pat(f"{i}{j}{off}{n_}",n_); cu.cuCtxSetCurrent(ctx[j]); ck(cu.cuMemsetD8_v2(buf[j]+off,0xA5,n_),"set"); ck(cu.cuCtxSynchronize(),"sync")
                if off>=64*GB: ck(cu.cuMemsetD8_v2(buf[j]+off-64*GB,0x5A,n_),"set low"); ck(cu.cuCtxSynchronize(),"sync")
                cu.cuCtxSetCurrent(ctx[i]); ck(cu.cuMemcpyHtoD_v2(buf[i]+off,w,n_),"htod")
                ck(cu.cuMemcpyPeer(buf[j]+off,ctx[j],buf[i]+off,ctx[i],n_),"peer copy"); ck(cu.cuCtxSynchronize(),"sync")
                cu.cuCtxSetCurrent(ctx[j]); ck(cu.cuCtxSynchronize(),"sync"); o=C.create_string_buffer(n_); ck(cu.cuMemcpyDtoH_v2(o,buf[j]+off,n_),"dtoh")
                if off>=64*GB:
                    q=C.create_string_buffer(n_); ck(cu.cuMemcpyDtoH_v2(q,buf[j]+off-64*GB,n_),"dtoh low")
                    if q.raw!=b"\x5a"*n_: stop(f"{i}->{j} at {off/GB:.0f} GiB wrapped: memory 64 GiB lower changed")
                if o.raw!=w: stop(f"{i}->{j} at {off/GB:.0f} GiB, {n_//MB} MiB: "+("nothing arrived" if o.raw==b"\xa5"*n_ else "wrong bytes"))
            if bad_log(): stop(f"{i}->{j}: "+bad_log()[0])
            canary()
            print(f"{i}->{j} {n_//MB} MiB: 5 offsets correct, canary unchanged",flush=True)
    print(f"{n_//MB} MiB: 12 directions x 5 offsets correct, host canary {CAN} GiB unchanged",flush=True)
print("P2P GATE PASS")
