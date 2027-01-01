#!/usr/bin/env python3
"""`check`: bridge windows, kernel BAR1 and card size register must all say 128 GB, no overlap.
`set`: after the driver load, put the size register (0xbc0, lost in the driver's card reset) back to 128 GB, then check. Volatile."""
import json,os,struct,sys,time
S="/sys/bus/pci/devices/0000:";G=1<<30
T=json.load(open(os.environ.get("CMP_TOPOLOGY","topology.json")))
C={c:v["port"] for c,v in T["cards"].items()};UP=T["bridges"]
def rd(b,o,n,f):
    h=os.open(S+b+"/config",os.O_RDONLY);r=struct.unpack(f,os.pread(h,n,o))[0];os.close(h);return r
def res(b,i):
    s,e,_=open(S+b+"/resource").read().splitlines()[i].split();return int(s,16),int(e,16)
def win(b): # prefetchable window from the bridge registers
    l,h=rd(b,0x24,2,"<H"),rd(b,0x26,2,"<H");return (rd(b,0x28,4,"<I")<<32)|((l&0xfff0)<<16),(rd(b,0x2c,4,"<I")<<32)|((h&0xfff0)<<16)|0xfffff
def die(m): print("REBAR FAIL:",m);sys.exit(1)
def check():
    R=[]
    for c,p in C.items():
        s,e=res(c,1);s3,e3=res(c,3);sz=(rd(c,0xbc0,4,"<I")>>8)&0x3f;base=((rd(c,0x18,4,"<I")<<32)|rd(c,0x14,4,"<I"))&~0xf
        print(c,f"kernel {(e-s+1)//G} GB, card register {(1<<sz)//1024} GB, base {base:#x}, bridge {p} {win(p)[0]:#x}-{win(p)[1]:#x}")
        if e-s+1!=128*G: die(c+" kernel size")
        if sz!=17: die(c+" card size register")
        if base!=s or s%(128*G): die(c+" base differs or is not aligned")
        w=win(p)
        if not(w[0]<=min(s,s3) and max(e,e3)<=w[1]): die(c+" outside its bridge window")
        R+=[(s,e,c),(s3,e3,c)]
    for b,cs in UP.items():
        w=win(b)
        for s,e,c in R:
            if c in cs and not(w[0]<=s and e<=w[1]): die(f"{c} outside {b}")
    R.sort()
    for a,b in zip(R,R[1:]):
        if a[1]>=b[0]: die(f"overlap {a} {b}")
    for a,b in T["disjoint"]:
        x,y=sorted((win(a),win(b)))
        if x[1]>=y[0]: die(f"bridge windows overlap {a} {b}")
    print("REBAR CHECK PASS")
def setsize():
    for c in C:
        cur=rd(c,0xbc0,4,"<I");s,_=res(c,1)
        if (cur>>8)&0x3f==17: print(c,"already 128 GB");continue
        h=os.open(S+c+"/config",os.O_RDWR);cmd=rd(c,4,2,"<H");new=(cur&~0x3f00)|(17<<8)
        lo=rd(c,0x14,4,"<I")&0xf
        a=struct.pack("<H",cmd&~2);z=struct.pack("<H",cmd);n=struct.pack("<I",new);l=struct.pack("<I",(s&0xffffffff)|lo);u=struct.pack("<I",s>>32)
        t=time.perf_counter()
        os.pwrite(h,a,4);os.pwrite(h,n,0xbc0);os.pwrite(h,l,0x14);os.pwrite(h,u,0x18);os.pwrite(h,z,4)
        t=time.perf_counter()-t;os.close(h);print(c,f"{cur:#x} -> {rd(c,0xbc0,4,'<I'):#x}, decode off {t*1e6:.0f} us")
if __name__=="__main__":
    if sys.argv[1]=="set" and os.environ.get("CMP_DISKS_SAFE")!="1": die("set CMP_DISKS_SAFE=1 only when no writable file system is mounted")
    if sys.argv[1]=="set": setsize()
    check()
