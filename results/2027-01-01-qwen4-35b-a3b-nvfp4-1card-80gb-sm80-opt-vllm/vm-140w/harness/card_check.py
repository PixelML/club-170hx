# Runs in docker.io/pytorch/pytorch@sha256:bfbb4a2b4fdba0fefdb428ea737e626d61bb3daf74a16e1ff935bdb03aa7c3f0
import torch,time
d='cuda'; print(torch.__version__,torch.cuda.get_device_name(0),torch.cuda.get_device_capability(0),'SMs',torch.cuda.get_device_properties(0).multi_processor_count)
h=torch.empty(1<<30,dtype=torch.uint8).pin_memory(); g=h.to(d)
for n,f in(('h2d',lambda:g.copy_(h)),('d2h',lambda:h.copy_(g))):
    torch.cuda.synchronize(); t=time.time(); [f() for _ in range(3)]; torch.cuda.synchronize(); print(n,round(3*1.0737/(time.time()-t),2),'GB/s')
a=torch.randn(8192,8192,device=d,dtype=torch.float16); b=a@a; torch.cuda.synchronize(); t=time.time()
for _ in range(20): b=a@a
torch.cuda.synchronize(); print('fp16 matmul',round(20*2*8192**3/(time.time()-t)/1e12,1),'TFLOPS')
r=a@a; print('repeatable',bool(torch.equal(torch.nan_to_num(r),torch.nan_to_num(b))))
del a,b,r,g; torch.cuda.empty_cache(); n=(256<<20)//8; base=torch.arange(n,device=d); cs=[]
while True:
    try: cs.append(torch.empty(n,dtype=torch.int64,device=d))
    except torch.OutOfMemoryError: break
bad=0
for s in (0x1234567,0x7edcba9876543):
    for i,c in enumerate(cs): torch.add(base,i*n+s,out=c)
    for i,c in enumerate(cs):
        for j in range(0,n,n//8): bad+=int((c[j:j+n//8]!=base[j:j+n//8]+(i*n+s)).sum())
print('memory',len(cs)/4,'GiB, 2 rounds, bad words',bad)
