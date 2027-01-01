# Streams chat completions at several concurrencies. Output tokens come from the server's usage field.
import json,sys,time,threading,urllib.request
U="http://127.0.0.1:8100/v1/chat/completions"; N=int(sys.argv[2]) if len(sys.argv)>2 else 768
P=["Write a Python LRU cache class with tests.","Explain how TCP congestion control works, in detail.","Write a JSON list of 40 fictional products with name, price and description.","Write a long story about a lighthouse keeper.","Count from 1 to 400, one number per line, digits only."]
def one(i,out):
    b=json.dumps({"model":"DeepSeek-V4.1-Flash-1214-170HX","messages":[{"role":"user","content":f"[{i}] "+(P[int(sys.argv[3])] if len(sys.argv)>3 else P[i%4])}],"max_tokens":N,"temperature":0,"reasoning_effort":"off","stream":True,"stream_options":{"include_usage":True}}).encode()
    t=time.time(); f=None; u=0
    try:
        with urllib.request.urlopen(urllib.request.Request(U,b,{"Content-Type":"application/json"}),timeout=300) as r:
            for l in r:
                if not l.startswith(b"data: {"): continue
                d=json.loads(l[6:])
                if d.get("choices") and f is None: f=time.time()
                if d.get("usage"): u=d["usage"]["completion_tokens"]
        out.append((t,f,time.time(),u))
    except Exception as e: out.append((t,None,time.time(),0)); print("ERR",e)
for c in map(int,sys.argv[1].split(",")):
    for k in ([0,1,2,3] if c==1 else [0]):
        o=[]; T=[threading.Thread(target=one,args=(i+k,o)) for i in range(c)]
        s=time.time(); [x.start() for x in T]; [x.join() for x in T]; e=time.time()
        tok=sum(x[3] for x in o); ok=[x for x in o if x[1] and x[3]>1]
        dec=sum((x[3]-1)/(x[2]-x[1]) for x in ok)/len(ok) if ok else 0
        print(json.dumps({"c":c,"prompt":sys.argv[3] if len(sys.argv)>3 else (k if c==1 else "mix"),"ok":len(ok),"tokens":tok,"wall_s":round(e-s,2),"total_tok_s":round(tok/(e-s),1),"decode_tok_s_per_user":round(dec,1),"ttft_s":round(sum(x[1]-x[0] for x in ok)/len(ok),3) if ok else None}),flush=True)
