# Correctness and prefill. Prints facts only.
import json,time,urllib.request,random,sys
U="http://127.0.0.1:8100/v1/chat/completions"
def q(m,n=200,to=280):
    b=json.dumps({"model":"DeepSeek-V4.1-Flash-1214-170HX","messages":[{"role":"user","content":m}],"max_tokens":n,"temperature":0,"reasoning_effort":"off","stream":True,"stream_options":{"include_usage":True}}).encode()
    t=time.time();f=None;s="";u={}
    for l in urllib.request.urlopen(urllib.request.Request(U,b,{"Content-Type":"application/json"}),timeout=to):
        if l.startswith(b"data: {"):
            d=json.loads(l[6:]); c=(d.get("choices") or [{}])[0].get("delta",{}).get("content")
            if c: f=f or time.time(); s+=c
            u=d.get("usage") or u
    return s,(f or time.time())-t,u
if sys.argv[1]=="smoke":
    for p,a in [("Compute 27*43+19. Reply with the number only.","1180"),("The capital of France is? One word.","Paris"),("Reply with the word BANANA reversed, letters only.","ANANAB"),("What is 17*23? Number only.","391"),("Which planet is the largest in the Solar System? One word.","Jupiter")]:
        s,t,u=q(p,60); print("OK " if a.lower() in s.lower() else "BAD",repr(s[:80]),round(t,2))
else:
    r=random.Random(7); W=[l for l in "river stone cloud paper engine garden window silver market yellow planet copper bridge winter signal forest".split()]
    for k in map(int,sys.argv[2].split(",")):
        code=str(r.randint(100000,999999)); ws=[r.choice(W)+str(r.randint(0,99)) for _ in range(int(k*1000/2.4))]; ws.insert(len(ws)//2,f". The secret code is {code}. ")
        s,t,u=q(f"[{code[::-1]}] "+" ".join(ws)+"\nWhat is the secret code? Number only.",30); n=u.get("prompt_tokens",0)
        print(json.dumps({"prefill_tokens":n,"cached":(u.get("prompt_tokens_details") or {}).get("cached_tokens"),"ttft_s":round(t,2),"tok_s":round(n/t),"needle":code in s}),flush=True)
