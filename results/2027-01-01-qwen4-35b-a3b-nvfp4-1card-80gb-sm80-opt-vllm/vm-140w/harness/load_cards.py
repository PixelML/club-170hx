# Runs inside a server container: load_cards.py <seconds>. Answer checks, then 16-user load. Stops at 80 C core or 85 C memory.
import sys,json,os,time,urllib.request,base64,io,subprocess,threading,concurrent.futures as F
from PIL import Image,ImageDraw
S=int(sys.argv[1]);K=os.environ['VLLM_API_KEY'];stop=threading.Event();why=[];tel=[]
def ask(c,n=300):
    b={'model':'qwen4-35b-a3b','messages':[{'role':'user','content':c}],'max_tokens':n,'temperature':0,'chat_template_kwargs':{'enable_thinking':False}}
    r=urllib.request.Request('http://localhost:8000/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json','Authorization':'Bearer '+K})
    d=json.load(urllib.request.urlopen(r,timeout=90));return d['choices'][0]['message'].get('content'),d['usage']['completion_tokens']
def smi():
    o=subprocess.run(['nvidia-smi','--query-gpu=temperature.gpu,temperature.memory,power.draw,clocks.sm,memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10).stdout.strip().split('\n')[0]
    return [float(x) for x in o.split(',')]
def mon():
    while not stop.is_set():
        try: v=smi()
        except Exception as e: why.append('smi failed '+repr(e));stop.set();return
        tel.append(v)
        if v[0]>=80 or v[1]>=85: why.append(f'heat limit {v[0]}/{v[1]}');stop.set()
        stop.wait(2)
a=ask('What is 17*23? Then name the capital of Vietnam. One short line.')[0];print('TEXT','PASS' if '391' in a and 'Hanoi' in a else 'FAIL',a)
im=Image.new('RGB',(640,360),'white');g=ImageDraw.Draw(im);g.rectangle((40,120,200,280),fill='red');g.ellipse((400,120,560,280),fill='blue')
s=Image.new('RGB',(90,14),'white');ImageDraw.Draw(s).text((2,1),'SAMPLE 4827',fill='black');im.paste(s.resize((540,84)),(50,15));o=io.BytesIO();im.save(o,'PNG')
a=ask([{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(o.getvalue()).decode()}},{'type':'text','text':'Describe everything in this image, including any text.'}],200)[0]
print('IMAGE','PASS' if '4827' in a and 'red' in a.lower() and 'blue' in a.lower() else 'FAIL '+a)
q=' '.join(f'Item {i} has value {i*7%1000}.' for i in range(3000));print('LONG','PASS' if '415' in ask(q+' What is the value of item 2345? Number only.',20)[0] else 'FAIL')
code='Write a complete Python module with an LRU cache class, type hints, docstrings and unit tests. Variant %s.';story='Write a long story about a lighthouse keeper. Variant %s.'
threading.Thread(target=mon,daemon=True).start();t=time.time()
def w(i):
    n=k=0
    while time.time()-t<S and not stop.is_set():
        try: n+=ask((code if i%2 else story)%(i*1000+k+os.getpid()),400)[1];k+=1
        except Exception as e: why.append(repr(e));stop.set()
    return n
with F.ThreadPoolExecutor(16) as e: x=list(e.map(w,range(16)))
dt=time.time()-t;stop.set();m=[max(c) for c in zip(*tel)];h=tel[len(tel)//2:]
print(f'LOAD {dt:.0f}s {sum(x)/dt:.0f} tok/s | max core {m[0]:.0f} mem {m[1]:.0f} C, {m[2]:.0f} W, {m[4]:.0f} MiB | 2nd half avg core {sum(v[0] for v in h)/len(h):.0f} mem {sum(v[1] for v in h)/len(h):.0f} C, clock {sum(v[3] for v in h)/len(h):.0f} MHz | stopped: {why or "no"}')
print('CURVE core/mem every ~20s',[(int(v[0]),int(v[1])) for v in tel[::10]])
