# As run inside the server container. Only the word drawn in the test image changed for publication.
import json,os,time,urllib.request,base64,io,concurrent.futures as F
from PIL import Image,ImageDraw
K=os.environ['VLLM_API_KEY']
def ask(c,n=300,think=False):
    b={'model':'qwen4-35b-a3b','messages':[{'role':'user','content':c}],'max_tokens':n,'temperature':0,'chat_template_kwargs':{'enable_thinking':think}}
    r=urllib.request.Request('http://localhost:8000/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json','Authorization':'Bearer '+K})
    t=time.time();d=json.load(urllib.request.urlopen(r,timeout=90));dt=time.time()-t
    return d['choices'][0]['message'].get('content'),d['usage']['completion_tokens'],dt,d['usage']['prompt_tokens']
print('TEXT',ask('What is 17*23? Then name the capital of Vietnam. One short line.'))
im=Image.new('RGB',(640,360),'white');g=ImageDraw.Draw(im);g.rectangle((40,120,200,280),fill='red');g.ellipse((400,120,560,280),fill='blue')
s=Image.new('RGB',(90,14),'white');ImageDraw.Draw(s).text((2,1),'SAMPLE 4827',fill='black');im.paste(s.resize((540,84)),(50,15))
o=io.BytesIO();im.save(o,'PNG')
print('IMAGE',ask([{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(o.getvalue()).decode()}},{'type':'text','text':'Read the text. Then name each shape, its colour and its side (left/right). One line.'}]))
code='Write a complete Python module with an LRU cache class, type hints, docstrings and unit tests. Variant %s.'
story='Write a long story about a lighthouse keeper. Variant %s.'
for n,p in(('code',code),('story',story)):
    ask(p%'w',200);x=[ask(p%i,600) for i in range(2)];print(n,'1 user tok/s',[round(a[1]/a[2]) for a in x])
with F.ThreadPoolExecutor(16) as e:
    t=time.time();x=list(e.map(lambda i:ask((code if i%2 else story)%(i+10),500),range(16)));print('16 users mixed total tok/s',round(sum(a[1] for a in x)/(time.time()-t)),'replies',len(x))
q=' '.join(f'Item {i} has value {i*7%1000}.' for i in range(3000))
a=ask(q+' What is the value of item 2345? Number only.',20);print('LONG expect',2345*7%1000,'got',a[0],'prompt',a[3],'s',round(a[2],1))
