# As run inside the server container. Only the word drawn in the test image changed for publication.
import json,os,time,urllib.request,base64,io,concurrent.futures as F
from PIL import Image,ImageDraw
K=os.environ['VLLM_API_KEY']
def ask(c,n=300,think=False):
    b={'model':'qwen4-35b-a3b','messages':[{'role':'user','content':c}],'max_tokens':n,'temperature':0,'chat_template_kwargs':{'enable_thinking':think}}
    r=urllib.request.Request('http://localhost:8000/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json','Authorization':'Bearer '+K})
    t=time.time();d=json.load(urllib.request.urlopen(r,timeout=90));dt=time.time()-t
    return d['choices'][0]['message'].get('content'),d['usage']['completion_tokens'],dt,d['usage']['prompt_tokens']
im=Image.new('RGB',(640,360),'white');g=ImageDraw.Draw(im);g.rectangle((40,120,200,280),fill='red');g.ellipse((400,120,560,280),fill='blue')
s=Image.new('RGB',(90,14),'white');ImageDraw.Draw(s).text((2,1),'SAMPLE 4827',fill='black');im.paste(s.resize((540,84)),(50,15))
o=io.BytesIO();im.save(o,'PNG')
U={'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(o.getvalue()).decode()}}
for q in ('What text is written in this image? Reply with the text only.','Describe everything in this image, including any text.'):
    print('IMAGE',ask([U,{'type':'text','text':q}])[0])
story='Write a long story about a lighthouse keeper. Variant %s.'
t=time.time()
def w(i):
    n=0;k=0
    while time.time()-t<62: n+=ask(story%(i*100+k+500),400)[1];k+=1
    return n
with F.ThreadPoolExecutor(16) as e: x=list(e.map(w,range(16)))
print('62 s load, 16 users, story tok/s',round(sum(x)/(time.time()-t)))
