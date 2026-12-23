# calibration traffic with images: image, some text, image ... one unique prompt per 5 images
import base64,json,sys,glob,random,urllib.request,uuid,time
url,corpus=sys.argv[1:3]; T=open(corpus,encoding="utf-8",errors="replace").read(); R=random.Random(5)
F=sorted(glob.glob("img/*.img")); R.shuffle(F); tok=n=0; t0=time.time()
def im(f):
    b=open(f,"rb").read(); m="image/png" if b[:4]==b"\x89PNG" else "image/webp" if b[8:12]==b"WEBP" else "image/jpeg"
    return {"type":"image_url","image_url":{"url":"data:%s;base64,%s"%(m,base64.b64encode(b).decode())}}
for i in range(0,len(F),5):
    c=[{"type":"text","text":uuid.uuid4().hex}]
    for f in F[i:i+5]:
        o=R.randrange(len(T)-9000); c+=[im(f),{"type":"text","text":R.choice(["Describe this image.","What does this show?","Notes on the image above:"])+"\n"+T[o:o+R.randrange(800,5000)]}]
    b={"model":"muse-glimmer-1.5-30b","messages":[{"role":"user","content":c}],"max_tokens":1}
    try: d=json.load(urllib.request.urlopen(urllib.request.Request(url+"/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=120)); tok+=d["usage"]["prompt_tokens"]; n+=1
    except Exception as e: print("fail",i,repr(e)[:120], getattr(e,"read",lambda:b"")()[:200])
print("prompts",n,"tokens",tok,"%.0f s"%(time.time()-t0))
