"""Generate offline badge PNGs (no external service needed)."""
from PIL import Image, ImageDraw, ImageFont
F='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
def badge(fn,label,value,color,h=22,fs=12,scale=3,lc='#555555'):
    f=ImageFont.truetype(F,fs*scale); H=h*scale; pad=9*scale
    tw=lambda t:int(f.getlength(t))
    lw,vw=tw(label)+2*pad,tw(value)+2*pad; W=lw+vw
    im=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(im)
    m=Image.new('L',(W,H),0); ImageDraw.Draw(m).rounded_rectangle((0,0,W-1,H-1),radius=4*scale,fill=255)
    base=Image.new('RGBA',(W,H),(0,0,0,0)); b=ImageDraw.Draw(base)
    b.rectangle((0,0,lw,H),fill=lc); b.rectangle((lw,0,W,H),fill=color)
    im.paste(base,(0,0),m); d=ImageDraw.Draw(im)
    d.text((pad,H/2),label,font=f,fill='white',anchor='lm'); d.text((lw+pad,H/2),value,font=f,fill='white',anchor='lm')
    im.save(fn)
big=[('paper','PAPER','PDF (v1 draft)','#b31b1b'),('notebook','NOTEBOOK','Kaggle pipeline v2','#0f8fb8'),('logs','LOGS','run outputs','#2f855a')]
for n,l,v,c in big: badge(f'badges/{n}.png',l,v,c,h=34,fs=14)
small=[('python','Python','3.x','#3776AB'),('tf','TensorFlow','2.19','#E8710A'),('xai','XAI','SHAP · LIME · Grad-CAM','#6b46c1'),('capsule','Fusion','Capsule network','#0f766e'),
 ('status','Status','research prototype','#c05621'),('clinical','Clinical use','NOT validated','#c53030'),('license','License','MIT','#c9a400')]
for n,l,v,c in small: badge(f'badges/{n}.png',l,v,c)
