import csv, json, zipfile, itertools
from pathlib import Path
from PIL import Image, ImageDraw
out=Path(__file__).resolve().parent
with zipfile.ZipFile(out/'ring_threefold_gpu_20261207_handoff.zip') as z:
    name=next(n for n in z.namelist() if n.endswith('fold1_timing/B1/predictions.json'))
    pred={r['path']:r for r in json.loads(z.read(name))}
with (out/'matched_per_image.csv').open(encoding='utf-8-sig') as f:
    rows=[r for r in csv.DictReader(f) if r['fold']=='1' and r['split']=='held' and r['orig_matched']=='1' and r['low_matched']=='0']
sheet=Image.new('RGB',(800,((len(rows)+3)//4)*230),'white')
draw=ImageDraw.Draw(sheet)
boxes=[]
for i,r in enumerate(rows):
    p=r['path']; box=pred[p]['crop_window']
    with Image.open(out.parent/'data'/p) as src:
        im=src.convert('RGB')
    crop=im.crop(tuple(box)).resize((74,74))
    w,h=im.size
    thumb=im.resize((190,155))
    scaled=[v*(190/w if j%2==0 else 155/h) for j,v in enumerate(box)]
    ImageDraw.Draw(thumb).rectangle(scaled,outline='red',width=2)
    x,y=i%4*200,i//4*230
    sheet.paste(thumb,(x,y));sheet.paste(crop,(x,y+156))
    draw.text((x+78,y+160),r['object'],fill='black');draw.text((x+78,y+181),p.split('_I')[-1],fill='black')
    if r['object']=='048':
        boxes.append(box)
        print(p,im.size,box)
sheet.save(out/'fold1_cases.png')
def overlap(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)
print('ious', [round(overlap(a,b),3) for a,b in itertools.combinations(boxes,2)])
