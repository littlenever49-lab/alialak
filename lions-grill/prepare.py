"""Build the curved sleeve artwork, transparent food plates and end lockup."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageEnhance
import urllib.request

root = Path('assets')
root.mkdir(exist_ok=True)
out = Path('build')
out.mkdir(exist_ok=True)

def source(name, url):
    path = root / name
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    return path

def cutout(category, number, name):
    url = f'https://pngimg.com/uploads/{category}/{category}_PNG{number}.png'
    image = Image.open(source(name, url)).convert('RGBA')
    image.thumbnail((1450, 1450), Image.Resampling.LANCZOS)
    return image

fontpath = source('lobster.ttf','https://raw.githubusercontent.com/google/fonts/main/ofl/lobster/Lobster-Regular.ttf')
logo = Image.open(root/'logo.png').convert('RGBA')
for corner in [(0,0),(639,0),(0,639),(639,639)]:
    ImageDraw.floodfill(logo,corner,(0,0,0,0),thresh=245)
logo = logo.crop(logo.getbbox())
logo.save(out/'crest.png')

def centered(draw, xy, text, size, color):
    draw.text(xy,text,anchor='mm',fill=color,font=ImageFont.truetype(str(fontpath),size))

gold = '#ffcf73'
for index, color in enumerate(['#19151a','#9d1020','#452252','#155249','#a33b0e']):
    label = Image.new('RGB',(2048,1024),color)
    draw = ImageDraw.Draw(label)
    for offset in range(-1100,2100,52):
        draw.line((offset,1024,offset+800,0),fill=tuple(min(255,value+6) for value in bytes.fromhex(color[1:])),width=5)
    for height, thick in [(1,15),(29,3),(47,2),(957,3),(974,6),(1001,20)]:
        draw.rectangle((0,height,2048,height+thick),fill=gold)
    for position in (514,1534):
        for height in range(100,950,75):
            draw.polygon([(position,height-14),(position+9,height),(position,height+14),(position-9,height)],fill=gold)
    seal=logo.resize((735,648),Image.Resampling.LANCZOS)
    label.paste(seal,(657,97),seal)
    centered(draw,(1024,824),'Шаурма',132,'#ffdf97')
    draw.line((917,912,1131,912),fill=gold,width=3)
    label.save(out/f'wrap{index}.png')

for index,(number,angle,ratio) in enumerate([(2,138,.726),(35,-28,.76),(27,-123,.59),(37,-105,.662),(44,111,.62)]):
    food=cutout('shawarma',number,f'food{number}.png').rotate(angle,Image.Resampling.BICUBIC,expand=True)
    bounds=food.getchannel('A').point(lambda alpha: 255 if alpha>115 else 0).getbbox()
    food=food.crop(bounds)
    food=food.crop((0,0,food.width,int(food.height*ratio)))
    food=ImageEnhance.Color(food).enhance(1.13)
    food=ImageEnhance.Contrast(food).enhance(1.06)
    food.save(out/f'top{index}.png')

for index,(category,number,key) in enumerate([('basil',117950,4),('basil',23,13),('chili_pepper',42,18),('tomato',117876,65),('tomato',117863,78)]):
    image=cutout(category,number,f'veg{key}.png')
    image=image.crop(image.getbbox())
    image.thumbnail((720,720))
    image.save(out/f'veg{index}.png')

title=Image.new('RGBA',(1100,510))
draw=ImageDraw.Draw(title)
centered(draw,(550,119),'Все твои',174,'#ffedc2')
centered(draw,(550,306),'вкусы',240,'#ffedc2')
draw.arc((200,213,900,471),17,154,fill=gold,width=12)
title.save(out/'title.png')
