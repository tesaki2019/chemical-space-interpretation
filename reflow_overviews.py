"""Add vertical spacing to existing 350-dpi overview TIFFs without refitting."""
from pathlib import Path
import argparse
import csv
import math
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager

DPI = 350
BASE = Path(__file__).resolve().parent

def reflow(path, output, counts):
    n = int(counts['n_analyzed'])
    groups = int(counts['n_clusters'])
    unassigned = int(counts['n_unassigned'])
    unembedded = int(counts['n_unembedded'])
    nrows = max(1, math.ceil(groups / 2))
    with Image.open(path) as source:
        w, h = source.size
        if tuple(source.info.get('dpi', ())) != (350., 350.) or w != 4900:
            raise ValueError(f'Unexpected image format: {path}')
        old_height = (7.15 + 1.65*nrows)*DPI
        if abs(h - (old_height + DPI)) <= 1:
            return False
        if abs(h - old_height) > 1:
            raise ValueError(f'Unexpected overview layout: {path}')
        im = source.convert('RGB')
    # The original A count annotation and C heading touch. Redraw only
    # those text lines from the saved counts; retain every data/structure pixel.
    xsplit = 1660
    ytext = 1425
    ychart = 1600
    ybottom = 2360
    gap = 175
    out = Image.new('RGB', (w, h+2*gap), 'white')
    out.paste(im.crop((0, 0, w, ybottom)), (0, 0))
    draw = ImageDraw.Draw(out)
    draw.rectangle((0,ytext,xsplit-1,ybottom-1), fill='white')
    out.paste(im.crop((0,ychart,xsplit,ybottom)), (0,ychart+gap))
    out.paste(im.crop((0,ybottom,w,h)), (0,ybottom+2*gap))
    font = ImageFont.truetype(font_manager.findfont('DejaVu Sans'), round(7.7*DPI/72))
    bold = ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans', weight='bold')), round(10*DPI/72))
    line1 = f'{n:,} parents | {groups} groups' + (f' (largest 8 labeled)' if groups > 8 else '')
    line2 = f'Unassigned {unassigned:,} ({unassigned/n:.1%}); unembedded {unembedded:,}' if n else f'Unassigned {unassigned:,}; unembedded {unembedded:,}'
    draw.text((228, 1440), line1, font=font, fill='#17212b', anchor='lt')
    draw.text((228, 1485), line2, font=font, fill='#17212b', anchor='lt')
    draw.text((157, 1519+gap), 'C  Classification fidelity', font=bold, fill='#17212b', anchor='lt')
    temp = output.with_name(output.stem+'.tmp.tiff')
    out.save(temp, dpi=(DPI,DPI), compression='tiff_lzw')
    temp.replace(output)
    return True

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=BASE/'results')
    args = parser.parse_args()
    paths = sorted(args.results.glob('*/overview.tiff'))
    if not paths:
        raise SystemExit('No overview TIFFs found.')
    for path in paths:
        with (path.parent/'metrics.csv').open(newline='') as f:
            counts = next(csv.DictReader(f))
        status = reflow(path, path, counts)
        print(f'{path.parent.name}: '+('updated' if status else 'already updated'))

if __name__ == '__main__':
    main()
