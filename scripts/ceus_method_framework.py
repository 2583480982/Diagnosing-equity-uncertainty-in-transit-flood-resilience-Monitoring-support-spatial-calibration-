"""Illustrated, editable draft of the CEUS methodological framework."""
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'manuscript' / 'Fig'
DATA = ROOT / 'data' / 'stage6'
BLUE = '#316C8E'
ORANGE = '#D58B41'
GRAY = '#7D8B88'
INK = '#222E38'
EDGE = '#CBD5DA'
PALE_BLUE = '#EDF4F7'
PALE_ORANGE = '#FBF2E7'
PAPER = '#F7F9FA'


def text(ax, x, y, value, size=7.7, color=INK, bold=False, ha='center', va='center'):
    ax.text(x, y, value, fontsize=size, color=color, fontweight='bold' if bold else 'normal',
            ha=ha, va=va, linespacing=1.12)


def line(ax, a, b, color=EDGE, lw=.75, ls='-', z=3):
    ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls,
            solid_capstyle='round', zorder=z)


def arrow(ax, a, b, color=GRAY, lw=.85, size=8):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=size,
                                 shrinkA=0, shrinkB=0, color=color, lw=lw, zorder=5))


def box(ax, x, y, w, h, face='white', edge=EDGE, lw=.65, radius=1.7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={radius}',
                               facecolor=face, edgecolor=edge, linewidth=lw, zorder=1))


def house(ax, x, y, size=3.5, color=BLUE, face='white'):
    ax.add_patch(Rectangle((x-size*.4,y),size*.8,size*.60,facecolor=face,edgecolor=color,lw=.75,zorder=5))
    ax.add_patch(Polygon([(x-size*.52,y+size*.60),(x,y+size),(x+size*.52,y+size*.60)],
                         closed=True,facecolor=color,edgecolor=color,lw=.65,zorder=6))
    ax.add_patch(Rectangle((x-size*.09,y),size*.18,size*.3,facecolor=color,lw=0,zorder=6))


def train(ax, x, y):
    box(ax,x,y,8.6,10,PALE_BLUE,BLUE,.85,1.5)
    for dx in (1.1,4.8):
        ax.add_patch(Rectangle((x+dx,y+5),2.7,3.1,facecolor=BLUE,edgecolor='none',zorder=4))
    for dx in (2,6.6):
        ax.add_patch(Circle((x+dx,y+2.2),.55,facecolor=ORANGE,edgecolor='none',zorder=5))
    line(ax,(x+1,y-.9),(x+3,y+.8),BLUE,.8)
    line(ax,(x+7.6,y-.9),(x+5.6,y+.8),BLUE,.8)
    line(ax,(x+1.4,y+3.8),(x+7.2,y+3.8),BLUE,.65)


def sensor(ax, x, y):
    line(ax,(x+3,y+1.5),(x+3,y+9.4),BLUE,1)
    box(ax,x+1.5,y+7.4,4.4,3.1,PALE_BLUE,BLUE,.8,.6)
    line(ax,(x+5.8,y+7.4),(x+5.8,y+3.6),ORANGE,.85,':')
    for dy in (0,1.1):
        xx=np.linspace(x-.1,x+8.2,70)
        ax.plot(xx,y+dy+.22*np.sin((xx-x)*np.pi/1.65),color=BLUE,lw=.85,zorder=5)
    for dx,dy in [(8,8.8),(10,10.6),(10,7.2)]:
        line(ax,(x+dx,y+dy),(x+dx-.65,y+dy-1.35),BLUE,1)


def clipboard(ax, x, y, s=1):
    box(ax,x,y,5.3*s,7.5*s,'white',GRAY,.7,.6)
    box(ax,x+1.4*s,y+6.5*s,2.5*s,1.8*s,PALE_BLUE,BLUE,.65,.35)
    for i in range(3):
        line(ax,(x+.85*s,y+(2+i*1.4)*s),(x+4.35*s,y+(2+i*1.4)*s),GRAY,.65)


def calendar(ax, x, y, color=BLUE, highlight=False, scale=1):
    box(ax,x,y,8.5*scale,7.2*scale,'white',color,.75,.6)
    ax.add_patch(Rectangle((x,y+5.2*scale),8.5*scale,2*scale,facecolor=color,edgecolor='none',zorder=3))
    for r in range(2):
        for c in range(3):
            chosen=highlight and (r,c)==(1,2)
            ax.add_patch(Rectangle((x+(1.1+c*2.15)*scale,y+(.9+r*2.1)*scale),1.3*scale,1.3*scale,
                                   facecolor=ORANGE if chosen else EDGE,edgecolor='none',zorder=4))


def station(ax, x, y, r=1.15, color=BLUE):
    ax.add_patch(Circle((x,y),r,facecolor='white',edgecolor=color,lw=1.05,zorder=7))
    ax.add_patch(Circle((x,y),r*.43,facecolor=color,edgecolor='none',zorder=8))


def row_label(ax, letter, label, top):
    text(ax,2.2,top,f'({letter})',10.4,bold=True,ha='left')
    text(ax,2.2,top-5.4,label,8.4,bold=True,ha='left')


def core_gap(ax,x,y):
    # Miniature model output uses the frozen SD focus-day components as a visual example.
    value=pd.read_csv(DATA/'city_focus_gap_decomposition.csv').query(
        'event_id == "2023-09-29_ophelia" and group == "senior_disability"').iloc[0]
    base=y+15.2
    line(ax,(x+5,base),(x+19,base),GRAY,.7)
    scale=0.77
    lower=base
    for field,color in [('within_pp',BLUE),('composition_pp',ORANGE),('fare_support_pp',GRAY)]:
        height=abs(value[field])*scale
        ax.add_patch(Rectangle((x+9,lower-height),6,height,facecolor=color,edgecolor='none',zorder=3))
        lower-=height
    ax.add_patch(Rectangle((x+9,base),6,value.zero_baseline_entries_pp*scale,
                           facecolor='#B39A97',edgecolor='none',zorder=3))
    ax.scatter(x+12,base+value.gap_pp*scale,s=22,marker='D',c=INK,zorder=6)
    for k,(name,color) in enumerate([('Within',BLUE),('Composition',ORANGE),('Support / zero',GRAY)]):
        yy=y+14.8-k*4.1
        ax.add_patch(Rectangle((x+22,yy-.9),2.5,1.8,facecolor=color,edgecolor='none',zorder=3))
        text(ax,x+26,yy,name,7.25,ha='left')


def core_support(ax,x,y):
    # Logical nesting indicates sample support, independent of geographical shape.
    for dx,dy,w,h,color,face,symbol in [(4,4,24,13,BLUE,PALE_BLUE,'A'),
                                      (7,5.8,17.5,9.6,ORANGE,PALE_ORANGE,'B'),
                                      (11,7.4,9,6.2,GRAY,'white','C')]:
        box(ax,x+dx,y+dy,w,h,face,color,.8,1.1)
        text(ax,x+dx+w-1.3,y+dy+h-1.5,symbol,7.1,color=color,bold=True,ha='right')
    # Add a simple weight comparison pictogram, separate from sampling nesting.
    for i,(r0,r1) in enumerate([(1.0,1.7),(1.6,.95),(1.2,1.45)]):
        yy=y+7.6+i*3.8
        ax.add_patch(Circle((x+33,yy),r0,facecolor=BLUE,edgecolor='white',lw=.25,zorder=4))
        ax.add_patch(Circle((x+46,yy),r1,facecolor=ORANGE,edgecolor='white',lw=.25,zorder=4))
    arrow(ax,(x+36,y+11.5),(x+42,y+11.5),GRAY,.7,7)
    text(ax,x+39.5,y+3.1,'Raw → weighted',7.1)


def core_capture(ax,x,y):
    curves=pd.read_csv(DATA/'capture_curves.csv').query(
        'scheme == "residential" and model == "local_main" and group == "senior_disability"')
    roots=pd.read_csv(DATA/'capture_thresholds.csv').query(
        'scheme == "residential" and model == "local_main" and group == "senior_disability"').iloc[0]
    X=lambda k:x+5.2+42*(np.asarray(k)-.5)
    Y=lambda v:y+5.3+12.2*(np.asarray(v)+49)/91
    ax.fill_between(X(curves.k),Y(curves.lower_pp),Y(curves.upper_pp),color=ORANGE,alpha=.19,zorder=2)
    ax.plot(X(curves.k),Y(curves.coefficient_pp),color=BLUE,lw=1.45,zorder=4)
    ax.plot(X(curves.k),Y(curves.upper_pp),color=ORANGE,lw=.8,ls=':',zorder=3)
    ax.plot(X(curves.k),Y(curves.lower_pp),color=ORANGE,lw=.8,ls=':',zorder=3)
    line(ax,(X(.5),Y(0)),(X(1.5),Y(0)),GRAY,.65)
    line(ax,(X(1),Y(-49)),(X(1),Y(42)),GRAY,.65,':')
    for value,marker,color in [(roots.k_zero,'o',BLUE),(roots.k_upper_CI_zero,'s',ORANGE)]:
        ax.scatter(X(value),Y(0),s=20,marker=marker,facecolor='white',edgecolors=color,linewidth=.9,zorder=7)
    text(ax,x+13,y+2.7,'○ Point zero',7.0,color=BLUE)
    text(ax,x+36,y+2.7,'□ CI zero',7.0,color='#926023')
    text(ax,x+3.4,Y(0),'0',7.0,ha='right')
    text(ax,X(1.5)+1,y+4.5,'k',7.1,ha='left')


def main():
    plt.rcParams.update({'font.family':'Arial','font.size':8,'pdf.fonttype':42,
                         'svg.fonttype':'none','axes.unicode_minus':False})
    fig=plt.figure(figsize=(190/25.4,100/25.4),facecolor='white')
    ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,190),ylim=(0,100));ax.set_axis_off()
    xs=[21.5,77,132.5]; w=53.5; centers=[x+w/2 for x in xs]

    # Input cards: use simple vector pictograms instead of source logos.
    row_label(ax,'a','Open\ndata',97)
    for x in xs:box(ax,x,85.5,w,13,face=PAPER)
    train(ax,xs[0]+3.7,87)
    sensor(ax,xs[1]+3,86.6)
    house(ax,xs[2]+5,87.1,4.5);house(ax,xs[2]+9,89.9,3.7,GRAY)
    clipboard(ax,xs[2]+11,86.7,.95)
    for x,title,sub in zip(xs,['MTA','OTTER-NYC / ASOS','ACS / CMS'],
                          ['Fare-specific entries','MTA service alerts','Census · trip diaries']):
        text(ax,x+18,94.0,title,8.7,bold=True,ha='left')
        text(ax,x+18,89.5,sub,7.25,ha='left')
        arrow(ax,(x+w/2,85.5),(x+w/2,82.5),size=6.5)

    # Match normal-period demand, environmental observations and spatial targets.
    row_label(ax,'b','Alignment',80.2)
    for x in xs:box(ax,x,61.8,w,20.7)
    text(ax,xs[0]+w/2,79.3,'Reference baseline',8.3,bold=True)
    for i in range(8):
        ax.add_patch(Rectangle((xs[0]+5+i*3.45,69.2),2.65,5.4,facecolor=BLUE,edgecolor='none',alpha=.7,zorder=4))
    for i in range(2):
        ax.add_patch(Rectangle((xs[0]+34+i*3.45,69.2),2.65,5.4,facecolor=ORANGE,edgecolor='none',zorder=4))
    line(ax,(xs[0]+4.6,68.3),(xs[0]+42.0,68.3),GRAY,.65)
    text(ax,xs[0]+16.9,65.3,'28 d reference',7.2);text(ax,xs[0]+37,65.3,'Shock',7.2,color='#926023')

    text(ax,xs[1]+w/2,79.3,'QC exposure match',8.3,bold=True)
    sx,sy=xs[1]+24,70.5
    # The dashed circle is a station-centered search radius, rather than a flood footprint.
    ax.add_patch(Circle((sx,sy),6.1,facecolor=PALE_BLUE,edgecolor=BLUE,lw=.7,ls='--',zorder=2))
    for a,b in [((sx-8,sy-3.8),(sx+8,sy+3.8)),((sx-3.8,sy-5.7),(sx+3.8,sy+5.7))]:line(ax,a,b,EDGE,1.0)
    station(ax,sx,sy)
    for dx,dy in [(-4,3),(4,-2)]:
        ax.scatter(sx+dx,sy+dy,marker='^',s=23,c=ORANGE,edgecolors='white',linewidth=.35,zorder=8)
    line(ax,(sx,sy),(sx+4,sy-2),ORANGE,.9)
    text(ax,xs[1]+40,72.4,'1 km',7.35,color=BLUE)
    text(ax,xs[1]+40,68.3,'QC radius',7.0)

    text(ax,xs[2]+w/2,79.3,'Fixed spatial calibration',8.3,bold=True)
    # A small residential allocation map and a weight glyph use the actual catchment scale.
    for dx,dy in [(4,3),(10,3),(4,9),(10,9)]:
        ax.add_patch(Rectangle((xs[2]+dx,61.5+dy),5.8,5.8,facecolor=PALE_BLUE,edgecolor=EDGE,lw=.55,zorder=2))
    house(ax,xs[2]+7.0,66.5,3.5,BLUE);house(ax,xs[2]+13.1,72.5,3.6,BLUE)
    ax.add_patch(Circle((xs[2]+12,70.5),6.1,facecolor='none',edgecolor=ORANGE,linewidth=.85,ls='--',zorder=5))
    station(ax,xs[2]+12,70.5,.95)
    arrow(ax,(xs[2]+19,70.5),(xs[2]+26,70.5),GRAY,.8,8)
    for j,r in enumerate([1.0,1.5,2.1]):
        ax.add_patch(Circle((xs[2]+29+j*4.4,70.5),r,facecolor=ORANGE,edgecolor='white',lw=.25,zorder=5))
    text(ax,xs[2]+33.5,65.8,'800 m · fixed w',7.25)

    # Merge the three independently constructed inputs into the common analytical panel.
    for cx in centers:line(ax,(cx,61.8),(cx,59.6),GRAY,.8)
    line(ax,(centers[0],59.6),(centers[-1],59.6),GRAY,.8)
    arrow(ax,(centers[1],59.6),(centers[1],57.5),size=6.5)
    box(ax,62.75,51,82,6.5,PALE_BLUE,BLUE,.95,1.3)
    for row in range(3):
        for col in range(4):
            ax.add_patch(Rectangle((66+col*1.4,52.25+row*1.3),1.12,1.05,
                                   facecolor=BLUE if (row+col)%3 else ORANGE,edgecolor='none',zorder=3))
    text(ax,74.0,54.25,'Station × hour × fare',8.7,bold=True,ha='left')
    text(ax,141.5,54.25,'RI = Y/B',7.9,color=BLUE,ha='right')
    line(ax,(centers[1],51),(centers[1],49.2),GRAY,.8)
    line(ax,(centers[0],49.2),(centers[-1],49.2),GRAY,.8)
    for cx in centers:arrow(ax,(cx,49.2),(cx,47.3),size=6.5)

    # Three inferential tasks use recognizable visual miniatures of the actual methods.
    row_label(ax,'c','Diagnostic\nanalysis',45.4)
    for x,face in zip(xs,[PALE_BLUE,PAPER,PALE_ORANGE]):box(ax,x,21.7,w,25.6,face)
    core_titles=['RI gap decomposition','Nested monitoring support','Capture tipping points']
    for i,(x,title,tag) in enumerate(zip(xs,core_titles,['4 events · network','2 events · A / B / C','2 events · own / paired FE'])):
        text(ax,x+w/2,44.3,title,8.4,bold=True)
        text(ax,x+w/2,40.5,tag,7.25,color=BLUE if i==0 else INK)
    core_gap(ax,xs[0],22.4);core_support(ax,xs[1],21.5);core_capture(ax,xs[2],21.4)

    # A common robustness strip is deliberately undirected, since these are checks on
    # the analytical paths rather than additional causal mechanisms.
    row_label(ax,'d','Robustness\nchecks',16.0)
    box(ax,21.5,2,164.5,16.2,PAPER,EDGE,.65,1.5)
    cell_width=164.5/4
    cells=[21.5+i*cell_width for i in range(4)]
    for x in cells[1:]:line(ax,(x,4.0),(x,16.2),EDGE,.55)
    x=cells[0];calendar(ax,x+2.1,8.2,GRAY,scale=.85);calendar(ax,x+4.8,6.1,BLUE,True,scale=.85)
    text(ax,x+15.5,10.1,'Day blocks\nACS/CMS',7.35,ha='left')
    x=cells[1];house(ax,x+4.1,8.0,4.5,GRAY);house(ax,x+9.4,8.0,4.5,BLUE)
    text(ax,x+15,10.1,'MapPLUTO\nweighting',7.35,ha='left')
    x=cells[2]
    for dx,dy in [(3,1.5),(7.5,4.8),(9,0),(12,3)]:station(ax,x+dx,7.6+dy,.95,BLUE)
    line(ax,(x+6.5,11.4),(x+8.5,13.4),ORANGE,1.0);line(ax,(x+8.5,11.4),(x+6.5,13.4),ORANGE,1.0)
    text(ax,x+15.5,10.1,'Station / sensor\nLOO',7.35,ha='left')
    x=cells[3];calendar(ax,x+1.6,7.6,BLUE,True,scale=.75);calendar(ax,x+9.2,7.6,GRAY,True,scale=.75)
    line(ax,(x+8.1,10.25),(x+9,10.25),GRAY,.65)
    text(ax,x+17.4,10.1,'Placebo /\nshock window',7.35,ha='left')

    stem=FIG/'Fig_method_framework_draft'
    for fmt in ('pdf','svg'):fig.savefig(stem.with_suffix('.'+fmt),facecolor='white')
    svg=stem.with_suffix('.svg')
    # The SVG is self-contained; remove Matplotlib's redundant external DTD.
    svg.write_text(re.sub(r'<!DOCTYPE svg[^>]*>\s*','',svg.read_text(encoding='utf-8'),count=1),encoding='utf-8')
    fig.savefig(stem.with_suffix('.png'),dpi=600,facecolor='white')
    plt.close(fig)


if __name__=='__main__':main()
