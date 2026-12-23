"""Four-panel study-area map with national and regional locator maps."""
from pathlib import Path
import json
import hashlib
import sys

import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np
from pyproj import Transformer
from shapely.geometry import LineString, box

from ceus_fig1 import DATA, FIG, SOURCE, CRS, station_data, points

WATER='#B8CCD6'
LAND='#F1F0E9'
STUDY='#FBFAF6'
EDGE='#77858A'
ORANGE='#D58B41'
BLUE='#367B9C'
GRAY='#A7B4BB'
INK='#233744'
USA='EPSG:5070'
METRO=(720000, 1240000, 40000, 352000)
LOCAL=(950000,1078000,134000,278000)


def boundary(name, crs):
    return gpd.read_file('zip://'+str((SOURCE/name).resolve())).to_crs(crs)


def clipped(data, extent):
    a,b,c,d=extent
    return gpd.clip(data,box(a,c,b,d),keep_geom_type=True)


def degree(value, longitude, minutes):
    val=abs(value); whole=int(val); m=round((val-whole)*60)
    if m==60:whole+=1;m=0
    hemisphere=('W' if value<0 else 'E') if longitude else ('S' if value<0 else 'N')
    return f'{whole}°{m:02d}′{hemisphere}' if minutes else f'{whole}°{hemisphere}'


def frame(ax, extent, crs, longitude, latitude, minutes=False, ylabels=True):
    """True geographic graticules in the projected map coordinate system."""
    xmin,xmax,ymin,ymax=extent
    ax.set(xlim=(xmin,xmax),ylim=(ymin,ymax),aspect='equal',facecolor=WATER)
    transform=Transformer.from_crs('EPSG:4326',crs,always_xy=True)
    top=LineString([(xmin,ymax),(xmax,ymax)]);left=LineString([(xmin,ymin),(xmin,ymax)])
    bounds=box(xmin,ymin,xmax,ymax)
    def gridline(line):
        inside=line.intersection(bounds)
        segments=inside.geoms if hasattr(inside,'geoms') else [inside]
        for segment in segments:
            if segment.geom_type=='LineString' and not segment.is_empty:
                gx,gy=segment.xy
                ax.plot(gx,gy,ls=(0,(2,3)),lw=.35,color='#657D89',alpha=.35,zorder=4.6)
    xt,yt,xl,yl=[],[],[],[]
    for lon in longitude:
        xx,yy=transform.transform(np.full(200,lon),np.linspace(20,55,200))
        gridline(LineString(zip(xx,yy)))
        crossing=LineString(zip(xx,yy)).intersection(top)
        if crossing.geom_type=='Point':xt.append(crossing.x);xl.append(degree(lon,True,minutes))
    for lat in latitude:
        xx,yy=transform.transform(np.linspace(-132,-63,300),np.full(300,lat))
        gridline(LineString(zip(xx,yy)))
        crossing=LineString(zip(xx,yy)).intersection(left)
        if crossing.geom_type=='Point':yt.append(crossing.y);yl.append(degree(lat,False,minutes))
    ax.set_xticks(xt,xl);ax.set_yticks(yt,yl if ylabels else ['']*len(yt))
    ax.tick_params(axis='x',top=True,labeltop=True,bottom=False,labelbottom=False,pad=2,length=2.2,labelsize=7.1,width=.5)
    ax.tick_params(axis='y',left=ylabels,labelleft=ylabels,right=False,pad=2,length=2.2,labelsize=7.1,width=.5)
    for label in ax.get_yticklabels():label.set_rotation(90);label.set_va('center')
    for spine in ax.spines.values():spine.set_color('#374952');spine.set_linewidth(.8)


def scale(ax, extent, km, feet=False, pos=(.06,.055)):
    xmin,xmax,ymin,ymax=extent; spanx=xmax-xmin;spany=ymax-ymin
    x=xmin+pos[0]*spanx;y=ymin+pos[1]*spany
    length=km*1000*(3937/1200 if feet else 1)
    for i in range(2):
        ax.plot([x+i*length/2,x+(i+1)*length/2],[y,y],lw=2.25,
                c=INK if i==0 else '#FFFFFF',solid_capstyle='butt',zorder=10)
    ax.plot([x,x+length],[y,y],lw=.40,c=INK,zorder=11)
    for amount,label in [(0,'0'),(.5,f'{km/2:g}'),(1,f'{km:g} km')]:
        xpos=x+length*amount
        ax.plot([xpos,xpos],[y-spany*.004,y+spany*.004],lw=.50,c=INK,zorder=12)
        ax.text(xpos,y+spany*.017,label,ha='center',va='bottom',fontsize=7.0,c=INK,zorder=12,
                bbox=dict(fc='white',ec='none',alpha=.82,pad=.45))


def heading(ax, letter, text):
    ax.text(.026,.967,letter+'  '+text,transform=ax.transAxes,fontsize=9.0,fontweight='bold',ha='left',va='top',
            c=INK,bbox=dict(facecolor='white',edgecolor='none',alpha=.94,pad=2.5),zorder=15)


def arrow_north(ax, xy=(.93,.87)):
    x,y=xy
    ax.annotate('',xy=(x,y),xytext=(x,y-.075),xycoords='axes fraction',arrowprops=dict(arrowstyle='-|>',color=INK,lw=.9),zorder=10)
    ax.text(x,y+.012,'N',transform=ax.transAxes,ha='center',va='bottom',color=INK,fontsize=7.6,fontweight='bold',zorder=11)


def text_at(ax, lon,lat,crs,s,**kw):
    x,y=Transformer.from_crs('EPSG:4326',crs,always_xy=True).transform(lon,lat)
    ax.text(x,y,s,ha='center',va='center',c=INK,fontsize=7.6,zorder=10,**kw)


def subregion(extent, source, target):
    a,b,c,d=extent
    return gpd.GeoSeries([box(a,c,b,d)],crs=source).to_crs(target)


def main():
    plt.rcParams.update({'font.family':'Arial','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False,'savefig.facecolor':'white'})
    stations=station_data()
    all_boroughs=gpd.read_file(SOURCE/'nyc_borough_boundaries.geojson').to_crs(CRS)
    study=all_boroughs[all_boroughs.boroname.ne('Staten Island')].copy()
    routes=gpd.read_file(SOURCE/'mta_subway_service_lines.geojson').to_crs(CRS)
    routes=routes[routes.service.ne('SIR')]
    network=gpd.GeoSeries([routes.geometry.simplify(20,preserve_topology=True).union_all()],crs=CRS)
    states=boundary('cb_2024_us_state_500k.zip',USA)
    states=states[~states.STUSPS.isin(['AK','HI','PR','AS','GU','MP','VI'])].copy()
    countries=boundary('ne_50m_admin_0_countries.zip',USA)
    neighbors=countries[countries.ADMIN.isin(['Canada','Mexico'])]
    state_local=states.to_crs(CRS)
    metro_bbox=box(METRO[0],METRO[2],METRO[1],METRO[3])
    state_local=state_local[state_local.intersects(metro_bbox)].copy()
    county_file=SOURCE/'cb_2024_us_county_500k.zip'
    if county_file.exists():
        counties=boundary(county_file.name,CRS)
        counties=counties[counties.intersects(metro_bbox)].copy()
        county_context=counties[~counties.GEOID.isin(['36005','36047','36061','36081','36085'])].copy()
    else:counties=state_local;county_context=state_local
    fig=plt.figure(figsize=(190/25.4,169/25.4),facecolor='white')
    boxes=[(.079,.685,.407,.265),(.575,.685,.407,.265),(.079,.085,.407,.515),(.575,.085,.407,.515)]
    a,b,c,d=[fig.add_axes(x) for x in boxes]
    # National locator: contiguous USA, NY state highlighted, metro footprint marked exactly.
    nat=(-2550000,2450000,150000,3150000)
    clipped(neighbors,nat).plot(ax=a,facecolor='#E6E5DE',edgecolor='#A5AEA9',linewidth=.25,zorder=1)
    clipped(states,nat).plot(ax=a,facecolor=STUDY,edgecolor='#A4ADB0',linewidth=.36,zorder=3)
    states[states.STUSPS.eq('NY')].plot(ax=a,facecolor=ORANGE,edgecolor='#9F713F',linewidth=.5,zorder=4)
    frame(a,nat,USA,[-120,-110,-100,-90,-80,-70],[30,40,50])
    x,y=Transformer.from_crs('EPSG:4326',USA,always_xy=True).transform(-74.006,40.7128)
    a.scatter(x,y,c='#9D4A23',s=14,edgecolor='white',linewidth=.4,zorder=9)
    subregion(METRO,CRS,USA).boundary.plot(ax=a,color=INK,linewidth=.65,linestyle='--',zorder=8)
    a.annotate('New York City',(x,y),xytext=(-34,-24),textcoords='offset points',ha='center',va='top',fontsize=7.6,fontweight='bold',
               arrowprops=dict(arrowstyle='-',color=INK,lw=.6),bbox=dict(fc='white',ec='none',alpha=.9,pad=1.3),zorder=12)
    text_at(a,-95,49,USA,'Canada')
    heading(a,'(a)','United States');scale(a,nat,1500,pos=(.08,.065))
    # Regional locator: shoreline-clipped county/state context and the four study boroughs.
    clipped(counties,METRO).plot(ax=b,color=LAND,edgecolor='#A7AFAF',linewidth=.38,zorder=1)
    clipped(state_local,METRO).boundary.plot(ax=b,color='#8B9799',linewidth=.62,zorder=3)
    all_boroughs.plot(ax=b,color=LAND,edgecolor=EDGE,linewidth=.34,zorder=4)
    study.plot(ax=b,color=ORANGE,edgecolor='#A06C3B',linewidth=.5,zorder=5)
    subregion(LOCAL,CRS,CRS).boundary.plot(ax=b,color=INK,linestyle='--',linewidth=.75,zorder=8)
    frame(b,METRO,CRS,[-74.5,-74,-73.5],[40.25,40.5,40.75,41],minutes=True)
    b.annotate('New York City',xy=(998000,205000),xytext=(1120000,135000),ha='center',va='center',fontsize=7.6,fontweight='bold',
               arrowprops=dict(arrowstyle='-',lw=.62,color=INK),bbox=dict(fc='white',ec='none',alpha=.88,pad=1.2),zorder=10)
    text_at(b,-74.48,40.55,CRS,'New Jersey')
    text_at(b,-74.25,40.96,CRS,'New York')
    text_at(b,-73.48,41.05,CRS,'Connecticut')
    heading(b,'(b)','New York City region');scale(b,METRO,30,feet=True,pos=(.08,.06))
    arrow_north(b,(.94,.82))
    # Exact original study support at identical scale in both lower panels.
    for ax in (c,d):
        clipped(county_context,LOCAL).plot(ax=ax,color=LAND,edgecolor='#B0B9B9',linewidth=.3,zorder=1)
        clipped(all_boroughs[all_boroughs.boroname.eq('Staten Island')],LOCAL).plot(ax=ax,color=LAND,edgecolor='#A7B0B0',linewidth=.4,zorder=2)
        clipped(study,LOCAL).plot(ax=ax,color=STUDY,edgecolor='#647983',linewidth=.65,zorder=3)
        clipped(network,LOCAL).plot(ax=ax,color='#8BA0A6',linewidth=.46,alpha=.78,zorder=4)
        frame(ax,LOCAL,CRS,[-74.1,-74,-73.9,-73.8,-73.7],[40.55,40.65,40.75,40.85,40.95],minutes=True)
        for name,x,y,ha in [('Bronx',1059000,257500,'center'),('Queens',1054000,210000,'center')]:
            ax.text(x,y,name,ha=ha,va='center',fontsize=7.2,c='#405560',zorder=9,bbox=dict(fc=STUDY,ec='none',alpha=.74,pad=.5))
        for name,xy,xytext in [('Manhattan',(989000,226000),(973000,219000)),('Brooklyn',(989000,176000),(971000,165000))]:
            ax.annotate(name,xy=xy,xytext=xytext,fontsize=7.2,ha='right',va='center',color='#405560',
                        arrowprops=dict(arrowstyle='-',color='#657A83',lw=.5),bbox=dict(fc=STUDY,ec='none',alpha=.92,pad=.6),zorder=9)
    neither=stations[~stations.qc_2025];new=stations[stations.qc_2025&~stations.qc_2023];common=stations[stations.qc_2023]
    points(c,neither,c=GRAY,s=6.8,alpha=.9,linewidths=0,zorder=5)
    points(c,new,c=BLUE,s=10.5,edgecolors='white',linewidths=.24,zorder=6)
    points(c,common,c=ORANGE,s=21,edgecolors='white',linewidths=.45,zorder=7)
    heading(c,'(c)','QC monitoring coverage');scale(c,LOCAL,10,feet=True,pos=(.055,.055));arrow_north(c,(.94,.83))
    c.text(.97,.034,'2023: 32 → 2025: 228\nmonitored stations',transform=c.transAxes,ha='right',va='bottom',fontsize=7.3,fontweight='bold',c=INK,zorder=11)
    valid=stations[stations.weight.notna()];omitted=stations[stations.weight.isna()]
    norm=TwoSlopeNorm(vmin=np.log2(.2),vcenter=0,vmax=np.log2(5))
    colors=LinearSegmentedColormap.from_list('weight',['#214F73','#6598B3','#F8F6F1','#DA925A','#913723'])
    points(d,valid,c=np.log2(valid.weight),cmap=colors,norm=norm,s=11.8,edgecolors='#788A94',linewidths=.22,zorder=5)
    points(d,omitted,marker='x',c='#596771',s=20,linewidths=.85,zorder=6)
    points(d,common,facecolors='none',edgecolors='#1F343F',linewidths=.59,s=28,zorder=7)
    heading(d,'(d)','2023 SD weekday calibration weights');scale(d,LOCAL,10,feet=True,pos=(.055,.055));arrow_north(d,(.94,.83))
    cb=d.inset_axes([.63,.058,.33,.018]);cbar=fig.colorbar(plt.cm.ScalarMappable(cmap=colors,norm=norm),cax=cb,orientation='horizontal',ticks=np.log2([.2,.5,1,2,5]))
    cbar.set_ticklabels(['0.2','0.5','1','2','5']);cbar.ax.tick_params(labelsize=6.7,length=1.6,pad=1);cbar.outline.set_linewidth(.45)
    d.text(.63,.085,'Downweight',transform=d.transAxes,fontsize=6.5,c='#325F87',va='bottom',zorder=12)
    d.text(.96,.085,'Upweight',transform=d.transAxes,fontsize=6.5,c='#A05C31',va='bottom',ha='right',zorder=12)
    legend_c=[Line2D([],[],marker='o',ms=s,mfc=col,mec='white',ls='none',label=l) for s,col,l in [(4.5,GRAY,'Neither (196)'),(5,BLUE,'2025 only (196)'),(6,ORANGE,'Both (32)')]]
    legend_d=[Line2D([],[],marker='o',ms=5.5,mfc='none',mec=INK,ls='none',label='2023 QC (32)'),Line2D([],[],marker='x',ms=5,c='#596771',ls='none',label='Below support (1)')]
    fig.legend(handles=legend_c,loc='lower center',bbox_to_anchor=(.2825,.015),ncol=3,fontsize=7.2,frameon=False,handletextpad=.25,columnspacing=.8)
    fig.legend(handles=legend_d,loc='lower center',bbox_to_anchor=(.7785,.015),ncol=2,fontsize=7.2,frameon=False,handletextpad=.3,columnspacing=1.0)
    fig.canvas.draw()
    if '--alignment-audit' in sys.argv:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig,axes=[a,b,c,d],panel_ids=['a','b','c','d'],row_groups=[['a','b'],['c','d']],json_out=SOURCE/'fig1_locator_alignment.json')
    stem=FIG/'Fig1_study_area_monitoring_weights'
    fig.savefig(stem.with_suffix('.pdf'));fig.savefig(stem.with_suffix('.png'),dpi=600);fig.savefig(SOURCE/'fig1_editable.svg')
    plt.close(fig)
    paths=[SOURCE/'cb_2024_us_state_500k.zip',SOURCE/'ne_50m_admin_0_countries.zip',SOURCE/'nyc_borough_boundaries.geojson',SOURCE/'mta_subway_service_lines.geojson']
    if county_file.exists():paths.append(county_file)
    result={'figure':'Fig. 1, two locator maps and two quantitative study-area maps','sources':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            'source_pages':['https://www.census.gov/geographies/mapping-files/2024/geo/carto-boundary-file.html','https://www.naturalearthdata.com/','https://data.cityofnewyork.us/City-Government/Borough-Boundaries/gthc-hcne'],
            'panel_crs':{'a':USA,'b':CRS,'c':CRS,'d':CRS},'station_count':424,'coverage':[32,228],'valid_weights':423,
            'figure_output_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [stem.with_suffix('.pdf'),stem.with_suffix('.png')]}}
    (SOURCE/'fig1_locator_provenance.json').write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__':main()
