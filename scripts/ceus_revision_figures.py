"""Render the updated figures from the validated stage-one CSVs."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'manuscript' / 'Fig'
STAGE6 = ROOT / 'data' / 'stage6'
REV = ROOT / 'data' / 'revision_stage1'
QA = ROOT / 'manuscript' / '.render' / 'revision_figures'
SOURCE = FIG / '.source' / 'revision'
BLUE, ORANGE, GRAY, MAUVE = '#316c8e', '#d58b41', '#7d8b88', '#b39a97'
GROUPS = ['senior_disability', 'fair_fares']
LABELS = ['Senior/disability', 'Fair Fares']
EVENTS = ['2023-09-29_ophelia', '2025-07-14_storm']


def read(directory, name):
    return pd.read_csv(directory / (name + '.csv'))


def signed(x, digits=2):
    return f'{x:+.{digits}f}'.replace('-', '−')


def panel(ax, title):
    ax.set_title(title, loc='left', fontweight='bold', pad=7)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(.65)
        s.set_color('#222222')
    ax.tick_params(width=.65, length=3, direction='out')


def export(fig, axes, name, **audit_options):
    QA.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    if '--audit' in sys.argv:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        ids = [chr(97+i) for i in range(len(axes))]
        require_matplotlib_panel_alignment(fig, axes=axes, panel_ids=ids, row_groups=[ids], json_out=QA / (name + '.alignment.json'), **audit_options)
    fig.savefig(FIG / (name + '.pdf'), facecolor='white')
    fig.savefig(FIG / (name + '.png'), dpi=600, facecolor='white')
    fig.savefig(SOURCE / (name + '.svg'), facecolor='white')
    plt.close(fig)


def gap_figure():
    p = read(STAGE6, 'city_focus_gap_decomposition')
    q = read(STAGE6, 'day_block_decomposition_summary')
    fields = ['within_pp', 'composition_pp', 'fare_support_pp', 'zero_baseline_entries_pp']
    labels = ['Within station-hour', 'Composition', 'Fare support', 'Zero-baseline entries']
    colors = [BLUE, ORANGE, GRAY, MAUVE]
    fig = plt.figure(figsize=(190/25.4, 96/25.4))
    axes = [fig.add_axes([.092, .255, .426, .65]), fig.add_axes([.554, .255, .426, .65])]
    for i, (ax, group) in enumerate(zip(axes, GROUPS)):
        z = p.loc[p.group.eq(group)].sort_values('event_id')
        x = np.arange(len(z)); pos = np.zeros(len(z)); neg = pos.copy()
        for field, label, col in zip(fields, labels, colors):
            v = z[field].to_numpy(); ax.bar(x, v, bottom=np.where(v >= 0, pos, neg), color=col, width=.61, label=label)
            pos += np.maximum(v, 0); neg += np.minimum(v, 0)
        ax.scatter(x, z.gap_pp, color='#111827', marker='D', s=22, zorder=5)
        for j, (_, point) in enumerate(z.iterrows()):
            interval = q[(q.event_id == point.event_id) & (q.group == group) & (q.statistic == 'within_pp')].iloc[0]
            ax.plot([j+.15, j+.15], [interval.p025, interval.p975], color='#111827', lw=1.1, zorder=6)
            ax.plot([j+.10, j+.20], [interval.p025]*2, color='#111827', lw=1.1, zorder=6)
            ax.plot([j+.10, j+.20], [interval.p975]*2, color='#111827', lw=1.1, zorder=6)
            if not (group == GROUPS[0] and j == 1) and not (group == GROUPS[1] and j == 3):
                ax.annotate(signed(point.gap_pp), (j, point.gap_pp), xytext=(-6, 7 if point.gap_pp >= 0 else -9), textcoords='offset points', ha='center', va='bottom' if point.gap_pp >= 0 else 'top', fontsize=7.2)
        ax.axhline(0, color='.35', lw=.7, zorder=1)
        ax.set(xticks=x, xticklabels=z.event_id.str[:4], xlabel='Event year', ylim=(-14.6, 7.3), xlim=(-.52, 3.52))
        panel(ax, f'({chr(97+i)})  {LABELS[i]}')
    axes[0].set_ylabel('RI gap vs. regular fare (pp)')
    axes[1].tick_params(labelleft=False)
    row = p.query('event_id == @EVENTS[0] and group == @GROUPS[0]').iloc[0]
    axes[0].text(1, row.within_pp/2, signed(row.within_pp), ha='center', color='white', fontsize=8, fontweight='bold')
    axes[0].annotate(signed(row.gap_pp), (1, row.gap_pp), xytext=(19, 0), textcoords='offset points', va='center', fontweight='bold')
    ff = p.query('event_id == @EVENTS[1] and group == @GROUPS[1]').iloc[0]
    axes[1].annotate(signed(ff.gap_pp), (3, ff.gap_pp), xytext=(0, -10), textcoords='offset points', ha='center', va='top', fontweight='bold')
    handles = [Patch(color=c, label=l) for c,l in zip(colors,labels)]
    handles += [Line2D([], [], marker='D', color='#111827', ls='none', label='Total gap'),
                Line2D([], [], marker='|', color='#111827', lw=1.2, label='95% date-resample range (within)')]
    fig.legend(handles=handles, ncol=3, loc='lower center', bbox_to_anchor=(.5,.025), frameon=False, fontsize=7.6)
    export(fig, axes, 'Fig3_ri_gap_decomposition')


def coverage_figure():
    p = read(STAGE6, 'nested_event_comparison').query('period == "focus_day"')
    z = read(REV, 'covariance_support_levels').query('group == "senior_disability"')
    loo = read(STAGE6, 'direction_reversal_leave_one_out').query('group == "senior_disability"')
    fig = plt.figure(figsize=(190/25.4, 108/25.4))
    axes = [fig.add_axes([.09,.25,.365,.65]), fig.add_axes([.59,.25,.39,.65])]
    left,right = axes
    for i,(ev,group) in enumerate((e,g) for e in EVENTS for g in GROUPS):
        a=p[(p.event_id==ev)&(p.group==group)].set_index('layer')
        vals=a.loc[['B_own_monitoring','C_common_stations'],'baseline_share_of_network'].to_numpy()*100
        bars=left.bar(i+np.array([-.19,.19]),vals,color=[ORANGE,GRAY],width=.34)
        left.bar_label(bars, labels=[f'{v:.2f}' for v in vals], padding=3, fontsize=7.4)
    left.axhline(100, color=BLUE, lw=1.1, ls='--')
    left.set(ylim=(0,110), ylabel='Share of network expected entries (%)', xticks=range(4), xticklabels=['2023\nSD','2023\nFF','2025\nSD','2025\nFF'])
    panel(left,'(a)  Nested monitoring coverage')
    left.legend(handles=[Line2D([],[],color=BLUE,ls='--',label='Network'),Patch(color=ORANGE,label='Own QC'),Patch(color=GRAY,label='Common QC')],
                loc='upper center',bbox_to_anchor=(.5,-.16),ncol=3,frameon=False,fontsize=7.4)
    methods=[('primary','o',BLUE,0),('residential_factor','s',ORANGE,.10),('units_factor','^',GRAY,-.10)]
    layers=['A','B0','B']; geom=z[z.method=='primary'].set_index('layer').loc[layers]
    for meth, mark, col, off in methods:
        a=z[z.method==meth].set_index('layer').loc[layers]
        right.scatter(a.delta_pp,np.arange(3)+off,color=col,marker=mark,s=29,zorder=5,edgecolor='white',linewidth=.35)
    for i,col in [(0,'network_delta_pp'),(2,'local_delta_pp')]:
        v=geom.delta_pp.iloc[i]; lo,hi=loo[col].min(),loo[col].max()
        right.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='none',color=BLUE,lw=1.1,capsize=3,zorder=3)
    vals=geom.delta_pp.to_numpy()
    right.plot(vals,range(3),color='#94a3b8',ls='--',lw=.9,zorder=0)
    right.axvline(0,color='.35',lw=.7)
    for i,v in enumerate(vals):
        offset=(-9,0) if i==1 else (0,-13)
        right.annotate(signed(v),(v,i),xytext=offset,textcoords='offset points',ha='right' if i==1 else 'center',va='center' if i==1 else 'top',color=BLUE,fontweight='bold')
    right.text(-1.95,.35,f'{signed(vals[1]-vals[0])} pp\nStation selection',ha='center',va='center',color='#475569',fontsize=7.6)
    right.text(-1.2,1.52,f'{signed(vals[2]-vals[1])} pp\nTime coverage',ha='center',va='center',color='#475569',fontsize=7.6,
               bbox=dict(fc='white',ec='none',pad=1))
    right.set(xlim=(-5,3.6),ylim=(2.48,-.48),yticks=[0,1,2],yticklabels=['A Network\n405 st. / 5,029 h','$B_0$ Monitored\n30 st. / 264 h','B Own QC\n30 st. / 244 h'],xlabel='Calibration change (pp)')
    panel(right,'(b)  2023 SD reversal (5.77 pp)')
    right.legend(handles=[Line2D([],[],marker='o',color=BLUE,ls='-',label='Geometric / deletion range'),Line2D([],[],marker='s',color=ORANGE,ls='none',label='Floor equivalent'),Line2D([],[],marker='^',color=GRAY,ls='none',label='Residential units')],
                 loc='upper center',bbox_to_anchor=(.5,-.16),ncol=2,frameon=False,fontsize=7.4)
    # The right panel is deliberately wider for the three support labels.
    export(fig,axes,'Fig4_monitoring_and_spatial_sensitivity', exemptions=[{'checks':['panel-width'],'panels':['b'],'reason':'Support decomposition requires additional annotation width.'}])


def placebo_figure():
    p=read(STAGE6,'residential_normal_day_placebo_ri')
    q=read(STAGE6,'day_block_ri_summary').query('scheme == "residential" and statistic == "gap_pp"')
    matched=read(REV,'window_matched_focal_details').query('scheme == "residential"')
    actual=read(REV,'window_full_and_focal').query('scheme == "residential"').set_index('step')
    placebo=read(STAGE6,'residential_pooled_weekday_placebo_exposure').query('model == "pair_local_main" and group == "senior_disability" and term == "wet_fraction_hour"').coefficient_pp
    fig=plt.figure(figsize=(190/25.4,111/25.4))
    axes=[fig.add_axes([.09,.25,.227,.66]),fig.add_axes([.352,.25,.227,.66]),fig.add_axes([.682,.25,.298,.66])]
    for i,(ax,g) in enumerate(zip(axes[:2],GROUPS)):
        for j,event in enumerate(EVENTS):
            z=p[(p.event_id==event)&(p.group==g)]
            normal=z[~z.actual_event&z.same_weekday].gap_pp.to_numpy(); assert len(normal)==4
            ax.add_patch(Rectangle((j-.21,normal.min()),.29,normal.max()-normal.min(),fc='#dce1e2',ec='none',alpha=.8))
            ax.scatter(j+np.linspace(-.16,.03,4),normal,color=GRAY,s=17,zorder=3)
            b=q[(q.event_id==event)&(q.group==g)].iloc[0]
            ax.plot([j+.16,j+.16],[b.p025,b.p975],color=BLUE,lw=1.5)
            ax.scatter(j+.16,z[z.actual_event].gap_pp.iloc[0],color=BLUE,marker='D',s=30,zorder=5)
        ax.axhline(0,color='.35',lw=.65)
        ax.set(xlim=(-.28,1.28),ylim=(-15,6),xticks=[0,1],xticklabels=['2023\nFriday','2025\nMonday'],xlabel='Matched weekday')
        panel(ax,f'({chr(97+i)})  {LABELS[i]}')
    axes[0].set_ylabel('Whole-city RI gap (pp)');axes[1].tick_params(labelleft=False)
    ax=axes[2]; ax.axhline(0,color='.35',lw=.65)
    for j,step in enumerate(['full_shock','focal_day_all_eligible']):
        a=actual.loc[step]; v=a.coefficient_pp
        ax.errorbar(j,v,yerr=[[v-a.station_ci_lower_pp],[a.station_ci_upper_pp-v]],color=BLUE,fmt='D',ms=4.2,capsize=2.5,lw=1.05,zorder=5)
        ax.annotate(signed(v),(j,v),xytext=(4,4),textcoords='offset points',fontsize=7.4,color=BLUE,fontweight='bold')
    ax.plot([0,1],[actual.loc['full_shock','coefficient_pp'],actual.loc['focal_day_all_eligible','coefficient_pp']],color='#94a3b8',ls='--',lw=.8)
    vals=matched.coefficient_pp.to_numpy();ax.scatter(2,np.median(vals),marker='s',s=23,color=ORANGE,zorder=5)
    ax.plot([2,2],[vals.min(),vals.max()],color=ORANGE,lw=1.8)
    ax.annotate(f'{signed(vals.min())} to\n{signed(vals.max())}',(2,np.median(vals)),xytext=(1,-9),textcoords='offset points',ha='center',va='top',fontsize=7.1,color='#93602c')
    ax.add_patch(Rectangle((2.81,placebo.min()),.38,placebo.max()-placebo.min(),fc='#dce1e2',ec='none',alpha=.8))
    ax.scatter(3+np.linspace(-.13,.13,len(placebo)),placebo,color=GRAY,s=9,zorder=4)
    ax.set(xlim=(-.4,3.45),ylim=(-38,23),xticks=[0,1,2,3],xticklabels=['Full\nshock','Focal\ndays','Matched\nfocal','Placebo\n(n=16)'],ylabel='SD paired wet-hour slope (pp)')
    ax.tick_params(axis='x',labelsize=7.1);panel(ax,'(c)  SD window sensitivity')
    handles=[Patch(fc='#dce1e2',label='Reference min–max'),Line2D([],[],color=GRAY,marker='o',ls='none',label='Reference / placebo'),Line2D([],[],color=BLUE,marker='D',ls='none',label='Actual estimate'),Line2D([],[],color=BLUE,lw=1.5,label='95% resample range (a,b)'),Line2D([],[],color=BLUE,marker='|',lw=1.05,label='95% station CI (c)'),Line2D([],[],color=ORANGE,marker='s',ls='none',label='Matched actual range (c)')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.025),ncol=3,frameon=False,fontsize=7.4)
    export(fig,axes,'Fig6_day_block_and_placebo',exemptions=[{'checks':['panel-width','horizontal-gutter'],'panels':['c'],'reason':'Third panel has four categories and a separate slope axis.'}])


def codrift_figure():
    d=read(REV,'capture_codrift_dense_grid').query('scheme == "residential"')
    fig=plt.figure(figsize=(190/25.4,109/25.4));axes=[fig.add_axes([.10,.30,.415,.61]),fig.add_axes([.56,.30,.415,.61])]
    cmap=LinearSegmentedColormap.from_list('slope',['#316c8e','#f8f9fa','#d58b41']); norm=TwoSlopeNorm(vmin=-18,vcenter=0,vmax=18)
    for i,(ax,group) in enumerate(zip(axes,GROUPS)):
        z=d[d.group.eq(group)]; assert len(z)==861
        pivot=z.pivot(index='weak_k',columns='regular_k',values='coefficient_pp');lower=z.pivot(index='weak_k',columns='regular_k',values='lower_pp')
        x=pivot.columns.to_numpy();y=pivot.index.to_numpy()
        im=ax.pcolormesh(x,y,pivot.to_numpy(),cmap=cmap,norm=norm,shading='nearest')
        ax.contour(x,y,pivot.to_numpy(),levels=[0],colors='#17212b',linewidths=1.2)
        ax.contour(x,y,lower.to_numpy(),levels=[0],colors='#17212b',linewidths=1.05,linestyles='--')
        ax.plot([.9,1.1],[.9,1.1],color='#475569',ls=':',lw=1.1)
        ax.scatter(1,1,marker='D',s=21,fc='white',ec='#17212b',lw=.7,zorder=5)
        ax.set(xlabel='Regular-fare capture $k_r$',xlim=(.9,1.1),ylim=(.8,1.2),xticks=[.9,.95,1,1.05,1.1],yticks=[.8,.9,1,1.1,1.2])
        panel(ax,f'({chr(97+i)})  {LABELS[i]}')
    axes[0].set_ylabel('Concession-fare capture $k_g$');axes[1].tick_params(labelleft=False)
    cax=fig.add_axes([.31,.15,.38,.025]);cbar=fig.colorbar(im,cax=cax,orientation='horizontal',ticks=[-18,-9,0,9,18]);cbar.set_label('Paired wet-hour slope (pp)',labelpad=2)
    handles=[Line2D([],[],color='#17212b',lw=1.2,label='Point estimate = 0'),Line2D([],[],color='#17212b',ls='--',lw=1.1,label='Lower 95% CI = 0'),Line2D([],[],color='#475569',ls=':',label='Equal drift'),Line2D([],[],color='#17212b',marker='D',markerfacecolor='white',ls='none',label='No drift')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.015),ncol=4,frameon=False,fontsize=7.5)
    export(fig,axes,'FigS3_capture_codrift')


if __name__=='__main__':
    plt.rcParams.update({'font.family':'Arial','font.size':8.2,'axes.titlesize':9.4,'axes.labelsize':8.2,'xtick.labelsize':7.7,'ytick.labelsize':7.7,'legend.fontsize':7.6,'pdf.fonttype':42,'svg.fonttype':'none','savefig.bbox':None,'axes.unicode_minus':True})
    gap_figure(); coverage_figure(); placebo_figure(); codrift_figure()
