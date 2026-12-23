"""Restyle the frozen Stage 6 plots for the manuscript's final figure set."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PathCollection
from matplotlib.container import BarContainer
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

import stage6_report as report


FIG = Path(__file__).resolve().parents[1] / 'manuscript' / 'Fig'
OUTPUT = FIG / '.source' / 'restyled'
FIGURES = {
    'F1_ri_gap_decomposition': ('Fig3_ri_gap_decomposition', 90),
    'F2_monitoring_and_spatial_sensitivity': ('Fig4_monitoring_and_spatial_sensitivity', 100),
    'F3_capture_thresholds': ('Fig5_capture_thresholds', 154),
    'F4_day_block_and_placebo': ('Fig6_day_block_and_placebo', 108),
}


def signed(value):
    return f'{value:+.2f}'.replace('-', '−')


def figure_placebo_extended():
    """Display baseline reference ranges and the frozen matched-exposure contrast."""
    p=report.read('residential_normal_day_placebo_ri.csv')
    q=report.read('day_block_ri_summary.csv').query('scheme == "residential" and statistic == "gap_pp"')
    blue,orange,gray=report.COLORS[:3]
    range_color='#DCE1E2'
    fig=plt.figure(layout='constrained')
    grid=fig.add_gridspec(1,3)
    left=fig.add_subplot(grid[0,0])
    middle=fig.add_subplot(grid[0,1],sharey=left)
    right=fig.add_subplot(grid[0,2])
    for ax,group in zip((left,middle),report.ADULTS):
        for i,event in enumerate(report.MAIN):
            z=p[(p.event_id==event)&(p.group==group)]
            normal=z[~z.actual_event&z.same_weekday].gap_pp.to_numpy()
            assert len(normal)==4
            actual=z[z.actual_event].gap_pp.iloc[0]
            low,high=normal.min(),normal.max()
            # The band is the observed range of the four normal dates, rather than a CI.
            ax.add_patch(Rectangle((i-.19,low),.27,high-low,facecolor=range_color,edgecolor='none',alpha=.75,zorder=0))
            ax.scatter(i+np.linspace(-.14,.02,4),normal,color=gray,s=21,zorder=3)
            bounds=q[(q.event_id==event)&(q.group==group)].iloc[0]
            ax.plot([i+.14,i+.14],[bounds.p025,bounds.p975],color=blue,lw=1.8,zorder=4)
            ax.scatter(i+.14,actual,marker='D',color=blue,s=31,zorder=5)
        ax.axhline(0,color='.35',lw=.65,zorder=1)
        ax.set(xlim=(-.27,1.27),xticks=[0,1],xticklabels=['2023\nFriday','2025\nMonday'])
        ax.set_title(report.LABELS[group])
        ax.set_xlabel('Matched weekday')
    left.set_ylabel('Whole-city RI gap (pp)')
    middle.tick_params(labelleft=False)

    # All 16 weekday-matched paired SD regressions are already frozen Stage 6 results.
    matched=report.read('residential_pooled_weekday_placebo_exposure.csv').query(
        'model == "pair_local_main" and group == "senior_disability" and term == "wet_fraction_hour"')
    full=report.read('residential_coefficients.csv').query(
        'model == "pair_local_main" and event_scope == "pooled" and group == "senior_disability" '
        'and method == "residential_factor" and term == "wet_fraction_hour"').iloc[0]
    assert len(matched)==16
    focal=matched.matched_actual_coefficient_pp.to_numpy()
    placebo=matched.coefficient_pp.to_numpy()
    assert full.coefficient_pp>0 and focal.max()<0
    right.axhline(0,color='.35',lw=.65,zorder=1)
    right.errorbar(0,full.coefficient_pp,
                   yerr=[[full.coefficient_pp-full.station_ci_lower_pp],[full.station_ci_upper_pp-full.coefficient_pp]],
                   fmt='D',ms=5,color=blue,lw=1.05,capsize=3,zorder=4)
    right.annotate(signed(full.coefficient_pp),(0,full.coefficient_pp),xytext=(6,3),
                   textcoords='offset points',ha='left',va='bottom',fontsize=7.7,fontweight='bold',color=blue)
    right.plot([1,1],[focal.min(),focal.max()],color=orange,lw=2.0,zorder=4)
    right.scatter(1,np.median(focal),marker='s',s=30,color=orange,zorder=5)
    right.annotate(f'{signed(focal.min())} to\n{signed(focal.max())}',(1,np.median(focal)),xytext=(0,8),
                   textcoords='offset points',ha='center',va='bottom',fontsize=7.2,color='#93602C')
    right.add_patch(Rectangle((1.81,placebo.min()),.38,placebo.max()-placebo.min(),
                              facecolor=range_color,edgecolor='none',alpha=.75,zorder=0))
    jitter=np.linspace(-.145,.145,len(placebo))
    right.scatter(2+jitter,placebo,color=gray,s=11,alpha=.90,zorder=3)
    for value,offset,va in [(placebo.max(),(0,4),'bottom'),(placebo.min(),(0,-5),'top')]:
        right.annotate(signed(value),(2,value),xytext=offset,textcoords='offset points',
                       ha='center',va=va,fontsize=7.2,color='#4D5858')
    right.set(title='SD paired slope',ylabel='Wet-hour paired slope (pp)',ylim=(-23,22),
              xlim=(-.45,2.45),xticks=[0,1,2],xticklabels=['Full\nshock','Matched\nfocal day','Placebo\n(n=16)'])
    right.tick_params(axis='x',labelsize=7.4)
    handles=[Rectangle((0,0),1,1,facecolor=range_color,alpha=.75,edgecolor='none'),
             Line2D([],[],marker='o',color=gray,ls='none',markersize=4.5),
             Line2D([],[],marker='D',color=blue,ls='none',markersize=5),
             Line2D([],[],color=blue,lw=1.8),
             Line2D([],[],marker='|',color=blue,lw=1.05,markersize=6),
             Line2D([],[],marker='s',color=orange,ls='none',markersize=5)]
    labels=['Empirical min–max','Normal-day / placebo values','Actual event / full shock',
            '95% baseline range (a, b)','95% clustered CI (c)','Matched focal-day range (c)']
    # Equal physical gutters leave room for the independent slope axis in panel (c).
    fig.set_layout_engine(None)
    for ax,x in zip((left,middle,right),(.092,.407,.722)):
        ax.set_position([x,.247,.245,.674])
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.023),ncol=3,
               frameon=False,fontsize=7.4,columnspacing=1.1,handletextpad=.5)
    save_manuscript_figure(fig,'F4_day_block_and_placebo')


def save_manuscript_figure(fig, original_name):
    name, height_mm = FIGURES[original_name]
    fig.set_size_inches(190 / 25.4, height_mm / 25.4)
    fig.set_facecolor('white')
    for panel, ax in enumerate(fig.axes):
        heading = ax.get_title()
        ax.set_title('', loc='center')
        ax.set_title(f'({chr(ord("a") + panel)})  {heading}', loc='left')
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color('#222222')
            spine.set_linewidth(.65)
        ax.tick_params(width=.65, length=3, direction='out')
    if original_name == 'F1_ri_gap_decomposition':
        row = report.read('city_focus_gap_decomposition.csv').query(
            'event_id == "2023-09-29_ophelia" and group == "senior_disability"').iloc[0]
        ax = fig.axes[0]
        ax.text(1, row.within_pp / 2, f'{row.within_pp:.2f}'.replace('-', '−'),
                fontsize=8, color='white', ha='center', va='center', fontweight='bold')
        ax.annotate(f'{row.gap_pp:.2f}'.replace('-', '−'), (1, row.gap_pp),
                    xytext=(24, 0), textcoords='offset points', va='center', fontsize=8,
                    color='#111827', fontweight='bold')
        ff=report.read('city_focus_gap_decomposition.csv').query(
            'event_id == "2025-07-14_storm" and group == "fair_fares"').iloc[0]
        fig.axes[1].annotate(signed(ff.gap_pp),(3,ff.gap_pp),xytext=(0,-10),
                             textcoords='offset points',ha='center',va='top',fontsize=8,
                             color='#111827',fontweight='bold')
    if original_name == 'F2_monitoring_and_spatial_sensitivity':
        left, right = fig.axes
        bars = [bar for container in left.containers if isinstance(container, BarContainer)
                for bar in container]
        assert len(left.texts) == len(bars) == 8
        for annotation, bar in zip(left.texts, bars):
            annotation.set_text(f'{bar.get_height():.2f}')
        for collection in right.collections:
            if isinstance(collection, PathCollection):
                xy = np.asarray(collection.get_offsets(), dtype=float).copy()
                group_y = np.round(xy[:, 1])
                xy[:, 1] = group_y + np.sign(xy[:, 1] - group_y) * .085
                collection.set_offsets(xy)
        z=report.read('nested_event_comparison.csv').query(
            'event_id == "2023-09-29_ophelia" and group == "senior_disability" and period == "focus_day"').set_index('layer')
        network=z.loc['A_network','calibration_delta_pp']
        local=z.loc['B_own_monitoring','calibration_delta_pp']
        assert local<0<network
        color='#94A3B8'
        right.plot([local,local],[.89,.5],ls='--',lw=.75,color=color,zorder=0)
        right.plot([network,network],[.11,.5],ls='--',lw=.75,color=color,zorder=0)
        right.annotate('',xy=(network,.5),xytext=(local,.5),
                       arrowprops=dict(arrowstyle='<->',color=color,linewidth=.85,linestyle='--'),zorder=2)
        right.text(-1.65,.60,f'{network-local:.2f} pp reversal',fontsize=8.1,
                   color=report.COLORS[0],fontweight='bold',ha='center',va='bottom')
        right.annotate(signed(local),(local,1),xytext=(0,15),textcoords='offset points',
                       ha='center',va='bottom',fontsize=8,color=report.COLORS[0],fontweight='bold')
        right.annotate(signed(network),(network,0),xytext=(0,-16),textcoords='offset points',
                       ha='center',va='top',fontsize=8,color=report.COLORS[0],fontweight='bold')
    if original_name == 'F3_capture_thresholds':
        # At the smaller manuscript width, these two labels otherwise cross
        # the scenario-band boundary or a plotted confidence boundary.
        for annotation in fig.axes[2].texts:
            if annotation.get_text() == '0.772':
                annotation.set_position((-12, -15))
        for annotation in fig.axes[3].texts:
            if annotation.get_text() == '1.021':
                annotation.set_position((14, 22))
        fig.axes[1].set_ylabel('')
        fig.axes[3].set_ylabel('')
    fig.canvas.draw()

    if '--alignment-audit' in sys.argv:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, json_out=OUTPUT / f'{name}.alignment.json')

    # Save the actual physical page width, independent of the content extent.
    with plt.rc_context({'savefig.bbox': None, 'savefig.pad_inches': 0}):
        fig.savefig(OUTPUT / f'{name}.pdf', facecolor='white')
        fig.savefig(OUTPUT / f'{name}.png', dpi=600, facecolor='white')
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        'font.family': 'Arial', 'font.size': 8.2,
        'axes.titlesize': 9.5, 'axes.titleweight': 'bold', 'axes.labelsize': 8.2,
        'xtick.labelsize': 7.8, 'ytick.labelsize': 7.8, 'legend.fontsize': 7.8,
        'axes.spines.top': True, 'axes.spines.right': True, 'axes.linewidth': .65,
        'legend.handlelength': 1.8, 'legend.columnspacing': 1.1,
        'legend.handletextpad': .5, 'legend.borderaxespad': .3,
        'pdf.fonttype': 42, 'svg.fonttype': 'none', 'savefig.bbox': None,
    })
    # Only the presentation/export hook is replaced; all frozen data and plot
    # construction code remain in the original stage-six report.
    report.save = save_manuscript_figure
    for draw in (report.figure_gap, report.figure_coverage, report.figure_capture, figure_placebo_extended):
        draw()


if __name__ == '__main__':
    main()
