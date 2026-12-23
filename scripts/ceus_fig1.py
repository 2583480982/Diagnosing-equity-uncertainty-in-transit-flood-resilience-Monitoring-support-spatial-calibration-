"""Draw the manuscript's study-area figure from frozen station support and weights."""
from pathlib import Path
import sys

import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from shapely.ops import unary_union


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
FIG = ROOT / 'manuscript' / 'Fig'
SOURCE = FIG / '.source'
EVENTS = ('2023-09-29_ophelia', '2025-07-14_storm')
EXPOSURE = ['qc1000_depth_mm', 'qc1000_wet_minutes', 'rain_mm_h',
            'interrupt_share_twohour', 'delay_share_twohour']
CRS = 'EPSG:2263'


def station_data():
    """Use the exact pre-fare-restriction Stage 6 QC exposure definition."""
    roster = pd.read_parquet(DATA / 'stage1/spatial/station_roster.parquet')
    roster = roster[roster.event_id.eq(EVENTS[0])].copy()
    roster.station_complex_id = roster.station_complex_id.astype(str)
    monitoring = []
    for event in EVENTS:
        panel = pd.read_parquet(DATA / 'stage3/model_panel' / f'{event}.parquet',
                                columns=['station_complex_id', 'phase', 'group', *EXPOSURE])
        qualified = panel[panel.group.eq('regular') & panel.phase.eq('shock')].dropna(subset=EXPOSURE)
        monitoring.append(set(qualified.station_complex_id.astype(str)))
    m23, m25 = monitoring
    assert len(roster) == 424 and roster.station_complex_id.is_unique
    assert (len(m23), len(m25), len(m23 & m25), len(m23 - m25)) == (32, 228, 32, 0)
    assert m23 | m25 <= set(roster.station_complex_id)
    weights = pd.read_parquet(DATA / 'stage5/common_calibration_weights.parquet')
    weights = weights[weights.event_id.eq(EVENTS[0]) & weights.daytype.eq('weekday') &
                      weights.group.eq('senior_disability')].copy()
    weights.station_complex_id = weights.station_complex_id.astype(str)
    stations = roster.merge(weights[['station_complex_id', 'common_support', 'primary']],
                            on='station_complex_id', how='left', validate='one_to_one')
    stations['qc_2023'] = stations.station_complex_id.isin(m23)
    stations['qc_2025'] = stations.station_complex_id.isin(m25)
    stations['weight'] = stations.primary.where(stations.common_support)
    assert stations.weight.notna().sum() == 423 and stations.weight.dropna().between(.2, 5).all()
    assert len(stations[~stations.qc_2025]) == 196
    stations[['station_complex_id', 'station_complex', 'borough', 'latitude', 'longitude',
              'qc_2023', 'qc_2025', 'common_support', 'weight']].to_csv(
        SOURCE / 'fig1_station_source.csv', index=False, encoding='utf-8-sig')
    return gpd.GeoDataFrame(stations, geometry=gpd.points_from_xy(stations.longitude, stations.latitude),
                            crs='EPSG:4326').to_crs(CRS)


def basemap():
    # Official shoreline-clipped NYC DCP and MTA current context layers.
    boroughs = gpd.read_file(SOURCE / 'nyc_borough_boundaries.geojson').to_crs(CRS)
    boroughs = boroughs[boroughs.boroname.ne('Staten Island')].copy()
    boroughs.geometry = boroughs.geometry.make_valid().simplify(20, preserve_topology=True)
    routes = gpd.read_file(SOURCE / 'mta_subway_service_lines.geojson').to_crs(CRS)
    routes = routes[routes.service.ne('SIR')]
    # Dissolve duplicate service-line paths to prevent darkening shared tracks.
    network = gpd.GeoSeries([unary_union(routes.geometry.simplify(20, preserve_topology=True))], crs=CRS)
    return boroughs, network


def draw_basemap(ax, boroughs, network, extent):
    ax.set_facecolor('#EAF2F5')
    boroughs.plot(ax=ax, facecolor='#FCFCFA', edgecolor='#B8C7CE', linewidth=.46, zorder=1)
    network.plot(ax=ax, color='#8CA3AF', linewidth=.46, alpha=.76, zorder=2)
    ax.set(xlim=extent[:2], ylim=extent[2:])
    ax.set_aspect('equal', adjustable='box')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color('#9FAFB6')
        spine.set_linewidth(.6)
    # Labels sit in low-density parts of each borough or adjacent water.
    label_positions = {'Manhattan': (974000, 220000, 'right'), 'Bronx': (1059000, 257500, 'center'),
                       'Queens': (1052800, 211000, 'center'), 'Brooklyn': (970000, 166000, 'right')}
    for name, (x, y, alignment) in label_positions.items():
        ax.text(x, y, name, ha=alignment, va='center', color='#3D5663', fontsize=8.0, zorder=8)


def points(ax, frame, **kwargs):
    return ax.scatter(frame.geometry.x, frame.geometry.y, **kwargs)


def map_scale(ax):
    # EPSG:2263 is in US survey feet. 1 m = 3937/1200 US survey feet.
    x, y = 957000, 140800
    segment = 5000 * (3937 / 1200)
    for i in (0, 1):
        ax.plot([x + i * segment, x + (i + 1) * segment], [y, y],
                color='#17212E' if i == 0 else '#9CA3AF', linewidth=1.6, solid_capstyle='butt', zorder=7, clip_on=False)
    for i, label in enumerate(('0', '5', '10 km')):
        xpos = x + i * segment
        ax.plot([xpos, xpos], [y - 300, y + 300], color='#17212E', lw=.65, zorder=7, clip_on=False)
        ax.text(xpos, y - 1700, label, ha='center', va='top', fontsize=7.2, color='#17212E', zorder=8)
    ax.annotate('', xy=(964000, 267000), xytext=(964000, 257000),
                arrowprops=dict(arrowstyle='-|>', color='#304A59', lw=.95, mutation_scale=9), zorder=8)
    ax.text(964000, 268500, 'N', ha='center', va='bottom', fontsize=8, fontweight='bold', color='#304A59')


def main():
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 8.2, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
                         'ps.fonttype': 42, 'axes.unicode_minus': False, 'savefig.facecolor': 'white'})
    stations = station_data()
    boroughs, network = basemap()
    extent = (950000, 1078000, 134000, 278000)
    fig = plt.figure(figsize=(190 / 25.4, 110 / 25.4), facecolor='white')
    grid = fig.add_gridspec(1, 2, left=.024, right=.976, bottom=.083, top=.935, wspace=.043)
    ax1, ax2 = [fig.add_subplot(grid[0, i]) for i in range(2)]
    for ax in (ax1, ax2):
        draw_basemap(ax, boroughs, network, extent)

    neither = stations[~stations.qc_2025]
    new = stations[stations.qc_2025 & ~stations.qc_2023]
    common = stations[stations.qc_2023]
    gray,blue,orange='#A7B4BB','#367B9C','#D58B41'
    points(ax1, neither, c=gray, s=7, alpha=.84, linewidths=0, zorder=3)
    points(ax1, new, c=blue, s=10.8, alpha=.94, edgecolors='white', linewidths=.26, zorder=4)
    points(ax1, common, c=orange, s=22, edgecolors='#FFFFFF', linewidths=.45, zorder=6)
    map_scale(ax1)

    valid = stations[stations.weight.notna()]
    omitted = stations[stations.weight.isna()]
    norm = TwoSlopeNorm(vmin=np.log2(.2), vcenter=0, vmax=np.log2(5))
    colors = LinearSegmentedColormap.from_list('calibration_weights', [
        (0.0,'#214F73'),(.28,'#6598B3'),(.5,'#F8F6F1'),(.72,'#DA925A'),(1.0,'#913723')])
    points(ax2, valid, c=np.log2(valid.weight), cmap=colors, norm=norm,
           s=12.0, edgecolors='#788A94', linewidths=.22, zorder=4)
    points(ax2, omitted, marker='x', c='#596771', s=21, linewidths=.9, zorder=5)
    points(ax2, common, facecolors='none', edgecolors='#1F343F', linewidths=.61, s=29, zorder=6)

    # Place the headings by the final map axes, keeping both map extents identical.
    fig.canvas.draw()
    for ax, key, heading in [(ax1, '(a)', 'QC monitoring coverage, 2023–2025'),
                            (ax2, '(b)', '2023 SD weekday calibration weights')]:
        box = ax.get_position()
        fig.text(box.x0, .975, key, fontsize=10.4, fontweight='bold', va='center')
        fig.text(box.x0+.035, .975, heading, fontsize=9.3, fontweight='bold', va='center')

    handles_a = [Line2D([], [], marker='o', linestyle='none', markerfacecolor=gray,
                        markeredgecolor='none', markersize=4.3,label='Neither (196)'),
                 Line2D([], [], marker='o', linestyle='none', markerfacecolor=blue,
                        markeredgecolor='white', markeredgewidth=.25, markersize=5.0,label='2025 only (196)'),
                 Line2D([], [], marker='o', linestyle='none', markerfacecolor=orange,
                        markeredgecolor='white', markeredgewidth=.35, markersize=6.0,label='Both (32)')]
    center_a=(ax1.get_position().x0+ax1.get_position().x1)/2
    center_b=(ax2.get_position().x0+ax2.get_position().x1)/2
    fig.legend(handles=handles_a, loc='center', bbox_to_anchor=(center_a,.040), ncol=3,
               fontsize=7.6, frameon=False, handletextpad=.30, columnspacing=.75, borderaxespad=0)
    ax1.text(.97,.035,'2023: 32 → 2025: 228\nmonitored stations',transform=ax1.transAxes,
             fontsize=7.4,color='#304A59',ha='right',va='bottom',fontweight='bold',linespacing=1.1,zorder=9)

    # Inset the scale in the open water below the Rockaway peninsula.
    map_box = ax2.get_position()
    scale_left = map_box.x0 + .63 * map_box.width
    scale_width = .34 * map_box.width
    scale_bottom = map_box.y0 + .043 * map_box.height
    scale_height = .019 * map_box.height
    color_ax = fig.add_axes([scale_left, scale_bottom, scale_width, scale_height])
    color_bar = fig.colorbar(plt.cm.ScalarMappable(cmap=colors, norm=norm), cax=color_ax,
                            orientation='horizontal', ticks=np.log2([.2,.5,1,2,5]))
    color_bar.set_ticklabels(['0.2','0.5','1.0','2.0','5.0'])
    color_bar.ax.tick_params(labelsize=6.7, length=1.8, pad=1)
    color_bar.outline.set_linewidth(.45)
    fig.text(scale_left, scale_bottom+scale_height+.003, 'Downweight', fontsize=6.5,
             color='#325F87', va='bottom')
    fig.text(scale_left+scale_width, scale_bottom+scale_height+.003, 'Upweight', fontsize=6.5,
             color='#A05C31', va='bottom', ha='right')
    handles_b = [Line2D([], [], marker='o', linestyle='none', markerfacecolor='none',
                        markeredgecolor='#1F343F', markeredgewidth=.61, markersize=5.5,
                        label='2023 QC (32)'),
                 Line2D([], [], marker='x', linestyle='none', color='#6B7280', markersize=4.6,
                        label='Below support (1)')]
    fig.legend(handles=handles_b, loc='center', bbox_to_anchor=(center_b,.040), fontsize=7.4,
               ncol=2, columnspacing=1.0, frameon=False, handletextpad=.4, borderaxespad=0)

    fig.canvas.draw()
    # Numerically verify the final rendered map rectangles share extent and physical scale.
    renderer = fig.canvas.get_renderer()
    b1, b2 = [ax.get_window_extent(renderer).transformed(fig.dpi_scale_trans.inverted()) for ax in (ax1, ax2)]
    np.testing.assert_allclose([b1.width,b1.height,b1.y0], [b2.width,b2.height,b2.y0], atol=1e-8)
    if '--alignment-audit' in sys.argv:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, axes=[ax1,ax2], panel_ids=['a','b'], row_groups=[['a','b']],
                                           json_out=SOURCE/'fig1_alignment_audit.json')
    stem = FIG / 'Fig1_study_area_monitoring_weights'
    fig.savefig(stem.with_suffix('.pdf'))
    fig.savefig(SOURCE / 'fig1_editable.svg')
    fig.savefig(stem.with_suffix('.png'), dpi=600)
    plt.close(fig)


if __name__ == '__main__':
    main()
