"""Readable frozen-field views from canonical manifests and existing artifacts.

Select a declared seed/checkpoint before looking at outcomes. This adapter
reuses field discovery and graph rendering, preserves reset boundaries, and
writes vector originals plus a machine-readable source/scale manifest.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hpc_runs.intrmotiv_study import load_study
from hpc_runs.intrmotiv_study.spatial import (
    _figure_runtime, overlay_geometry_walls, render_graph_outcomes,
)
from hpc_runs.intrmotiv_study.spatial_contract import SpatialBounds


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def selected_rows(study, rows, seed, target):
    runs={run.name:run for run in study.expand_runs() if run.seed==seed}
    if not runs or target not in study.telemetry['target_frames']:
        raise ValueError('Seed and target must be declared in the study')
    selected=[]
    for row in rows:
        if int(row['seed'])!=seed or int(row['target_frames'])!=target:
            continue
        name=Path(row['run_dir']).name.removeprefix('00_')
        if name not in runs or runs[name].condition!=row['condition']:
            raise ValueError('Selected field identity differs from StudySpec')
        selected.append(row)
    if len(selected)!=len(runs) or len({row['condition'] for row in selected})!=len(runs):
        raise ValueError('Require every declared condition exactly once at the selected seed/age')
    order={run.condition:index for index,run in enumerate(runs.values())}
    return sorted(selected,key=lambda row:order[row['condition']])


def frozen_segments(pose):
    """Native field CSV segments are grouped by agent and episode, never joined."""
    required={'x','y','agent','num_traj','frame'}
    if not required.issubset(pose.columns) or pose.empty:
        raise ValueError('Frozen trajectories require nonempty reset-aware pose rows')
    if not np.isfinite(pose[['x','y']].to_numpy()).all():
        raise ValueError('Frozen positions must be finite')
    segments=[]
    for _,group in pose.groupby(['agent','num_traj'],sort=False):
        group=group.sort_values('frame',kind='stable')
        if group['frame'].duplicated().any():
            raise ValueError('Duplicate decision within a frozen trajectory segment')
        segments.append(group[['x','y']].to_numpy())
    return segments


def save(fig, stem, plt):
    files=[]
    for suffix in ('svg','pdf','png'):
        path=stem.with_suffix('.'+suffix)
        fig.savefig(path,dpi=150,bbox_inches='tight',facecolor='white')
        files.append(str(path))
    plt.close(fig)
    return files


def overlay_archived_walls(ax, data, bounds):
    """Use certified world-cell coordinates, without stretching to field bounds."""
    if 'certified_geometry' not in data:
        overlay_geometry_walls(ax,data,bounds)
        return
    from matplotlib.patches import Rectangle
    geometry=data['certified_geometry']
    grid=np.array([list(line) for line in geometry['entity_layer'].splitlines()])
    cell=float(geometry['cell_size'])
    for row,column in np.argwhere(grid=='*'):
        ax.add_patch(Rectangle((column*cell,(len(grid)-1-row)*cell),cell,cell,
                              facecolor='#202020',edgecolor='none',zorder=2))


def render_fields(rows, artifacts, output):
    plt=_figure_runtime()
    plt.rcParams.update({'font.size':20,'axes.titlesize':20,'axes.labelsize':20,'xtick.labelsize':20,
                         'ytick.labelsize':20,'figure.titlesize':22,'svg.fonttype':'none'})
    scales={key:max(float(np.nanmax(np.abs(data[key]))) for data in artifacts)
            for key in ('rate_maps','pre_threshold_rate_maps')}
    outputs=[]
    for row,data in zip(rows,artifacts):
        bounds=SpatialBounds(*data['bounds'].tolist())
        extent=(bounds.x_min,bounds.x_max,bounds.y_min,bounds.y_max)
        mask=data['occupancy'].T<=0
        label=row['condition']
        for key in scales:
            signed=key=='pre_threshold_rate_maps'
            cmap=plt.get_cmap('RdBu_r' if signed else 'viridis').copy();cmap.set_bad('#dddddd')
            limit=scales[key] or 1.0
            for start in range(0,data[key].shape[2],4):
                fig,axes=plt.subplots(2,2,figsize=(7,7.8),layout='constrained')
                image=None
                for ax,unit in zip(axes.flat,range(start,min(start+4,data[key].shape[2]))):
                    image=ax.imshow(np.ma.array(data[key][:,:,unit].T,mask=mask),origin='lower',extent=extent,
                        cmap=cmap,vmin=-limit if signed else 0,vmax=limit,interpolation='nearest')
                    overlay_archived_walls(ax,data,bounds)
                    silent=not signed and not bool(data['active_fraction'][unit]>0)
                    ax.set(title=f'DG {unit}'+(' · silent' if silent else ''),xticks=[bounds.x_min,bounds.x_max],
                           yticks=[bounds.y_min,bounds.y_max],aspect='equal',xlim=extent[:2],ylim=extent[2:])
                for ax in axes.flat[min(4,data[key].shape[2]-start):]:ax.set_visible(False)
                fig.colorbar(image,ax=list(axes.flat),orientation='horizontal',shrink=.8,
                    label='Mean pre-threshold logit' if signed else 'Mean DG activity')
                fig.suptitle(label+f' · seed {row["seed"]}\n'+('Pre-threshold' if signed else 'Post-threshold'))
                fig.supxlabel('x (DMLab units)');fig.supylabel('y (DMLab units)')
                outputs.extend(save(fig,output/f'{label}_{key}_{start:02d}',plt))
        segments=frozen_segments(data['pose_frame'])
        fig,ax=plt.subplots(figsize=(7,7),layout='constrained')
        ax.set_facecolor('#eeeeee');overlay_archived_walls(ax,data,bounds)
        for segment in segments:
            ax.plot(segment[:,0],segment[:,1],color='#0072B2',lw=.8,alpha=.5)
            ax.scatter(*segment[0],color='#009E73',marker='o',s=30,zorder=3)
            ax.scatter(*segment[-1],color='#D55E00',marker='x',s=35,zorder=3)
        ax.set(xlim=extent[:2],ylim=extent[2:],aspect='equal',xlabel='x (DMLab units)',ylabel='y (DMLab units)',
            title=f'{label} · seed {row["seed"]}\n{len(segments)} episode segments')
        outputs.extend(save(fig,output/f'{label}_trajectory',plt))
        # Stored confidence is hit evidence, distinct from physical arrivals and
        # from the Beta-smoothed reliability used by the graph admission rule.
        outputs.extend(str(path) for path in render_graph_outcomes(data['control_attempts'],data['control_edge_confidence'],
            output/f'{label}_stored_graph',title=f'{label} · stored graph',
            ratio_label='Stored hit evidence / attempts',figure_scale=.65,formats=('svg','pdf','png'),png_dpi=150))
        plt.rcParams.update({'font.size':20,'axes.titlesize':20,'axes.labelsize':20,'xtick.labelsize':20,
                             'ytick.labelsize':20,'figure.titlesize':22,'svg.fonttype':'none'})
    return outputs,scales


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--input-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=99)
    parser.add_argument('--target-frames',type=int,required=True)
    args=parser.parse_args()
    from sf_working_directories.IntrMotiv.evaluation.analyze_place_field_manifest import artifact_for_suffix
    study=load_study(args.study)
    rows=selected_rows(study,list(csv.DictReader(args.manifest.open(),delimiter='\t')),args.seed,args.target_frames)
    artifacts=[];sources=[]
    for row in rows:
        path=artifact_for_suffix(args.input_dir/'raw',row['label_suffix'])
        with np.load(path,allow_pickle=False) as archive:data={key:archive[key] for key in archive.files}
        if str(data['checkpoint'])!=row['checkpoint']:raise ValueError('Frozen artifact checkpoint differs from manifest')
        pose=path.with_name('pose.csv');data['pose_frame']=pd.read_csv(pose)
        sidecar=args.input_dir/'sensory'/row['label_suffix']/'physical_strata.json'
        certified=json.loads(sidecar.read_text())
        if certified['geometry_pose_validation']!='all recorded centers occupy archived floor cells':
            raise ValueError('Uncertified archived geometry')
        from sf_working_directories.IntrMotiv.evaluation.physical_prediction_strata import wall_clearance
        wall_clearance(data['pose_frame'][['x','y']].to_numpy(),certified['geometry'])
        data['certified_geometry']=certified['geometry']
        artifacts.append(data);sources.append(dict(condition=row['condition'],artifact=str(path),sha256=digest(path),
            pose=str(pose),pose_sha256=digest(pose),geometry_sidecar=str(sidecar),geometry_sidecar_sha256=digest(sidecar),checkpoint=row['checkpoint']))
    if any(not np.array_equal(data['bounds'],artifacts[0]['bounds']) for data in artifacts):
        raise ValueError('Shared comparison requires identical world bounds')
    args.output_dir.mkdir(parents=True,exist_ok=False)
    outputs,scales=render_fields(rows,artifacts,args.output_dir)
    import matplotlib
    from matplotlib import font_manager
    metadata=dict(**study.provenance(),font=font_manager.findfont('DejaVu Sans',fallback_to_default=False),
        matplotlib_version=matplotlib.__version__,numpy_version=np.__version__,selection=dict(seed=args.seed,target_frames=args.target_frames),sources=sources,
        shared_scale_limits=scales,outputs=outputs,renderer_sha256=digest(__file__),
        maps='Existing occupancy-corrected means; no smoothing; shared absolute scale across selected conditions; gray unvisited, black walls.',
        trajectories='Every recorded episode; no joins across resets; green circles starts, orange crosses ends.',
        interpretation='Fixed DG functions; own-policy sampling differences do not demonstrate DG plasticity. Stored graph hits are not physical arrivals.')
    (args.output_dir/'figure_manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__=='__main__':main()
