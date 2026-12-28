# -*- coding: utf-8 -*-
"""
Created on 2026-08-26
"""
# Step 1b (optional): terrain horizons and shadow curves for each reach from 3DEP.
import numpy as np 
import pandas as pd
import os
import sys
import time
import hls_setup as cfg  # import before geopandas
import geopandas as gpd
from rasterio.features import rasterize
import hls_terrain as terrain
import matplotlib
matplotlib.use('Agg')  # no display windows
import matplotlib.pyplot as plt

########## code parameters
dem_buffer_m=3000  # m of DEM beyond the reach
clear_threshold=0.05  # shaded fraction counted as clear
elevations=np.arange(2.5,87.5,2.5)  # solar elevations for the shadow curves
overwrite=False  # True rebuilds cached horizons

Reach_gpkg=os.path.join(cfg.Reach_folder,'Reach_polygons.gpkg')
Horizon_folder=cfg.Horizon_folder
Plot_folder=os.path.join(os.path.dirname(Horizon_folder),'Diagnostics')
os.makedirs(Horizon_folder,exist_ok=True)
os.makedirs(Plot_folder,exist_ok=True)
Curve_csv=os.path.join(Horizon_folder,'Terrain_shadow_curves.csv')
Critical_csv=os.path.join(Horizon_folder,'Terrain_critical_elevation.csv')

if not os.path.exists(Reach_gpkg):
    raise SystemExit('no reach polygons at '+Reach_gpkg+'\nrun 01_Reach_polygons.py first')

gdf_reach=gpd.read_file(Reach_gpkg,layer='reach_polygons')
only_sites=sys.argv[1:]
if only_sites:
    gdf_reach=gdf_reach[gdf_reach['site'].isin(only_sites)]

curves=[]; criticals=[]
for _,reach in gdf_reach.iterrows():
    site=str(reach['site']); comid=int(reach['comid'])
    npz_path=os.path.join(Horizon_folder,site+'_horizon.npz')
    dem_path=os.path.join(cfg.Dem_folder,site+'_dem30.tif')

    if os.path.exists(npz_path) and not overwrite:
        print(site+': horizon already cached, loading')
        stack,azimuths,dem_transform,dem_crs=terrain.load_horizon(npz_path)
    else:
        t0=time.time()
        bundle=terrain.get_dem(reach.geometry,dem_path,buffer_m=dem_buffer_m,
                               geo_crs=cfg.Nhd_projection,metric_crs=cfg.Projection)
        if bundle is None:
            print(site+': no 3DEP DEM available, skipping')
            continue
        dem,dem_transform,dem_crs=bundle
        print(site+': DEM '+str(dem.shape)+', relief '
              +'{:.0f}'.format(np.nanmax(dem)-np.nanmin(dem))+' m, building horizon')
        stack,azimuths=terrain.build_horizon_stack(dem,dem_transform)
        terrain.save_horizon(npz_path,stack,azimuths,dem_transform,dem_crs)
        print('   '+str(len(azimuths))+' azimuths in '+'{:.1f}'.format(time.time()-t0)+'s -> '
              +npz_path)

    # reach mask on the DEM grid
    poly_local=gpd.GeoSeries([reach.geometry],crs=cfg.Nhd_projection).to_crs(dem_crs).iloc[0]
    poly_mask=rasterize([(poly_local,1)],out_shape=stack.shape[1:],transform=dem_transform,
                        fill=0,dtype='uint8',all_touched=True).astype(bool)
    if not poly_mask.any():
        print(site+': reach did not land on the DEM grid, skipping')
        continue

    # shaded fraction for every sun bearing
    grid=np.array([terrain.shadow_fraction_curve(stack,azimuths,poly_mask,elevations,a)
                   for a in azimuths])
    for i,a in enumerate(azimuths):
        clear=elevations[grid[i]<clear_threshold]
        crit=float(clear.min()) if clear.size else float(elevations.max())
        criticals.append({'site':site,'comid':comid,'azimuth':float(a),
                          'critical_elevation':crit,
                          'shaded_at_20deg':float(grid[i][np.argmin(abs(elevations-20))]),
                          'shaded_at_40deg':float(grid[i][np.argmin(abs(elevations-40))])})
        for j,e in enumerate(elevations):
            curves.append({'site':site,'comid':comid,'azimuth':float(a),
                           'sun_elevation':float(e),'shaded_fraction':float(grid[i,j])})

    worst=max(criticals[-len(azimuths):],key=lambda r:r['critical_elevation'])
    best=min(criticals[-len(azimuths):],key=lambda r:r['critical_elevation'])
    print(site+': clears at '+'{:.1f}'.format(best['critical_elevation'])+' deg from azimuth '
          +'{:.0f}'.format(best['azimuth'])+', needs '
          +'{:.1f}'.format(worst['critical_elevation'])+' deg from azimuth '
          +'{:.0f}'.format(worst['azimuth']))

    # polar plot of the critical elevation
    fig=plt.figure(figsize=(11,4.6))
    ax=fig.add_subplot(1,2,1,projection='polar')
    ax.set_theta_zero_location('N'); ax.set_theta_direction(-1)  # compass convention
    crit_by_az=[r['critical_elevation'] for r in criticals[-len(azimuths):]]
    theta=np.deg2rad(np.append(azimuths,azimuths[0]))
    ax.plot(theta,np.append(crit_by_az,crit_by_az[0]),color='tab:red')
    ax.fill(theta,np.append(crit_by_az,crit_by_az[0]),color='tab:red',alpha=0.2)
    ax.set_title('solar elevation needed to clear\nthe terrain, by sun azimuth',fontsize=9)

    ax2=fig.add_subplot(1,2,2)
    mesh=ax2.pcolormesh(azimuths,elevations,grid.T,cmap='magma_r',vmin=0,vmax=1,shading='auto')
    ax2.set_xlabel('sun azimuth (degrees)'); ax2.set_ylabel('solar elevation (degrees)')
    ax2.set_title('shaded fraction of the reach',fontsize=9)
    fig.colorbar(mesh,ax=ax2,label='fraction shaded')
    fig.suptitle(site+'  (comid '+str(comid)+')')
    fig.tight_layout()
    path=os.path.join(Plot_folder,site+'_terrain_shadow.png')
    fig.savefig(path,dpi=110); plt.close(fig)

if curves:
    pd.DataFrame(curves).to_csv(Curve_csv,index=False)
    pd.DataFrame(criticals).to_csv(Critical_csv,index=False)
    print('\nwrote shadow curves -> '+Curve_csv)
    print('wrote critical elevations -> '+Critical_csv)
    print('step 3 will use the cached horizons automatically when use_terrain_shadow is True')
