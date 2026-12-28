# -*- coding: utf-8 -*-
"""
Created on 2026-08-26
"""
# Step 2b: terrain shadow cost per granule and month, from steps 1b and 2.
import numpy as np
import pandas as pd
import os
import hls_setup as cfg  # import before geopandas
import geopandas as gpd
import hls_terrain as terrain
import matplotlib
matplotlib.use('Agg')  # no display windows
import matplotlib.pyplot as plt

########## code parameters
shade_thresholds=[0.10,0.25,0.50]  # shaded fractions to count
report_threshold=0.25  # threshold for the monthly breakdown and plots

Reach_gpkg=os.path.join(cfg.Reach_folder,'Reach_polygons.gpkg')
Inventory_all=os.path.join(cfg.Inventory_folder,'HLS_granule_inventory.csv')
Curve_csv=os.path.join(cfg.Horizon_folder,'Terrain_shadow_curves.csv')
Plot_folder=os.path.join(cfg.Processed_data_folder,'Diagnostics')
os.makedirs(Plot_folder,exist_ok=True)
Impact_csv=os.path.join(cfg.Horizon_folder,'Shadow_impact_by_month.csv')
Granule_csv=os.path.join(cfg.Horizon_folder,'Shadow_impact_by_granule.csv')

for path,who in ((Inventory_all,'02_HLS_search.py'),(Curve_csv,'01b_Terrain_horizon.py')):
    if not os.path.exists(path):
        raise SystemExit('missing '+path+'\nrun '+who+' first')

gdf=gpd.read_file(Reach_gpkg,layer='reach_polygons')
# one lat/long per reach
centroids={r['site']:(r.geometry.centroid.y,r.geometry.centroid.x) for _,r in gdf.iterrows()}

curves=pd.read_csv(Curve_csv)
inv=pd.read_csv(Inventory_all)
inv=inv[inv['use']]
if 'primary' in inv.columns:
    inv=inv[inv['primary']]  # primary granules only
inv['datetime']=pd.to_datetime(inv['datetime'],format='mixed',utc=True)


def shaded_lookup(site_curves,elev,azim):
    """Shaded fraction per (elevation, azimuth) pair from the step 1b curves."""
    pivot=site_curves.pivot_table(index='sun_elevation',columns='azimuth',values='shaded_fraction')
    grid_elev=pivot.index.values.astype('float64')
    grid_azim=pivot.columns.values.astype('float64')
    values=pivot.values  # (elevation, azimuth)

    # nearest azimuth, on a circle
    diff=np.abs((azim[:,None]-grid_azim[None,:]+180.0)%360.0-180.0)
    col=np.argmin(diff,axis=1)

    out=np.empty(len(elev),dtype='float64')
    for j in np.unique(col):  # one interpolation per azimuth column
        sel=col==j
        out[sel]=np.interp(elev[sel],grid_elev,values[:,j],left=1.0,right=0.0)
    # below the grid: shaded; above: clear
    out[elev<=0]=1.0  # sun below the horizon
    return out


rows=[]
for site,group in inv.groupby('site',sort=False):
    if site not in centroids:
        continue
    site_curves=curves[curves['site']==site]
    if site_curves.empty:
        print(site+': no horizon curves, run 01b_Terrain_horizon.py for it')
        continue

    lat,lon=centroids[site]
    elev,azim=terrain.solar_position(group['datetime'],lat,lon)
    shaded=shaded_lookup(site_curves,elev,azim)

    part=pd.DataFrame({'site':site,'comid':group['comid'].values,
                       'granule':group['granule'].values,'product':group['product'].values,
                       'datetime':group['datetime'].values,
                       'month':group['datetime'].dt.month.values,
                       'sun_elevation':np.round(elev,2),'sun_azimuth':np.round(azim,2),
                       'shaded_fraction':np.round(shaded,4)})
    rows.append(part)

if not rows:
    raise SystemExit('no reaches had both an inventory and a horizon')

df=pd.concat(rows,ignore_index=True)
df.to_csv(Granule_csv,index=False)

########## per-reach summary
print('Terrain shadow over the granules step 3 would actually read\n')
head=[]
for site,g in df.groupby('site'):
    row={'site':site,'n_granules':len(g),
         'median_sun_elev':round(float(g['sun_elevation'].median()),1),
         'mean_shaded':round(float(g['shaded_fraction'].mean()),3)}
    for thr in shade_thresholds:
        n=int((g['shaded_fraction']>thr).sum())
        row['n_over_'+str(int(thr*100))+'pct']=n
        row['pct_over_'+str(int(thr*100))+'pct']=round(100.0*n/len(g),1)
    head.append(row)
head=pd.DataFrame(head).sort_values('mean_shaded',ascending=False)
print(head.to_string(index=False))

########## monthly breakdown
month=(df.assign(affected=df['shaded_fraction']>report_threshold)
       .groupby(['site','month'])
       .agg(n=('granule','size'),n_affected=('affected','sum'),
            mean_shaded=('shaded_fraction','mean'),
            median_sun_elev=('sun_elevation','median'))
       .reset_index())
month['pct_affected']=(100.0*month['n_affected']/month['n']).round(1)
month.to_csv(Impact_csv,index=False)

print('\nPercent of granules more than '+str(int(report_threshold*100))+'% shaded, by month:\n')
table=month.pivot_table(index='site',columns='month',values='pct_affected').round(0)
table.columns=[pd.Timestamp(2020,m,1).strftime('%b') for m in table.columns]
print(table.fillna(0).to_string())

########## plots
for site,g in df.groupby('site'):
    m=month[month['site']==site].sort_values('month')
    fig,axes=plt.subplots(1,2,figsize=(12,4.2))
    fig.suptitle(site+'  -  terrain shadow over '+str(len(g))+' granules')

    ax=axes[0]
    ax.bar(m['month'],m['n'],color='0.8',label='all granules')
    ax.bar(m['month'],m['n_affected'],color='tab:red',
           label='>'+str(int(report_threshold*100))+'% shaded')
    ax.set_xticks(range(1,13))
    ax.set_xticklabels([pd.Timestamp(2020,i,1).strftime('%b') for i in range(1,13)],fontsize=7)
    ax.set_ylabel('granules'); ax.legend(fontsize=8)
    ax.set_title('how many observations shadow costs, by month',fontsize=9)

    ax=axes[1]
    sc=ax.scatter(g['datetime'].dt.dayofyear,g['sun_elevation'],c=g['shaded_fraction'],
                  cmap='magma_r',s=5,vmin=0,vmax=1)
    ax.set_xlabel('day of year'); ax.set_ylabel('solar elevation at acquisition (degrees)')
    ax.set_title('every granule, colored by shaded fraction',fontsize=9)
    fig.colorbar(sc,ax=ax,label='fraction of reach shaded')
    fig.tight_layout()
    fig.savefig(os.path.join(Plot_folder,str(site)+'_shadow_impact.png'),dpi=110)
    plt.close(fig)

print('\nwrote per granule shadow -> '+Granule_csv)
print('wrote per month summary -> '+Impact_csv)
print('wrote plots -> '+Plot_folder)
