# -*- coding: utf-8 -*-
"""
Created on 2026-08-26
"""
# Plots reflectance and water pixel count against solar elevation per reach.
import numpy as np
import pandas as pd
import os
import hls_setup as cfg
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

########## parameters
elev_bin=5.0 # solar elevation bin width, degrees
min_per_bin=5 # minimum observations to plot a bin
candidate_cut=25.0 # reference line, degrees
plot_bands=['Blue','Green','Red','Nir']

Plot_folder=os.path.join(cfg.Processed_data_folder,'Diagnostics')
os.makedirs(Plot_folder,exist_ok=True)
Table_out=os.path.join(Plot_folder,'Sun_elevation_bins.csv')

if not os.path.exists(cfg.Stacked_feather):
    raise SystemExit('no stacked output at '+cfg.Stacked_feather+'\nrun 04_Stack_output.py first')

df=pd.read_feather(cfg.Stacked_feather)
# clear observations with water only
df=df[(df['n_water']>=10)&(df['frac_clear']>=0.5)&np.isfinite(df['sun_elevation'])].copy()
if df.empty:
    raise SystemExit('no clear water observations to diagnose')

df['elev_bin']=(df['sun_elevation']//elev_bin)*elev_bin+elev_bin/2.0
df['doy']=pd.to_datetime(df['date']).dt.dayofyear

tables=[]
for (comid,site),g in df.groupby(['comid','site']):
    binned=(g.groupby('elev_bin')
            .agg(n=('Red','size'),
                 **{b:(b,'median') for b in cfg.reflectance_bands},
                 n_water=('n_water','median'))
            .reset_index())
    binned=binned[binned['n']>=min_per_bin]
    if len(binned)<3:
        print(str(site)+': too few solar elevation bins to plot')
        continue
    binned.insert(0,'site',site); binned.insert(0,'comid',comid)
    tables.append(binned)

    fig,axes=plt.subplots(1,3,figsize=(15,4.2))
    fig.suptitle(str(site)+'  (comid '+str(comid)+')  n='+str(len(g))+' clear water observations')

    ax=axes[0]
    for band in plot_bands:
        ax.plot(binned['elev_bin'],binned[band],marker='o',ms=4,label=band)
    ax.axvline(candidate_cut,color='k',ls='--',lw=1)
    ax.set_xlabel('solar elevation (degrees)'); ax.set_ylabel('median reflectance over water')
    ax.set_title('all bands bending down together = shadow'); ax.legend(fontsize=8)

    ax=axes[1]
    ax.plot(binned['elev_bin'],binned['n_water'],marker='o',ms=4,color='tab:blue')
    ax.axvline(candidate_cut,color='k',ls='--',lw=1)
    ax.set_xlabel('solar elevation (degrees)'); ax.set_ylabel('median water pixels detected')
    ax.set_title('water detection usually fails first')

    ax=axes[2]
    ax.scatter(g['doy'],g['sun_elevation'],s=4,alpha=0.35,color='tab:orange')
    ax.axhline(candidate_cut,color='k',ls='--',lw=1)
    lost=int((g['sun_elevation']<candidate_cut).sum())
    ax.set_xlabel('day of year'); ax.set_ylabel('solar elevation (degrees)')
    ax.set_title('cut at '+str(candidate_cut)+' deg costs '+str(lost)+' of '+str(len(g))
                 +' ('+'{:.0f}'.format(100*lost/len(g))+'%)')

    fig.tight_layout()
    path=os.path.join(Plot_folder,str(site)+'_sun_elevation.png')
    fig.savefig(path,dpi=110); plt.close(fig)
    print(str(site)+': wrote '+path)

if tables:
    pd.concat(tables,ignore_index=True).to_csv(Table_out,index=False)
    print('\nwrote binned medians -> '+Table_out)
print('read the first panel of each plot, then set min_sun_elevation in 04_Stack_output.py')
