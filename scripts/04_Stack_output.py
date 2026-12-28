# -*- coding: utf-8 -*-
"""
Created on 2026-08-26
"""
# Stacks the per-tile band tables from step 3, adds derived features and quality flags.
import numpy as np
import pandas as pd
import os
import glob

import hls_setup as cfg
import hls_masks as masks

########## parameters
# good_obs thresholds
min_water_pixels=10 # minimum water pixels
min_frac_clear=0.5 # minimum clear fraction of the reach
max_aerosol_high_frac=0.5 # maximum share of water pixels at high aerosol
min_sun_elevation=25.0 # degrees
max_neg_fraction=0.2 # maximum share of water pixels with negative reflectance
neg_check_bands=['Red','Green','Nir'] # bands checked for negative reflectance
# flag thresholds, not in good_obs
max_frac_swir_bright=0.5 # share of water pixels bright in Swir1
max_frac_terrain_shadow=0.3 # modeled shaded share of the water, needs step 1b

Summary_csv=os.path.join(os.path.dirname(cfg.Stacked_feather),'HLS_stack_summary.csv')

paths=sorted(glob.glob(os.path.join(cfg.Bands_folder,'*_HLS.feather')))
if not paths:
    raise SystemExit('no per reach outputs in '+cfg.Bands_folder+'\nrun 03_HLS_extract.py first')

frames=[]
for path in paths:
    df=pd.read_feather(path)
    frames.append(df)
    print(os.path.basename(path)+': '+str(len(df))+' observations')

df_all=pd.concat(frames,ignore_index=True)
df_all['datetime']=pd.to_datetime(df_all['datetime'],format='mixed',utc=True)
df_all['date']=pd.to_datetime(df_all['date'])
df_all=df_all.sort_values(['comid','datetime','tile']).reset_index(drop=True)

########## derived color features
# computed from the reach medians
bands={b:df_all[b] for b in cfg.reflectance_bands}
for name,values in masks.band_ratios(bands).items():
    df_all['r_'+name]=values
for name,values in masks.water_indices(bands).items():
    df_all[name]=values
for name,values in masks.sediment_indices(bands).items():
    df_all[name]=values
for name,values in masks.chromaticity(bands).items():
    df_all[name]=values
# null color where a visible band is negative
visible_ok=(df_all['Red']>0)&(df_all['Green']>0)&(df_all['Blue']>0)
for name in ('chroma_x','chroma_y','hue_angle','chroma_saturation','chroma_brightness'):
    df_all.loc[~visible_ok,name]=np.nan
measured=df_all['n_water']>0
n_negative=int((measured&~visible_ok).sum())
n_no_water=int((~measured).sum())
print('added '+str(len(masks.band_ratios(bands))+len(masks.water_indices(bands))
                   +len(masks.sediment_indices(bands))+5)+' derived color features')
print('  '+str(n_negative)+' of the '+str(int(measured.sum()))+' rows that measured water have a '
      'negative visible band and get null color ('
      +'{:.1f}'.format(100.0*n_negative/max(int(measured.sum()),1))+'%)')
print('  '+str(n_no_water)+' rows found no water at all, so their bands are null to begin with')

########## quality flags
# worst negative-pixel fraction across the checked bands
neg_frac=pd.Series(0.0,index=df_all.index)
water_n=df_all['n_water'].replace(0,np.nan)
for band in neg_check_bands:
    neg_frac=np.maximum(neg_frac,df_all['neg_'+band]/water_n)
df_all['worst_neg_frac']=neg_frac

df_all['good_obs']=((df_all['n_water']>=min_water_pixels)
                    &(df_all['frac_clear']>=min_frac_clear)
                    &(df_all['sun_elevation']>=min_sun_elevation)
                    &(df_all['aerosol_high_frac'].fillna(1.0)<=max_aerosol_high_frac)
                    &(df_all['worst_neg_frac']<=max_neg_fraction)
                    &np.isfinite(df_all['Red']))

df_all['low_sun']=df_all['sun_elevation']<min_sun_elevation
df_all['month']=df_all['datetime'].dt.month

# flags kept out of good_obs
df_all['optically_shallow']=df_all['frac_swir_bright']>max_frac_swir_bright
conn_on=df_all['connected_applied'].astype(bool).any() # False while connectivity is off
df_all['connectivity_failed']=(conn_on&(~df_all['connected_applied'].astype(bool))
                               &(df_all['n_water_raw']>0))
if 'frac_water_terrain_shadow' in df_all.columns:
    df_all['terrain_shaded']=df_all['frac_water_terrain_shadow']>max_frac_terrain_shadow
else:
    df_all['terrain_shaded']=False

# repeat views of one overpass from overlapping tiles
df_all['overpass']=df_all['datetime'].dt.floor('1min')
dup_key=['comid','overpass','product']
df_all['duplicate_overpass']=df_all.duplicated(dup_key,keep=False)
# keep the view with the most clear and water pixels
best=(df_all.sort_values(['n_clear','n_water'],ascending=False)
      .groupby(dup_key,observed=True).head(1).index)
df_all['best_of_overpass']=df_all.index.isin(best)
n_dup=int((~df_all['best_of_overpass']).sum())
if n_dup:
    print('\n'+str(n_dup)+' rows are redundant views of an overpass already covered by another tile')
    print('  they are kept and flagged, not dropped - filter on best_of_overpass for one row per')
    print('  overpass, which is what any statistics over these observations should use')

df_all=cfg.shrink_dtypes(df_all)
df_all.to_feather(cfg.Stacked_feather,compression='zstd')

########## per reach summary
summary=(df_all.groupby(['comid','site'],observed=True) # observed=True: categorical columns
         .agg(n_obs=('granule','size'),
              n_good=('good_obs','sum'),
              n_L30=('product',lambda s:int((s=='L30').sum())),
              n_S30=('product',lambda s:int((s=='S30').sum())),
              first=('date','min'),last=('date','max'),
              median_water_px=('n_water','median'),
              n_low_sun=('low_sun','sum'),
              min_sun_elev=('sun_elevation','min'),
              max_sun_elev=('sun_elevation','max'),
              n_buffer_clipped=('buffer_clipped','sum'),
              n_shallow=('optically_shallow','sum'),
              n_terrain_shaded=('terrain_shaded','sum'),
              n_no_connectivity=('connectivity_failed','sum'))
         .reset_index())
summary['pct_good']=(100*summary['n_good']/summary['n_obs']).round(1)
summary['pct_clipped']=(100*summary['n_buffer_clipped']/summary['n_obs']).round(1)
summary['pct_shallow']=(100*summary['n_shallow']/summary['n_obs']).round(1)
summary.to_csv(Summary_csv,index=False)

print('\nstacked '+str(len(df_all))+' observations across '+str(df_all['comid'].nunique())+' comids')
print(str(int(df_all['good_obs'].sum()))+' pass the good_obs filter ('
      +'{:.1f}'.format(100*df_all['good_obs'].mean())+'%)')
print(str(int(df_all['duplicate_overpass'].sum()))+' rows are repeat views of the same overpass '
      'from an overlapping MGRS tile')
print('\nflags kept out of good_obs, because each one is correlated with discharge:')
print('  buffer_clipped    '+str(int(df_all['buffer_clipped'].sum()))+'  river reached the side of '
      'the polygon, biased toward high flow - widen buffer_m if this is common')
print('  optically_shallow '+str(int(df_all['optically_shallow'].sum()))+'  bed showing through, '
      'biased toward low flow')
print('  terrain_shaded    '+str(int(df_all['terrain_shaded'].sum()))+'  modeled canyon shadow '
      'over the water')
n_noconn=int(df_all['connectivity_failed'].sum())
if n_noconn:
    print('  no connectivity   '+str(n_noconn)+'  the NHD centerline missed water that DSWE found, '
          'so these rows were NOT filtered for connectivity')
print('\n'+summary.to_string(index=False))
import os as _os
print('\nwrote '+cfg.Stacked_feather+'  ('
      +'{:.1f}'.format(_os.path.getsize(cfg.Stacked_feather)/1e6)+' MB, '
      +str(len(df_all.columns))+' columns)')
print('wrote '+Summary_csv)
print('\nread it back with:')
print("  df=pd.read_feather(r'"+cfg.Stacked_feather+"')")
print("  df=pd.read_feather(path,columns=['comid','date','Red','NDSSI'])  # column subset")
