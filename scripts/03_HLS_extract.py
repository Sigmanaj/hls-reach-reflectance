# -*- coding: utf-8 -*-
"""
Created on 2026-08-26
"""
# Extracts per-reach HLS reflectance granule by granule, one feather per tile.
import numpy as np
import pandas as pd
import os
import sys
import time
import glob
import warnings
import hls_setup as cfg
cfg.gdal_env() # must run before rasterio and geopandas are imported

import geopandas as gpd
from concurrent.futures import ThreadPoolExecutor, as_completed
import rasterio
from rasterio.windows import from_bounds, Window
from rasterio.features import rasterize
from rasterio.warp import transform_bounds
import hls_masks as masks
import hls_terrain as terrain
from scipy import ndimage as ndimage

########## parameters
n_workers=6 # granules read in parallel
requests_per_sec=12.0 # requests per second, shared across workers
throttle_penalty_s=20.0 # seconds
read_retries=4 # read attempts per band

min_clear_pixels=10 # minimum clear pixels to read a reach
cloud_dilate_px=1 # cloud and cloud shadow buffer, pixels
# keep Fmask snow pixels that look like muddy water; override: HLS_SNOW_COLOR_TEST
snow_color_test=True
# keep DSWE class 2-4 pixels that look like muddy water; override: HLS_MUDDY_RESCUE
muddy_rescue=True
# bank pixels trimmed off the water mask; override: HLS_WATER_ERODE_PX
water_erode_px=0
# restore the uneroded mask where erosion empties it; override: HLS_BACKOUT_EDGE_SHRINK
backout_edge_shrink=False
min_water_pixels=5 # used only when backout_edge_shrink is True
# keep only water connected to the NHD centerline; override: HLS_REQUIRE_CONNECTED
require_connected=False
# drop modeled terrain shadow from the water mask (needs step 1b); override: HLS_MASK_TERRAIN_SHADOW
mask_terrain_shadow=True

########## environment overrides
def _env_int(name,default):
    raw=os.environ.get(name)
    return default if raw is None or raw=='' else int(raw)


def _env_bool(name,default):
    raw=os.environ.get(name)
    if raw is None or raw=='':
        return default
    return raw.strip().lower() in ('1','true','yes','on')


water_erode_px=_env_int('HLS_WATER_ERODE_PX',water_erode_px)
require_connected=_env_bool('HLS_REQUIRE_CONNECTED',require_connected)
mask_terrain_shadow=_env_bool('HLS_MASK_TERRAIN_SHADOW',mask_terrain_shadow)
backout_edge_shrink=_env_bool('HLS_BACKOUT_EDGE_SHRINK',backout_edge_shrink)
snow_color_test=_env_bool('HLS_SNOW_COLOR_TEST',snow_color_test)
muddy_rescue=_env_bool('HLS_MUDDY_RESCUE',muddy_rescue)
primary_only=True # one granule per overpass, see step 2
fallback_tiles=True # retry missed overpasses on a backup tile
overwrite=False # re-read tiles that already have an output file
# granules between checkpoint flushes
checkpoint_every=200
# maximum failed granules before a tile is left open for a rerun
max_failed_granules=10
# overrides: HLS_N_WORKERS, HLS_REQUESTS_PER_SEC, HLS_CHECKPOINT_EVERY, HLS_MAX_FAILED
n_workers=_env_int('HLS_N_WORKERS',n_workers)
requests_per_sec=float(os.environ.get('HLS_REQUESTS_PER_SEC') or requests_per_sec)
checkpoint_every=_env_int('HLS_CHECKPOINT_EVERY',checkpoint_every)
max_failed_granules=_env_int('HLS_MAX_FAILED',max_failed_granules)
# adjust the request rate to server throttling; override: HLS_ADAPTIVE
adaptive_rate=_env_bool('HLS_ADAPTIVE',False)
left_open=[] # tiles left open this run
lateral_edge_frac=0.8 # fraction of buffer width beyond which a boundary pixel is a lateral side
whitewater_brightness=0.10 # mean Blue..Swir1 reflectance above which a pixel may be foam
whitewater_cv=0.35 # spectral coefficient of variation below which a pixel may be foam
shallow_swir1=0.03 # Swir1 reflectance above which a water pixel may include bed or bank
use_terrain_shadow=True # use the cached horizon from step 1b if present

Reach_gpkg=os.path.join(cfg.Reach_folder,'Reach_polygons.gpkg')
Inventory_all=os.path.join(cfg.Inventory_folder,'HLS_granule_inventory.csv')
# partial results, deleted once a tile's feather is written
Parts_folder=os.path.join(cfg.Bands_folder,'parts')
os.makedirs(Parts_folder,exist_ok=True)

warnings.filterwarnings('ignore',category=RuntimeWarning) # all-nan slices are expected
limiter=cfg.RateLimiter(requests_per_sec) # shared by every worker thread
rate_control=cfg.AdaptiveRate(limiter,requests_per_sec) if adaptive_rate else None


########## checkpointing
# checkpoint files per tile:
#   tile_<tile>_part<NNNN>.feather   rows
#   tile_<tile>_done.csv             attempted granules
def part_stem(tile,suffix):
    """The shared filename stem for one tile's checkpoint files."""
    return 'tile_'+str(tile)+suffix


def part_files(tile,suffix):
    """Returns (ledger path, sorted list of existing part paths)."""
    stem=part_stem(tile,suffix)
    return (os.path.join(Parts_folder,stem+'_done.csv'),
            sorted(glob.glob(os.path.join(Parts_folder,stem+'_part*.feather'))))


def load_checkpoint(tile,suffix):
    """Returns (granules already attempted, frames already flushed) for one tile."""
    ledger,parts=part_files(tile,suffix)
    done=set()
    if os.path.exists(ledger):
        try:
            done=set(pd.read_csv(ledger)['granule'].astype(str))
        except Exception as err:
            print('   checkpoint ledger unreadable, starting this tile over: '+str(err))
    frames=[]
    for path in parts:
        try:
            frames.append(pd.read_feather(path))
        except Exception as err:
            print('   ignoring unreadable checkpoint part '+os.path.basename(path)+': '+str(err))
    return done,frames


def flush_checkpoint(tile,suffix,rows,attempted,part_index):
    """Writes one part file, then appends the ledger. Returns the next part index."""
    ledger,_=part_files(tile,suffix)
    if rows:
        path=os.path.join(Parts_folder,
                          part_stem(tile,suffix)+'_part'+'{:04d}'.format(part_index)+'.feather')
        cfg.shrink_dtypes(pd.DataFrame(rows)).to_feather(path,compression='zstd')
        part_index+=1
    # ledger appended after the rows are on disk
    with open(ledger,'a',encoding='utf-8',newline='') as handle:
        if handle.tell()==0:
            handle.write('granule,n_rows\n')
        for granule,n_rows in attempted:
            handle.write(str(granule)+','+str(n_rows)+'\n')
        handle.flush()
        os.fsync(handle.fileno())
    return part_index


def log_failure(tile,suffix,granule,message):
    """Appends one failed granule to the tile's failure log."""
    path=os.path.join(Parts_folder,part_stem(tile,suffix)+'_failed.csv')
    with open(path,'a',encoding='utf-8',newline='') as handle:
        if handle.tell()==0:
            handle.write('time,granule,error\n')
        handle.write(time.strftime('%Y-%m-%d %H:%M:%S')+','+str(granule)+','
                     +str(message).replace(',',';').replace('\n',' ')[:200]+'\n')


_live_last=[0.0]


def write_live(tile,suffix,n_granules,n_done,n_failed,force=False):
    """Writes the running tile's progress to parts/live_progress.json, at most once a second."""
    now=time.time()
    if not force and now-_live_last[0]<1.0:
        return
    _live_last[0]=now
    import json
    path=os.path.join(Parts_folder,'live_progress.json')
    try:
        with open(path+'.tmp','w',encoding='utf-8') as f:
            json.dump({'time':now,'tile':str(tile)+suffix,'granules':int(n_granules),'done':int(n_done),
                       'failed':int(n_failed),'pid':os.getpid(),'rate':limiter.rate,'workers':n_workers},f)
        os.replace(path+'.tmp',path)
    except OSError:
        pass # a locked file must not stop the extraction


def clear_checkpoint(tile,suffix):
    """Removes a tile's checkpoint once its final feather is written."""
    ledger,parts=part_files(tile,suffix)
    failed=os.path.join(Parts_folder,part_stem(tile,suffix)+'_failed.csv')
    for path in parts+[ledger,failed]:
        if os.path.exists(path):
            try:
                os.remove(path)
            except OSError as err:
                print('   could not remove '+os.path.basename(path)+': '+str(err))


########## reading
def parse_assets(text):
    """Turns the packed 'B02=url|B03=url' inventory field back into a dict."""
    out={}
    for part in str(text).split('|'):
        if '=' in part:
            key,value=part.split('=',1)
            out[key]=value
    return out


def vsi_path(url):
    """Prefixes http urls with /vsicurl; passes local paths through unchanged."""
    return '/vsicurl/'+url if url.startswith(('http://','https://')) else url


def _is_throttle(err):
    """True when a GDAL error looks like throttling."""
    text=str(err).lower()
    return ('429' in text or '503' in text or '500' in text
            or 'too many requests' in text or 'timed out' in text or 'timeout' in text)


def read_windows(url,windows):
    """Reads one window per reach from a single open of a remote band. Returns a list."""
    last=None
    for attempt in range(read_retries):
        limiter.acquire()
        t_read=time.monotonic()
        try:
            out=[]
            with rasterio.open(vsi_path(url)) as src:
                for win in windows:
                    out.append(None if win is None else src.read(1,window=win))
            if rate_control is not None:
                rate_control.read_ok(time.monotonic()-t_read)
            return out
        except Exception as err:
            last=err
            if not _is_throttle(err):
                raise
            if rate_control is not None:
                rate_control.throttled()
            limiter.penalize(throttle_penalty_s)
            time.sleep(min(2.0**attempt,30.0))
    raise last


########## per tile geometry
def reach_window(src,poly_wgs84):
    """Pixel window covering one reach in this granule's grid, or None if it does not overlap."""
    left,bottom,right,top=transform_bounds(cfg.Nhd_projection,src.crs,*poly_wgs84.bounds,
                                           densify_pts=21)
    win=from_bounds(left,bottom,right,top,src.transform).round_lengths().round_offsets()
    col_off=max(0,int(win.col_off)); row_off=max(0,int(win.row_off))
    col_off=min(col_off,src.width); row_off=min(row_off,src.height)
    width=max(0,min(int(win.width),src.width-col_off))
    height=max(0,min(int(win.height),src.height-row_off))
    if width<1 or height<1:
        return None
    return Window(col_off,row_off,width,height)


def build_tile_geometry(sample_url,reaches):
    """Builds each reach's window and masks on this tile's grid.

    Returns
    -------
    geoms : list of dict or None, one per reach
    crs, transform, shape : the tile grid
    """
    limiter.acquire()
    with rasterio.open(vsi_path(sample_url)) as src:
        crs=src.crs; transform=src.transform; shape=(src.height,src.width)
        geoms=[]
        for reach in reaches:
            win=reach_window(src,reach['poly'])
            if win is None:
                geoms.append(None); continue
            win_transform=src.window_transform(win)
            out_shape=(int(win.height),int(win.width))
            poly_local=gpd.GeoSeries([reach['poly']],crs=cfg.Nhd_projection).to_crs(crs).iloc[0]
            poly_mask=rasterize([(poly_local,1)],out_shape=out_shape,transform=win_transform,
                                fill=0,dtype='uint8',all_touched=True).astype(bool)
            if not poly_mask.any():
                geoms.append(None); continue
            line_local=gpd.GeoSeries([reach['line']],crs=cfg.Nhd_projection).to_crs(crs).iloc[0]
            centerline_mask=rasterize([(line_local,1)],out_shape=out_shape,transform=win_transform,
                                      fill=0,dtype='uint8',all_touched=True).astype(bool)

            # lateral sides only, not the end caps
            edge=poly_mask & ~ndimage.binary_erosion(poly_mask,structure=np.ones((3,3),dtype=bool),
                                                     border_value=0)
            dist_from_line=ndimage.distance_transform_edt(~centerline_mask)
            half_width=float(dist_from_line[poly_mask].max())
            lateral_edge=edge&(dist_from_line>lateral_edge_frac*half_width)

            geoms.append({'win':win,'transform':win_transform,'shape':out_shape,
                          'poly_mask':poly_mask,'centerline_mask':centerline_mask,
                          'lateral_edge':lateral_edge,'n_poly':int(poly_mask.sum()),
                          'n_edge':int(lateral_edge.sum())})
    return geoms,crs,transform,shape


########## masking and reduction
def load_horizon(site):
    """Loads the cached terrain horizon for a reach, or None if step 1b has not run."""
    path=os.path.join(cfg.Horizon_folder,str(site)+'_horizon.npz')
    if not os.path.exists(path):
        return None
    try:
        return terrain.load_horizon(path)
    except Exception as err:
        print('   could not read horizon for '+str(site)+': '+str(err))
        return None


def terrain_shaded(horizon_bundle,win_transform,shape,crs,sun_az,sun_elev):
    """Terrain shadow over the window, from the cached horizon and the sun position."""
    from rasterio.warp import reproject, Resampling
    stack,azimuths,dem_transform,dem_crs=horizon_bundle
    shaded=terrain.shadow_mask(stack,azimuths,sun_az,sun_elev)
    out=np.zeros(shape,dtype='uint8')
    reproject(source=shaded.astype('uint8'),destination=out,
              src_transform=dem_transform,src_crs=dem_crs,
              dst_transform=win_transform,dst_crs=crs,resampling=Resampling.nearest)
    return out.astype(bool)


def summarize(values,prefix,out):
    """Adds median, standard deviation and negative-pixel count for one band to the row."""
    if values.size==0:
        out[prefix]=np.nan; out['sd_'+prefix]=np.nan; out['neg_'+prefix]=0
        return
    out[prefix]=float(np.nanmedian(values))
    out['sd_'+prefix]=float(np.nanstd(values)) if values.size>1 else np.nan
    out['neg_'+prefix]=int(np.nansum(values<0))


def reduce_reach(meta,geom,fm,refl,angles,crs,horizon_bundle):
    """Masks and reduces one reach on one granule from arrays already read. Returns a row dict."""
    poly_mask=geom['poly_mask']; n_poly=geom['n_poly']
    centerline_mask=geom['centerline_mask']

    # dilate only cloud and cloud shadow
    bad=(masks.cloud_mask(fm,use_snow=not snow_color_test)
         |masks.dilate_clouds(masks.cloud_core(fm),cloud_dilate_px))
    n_snow_kept=0
    if snow_color_test:
        snow=fm['snow_ice'] & ~fm['water']
        muddy=masks.muddy_snow(fm,refl)
        n_snow_kept=int((poly_mask & muddy & ~bad).sum())
        bad=bad | (snow & ~muddy)
    clear=poly_mask & ~bad
    n_clear=int(clear.sum())
    if n_clear<min_clear_pixels:
        return None # clouded out

    valid=clear & np.isfinite(refl['Red']) & np.isfinite(refl['Green']) & np.isfinite(refl['Swir1'])

    # sun and view geometry
    geom_out={}
    # drop fill values beyond each angle's physical limit
    for name,label,limit in (('SZA','sun_zenith',90.0),('SAA','sun_azimuth',360.0),
                             ('VZA','view_zenith',90.0),('VAA','view_azimuth',360.0)):
        arr=angles.get(name)
        if arr is None:
            geom_out[label]=np.nan; geom_out[label+'_sd']=np.nan; continue
        vals=arr[poly_mask]; vals=vals[np.isfinite(vals)&(vals>=0.0)&(vals<=limit)]
        geom_out[label]=float(np.median(vals)) if vals.size else np.nan
        geom_out[label+'_sd']=float(np.std(vals)) if vals.size>1 else np.nan

    sun_zen=geom_out['sun_zenith']; sun_az=geom_out['sun_azimuth']
    geom_out['sun_elevation']=90.0-sun_zen if np.isfinite(sun_zen) else np.nan
    if np.isfinite(sun_az) and np.isfinite(geom_out['view_azimuth']):
        rel=abs(sun_az-geom_out['view_azimuth'])%360.0
        geom_out['relative_azimuth']=360.0-rel if rel>180.0 else rel
    else:
        geom_out['relative_azimuth']=np.nan

    # modeled terrain shadow
    n_terrain_shadow=-1; shaded=None
    sun_elev=geom_out['sun_elevation']
    if horizon_bundle is not None and np.isfinite(sun_elev) and np.isfinite(sun_az):
        try:
            shaded=terrain_shaded(horizon_bundle,geom['transform'],poly_mask.shape,crs,
                                  sun_az,sun_elev)
            n_terrain_shadow=int((poly_mask & shaded).sum())
        except Exception:
            shaded=None; n_terrain_shadow=-1

    # water
    water_all,dswe_class=masks.water_mask(refl,muddy_rescue=muddy_rescue)
    water=water_all & valid
    # drop modeled terrain shadow before counting n_water_raw
    terrain_masked=False
    if mask_terrain_shadow and shaded is not None:
        water=water & ~shaded
        terrain_masked=True
    n_water_raw=int(water.sum())

    # keep the unfiltered mask if the centerline misses the water
    connected_applied=False
    if require_connected and n_water_raw>0:
        connected=masks.connect_to_centerline(water,centerline_mask)
        if connected.any():
            water=connected; connected_applied=True
    n_water_connected=int(water.sum())

    water_final=masks.shrink_water_edge(water,water_erode_px)
    eroded=water_erode_px>0
    if backout_edge_shrink and int(water_final.sum())<min_water_pixels:
        water_final=water; eroded=False # keep the uneroded mask
    n_water=int(water_final.sum())

    n_water_on_edge=int((water & geom['lateral_edge']).sum())

    # reduce
    out={'site':meta['site'],'comid':int(meta['comid']),'granule':meta['granule'],
         'product':meta['product'],'tile':meta['tile'],'datetime':meta['datetime'],
         'date':meta['date'],'scene_cloud_cover':meta['cloud_cover'],
         'n_poly_pixels':n_poly,'n_clear':n_clear,'n_snow_kept':n_snow_kept,'n_water_raw':n_water_raw,
         'n_water_connected':n_water_connected,'n_water':n_water,'edge_eroded':eroded,
         'connected_applied':connected_applied,'terrain_masked':terrain_masked,
         'frac_clear':n_clear/n_poly if n_poly else np.nan,
         'frac_cloud':float((poly_mask&fm['cloud']).sum())/n_poly if n_poly else np.nan,
         'frac_cloud_shadow':float((poly_mask&fm['cloud_shadow']).sum())/n_poly if n_poly else np.nan,
         'frac_adjacent':float((poly_mask&fm['adjacent']).sum())/n_poly if n_poly else np.nan,
         'frac_cirrus':float((poly_mask&fm['cirrus']).sum())/n_poly if n_poly else np.nan,
         'frac_snow':float((poly_mask&fm['snow_ice']).sum())/n_poly if n_poly else np.nan,
         'frac_terrain_shadow':(n_terrain_shadow/n_poly if (n_poly and n_terrain_shadow>=0)
                                else np.nan),
         'frac_fmask_water':float((poly_mask&fm['water']).sum())/n_poly if n_poly else np.nan,
         # Fmask snow flag over water, see hls_masks.cloud_mask
         'frac_snow_on_water':(float((poly_mask&fm['snow_ice']&fm['water']).sum())/n_poly
                               if n_poly else np.nan),
         'n_water_on_edge':n_water_on_edge,
         'frac_edge_wet':n_water_on_edge/geom['n_edge'] if geom['n_edge'] else np.nan,
         'buffer_clipped':bool(n_water_on_edge>0)}
    out.update(geom_out)

    # aerosol over the water
    if n_water>0:
        out['aerosol_max']=int(np.max(fm['aerosol'][water_final]))
        out['aerosol_high_frac']=float(np.mean(fm['aerosol'][water_final]>=3))
    else:
        out['aerosol_max']=-1; out['aerosol_high_frac']=np.nan

    if shaded is not None and n_water>0:
        out['frac_water_terrain_shadow']=float((water_final & shaded).sum())/n_water
    else:
        out['frac_water_terrain_shadow']=np.nan

    for common in cfg.reflectance_bands:
        summarize(refl[common][water_final] if n_water>0 else np.array([]),common,out)

    # sensor-specific bands, median only
    tir=refl.get('Tir1')
    out['Tir1']=float(np.nanmedian(tir[water_final])) if (tir is not None and n_water>0) else np.nan
    rededge=refl.get('RedEdge1')
    out['RedEdge1']=(float(np.nanmedian(rededge[water_final]))
                     if (rededge is not None and n_water>0) else np.nan)

    # algae, whitewater, optically shallow water (reported only)
    if n_water>0:
        out['fai']=float(np.nanmedian(masks.fai(refl)[water_final]))
        ndvi_arr=masks.ndvi_water(refl)[water_final]
        out['ndvi']=float(np.nanmedian(ndvi_arr))
        out['frac_ndvi_positive']=float(np.nanmean(ndvi_arr>0))
        ndci_arr=masks.ndci(refl)
        out['ndci']=float(np.nanmedian(ndci_arr[water_final])) if ndci_arr is not None else np.nan

        bright,cv=masks.whitewater(refl)
        bw=bright[water_final]; cw=cv[water_final]
        out['brightness']=float(np.nanmedian(bw))
        out['spectral_cv']=float(np.nanmedian(cw))
        out['frac_whitewater']=float(np.nanmean((bw>whitewater_brightness)&(cw<whitewater_cv)))

        out['frac_swir_bright']=float(np.nanmean(refl['Swir1'][water_final]>shallow_swir1))
        out['swir_red_ratio']=(out['Swir1']/out['Red']
                               if np.isfinite(out['Red']) and out['Red']>0 else np.nan)
        out['dswe1_frac']=float(np.mean(dswe_class[water_final]==1))
    else:
        for k in ('fai','ndvi','frac_ndvi_positive','ndci','brightness','spectral_cv',
                  'frac_whitewater','frac_swir_bright','swir_red_ratio','dswe1_frac'):
            out[k]=np.nan
    return out


########## granule driver
def process_granule(granule_rows,reaches,geoms,crs,horizons):
    """Reads one granule once and reduces every reach in its tile. Returns a list of row dicts."""
    first=granule_rows.iloc[0]
    assets=parse_assets(first['assets'])
    product=first['product']
    bmap=cfg.band_map(product)

    idx=[reaches.index(r) for r in reaches] # position of each reach in the geometry list
    active=[i for i in idx if geoms[i] is not None
            and reaches[i]['site'] in set(granule_rows['site'])]
    if not active:
        return []

    # Fmask first as a cheap gate
    try:
        wins=[geoms[i]['win'] for i in active]
        fmask_arrays=read_windows(assets['Fmask'],wins)
    except Exception as err:
        return [{'_error':'fmask read failed: '+str(err)}]

    fms={}; keep=[]
    for i,arr in zip(active,fmask_arrays):
        if arr is None:
            continue
        fm=masks.unpack_fmask(arr)
        # with the snow color test on, snow passes the gate
        bad=(masks.cloud_mask(fm,use_snow=not snow_color_test)
             |masks.dilate_clouds(masks.cloud_core(fm),cloud_dilate_px))
        if int((geoms[i]['poly_mask'] & ~bad).sum())>=min_clear_pixels:
            fms[i]=fm; keep.append(i)
    if not keep:
        return [] # every reach clouded out

    # reflectance and angle bands for reaches that passed the gate
    wins=[geoms[i]['win'] for i in keep]
    refls={i:{} for i in keep}
    try:
        for sensor_band,common in bmap.items():
            if sensor_band not in assets:
                continue
            arrays=read_windows(assets[sensor_band],wins)
            scale=cfg.thermal_scale if common.startswith('Tir') else cfg.hls_scale
            for i,arr in zip(keep,arrays):
                a=arr.astype('float32')
                a[a==cfg.hls_fill]=np.nan
                refls[i][common]=a*scale
    except Exception as err:
        return [{'_error':'band read failed: '+str(err)}]

    angles={i:{} for i in keep}
    for name in cfg.angle_bands:
        if name not in assets:
            for i in keep:
                angles[i][name]=None
            continue
        try:
            arrays=read_windows(assets[name],wins)
            for i,arr in zip(keep,arrays):
                a=arr.astype('float32')
                # mask the angle fill, then values outside the physical range
                a[a==cfg.angle_fill]=np.nan
                a=a*cfg.angle_scale
                a[(a<0.0)|(a>cfg.angle_max_deg)]=np.nan
                angles[i][name]=a
        except Exception:
            for i in keep:
                angles[i][name]=None

    # reduce each reach
    by_site=granule_rows.set_index('site')
    rows=[]
    for i in keep:
        site=reaches[i]['site']
        if site not in by_site.index:
            continue
        if not set(cfg.reflectance_bands)<=set(refls[i]):
            continue
        meta=by_site.loc[site]
        meta=meta.iloc[0] if isinstance(meta,pd.DataFrame) else meta
        meta={'site':site,'comid':meta['comid'],'granule':first['granule'],
              'product':product,'tile':first['tile'],'datetime':first['datetime'],
              'date':first['date'],'cloud_cover':first['cloud_cover']}
        try:
            row=reduce_reach(meta,geoms[i],fms[i],refls[i],angles[i],crs,horizons.get(site))
        except Exception as err:
            rows.append({'_error':'reduce failed for '+str(site)+': '+str(err)}); continue
        if row is not None:
            rows.append(row)
    return rows


def main():
    if not os.path.exists(Inventory_all):
        raise SystemExit('no granule inventory at '+Inventory_all+'\nrun 02_HLS_search.py first')
    if not cfg.check_earthdata():
        raise SystemExit('\ncannot read HLS without a working Earthdata login, '
                         'stopping before any reads')

    poly_gdf=gpd.read_file(Reach_gpkg,layer='reach_polygons').set_index('site')
    line_gdf=gpd.read_file(Reach_gpkg,layer='reach_centerlines').set_index('site')

    df_all_rows=pd.read_csv(Inventory_all)
    df_all_rows=df_all_rows[df_all_rows['use']]

    only=sys.argv[1:] # optional tile ids or site names
    if only:
        df_all_rows=df_all_rows[df_all_rows['tile'].isin(only)|df_all_rows['site'].isin(only)]
        print('restricted to '+str(len(df_all_rows))+' granule-reach pairs')

    df=df_all_rows
    if primary_only and 'primary' in df.columns:
        n_before=len(df)
        df=df[df['primary']]
        print('primary_only: '+str(len(df))+' of '+str(n_before)+' granule-reach pairs')
    df=df.reset_index(drop=True)

    n_pairs=len(df); n_granules=df['granule'].nunique()
    print('granule-first: '+str(n_pairs)+' granule-reach pairs collapse to '+str(n_granules)
          +' distinct granules across '+str(df['tile'].nunique())+' tiles')
    print('  reach-first would open each granule once per reach; this opens each once in total')

    written=run_tiles(df,poly_gdf,line_gdf)

    # fallback: retry overpasses whose primary tile produced nothing
    if fallback_tiles and 'tile_rank' in df_all_rows.columns and written and not left_open:
        # key columns only, since skipped tiles are read back with just these
        key=['site','datetime','product']
        done=pd.concat([f[key].astype(str) for f in written],ignore_index=True).drop_duplicates()
        done['_seen']=True
        want=df_all_rows[df_all_rows['primary']][['site','datetime','product']].drop_duplicates()
        missed=want.merge(done,on=['site','datetime','product'],how='left')
        missed=missed[missed['_seen'].isna()].drop(columns='_seen')
        backups=df_all_rows[df_all_rows['tile_rank']>0].merge(
            missed,on=['site','datetime','product'],how='inner')
        if len(backups):
            backups=backups.sort_values('tile_rank').drop_duplicates(
                ['site','datetime','product'],keep='first').reset_index(drop=True)
            print('\nfallback: '+str(len(backups))+' overpasses lost their primary tile and have a '
                  'backup, retrying those')
            run_tiles(backups,poly_gdf,line_gdf,suffix='_fallback')
        else:
            print('\nfallback: no missed overpass has an alternate tile')

    if left_open:
        print('\nNOT DONE: '+str(len(left_open))+' tiles left open after failed reads ('+', '.join(left_open)
              +'). Rerun this step; it retries only what failed.')
    else:
        print('\ndone')


_pool=None
def worker_pool():
    """Returns the thread pool shared by every tile in the run."""
    # kept open for the whole run: shutting GDAL worker threads down can hang on Windows
    global _pool
    if _pool is None:
        _pool=ThreadPoolExecutor(max_workers=n_workers)
    return _pool


def run_tiles(df,poly_gdf,line_gdf,suffix=''):
    """Processes every tile in df, writing one feather each. Returns the frames it wrote."""
    written=[]
    for tile,tile_df in df.groupby('tile',sort=False):
        out_path=os.path.join(cfg.Bands_folder,'tile_'+str(tile)+suffix+'_HLS.feather')
        if os.path.exists(out_path) and not overwrite:
            print(tile+': already done, skipping')
            # read back for the fallback pass
            try:
                written.append(pd.read_feather(out_path,columns=['site','datetime','product']))
            except Exception as err:
                print('   could not read it back for the fallback pass: '+str(err))
            continue

        sites=sorted(tile_df['site'].unique())
        reaches=[{'site':s,'poly':poly_gdf.loc[s,'geometry'],'line':line_gdf.loc[s,'geometry']}
                 for s in sites if s in poly_gdf.index]
        if not reaches:
            continue
        horizons={r['site']:(load_horizon(r['site']) if use_terrain_shadow else None)
                  for r in reaches}

        groups=[g for _,g in tile_df.groupby('granule',sort=False)]
        print(tile+': '+str(len(sites))+' reaches, '+str(len(groups))+' granules')

        # resume from the checkpoint
        done,carried=load_checkpoint(tile,suffix)
        pending=[g for g in groups if str(g.iloc[0]['granule']) not in done]
        part_index=len(part_files(tile,suffix)[1])
        if done:
            print('   resuming: '+str(len(done))+' granules already attempted, '
                  +str(sum(len(f) for f in carried))+' observations recovered from '
                  +str(part_index)+' parts, '+str(len(pending))+' granules to go')

        t0=time.time(); n_err=0; n_failed=0
        rows=[]; attempted=[] # since the last flush
        if pending:
            # one sample granule fixes the tile grid
            try:
                sample=parse_assets(pending[0].iloc[0]['assets'])['Fmask']
                geoms,crs,transform,shape=build_tile_geometry(sample,reaches)
            except Exception as err:
                print('   could not establish tile geometry: '+str(err)); left_open.append(tile+suffix); continue
            n_in=sum(1 for g in geoms if g is not None)
            print('   tile grid '+str(shape)+' '+str(crs)+', '+str(n_in)+' reaches land on it, '
                  +'geometry cached in '+'{:.1f}'.format(time.time()-t0)+'s')

            n_done=0; n_ok=0
            write_live(tile,suffix,len(groups),len(done),0,force=True)
            try:
                pool=worker_pool()
                futures={pool.submit(process_granule,g,reaches,geoms,crs,horizons):
                         str(g.iloc[0]['granule']) for g in pending}
                for future in as_completed(futures):
                    granule=futures[future]
                    n_done+=1
                    write_live(tile,suffix,len(groups),len(done)+n_ok,n_failed)
                    try:
                        got=future.result()
                    except Exception as err:
                        # not recorded as attempted, so a rerun retries it
                        n_err+=1; n_failed+=1
                        log_failure(tile,suffix,granule,err)
                        if n_err<=5:
                            print('   granule failed: '+str(err))
                        continue
                    failed=[r['_error'] for r in got if '_error' in r]
                    good=[r for r in got if '_error' not in r]
                    for message in failed:
                        n_err+=1
                        if n_err<=5:
                            print('   '+str(message))
                    if failed:
                        n_failed+=1
                        log_failure(tile,suffix,granule,failed[0])
                    rows.extend(good)
                    # a clean read with no rows still counts as done
                    if not failed:
                        attempted.append((granule,len(good)))
                        n_ok+=1
                    if len(attempted)>=checkpoint_every:
                        part_index=flush_checkpoint(tile,suffix,rows,attempted,part_index)
                        if rows:
                            carried.append(pd.DataFrame(rows))
                        rows=[]; attempted=[]
                    if n_done%250==0:
                        print('   '+str(n_done)+'/'+str(len(pending))+' granules, '
                              +str(sum(len(f) for f in carried)+len(rows))+' observations, '
                              +'{:.1f}'.format(time.time()-t0)+'s')
            finally:
                # flush on any exit
                write_live(tile,suffix,len(groups),len(done)+n_ok,n_failed,force=True)
                if rows or attempted:
                    part_index=flush_checkpoint(tile,suffix,rows,attempted,part_index)
                    if rows:
                        carried.append(pd.DataFrame(rows))
                    rows=[]; attempted=[]

        if n_failed>max_failed_granules:
            left_open.append(tile+suffix)
            print(tile+': '+str(n_failed)+' granules failed to read (internet outage?); left open with its '
                  'checkpoint, rerun to retry only those')
            continue
        frames=[f for f in carried if len(f)]
        if not frames:
            # checkpoint kept so a rerun does not reread the tile
            print(tile+': no usable observations, nothing written'); continue
        out=pd.concat(frames,ignore_index=True)
        # drop rows duplicated by a checkpoint replay
        n_before=len(out)
        out=out.drop_duplicates(['granule','site'],keep='first')
        if len(out)<n_before:
            print('   dropped '+str(n_before-len(out))+' rows duplicated by a checkpoint replay')
        out=cfg.shrink_dtypes(out.sort_values(['site','datetime']).reset_index(drop=True))
        out.to_feather(out_path,compression='zstd')
        clear_checkpoint(tile,suffix)
        written.append(out)
        print(tile+': '+str(len(out))+' observations from '+str(len(groups))+' granules, '
              +str(n_err)+' errors, '+'{:.1f}'.format(time.time()-t0)+'s -> '+out_path)
    return written


if __name__=='__main__':
    main()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(3 if left_open else 0) # 3 tells a runner to retry; skip joining idle workers
