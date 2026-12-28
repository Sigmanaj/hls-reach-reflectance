# -*- coding: utf-8 -*-
"""
Created on 2026-08-26
"""
# Terrain horizon angles, shadow masks and solar position.
import numpy as np
import os as os
import time as time

########## code parameters
n_azimuths=36  # compass bearings, every 10 degrees
max_horizon_m=12000  # m, horizon search distance
near_steps=60  # one-pixel steps before geometric spacing
step_growth=1.08  # geometric step growth; larger values can skip narrow ridges
dem_resolution=30  # m, DEM resolution
dem_crs='EPSG:5070'  # metric projection for the horizon calculation
horizon_quant=2.5  # uint8 units per degree in the cached horizon; higher values clip steep horizons


def _cache_covers(cache_path,poly_wgs84,geo_crs,margin_m):
    """True when a cached DEM extends at least margin_m past the polygon on all sides."""
    import geopandas as gpd
    import rasterio as rasterio
    try:
        with rasterio.open(cache_path) as src:
            bounds=src.bounds; dem_crs=src.crs
        local=gpd.GeoSeries([poly_wgs84],crs=geo_crs).to_crs(dem_crs).iloc[0].bounds
        return (local[0]-bounds.left>=margin_m and local[1]-bounds.bottom>=margin_m
                and bounds.right-local[2]>=margin_m and bounds.top-local[3]>=margin_m)
    except Exception:
        return False  # unreadable counts as not covering


def get_dem(poly_wgs84,cache_path,buffer_m=3000,geo_crs='EPSG:4326',metric_crs='ESRI:102008',
            retries=3,min_margin_frac=0.5):
    """Fetch and cache a 3DEP DEM over the polygon plus buffer_m.

    Parameters
    ----------
    poly_wgs84 : shapely geometry
        Reach polygon in geo_crs.
    cache_path : str
        GeoTIFF cache path.
    buffer_m : float
        m of terrain around the polygon.
    min_margin_frac : float
        Refetch a cached DEM that reaches less than this fraction of buffer_m past the polygon.

    Returns
    -------
    (array, transform, crs), or None if the DEM cannot be fetched.
    """
    import geopandas as gpd
    import rasterio as rasterio

    if os.path.exists(cache_path) and not _cache_covers(cache_path,poly_wgs84,geo_crs,
                                                        buffer_m*min_margin_frac):
        print('   cached DEM no longer reaches '+'{:.0f}'.format(buffer_m*min_margin_frac)
              +' m past the reach - the polygon has grown since it was cached, refetching')
        try:
            os.remove(cache_path)
        except OSError as err:
            print('   could not remove the stale DEM, using it anyway: '+str(err))

    if not os.path.exists(cache_path):
        import hls_setup as cfg
        # buffer in meters
        poly_m=gpd.GeoSeries([poly_wgs84],crs=geo_crs).to_crs(metric_crs)
        poly_buf=poly_m.buffer(buffer_m).to_crs(geo_crs).iloc[0]
        for attempt in range(retries):
            try:
                write_dem(cfg.Dem_url,poly_buf.bounds,geo_crs,cache_path)
                break
            except Exception as err:
                print('   3DEP attempt '+str(attempt+1)+' of '+str(retries)+' failed: '+str(err))
                time.sleep(30)  # back off on rate limits
        else:
            return None
    try:
        with rasterio.open(cache_path) as src:
            arr=src.read(1).astype('float32')
            arr[arr<-1e5]=np.nan  # 3DEP nodata
            return arr,src.transform,src.crs
    except Exception:
        return None


def write_dem(url,bounds,bounds_crs,out_path):
    """Read a DEM window from a cloud-hosted raster, average it to dem_resolution in dem_crs, and save it."""
    import rasterio as rasterio
    from rasterio.warp import transform_bounds, calculate_default_transform, reproject, Resampling
    from rasterio.windows import from_bounds
    from rasterio.transform import array_bounds
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.vrt,.tif'):
        with rasterio.open('/vsicurl/'+url) as src:
            window=from_bounds(*transform_bounds(bounds_crs,src.crs,*bounds,densify_pts=21),
                               transform=src.transform).round_offsets().round_lengths()
            arr=src.read(1,window=window).astype('float32')
            if src.nodata is not None:
                arr[arr==src.nodata]=np.nan
            src_transform=src.window_transform(window)
            src_crs=src.crs
    height,width=arr.shape
    dst_transform,dst_width,dst_height=calculate_default_transform(
        src_crs,dem_crs,width,height,*array_bounds(height,width,src_transform),resolution=dem_resolution)
    dst=np.full((dst_height,dst_width),np.nan,dtype='float32')
    reproject(arr,dst,src_transform=src_transform,src_crs=src_crs,src_nodata=np.nan,
              dst_transform=dst_transform,dst_crs=dem_crs,dst_nodata=np.nan,resampling=Resampling.average)
    with rasterio.open(out_path,'w',driver='GTiff',width=dst_width,height=dst_height,count=1,dtype='float32',
                       crs=dem_crs,transform=dst_transform,nodata=np.nan,compress='deflate') as out:
        out.write(dst,1)


def _ray_steps(px_m):
    """Distances along a ray, in pixels: one-pixel steps close in, geometric farther out."""
    steps=list(range(1,near_steps+1))
    k=float(near_steps)
    limit=max_horizon_m/px_m
    while k<limit:
        k*=step_growth
        if int(round(k))>steps[-1]:
            steps.append(int(round(k)))
    return np.array([s for s in steps if s<=limit],dtype=np.int32)


def horizon_angle(dem,transform,azimuth_deg):
    """Horizon elevation angle (degrees) from each pixel toward azimuth_deg (clockwise from north)."""
    n_rows,n_cols=dem.shape
    px=abs(transform.a); py=abs(transform.e)
    px_m=(px+py)/2.0

    az=np.deg2rad(azimuth_deg)
    dx=np.sin(az)  # east component
    dy=-np.cos(az)  # north component (rows increase south)

    z=np.where(np.isfinite(dem),dem,np.nan).astype(np.float32)
    max_tan=np.zeros(dem.shape,dtype=np.float32)  # flat horizon is zero

    for k in _ray_steps(px_m):
        shift_c=int(round(dx*k))  # whole pixels
        shift_r=int(round(dy*k))
        dist_m=np.hypot(shift_c*px,shift_r*py)  # m
        if dist_m<=0:
            continue

        # slice rather than roll, so edges do not wrap
        sampled=np.full(dem.shape,np.nan,dtype=np.float32)
        src_r0=max(0,shift_r); src_r1=min(n_rows,n_rows+shift_r)
        src_c0=max(0,shift_c); src_c1=min(n_cols,n_cols+shift_c)
        dst_r0=max(0,-shift_r); dst_r1=dst_r0+(src_r1-src_r0)
        dst_c0=max(0,-shift_c); dst_c1=dst_c0+(src_c1-src_c0)
        if src_r1<=src_r0 or src_c1<=src_c0:
            break  # ray has left the grid
        sampled[dst_r0:dst_r1,dst_c0:dst_c1]=z[src_r0:src_r1,src_c0:src_c1]

        with np.errstate(invalid='ignore'):
            tan_k=(sampled-z)/dist_m
        np.fmax(max_tan,np.nan_to_num(tan_k,nan=0.0),out=max_tan)

    return np.rad2deg(np.arctan(max_tan))


def build_horizon_stack(dem,transform,azimuths=None):
    """Horizon angles for every azimuth. Returns (stack, azimuths), stack in degrees."""
    if azimuths is None:
        azimuths=np.arange(0,360,360.0/n_azimuths)
    stack=np.stack([horizon_angle(dem,transform,a) for a in azimuths]).astype('float32')
    return stack,np.asarray(azimuths,dtype='float32')


def shadow_mask(stack,azimuths,sun_azimuth,sun_elevation):
    """True where terrain shades the pixel for the given sun position (max of the two nearest azimuths)."""
    az=float(sun_azimuth)%360.0
    step=360.0/len(azimuths)
    i0=int(np.floor(az/step))%len(azimuths)
    i1=(i0+1)%len(azimuths)
    horizon=np.maximum(stack[i0],stack[i1])
    return horizon>float(sun_elevation)


def shadow_fraction_curve(stack,azimuths,poly_mask,elevations,sun_azimuth):
    """Shaded fraction of the reach at each solar elevation, for one sun azimuth."""
    return np.array([float(shadow_mask(stack,azimuths,sun_azimuth,e)[poly_mask].mean())
                     for e in elevations])


########## solar position
def solar_position(when_utc,lat,lon):
    """Solar elevation and azimuth (degrees) for UTC time(s) and a lat/long, NOAA algorithm.

    lon is negative west; azimuth is clockwise from north; elevation includes refraction.
    """
    import pandas as pd
    t=pd.to_datetime(when_utc,utc=True)
    single=not hasattr(t,'__len__')
    t=pd.DatetimeIndex([t]) if single else pd.DatetimeIndex(t)

    # Julian day and Julian century since J2000.0
    jd=t.to_julian_date().values.astype('float64')
    jc=(jd-2451545.0)/36525.0

    # sun's ecliptic position
    geom_mean_long=(280.46646+jc*(36000.76983+jc*0.0003032))%360.0  # degrees
    geom_mean_anom=357.52911+jc*(35999.05029-0.0001537*jc)
    eccent=0.016708634-jc*(0.000042037+0.0000001267*jc)

    anom_rad=np.deg2rad(geom_mean_anom)
    # equation of the center
    sun_eq_ctr=(np.sin(anom_rad)*(1.914602-jc*(0.004817+0.000014*jc))
                +np.sin(2*anom_rad)*(0.019993-0.000101*jc)
                +np.sin(3*anom_rad)*0.000289)
    sun_true_long=geom_mean_long+sun_eq_ctr
    # apparent longitude (nutation and aberration)
    sun_app_long=sun_true_long-0.00569-0.00478*np.sin(np.deg2rad(125.04-1934.136*jc))

    # obliquity of the ecliptic
    mean_obliq=23.0+(26.0+((21.448-jc*(46.815+jc*(0.00059-jc*0.001813))))/60.0)/60.0
    obliq_corr=mean_obliq+0.00256*np.cos(np.deg2rad(125.04-1934.136*jc))

    obliq_rad=np.deg2rad(obliq_corr)
    app_long_rad=np.deg2rad(sun_app_long)
    declination=np.rad2deg(np.arcsin(np.sin(obliq_rad)*np.sin(app_long_rad)))

    # equation of time
    y=np.tan(obliq_rad/2.0)**2
    gml_rad=np.deg2rad(geom_mean_long)
    eq_time=4.0*np.rad2deg(y*np.sin(2*gml_rad)-2*eccent*np.sin(anom_rad)
                           +4*eccent*y*np.sin(anom_rad)*np.cos(2*gml_rad)
                           -0.5*y*y*np.sin(4*gml_rad)-1.25*eccent*eccent*np.sin(2*anom_rad))

    # hour angle
    minutes=(t.hour*60.0+t.minute+t.second/60.0).values.astype('float64')
    true_solar_time=(minutes+eq_time+4.0*lon)%1440.0
    hour_angle=np.where(true_solar_time/4.0<0,true_solar_time/4.0+180.0,true_solar_time/4.0-180.0)

    lat_rad=np.deg2rad(lat); dec_rad=np.deg2rad(declination); ha_rad=np.deg2rad(hour_angle)
    cos_zenith=(np.sin(lat_rad)*np.sin(dec_rad)
                +np.cos(lat_rad)*np.cos(dec_rad)*np.cos(ha_rad))
    cos_zenith=np.clip(cos_zenith,-1.0,1.0)
    zenith=np.rad2deg(np.arccos(cos_zenith))
    elevation=90.0-zenith

    # atmospheric refraction
    elev_rad=np.deg2rad(np.where(abs(elevation)<1e-6,1e-6,elevation))
    with np.errstate(divide='ignore',invalid='ignore'):
        refraction=np.where(elevation>85.0,0.0,
                   np.where(elevation>5.0,
                            58.1/np.tan(elev_rad)-0.07/np.tan(elev_rad)**3
                            +0.000086/np.tan(elev_rad)**5,
                   np.where(elevation>-0.575,
                            1735.0+elevation*(-518.2+elevation*(103.4
                            +elevation*(-12.79+elevation*0.711))),
                            -20.772/np.tan(elev_rad))))/3600.0
    elevation=elevation+np.where(np.isfinite(refraction),refraction,0.0)

    # azimuth on the full compass circle
    denom=np.cos(np.deg2rad(zenith))*np.sin(lat_rad)-np.sin(lat_rad)*0+1e-12
    cos_az=((np.sin(lat_rad)*np.cos(np.deg2rad(zenith))-np.sin(dec_rad))
            /(np.cos(lat_rad)*np.sin(np.deg2rad(zenith))+1e-12))
    cos_az=np.clip(cos_az,-1.0,1.0)
    azimuth=np.where(hour_angle>0,
                     (np.rad2deg(np.arccos(cos_az))+180.0)%360.0,
                     (540.0-np.rad2deg(np.arccos(cos_az)))%360.0)

    if single:
        return float(elevation[0]),float(azimuth[0])
    return elevation,azimuth


def save_horizon(path,stack,azimuths,transform,crs):
    """Write the horizon stack to a compressed npz as uint8 (horizon_quant units per degree)."""
    if np.nanmax(stack)*horizon_quant>255:
        raise ValueError('horizon angles exceed the uint8 range at horizon_quant='
                         +str(horizon_quant)+'; lower it rather than letting values clip')
    quant=np.clip(np.round(stack*horizon_quant),0,255).astype('uint8')
    np.savez_compressed(path,horizon=quant,azimuths=azimuths.astype('float32'),
                        transform=np.array(transform).astype('float64'),crs=str(crs))


def load_horizon(path):
    """Reads back a saved horizon stack, returning (stack_degrees, azimuths, transform, crs)."""
    from affine import Affine
    with np.load(path,allow_pickle=False) as data:
        stack=data['horizon'].astype('float32')/horizon_quant
        azimuths=data['azimuths']
        transform=Affine(*data['transform'][:6])
        crs=str(data['crs'])
    return stack,azimuths,transform,crs
