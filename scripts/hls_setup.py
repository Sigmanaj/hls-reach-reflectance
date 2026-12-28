# -*- coding: utf-8 -*-
"""
Created on 2026-08-26
"""
# Shared settings, paths, band tables, Earthdata login and request rate limiting.
# Import before geopandas or rasterio (sets GDAL_DATA and the Earthdata options).
import os as os
import sys as sys
import time as time
import netrc as netrc

########## code parameters
Nhd_projection='EPSG:4326'  # lat/long (WGS84)
Projection='ESRI:102008'  # equal-area projection for buffering in meters
dist_km=5  # km of mainstem upstream of the gage

buffer_m=400  # m, reach polygon half width
scale_buffer_by_area=True  # default: max(buffer_m, coef * totdasqkm**exp)
buffer_area_coef=6.0  # drainage-area scaling coefficient
buffer_area_exp=0.4

########## optional: buffer from measured channel width
# buffer = buffer_width_safety * (width/2 + thalweg offset + centerline shift)
buffer_from_width=False
buffer_width_safety=1.25  # multiplier on the measured requirement
buffer_min_m=250  # m, minimum half width
buffer_max_m=2000  # m, maximum half width
buffer_width_column='w_part_max'  # width column in the width summary
start_date='2013-04-01'  # HLSL30 starts 2013-04-11, HLSS30 2015-11-28
end_date=time.strftime('%Y-%m-%d')
# maximum scene cloud cover, %
max_cloud_cover=99
hls_scale=0.0001  # HLS v2.0 reflectance scale factor
hls_fill=-9999  # HLS v2.0 reflectance fill value
angle_scale=0.01  # angle bands are in hundredths of a degree
angle_fill=40000  # raw uint16 fill for the angle bands
angle_max_deg=360.0  # degrees; larger scaled angles are fill
thermal_scale=0.01  # B10/B11, hundredths of a degree Celsius
hls_res_m=30  # m, HLS grid spacing

########## paths
scripts_data_folder=os.path.dirname(os.path.realpath(__file__))  # folder this script is in
main_folder_path, scripts_filename = os.path.split(os.path.dirname(os.path.realpath(__file__)))

# output folders, each overridable with its HLS_* environment variable
Processed_data_folder=os.path.join(main_folder_path,'data')
Reach_folder=os.environ.get('HLS_REACH_FOLDER',
                            os.path.join(Processed_data_folder,'Reaches'))
Inventory_folder=os.environ.get('HLS_INVENTORY_FOLDER',
                                os.path.join(Processed_data_folder,'Inventory'))
Bands_folder=os.environ.get('HLS_BANDS_FOLDER',
                            os.path.join(Processed_data_folder,'Bands'))
Dem_folder=os.environ.get('HLS_DEM_FOLDER',
                          os.path.join(Processed_data_folder,'DEM_cache'))
Horizon_folder=os.environ.get('HLS_HORIZON_FOLDER',os.path.join(Processed_data_folder,'Horizon'))
for _f in (Processed_data_folder,Reach_folder,Inventory_folder,Bands_folder,Dem_folder,Horizon_folder):
    os.makedirs(_f,exist_ok=True)

# site list (HLS_SITE_LIST)
Site_list_file=os.environ.get('HLS_SITE_LIST',os.path.join(scripts_data_folder,'Site_list.txt'))
Cookie_file=os.path.join(Processed_data_folder,'.hls_cookies.txt')  # GDAL session cookie
Netrc_file=os.path.join(os.path.expanduser('~'),'.netrc')  # Earthdata login
# stacked band table (HLS_STACKED_FEATHER)
Stacked_feather=os.environ.get('HLS_STACKED_FEATHER',
                               os.path.join(Processed_data_folder,'HLS_reach_bands.feather'))

########## band tables
# sensor band names to common names
l30_band_map={'B01':'Coastal','B02':'Blue','B03':'Green','B04':'Red',
              'B05':'Nir','B06':'Swir1','B07':'Swir2'}
s30_band_map={'B01':'Coastal','B02':'Blue','B03':'Green','B04':'Red',
              'B8A':'Nir','B11':'Swir1','B12':'Swir2'}
reflectance_bands=['Coastal','Blue','Green','Red','Nir','Swir1','Swir2']  # harmonized bands
angle_bands=['SZA','SAA','VZA','VAA']  # sun and view angles, both products
# sensor-specific bands, null for the other sensor
l30_thermal={'B10':'Tir1'}  # L30 only
s30_rededge={'B05':'RedEdge1'}  # S30 only, 705 nm; not harmonized across sensors

collection_ids={'L30':'HLSL30_2.0','S30':'HLSS30_2.0'}  # CMR STAC collection names

########## optional measured-width inputs
# set HLS_WIDTH_SUMMARY / HLS_CENTERLINE_SUMMARY to use them
Width_summary_csv=os.environ.get('HLS_WIDTH_SUMMARY','')
Centerline_summary_csv=os.environ.get('HLS_CENTERLINE_SUMMARY','')

########## National Inventory of Dams
# optional local NID geopackage (HLS_NID_GPKG), from https://nid.sec.usace.army.mil
Nid_gpkg=os.environ.get('HLS_NID_GPKG','')
Nid_min_storage=1000  # acre-ft; a dam is kept if it passes storage or height
Nid_min_height=20  # ft
Nid_working_crs='EPSG:5070'  # CRS for dam distances
Nid_corridor_m=1000  # m, search corridor around the flowlines
Nid_tolerance_m=250  # m, maximum distance from a dam to the network
Nid_trace_km=500  # km upstream to search
Nid_major_storage=10000  # acre-ft, threshold for the dam_major_* columns

########## cross-sensor reference
# other sensors are adjusted to HLS, not the reverse
reference_sensor='HLS'
Stac_url='https://cmr.earthdata.nasa.gov/stac/LPCLOUD/search'  # search needs no login
Nldi_url='https://api.water.usgs.gov/nldi/linked-data'  # USGS NLDI
Fabric_url='https://api.water.usgs.gov/fabric/pygeoapi/collections'  # USGS NHDPlusV2 features (NHGF)
Dem_url='https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/USGS_Seamless_DEM_13.vrt'  # USGS 3DEP 1/3 arc-second (10 m)
Usgs_timeout_s=120  # s


class RateLimiter:
    """Token-bucket request rate limiter shared across worker threads."""

    def __init__(self,rate_per_sec,capacity=None):
        import threading as threading
        self.rate=float(rate_per_sec)
        self.capacity=float(capacity if capacity is not None else max(1.0,rate_per_sec))
        self._tokens=self.capacity
        self._last=time.monotonic()
        self._lock=threading.Lock()
        self._penalty_until=0.0
        self.n_throttled=0

    def acquire(self,tokens=1.0):
        """Block until tokens are available, then spend them."""
        while True:
            with self._lock:
                now=time.monotonic()
                # a penalty pauses refilling
                if now>=self._penalty_until:
                    elapsed=now-self._last
                    self._tokens=min(self.capacity,self._tokens+elapsed*self.rate)
                self._last=now
                if self._tokens>=tokens:
                    self._tokens-=tokens
                    return
                # time until enough tokens
                shortfall=tokens-self._tokens
                wait=max(shortfall/self.rate,self._penalty_until-now,0.01)
            time.sleep(min(wait,5.0))

    def penalize(self,seconds=10.0):
        """Slow the whole run down after the server signals throttling."""
        with self._lock:
            self.n_throttled+=1
            self._tokens=0.0
            self._penalty_until=max(self._penalty_until,time.monotonic()+seconds)

    def set_rate(self,rate_per_sec):
        """Change the request rate during a run (used by AdaptiveRate)."""
        with self._lock:
            self.rate=float(rate_per_sec)
            self.capacity=max(1.0,self.rate)
            self._tokens=min(self._tokens,self.capacity)


class AdaptiveRate:
    """Adjust a RateLimiter's rate as the server slows down or recovers.

    Parameters
    ----------
    limiter : RateLimiter
        Limiter whose rate is adjusted.
    max_rate : float
        Highest rate, requests/s.
    min_rate : float
        Lowest rate after throttling or timeouts, requests/s.
    cut_factor : float
        Fraction of the rate kept on each cut.
    step : float
        Rate increase after a calm period, requests/s.
    slow_factor : float
        Cut when the median read time exceeds this multiple of the fastest median.
    slow_floor : float
        Lowest rate for slow-read cuts, as a fraction of max_rate.
    window : int
        Number of recent reads in the median.
    cooldown_s, calm_s : float
        s between cuts, and s without a cut before stepping up.
    clock : callable
        Time source in seconds.
    """

    def __init__(self,limiter,max_rate,min_rate=3.0,cut_factor=0.6,step=1.0,slow_factor=2.5,slow_floor=0.5,
                 window=60,cooldown_s=60.0,calm_s=120.0,clock=time.monotonic):
        import threading as threading
        from collections import deque
        self.limiter=limiter;self.max_rate=float(max_rate);self.min_rate=float(min(min_rate,max_rate))
        self.cut_factor=cut_factor;self.step=step;self.slow_factor=slow_factor;self.window=window
        self.slow_min=max(self.min_rate,slow_floor*self.max_rate)
        self.cooldown_s=cooldown_s;self.calm_s=calm_s;self.clock=clock
        self._reads=deque(maxlen=window);self._lock=threading.Lock()
        self.baseline=None;self._last_change=clock();self._last_cut=-1e9;self._n=0
        self.n_cuts=0

    def _set(self,rate,why):
        rate=max(self.min_rate,min(self.max_rate,rate))
        if abs(rate-self.limiter.rate)<1e-9:
            return
        print('   request rate %.0f -> %.0f per second (%s)'%(self.limiter.rate,rate,why),flush=True)
        self.limiter.set_rate(rate)
        self._last_change=self.clock()

    def _cut(self,why,floor):
        now=self.clock()
        if now-self._last_cut<self.cooldown_s or self.limiter.rate<=floor:
            return
        self._last_cut=now;self.n_cuts+=1
        self._set(max(floor,self.limiter.rate*self.cut_factor),why)

    def throttled(self):
        """Call when the server throttles or a read times out."""
        with self._lock:
            self._cut('server throttling or timeouts',self.min_rate)

    def read_ok(self,seconds):
        """Call with the time one successful remote read took, in s."""
        import statistics
        with self._lock:
            self._reads.append(seconds);self._n+=1
            if len(self._reads)<self.window or self._n%10:
                return
            med=statistics.median(self._reads)
            if self.baseline is None or med<self.baseline:
                self.baseline=med
            if med>self.slow_factor*self.baseline:
                self._cut('reads slowed to %.1f s, %.1fx normal'%(med,med/self.baseline),self.slow_min)
            elif (self.clock()-max(self._last_change,self._last_cut)>=self.calm_s
                  and self.limiter.rate<self.max_rate and med<=1.5*self.baseline):
                self._set(self.limiter.rate+self.step,'server keeping up')


def shrink_dtypes(df):
    """Downcast floats, integers and repeated strings to save memory. Returns a new frame."""
    import pandas as pd
    out=df.copy()
    for col in out.columns:
        kind=out[col].dtype.kind
        if kind=='f':
            out[col]=out[col].astype('float32')
        elif kind in 'iu':
            out[col]=pd.to_numeric(out[col],downcast='integer')
        elif kind=='O' and out[col].nunique(dropna=False)<max(1,len(out)//2):
            out[col]=out[col].astype('category')
    return out


def width_buffer_table(verbose=True):
    """Per-site buffer half width from measured channel widths.

    Returns
    -------
    dict
        {site: (buffer_m, note)}; empty when buffer_from_width is off or the width summary is missing.
    """
    import pandas as pd
    import numpy as np

    if not buffer_from_width:
        return {}
    if not os.path.exists(Width_summary_csv):
        if verbose:
            print('no width summary set (HLS_WIDTH_SUMMARY)')
            print('  buffer falls back to '
                  +('drainage area scaling' if scale_buffer_by_area else str(buffer_m)+' m flat'))
        return {}

    widths=pd.read_csv(Width_summary_csv)
    if buffer_width_column not in widths.columns:
        if verbose:
            print('width summary has no '+buffer_width_column+' column, buffer falls back')
        return {}

    # centerline shift, from the centerline summary
    shift={}
    if os.path.exists(Centerline_summary_csv):
        lines=pd.read_csv(Centerline_summary_csv)
        if 'shift_max_m' in lines.columns:
            shift=dict(zip(lines['gage'],pd.to_numeric(lines['shift_max_m'],errors='coerce')))
    elif verbose:
        print('no centerline summary at '+Centerline_summary_csv
              +' - buffers will not include the NHD offset term and may run narrow')

    out={}
    for _,row in widths.iterrows():
        site=str(row['gage'])
        half_width=pd.to_numeric(row.get(buffer_width_column),errors='coerce')
        if not np.isfinite(half_width) or half_width<=0:
            continue
        half_width=float(half_width)/2.0
        thal=pd.to_numeric(row.get('thal_off_max_m'),errors='coerce')
        thal=float(thal) if np.isfinite(thal) else 0.0
        nhd=shift.get(site,np.nan)
        nhd=float(nhd) if np.isfinite(nhd) else 0.0

        need=half_width+thal+nhd
        buffer=float(np.clip(buffer_width_safety*need,buffer_min_m,buffer_max_m))
        buffer=float(np.ceil(buffer/10.0)*10.0)  # round up to 10 m
        note=('half width '+'{:.0f}'.format(half_width)+' m + thalweg offset '
              +'{:.0f}'.format(thal)+' m + NHD offset '+'{:.0f}'.format(nhd)+' m = '
              +'{:.0f}'.format(need)+' m needed')
        if buffer_width_safety*need>buffer_max_m:
            note+=', CAPPED at '+str(buffer_max_m)+' m'
        elif buffer_width_safety*need<buffer_min_m:
            note+=', floored at '+str(buffer_min_m)+' m'
        out[site]=(buffer,note)

    if verbose and out:
        print('measured buffer widths available for '+str(len(out))+' sites from '
              +os.path.basename(Width_summary_csv))
    return out


def _set_gdal_data():
    """Set GDAL_DATA and PROJ_DATA from the conda environment (before geopandas is imported)."""
    for var,sub in (('GDAL_DATA','gdal'),('PROJ_DATA','proj')):
        if var in os.environ:
            continue
        path=os.path.join(sys.prefix,'Library','share',sub)
        if os.path.isdir(path):
            os.environ[var]=path


_set_gdal_data()  # runs on import, no network access


def band_map(product):
    """Returns the sensor band name -> harmonized band name map for 'L30' or 'S30'."""
    if product=='L30':
        m=dict(l30_band_map)
        m.update(l30_thermal)
        return m
    if product=='S30':
        m=dict(s30_band_map)
        m.update(s30_rededge)
        return m
    raise ValueError("product must be 'L30' or 'S30', got "+repr(product))


def gdal_env():
    """Set the GDAL options for reading protected HLS COGs over /vsicurl. Returns os.environ."""
    env=os.environ
    env['GDAL_HTTP_NETRC']='YES'
    env['GDAL_HTTP_NETRC_FILE']=Netrc_file
    env['GDAL_HTTP_COOKIEFILE']=Cookie_file  # read the session cookie
    env['GDAL_HTTP_COOKIEJAR']=Cookie_file  # write the session cookie
    env['GDAL_DISABLE_READDIR_ON_OPEN']='EMPTY_DIR'  # skip directory listing on open
    env['CPL_VSIL_CURL_ALLOWED_EXTENSIONS']='.tif'  # fetch only .tif files
    env['GDAL_HTTP_MAX_RETRY']='6'  # retry throttled requests
    env['GDAL_HTTP_RETRY_DELAY']='3'
    env['GDAL_HTTP_CONNECTTIMEOUT']='30'  # s
    env['GDAL_HTTP_TIMEOUT']='120'  # s
    env['CPL_VSIL_CURL_USE_HEAD']='NO'
    env['VSI_CACHE']='TRUE'  # cache fetched byte ranges
    env['VSI_CACHE_SIZE']='134217728'  # 128 MB
    _set_gdal_data()
    return env


def earthdata_login():
    """Read the Earthdata username and password from ~/.netrc. Returns (login, password)."""
    if not os.path.exists(Netrc_file):
        raise RuntimeError('no ~/.netrc found at '+Netrc_file+'\n'
                           'create one containing a single line:\n'
                           '  machine urs.earthdata.nasa.gov login YOURUSER password YOURPASS')
    auth=netrc.netrc(Netrc_file).authenticators('urs.earthdata.nasa.gov')
    if auth is None:
        raise RuntimeError(Netrc_file+' has no entry for urs.earthdata.nasa.gov')
    return auth[0], auth[2]


def check_earthdata(verbose=True):
    """Read 2 kB of a known HLS granule to test the Earthdata login. Returns True or False."""
    import requests as requests
    from urllib.parse import urlparse

    class _EarthdataSession(requests.Session):
        """Session that keeps the Authorization header on Earthdata redirects."""
        def rebuild_auth(self,prepared_request,response):
            if 'Authorization' in prepared_request.headers:
                orig=urlparse(response.request.url).hostname
                new=urlparse(prepared_request.url).hostname
                if orig!=new and new!='urs.earthdata.nasa.gov' and orig!='urs.earthdata.nasa.gov':
                    del prepared_request.headers['Authorization']

    probe=('https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/HLSS30.020/'
           'HLS.S30.T12SWH.2023154T175921.v2.0/HLS.S30.T12SWH.2023154T175921.v2.0.B04.tif')
    try:
        login,password=earthdata_login()
    except RuntimeError as err:
        print('Earthdata check failed: '+str(err))
        return False

    session=_EarthdataSession()
    session.auth=(login,password)
    try:
        r=session.get(probe,headers={'Range':'bytes=0-2047'},timeout=120)
    except Exception as err:
        print('Earthdata check failed: could not reach LP DAAC - '+str(err))
        return False

    if r.status_code in (200,206) and r.content[:2] in (b'II',b'MM'):  # TIFF byte-order marker
        if verbose:
            print('Earthdata login OK for '+login)
        return True

    print('Earthdata check failed for user '+login+' (HTTP '+str(r.status_code)+')')
    print('  server said: '+r.text[:300].strip())
    print('  fix at https://urs.earthdata.nasa.gov/ , then re-run. Two things to confirm there:')
    print('   1. the account is active and the password is current')
    print('   2. "LP DAAC Data Pool" is authorized under Applications -> Authorized Apps')
    return False
