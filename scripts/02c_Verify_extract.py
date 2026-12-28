# -*- coding: utf-8 -*-
"""
Created on 2026-08-27
"""
# Pre-flight checks before step 3: environment, masks, inventory, real granules, cross-checks, step 4
# importing packages
import numpy as np
import pandas as pd
import os
import sys
import time
import runpy
import importlib.util
import hls_setup as cfg # shared paths, band tables and run parameters
cfg.gdal_env()

import geopandas as gpd
import rasterio
import hls_masks as masks # masking code under test
import hls_terrain as terrain # horizon and solar position

########## code parameters
# granule selection
sites_to_test=0 # 0 = every site in the inventory
max_granules=20 # max granules read
clear_cloud_max=5.0 # scene cloud %
cloudy_range=(55.0,95.0) # scene cloud %
high_sun_months=(6,7,8)
low_sun_months=(12,1,2)
run_step4=True
keep_sandbox=True

# cross-check tolerances
tol_solar_elev_deg=3.0 # degrees
tol_solar_azim_deg=8.0 # degrees
warn_solar_elev_deg=0.3 # degrees
warn_solar_azim_deg=1.5
tol_shadow_frac=0.12
tol_poly_pixels_frac=0.25
tol_cross_tile_rel=0.10 # relative
tol_cross_tile_abs=0.005 # reflectance

# plausible water reflectance ranges
water_band_max={'Coastal':0.35,'Blue':0.35,'Green':0.40,'Red':0.40,'Nir':0.30,
                'Swir1':0.20,'Swir2':0.15}
water_band_min=-0.05
tir_range=(-40.0,60.0) # degrees C

Scripts_folder=os.path.dirname(os.path.realpath(__file__))
Reach_gpkg=os.path.join(cfg.Reach_folder,'Reach_polygons.gpkg')
Reach_summary_csv=os.path.join(cfg.Reach_folder,'Reach_summary.csv')
Inventory_all=os.path.join(cfg.Inventory_folder,'HLS_granule_inventory.csv')
Verify_folder=os.path.join(cfg.Processed_data_folder,'Verify')
Diagnostics_folder=os.path.join(cfg.Processed_data_folder,'Diagnostics')
Report_txt=os.path.join(Diagnostics_folder,'Verify_report.txt')
Rows_csv=os.path.join(Verify_folder,'Verify_rows.csv')
for _f in (Verify_folder,Diagnostics_folder):
    os.makedirs(_f,exist_ok=True)


########## report
results=[] # (level, section, message)
_transcript=[]


def say(text=''):
    """Prints and keeps a copy for the report file."""
    print(text)
    _transcript.append(text)


def record(level,section,message):
    """Files one check result (level is PASS, WARN or FAIL)."""
    results.append((level,section,message))
    if level!='PASS':
        say('   ['+level+'] '+message)


def expect(condition,section,message,level='FAIL',detail=''):
    """Records PASS if condition holds, otherwise level. Returns the condition."""
    good=bool(condition)
    record('PASS' if good else level,section,message+(('  -  '+detail) if detail and not good
                                                     else ''))
    return good


def section(letter,title):
    say('')
    say('='*96)
    say('  '+letter+'.  '+title)
    say('='*96)


########## step 3 import
def load_step3():
    """Imports 03_HLS_extract.py as a module."""
    path=os.path.join(Scripts_folder,'03_HLS_extract.py')
    spec=importlib.util.spec_from_file_location('step3_hls_extract',path)
    module=importlib.util.module_from_spec(spec)
    sys.modules['step3_hls_extract']=module
    spec.loader.exec_module(module)
    return module


########## A - environment, paths, credentials
def check_environment():
    section('A','environment, paths and configuration')
    import scipy as scipy
    import pyarrow as pyarrow
    import shapely as shapely
    say('   python      '+sys.version.split()[0]+'  ('+sys.prefix+')')
    say('   numpy '+np.__version__+'   pandas '+pd.__version__+'   scipy '+scipy.__version__)
    say('   rasterio '+rasterio.__version__+'   gdal '+rasterio.__gdal_version__
        +'   geopandas '+gpd.__version__)
    say('   shapely '+shapely.__version__+'   pyarrow '+pyarrow.__version__)

    expect(os.environ.get('GDAL_DATA') and os.path.isdir(os.environ['GDAL_DATA']),
           'A','GDAL_DATA points at a real directory','WARN',
           'unset - pyogrio will warn on every call and some projections may fail')
    expect(os.path.exists(cfg.Netrc_file),'A','~/.netrc exists',
           detail='no '+cfg.Netrc_file+', step 3 cannot read a single pixel')
    expect(os.path.exists(Reach_gpkg),'A','reach polygons from step 1 exist',
           detail='no '+Reach_gpkg+', run 01_Reach_polygons.py')
    expect(os.path.exists(Inventory_all),'A','granule inventory from step 2 exists',
           detail='no '+Inventory_all+', run 02_HLS_search.py')
    expect(os.path.exists(cfg.Nid_gpkg),'A','NID geopackage present','WARN',
           'no '+cfg.Nid_gpkg+' - the dam columns in Reach_summary.csv are null')
    if cfg.buffer_from_width:
        expect(os.path.exists(cfg.Width_summary_csv),'A','width summary present','WARN',
               'no '+cfg.Width_summary_csv+' - buffers fall back off the measured width')

    # scale, fill and band constants
    expect(cfg.hls_scale==0.0001,'A','hls_scale is the v2.0 reflectance scale factor',
           detail='hls_scale='+str(cfg.hls_scale))
    expect(cfg.hls_fill==-9999,'A','hls_fill is the v2.0 fill value',
           detail='hls_fill='+str(cfg.hls_fill))
    expect(cfg.angle_scale==0.01,'A','angle_scale is hundredths of a degree',
           detail='angle_scale='+str(cfg.angle_scale))
    expect(cfg.s30_band_map.get('B8A')=='Nir','A',
           'Sentinel Nir maps from B8A, not B08 - the narrow 865 nm band matching OLI B05',
           detail='S30 Nir comes from '+str([k for k,v in cfg.s30_band_map.items() if v=='Nir']))
    expect(cfg.l30_band_map.get('B05')=='Nir','A','Landsat Nir maps from B05')
    expect(cfg.reference_sensor=='HLS','A','HLS is the cross-sensor reference')

    # free disk space
    try:
        import shutil as shutil
        free_gb=shutil.disk_usage(cfg.Processed_data_folder).free/1e9
        say('   free space on the output volume: '+'{:.1f}'.format(free_gb)+' GB')
        expect(free_gb>2.0,'A','at least 2 GB free where the output is written','WARN',
               '{:.1f}'.format(free_gb)+' GB free')
    except Exception as err:
        record('WARN','A','could not measure free disk space: '+str(err))

    ok=cfg.check_earthdata()
    expect(ok,'A','Earthdata login reads a known HLS granule',
           detail='fix the login before running step 3; a bad account looks like a corrupt raster')
    return ok


########## B - masking code on crafted input
def check_fmask_bits():
    """Fmask bit unpacking against values built from the User Guide bit layout."""
    cases={'clear':0,
           'cirrus':1<<0,
           'cloud':1<<1,
           'adjacent':1<<2,
           'cloud_shadow':1<<3,
           'snow_ice':1<<4,
           'water':1<<5,
           'snow_and_water':(1<<4)|(1<<5),
           'aerosol_high':3<<6,
           'fill':255}
    arr=np.array([[cases[k] for k in cases]],dtype='uint8')
    fm=masks.unpack_fmask(arr)
    idx={k:i for i,k in enumerate(cases)}

    for flag in ('cirrus','cloud','adjacent','cloud_shadow','snow_ice','water'):
        expect(bool(fm[flag][0,idx[flag]]),'B','Fmask bit for '+flag+' unpacks at its own value')
        expect(not bool(fm[flag][0,idx['clear']]),'B','Fmask '+flag+' is False on a clear pixel')
    expect(int(fm['aerosol'][0,idx['aerosol_high']])==3,'B',
           'Fmask aerosol unpacks as a 2-bit level, not a flag',
           detail='got '+str(int(fm['aerosol'][0,idx['aerosol_high']])))
    expect(int(fm['aerosol'][0,idx['clear']])==0,'B','Fmask aerosol is 0 on a clear pixel')
    expect(bool(fm['fill'][0,idx['fill']]),'B','Fmask 255 is fill')
    expect(not bool(fm['fill'][0,idx['clear']]),'B','Fmask 0 is not fill')

    # snow on turbid water
    bad_keep=masks.cloud_mask(fm,snow_unless_water=True)
    bad_drop=masks.cloud_mask(fm,snow_unless_water=False)
    expect(not bool(bad_keep[0,idx['snow_and_water']]),'B',
           'snow_unless_water=True keeps a pixel flagged both snow and water')
    expect(bool(bad_drop[0,idx['snow_and_water']]),'B',
           'snow_unless_water=False drops it, so the switch actually switches')
    expect(bool(bad_keep[0,idx['snow_ice']]),'B','snow without water is still dropped')
    expect(bool(bad_keep[0,idx['cloud']]) and bool(bad_keep[0,idx['cloud_shadow']]),'B',
           'cloud and cloud shadow are always dropped')
    expect(bool(bad_keep[0,idx['fill']]),'B','fill is always dropped')
    expect(not bool(bad_keep[0,idx['aerosol_high']]),'B',
           'high aerosol is recorded, not masked - it is a warning column, not a gate')
    expect(not bool(bad_keep[0,idx['water']]),'B','a plain water pixel survives the cloud mask')

    # cloud dilation
    single=np.zeros((7,7),dtype=bool); single[3,3]=True
    grown=masks.dilate_clouds(single,1)
    expect(int(grown.sum())==9,'B','dilate_clouds grows one pixel into its eight neighbors',
           detail='got '+str(int(grown.sum()))+' pixels')
    expect(int(masks.dilate_clouds(np.zeros((5,5),dtype=bool),1).sum())==0,'B',
           'dilate_clouds on an empty mask stays empty')


def check_dswe():
    """DSWE and the water mask on spectra with a known answer."""
    spectra={'clear water':      {'Coastal':0.06,'Blue':0.050,'Green':0.045,'Red':0.025,
                                  'Nir':0.012,'Swir1':0.006,'Swir2':0.004},
             'turbid water':     {'Coastal':0.08,'Blue':0.070,'Green':0.120,'Red':0.100,
                                  'Nir':0.050,'Swir1':0.020,'Swir2':0.012},
             'green vegetation': {'Coastal':0.02,'Blue':0.030,'Green':0.060,'Red':0.040,
                                  'Nir':0.350,'Swir1':0.180,'Swir2':0.100},
             'dry sand bank':    {'Coastal':0.20,'Blue':0.220,'Green':0.260,'Red':0.300,
                                  'Nir':0.340,'Swir1':0.380,'Swir2':0.330},
             'shaded bare rock': {'Coastal':0.014,'Blue':0.012,'Green':0.010,'Red':0.008,
                                  'Nir':0.006,'Swir1':0.004,'Swir2':0.003}}
    names=list(spectra)
    b={band:np.array([[spectra[n][band] for n in names]],dtype='float32')
       for band in ('Coastal','Blue','Green','Red','Nir','Swir1','Swir2')}
    water,klass=masks.water_mask(b)
    got={n:(int(klass[0,i]),bool(water[0,i])) for i,n in enumerate(names)}
    for n in names:
        say('      '+n.ljust(18)+'DSWE class '+str(got[n][0])+'   water='+str(got[n][1]))

    expect(got['clear water'][0]==1 and got['clear water'][1],'B',
           'clear water is high-confidence DSWE and kept',detail=str(got['clear water']))
    expect(got['turbid water'][1],'B','turbid water is kept - the case plain DSWE demotes',
           detail=str(got['turbid water']))
    expect(got['green vegetation'][0]==0 and not got['green vegetation'][1],'B',
           'green vegetation is not water',detail=str(got['green vegetation']))
    expect(got['dry sand bank'][0]==0 and not got['dry sand bank'][1],'B',
           'a dry sand bank is not water',detail=str(got['dry sand bank']))
    expect(got['shaded bare rock'][1],'B',
           'shaded bare rock IS called water by DSWE - which is why the terrain-shadow mask is on',
           'WARN',detail='DSWE no longer calls dark rock water: '+str(got['shaded bare rock']))

    # turbidity rescue
    found=None
    for swir1 in np.arange(0.02,0.14,0.01):
        for red in np.arange(0.005,0.040,0.005):
            probe={'Coastal':0.07,'Blue':0.06,'Green':0.09,'Red':float(red),
                   'Nir':0.05,'Swir1':float(swir1),'Swir2':0.03}
            pb={k:np.array([[v]],dtype='float32') for k,v in probe.items()}
            w,kl=masks.water_mask(pb)
            if 2<=int(kl[0,0])<=4 and bool(w[0,0]):
                found=(probe,int(kl[0,0])); break
        if found:
            break
    if found:
        expect(True,'B','the green/red turbidity test rescues DSWE class '+str(found[1])
               +' water (Swir1='+'{:.2f}'.format(found[0]['Swir1'])+', Red='
               +'{:.3f}'.format(found[0]['Red'])+')')
    else:
        record('WARN','B','found no lower-class DSWE spectrum that the turbidity test rescues - '
               'water_mask may be collapsing to dswe==1 only')

    # snow color test
    snowy={'muddy water':     [0.083,0.144,0.201,0.229,0.008,0.007],
           'fresh snow':      [0.90,0.90,0.85,0.75,0.10,0.08],
           'white ice':       [0.50,0.50,0.45,0.35,0.05,0.04],
           'gray river ice':  [0.15,0.15,0.13,0.10,0.03,0.02]}
    sb={band:np.array([[v[i] for v in snowy.values()]],dtype='float32')
        for i,band in enumerate(('Blue','Green','Red','Nir','Swir1','Swir2'))}
    fm_snow={'snow_ice':np.ones((1,len(snowy)),bool),'water':np.zeros((1,len(snowy)),bool)}
    kept=dict(zip(snowy,masks.muddy_snow(fm_snow,sb)[0].tolist()))
    expect(kept['muddy water'] and not any(kept[n] for n in ('fresh snow','white ice','gray river ice')),
           'B','the snow color test keeps muddy water and rejects snow and ice',detail=str(kept))

    # muddy rescue
    rescue_in={'very muddy water':[0.096,0.165,0.251,0.336,0.018,0.014],
               'fresh snow':      [0.90,0.90,0.85,0.75,0.10,0.08],
               'white ice':       [0.50,0.50,0.45,0.35,0.05,0.04],
               'wet braid bar':   [0.029,0.053,0.063,0.092,0.083,0.059]}
    rb={band:np.array([[v[i] for v in rescue_in.values()]],dtype='float32')
        for i,band in enumerate(('Blue','Green','Red','Nir','Swir1','Swir2'))}
    w_on,kl=masks.water_mask(rb,muddy_rescue=True)
    w_off,_=masks.water_mask(rb)
    got=dict(zip(rescue_in,zip(kl[0].tolist(),w_on[0].tolist())))
    expect(got['very muddy water'][1] and not w_off[0,0]
           and not any(got[n][1] for n in ('fresh snow','white ice','wet braid bar')),
           'B','the muddy rescue keeps very muddy water and rejects snow, ice and a braid bar',
           detail=str(got))

    # sediment index signs
    clear={k:v for k,v in spectra['clear water'].items()}
    turbid={k:v for k,v in spectra['turbid water'].items()}
    sc=masks.sediment_indices(clear); st=masks.sediment_indices(turbid)
    expect(st['NDSSI']<sc['NDSSI'],'B','NDSSI falls with sediment load',
           detail='clear '+'{:.3f}'.format(sc['NDSSI'])+' vs turbid '+'{:.3f}'.format(st['NDSSI']))
    for name in ('NDTI','NSMI','MSR','R_minus_B','N_minus_B'):
        expect(st[name]>sc[name],'B',name+' rises with sediment load',
               detail='clear '+'{:.4f}'.format(sc[name])+' vs turbid '+'{:.4f}'.format(st[name]))

    # derived feature count
    n_derived=(len(masks.band_ratios(clear))+len(masks.water_indices(clear))
               +len(masks.sediment_indices(clear))+len(masks.chromaticity(clear)))
    expect(n_derived==80,'B','step 4 adds the documented 80 derived features',
           detail='counted '+str(n_derived)+' (ratios '+str(len(masks.band_ratios(clear)))
           +', water '+str(len(masks.water_indices(clear)))+', sediment '
           +str(len(masks.sediment_indices(clear)))+', chroma '
           +str(len(masks.chromaticity(clear)))+')')
    chroma=masks.chromaticity(turbid)
    expect(0.0<=float(chroma['hue_angle'])<360.0,'B','hue angle lands on the compass circle',
           detail=str(chroma['hue_angle']))
    # divide by zero returns nan
    allvals=list(masks.band_ratios(clear).values())+list(masks.water_indices(clear).values()) \
            +list(masks.sediment_indices(clear).values())+list(chroma.values())
    expect(not any(np.isinf(np.asarray(v,dtype='float64')).any() for v in allvals),'B',
           'no derived feature returns an infinity')


def check_connectivity_and_erosion():
    """Connectivity and the edge shrink on synthetic blobs."""
    water=np.zeros((12,12),dtype=bool)
    water[1:5,1:5]=True
    water[7:11,7:11]=True # off-channel blob
    line=np.zeros((12,12),dtype=bool)
    line[2,0:12]=True # centerline through the first blob only

    kept=masks.connect_to_centerline(water,line)
    expect(int(kept.sum())==16,'B','connectivity keeps the blob the centerline crosses',
           detail=str(int(kept.sum()))+' pixels kept, expected 16')
    expect(not kept[8,8],'B','connectivity drops the blob the centerline misses')
    expect(int(masks.connect_to_centerline(water,np.zeros((12,12),dtype=bool)).sum())==0,'B',
           'an empty centerline mask keeps nothing, so step 3 falls back rather than guessing')

    # diagonal connectivity
    diag=np.zeros((6,6),dtype=bool); diag[1,1]=True; diag[2,2]=True
    dline=np.zeros((6,6),dtype=bool); dline[1,1]=True
    expect(int(masks.connect_to_centerline(diag,dline).sum())==2,'B',
           'connectivity is eight-way, so a diagonal contact is one blob')

    # edge shrink
    block=np.zeros((9,9),dtype=bool); block[2:7,2:7]=True
    expect(int(masks.shrink_water_edge(block,1).sum())==9,'B',
           'the edge shrink takes one ring off a 5x5 block, leaving 3x3',
           detail=str(int(masks.shrink_water_edge(block,1).sum()))+' left, expected 9')
    thin=np.zeros((9,9),dtype=bool); thin[4,1:8]=True
    expect(int(masks.shrink_water_edge(thin,1).sum())==0,'B',
           'the edge shrink empties a one-pixel-wide channel - which step 3 must back out of')
    expect(int(masks.shrink_water_edge(block,0).sum())==25,'B',
           'n_pixels=0 skips the shrink entirely')


def check_terrain():
    """Horizon shadow lookup and solar position against known geometry."""
    # uniform 20 degree skyline
    stack=np.full((36,4,4),20.0,dtype='float32')
    azimuths=np.arange(0,360,10.0,dtype='float32')
    expect(masks is not None and terrain.shadow_mask(stack,azimuths,180.0,10.0).all(),'B',
           'a 20 degree skyline shades a 10 degree sun')
    expect(not terrain.shadow_mask(stack,azimuths,180.0,30.0).any(),'B',
           'a 20 degree skyline does not shade a 30 degree sun')

    # azimuth bracketing
    stack2=np.zeros((36,2,2),dtype='float32')
    stack2[9]=15.0 # degrees
    stack2[10]=25.0 # degrees
    expect(terrain.shadow_mask(stack2,azimuths,95.0,20.0).all(),'B',
           'the horizon lookup takes the larger of the two bracketing bearings')
    expect(not terrain.shadow_mask(stack2,azimuths,95.0,30.0).any(),'B',
           'and still lets a sun above both through')

    # horizon angle of a wall
    dem=np.zeros((40,40),dtype='float32')
    dem[:,30:]=300.0 # 300 m wall, 10 pixels east
    from affine import Affine
    tr=Affine(30.0,0.0,0.0,0.0,-30.0,0.0)
    angles=terrain.horizon_angle(dem,tr,90.0) # due east
    expect_deg=np.degrees(np.arctan(300.0/(30.0*10.0)))
    got=float(angles[20,20])
    expect(abs(got-expect_deg)<1.5,'B','a 300 m wall 300 m east gives a 45 degree horizon',
           detail='got '+'{:.2f}'.format(got)+', expected '+'{:.2f}'.format(expect_deg))
    expect(float(angles[20,35])==0.0,'B','a pixel on top of the wall sees open sky to the east')

    # solar noon elevation
    lat=38.5; lon=-110.0
    elev,azim=terrain.solar_position(pd.Timestamp('2023-06-21T19:20:00Z'),lat,lon)
    solstice_max=90.0-abs(lat-23.44)
    expect(abs(elev-solstice_max)<1.5,'B',
           'solar elevation at solstice local noon matches 90 - |lat - declination|',
           detail='got '+'{:.2f}'.format(elev)+', expected about '
           +'{:.2f}'.format(solstice_max))
    expect(150.0<azim<210.0,'B','solar azimuth at local noon is roughly due south',
           detail='got '+'{:.1f}'.format(azim))
    night,_=terrain.solar_position(pd.Timestamp('2023-06-21T08:00:00Z'),lat,lon)
    expect(night<0.0,'B','the sun is below the horizon at local midnight',
           detail='got '+'{:.2f}'.format(night))
    # horizon cache byte quantization
    try:
        terrain.save_horizon(os.path.join(Verify_folder,'_quant_probe.npz'),
                             np.full((2,2,2),200.0,dtype='float32'),azimuths[:2],
                             Affine(30.0,0,0,0,-30.0,0),'EPSG:5070')
        record('FAIL','B','save_horizon accepted horizon angles that overflow its uint8 store')
    except ValueError:
        record('PASS','B','save_horizon refuses angles that would clip its uint8 quantization')
    finally:
        probe=os.path.join(Verify_folder,'_quant_probe.npz')
        if os.path.exists(probe):
            os.remove(probe)


def check_checkpointing(step3):
    """Step 3's crash recovery on fake rows in a scratch parts folder."""
    real_parts=step3.Parts_folder
    scratch=os.path.join(Verify_folder,'parts_test')
    try:
        os.makedirs(scratch,exist_ok=True)
        for old in os.listdir(scratch):
            os.remove(os.path.join(scratch,old))
        step3.Parts_folder=scratch

        def fake(granule,site,n_water):
            return {'granule':granule,'site':site,'datetime':'2020-01-01T00:00:00Z',
                    'n_water':n_water,'Red':0.1}

        # first flush
        index=step3.flush_checkpoint('TEST','',[fake('g1','A',5)],[('g1',1),('g2',0)],0)
        done,frames=step3.load_checkpoint('TEST','')
        expect(done=={'g1','g2'},'B',
               'the checkpoint ledger records a granule that produced no row, so a resume does not '
               're-read every clouded granule',detail='ledger holds '+str(sorted(done)))
        expect(sum(len(f) for f in frames)==1,'B','the checkpoint reads its rows back',
               detail=str(sum(len(f) for f in frames))+' rows')

        # second flush appends
        index=step3.flush_checkpoint('TEST','',[fake('g3','A',7)],[('g3',1)],index)
        done,frames=step3.load_checkpoint('TEST','')
        expect(done=={'g1','g2','g3'},'B','a second flush appends to the ledger')
        expect(sum(len(f) for f in frames)==2,'B','and adds a part rather than overwriting one',
               detail=str(len(frames))+' parts, '+str(sum(len(f) for f in frames))+' rows')

        # replayed part is deduplicated
        step3.flush_checkpoint('TEST','',[fake('g3','A',7)],[],index)
        _,frames=step3.load_checkpoint('TEST','')
        merged=pd.concat(frames,ignore_index=True)
        deduped=merged.drop_duplicates(['granule','site'],keep='first')
        expect(len(merged)==3 and len(deduped)==2,'B',
               'a replayed part is deduped on (granule, site) rather than double counted',
               detail=str(len(merged))+' rows concatenated, '+str(len(deduped))+' after dedupe')

        # part file names
        import glob as glob
        names=os.listdir(scratch)
        expect(not any(n.endswith('_HLS.feather') for n in names),'B',
               "no checkpoint part matches step 4's *_HLS.feather glob",
               detail='these would be picked up: '
               +str([n for n in names if n.endswith('_HLS.feather')]))
        expect(os.path.dirname(step3.part_files('TEST','')[0])!=cfg.Bands_folder,'B',
               'the parts live in a subfolder of Bands, not beside the tile outputs')

        step3.clear_checkpoint('TEST','')
        done,frames=step3.load_checkpoint('TEST','')
        expect(not done and not frames,'B',
               'clearing the checkpoint removes the ledger and every part',
               detail='left behind '+str(os.listdir(scratch)))
    except Exception as err:
        record('FAIL','B','the checkpoint round trip raised '+type(err).__name__+': '+str(err))
    finally:
        step3.Parts_folder=real_parts
        if os.path.isdir(scratch):
            for old in os.listdir(scratch):
                try:
                    os.remove(os.path.join(scratch,old))
                except OSError:
                    pass
            try:
                os.rmdir(scratch)
            except OSError:
                pass


def check_dtype_shrink():
    """Checks that shrink_dtypes does not change the values."""
    df=pd.DataFrame({'f':[0.12345678,1e-6,-3.5]*3+[0.5],'i':list(range(10)),
                     's':['a']*5+['b']*5,'b':[True,False]*5})
    out=cfg.shrink_dtypes(df)
    expect(out['f'].dtype==np.float32,'B','shrink_dtypes downcasts float64 to float32')
    expect(np.allclose(out['f'].values,df['f'].values,rtol=1e-6),'B',
           'the downcast keeps the values inside float32 precision')
    expect(str(out['s'].dtype)=='category','B','repeated strings become categories')
    expect(out['b'].dtype==bool,'B','booleans are left alone')


########## C - inventory and reach geometry
def check_inventory():
    """The granule inventory and its asset urls."""
    section('C','granule inventory and reach geometry')
    cols=['site','comid','granule','product','tile','datetime','date','cloud_cover',
          'use','primary','tile_rank']
    inv=pd.read_csv(Inventory_all,usecols=cols)
    inv['datetime']=pd.to_datetime(inv['datetime'],format='mixed',utc=True)
    inv['month']=inv['datetime'].dt.month

    say('   '+str(len(inv))+' granule-reach rows, '+str(inv['granule'].nunique())
        +' distinct granules, '+str(inv['tile'].nunique())+' tiles, '
        +str(inv['site'].nunique())+' sites')
    usable=inv[inv['use']&inv['primary']]
    say('   '+str(len(usable))+' usable primary pairs -> '+str(usable['granule'].nunique())
        +' distinct granules to read, '+str(int((usable['product']=='L30').sum()))+' L30 / '
        +str(int((usable['product']=='S30').sum()))+' S30')
    say('   date range '+str(inv['datetime'].min().date())+' to '
        +str(inv['datetime'].max().date()))

    expect(len(usable)>0,'C','the inventory has usable primary granules')
    expect(inv['datetime'].min().year>=2013,'C','nothing predates HLS L30 (April 2013)',
           detail='earliest '+str(inv['datetime'].min()))
    s30=inv[inv['product']=='S30']
    expect(len(s30)==0 or s30['datetime'].min()>=pd.Timestamp('2015-11-01',tz='UTC'),'C',
           'no S30 granule predates HLSS30 v2.0 (late 2015)',
           detail='earliest S30 '+str(s30['datetime'].min()))
    expect(inv.groupby(['site','granule']).size().max()==1,'C',
           'one row per site per granule, so no reach is reduced twice from the same file')
    # one primary per overpass
    per_overpass=inv.groupby(['site','product','datetime'])['primary'].sum()
    expect(int(per_overpass.max())==1,'C',
           'no overpass has more than one primary tile',
           detail='one overpass has '+str(int(per_overpass.max()))+' primaries')
    # overpasses with a cloud-excluded primary
    usable_overpass=inv[inv['use']].groupby(['site','product','datetime'])['primary'].sum()
    orphaned=int((usable_overpass==0).sum())
    expect(orphaned==0,'C','no overpass loses its primary tile to the cloud filter','WARN',
           str(orphaned)+' of '+str(len(usable_overpass))+' overpasses have a usable backup tile '
           'but an excluded primary, so step 3 skips them and the fallback pass does not pick them '
           'up - it only retries overpasses whose primary was usable. Raising max_cloud_cover to '
           '100 in hls_setup would recover them')

    # asset coverage
    need={'L30':set(cfg.l30_band_map)|{'Fmask'}|set(cfg.angle_bands),
          'S30':set(cfg.s30_band_map)|{'Fmask'}|set(cfg.angle_bands)}
    optional={'L30':set(cfg.l30_thermal),'S30':set(cfg.s30_rededge)}
    missing={}; n_optional_missing={'L30':0,'S30':0}; n_scanned=0
    seen_granules=set()
    for chunk in pd.read_csv(Inventory_all,usecols=['granule','product','assets'],chunksize=20000):
        for gid,product,text in zip(chunk['granule'],chunk['product'],chunk['assets']):
            if gid in seen_granules:
                continue
            seen_granules.add(gid)
            n_scanned+=1
            keys={p.split('=',1)[0] for p in str(text).split('|') if '=' in p}
            gone=need.get(product,set())-keys
            for key in gone:
                missing[key]=missing.get(key,0)+1
            if optional.get(product,set())-keys:
                n_optional_missing[product]=n_optional_missing.get(product,0)+1
    say('   scanned the asset urls of all '+str(n_scanned)+' distinct granules')
    if missing:
        for key,count in sorted(missing.items(),key=lambda kv:-kv[1]):
            record('FAIL','C',str(count)+' granules are missing the '+key+' asset'
                   +('  - every row from those will carry a null sun angle, and null sun_elevation '
                     'makes good_obs False' if key in cfg.angle_bands else ''))
    else:
        record('PASS','C','every granule carries Fmask, all six harmonized bands and SZA/SAA/VZA/VAA')
    say('   sensor-specific extras missing: '+str(n_optional_missing['L30'])+' L30 without B10, '
        +str(n_optional_missing['S30'])+' S30 without B05')

    # reach geometry
    poly=gpd.read_file(Reach_gpkg,layer='reach_polygons')
    line=gpd.read_file(Reach_gpkg,layer='reach_centerlines')
    summary=pd.read_csv(Reach_summary_csv)
    expect(str(poly.crs)==cfg.Nhd_projection,'C','reach polygons are stored in '+cfg.Nhd_projection,
           detail='found '+str(poly.crs))
    expect(bool(poly.geometry.is_valid.all()),'C','every reach polygon is a valid geometry')
    expect(set(poly['site'])==set(line['site']),'C',
           'every reach polygon has a matching centerline - connectivity has nothing to seed from '
           'otherwise')
    expect(set(inv['site'])<=set(poly['site']),'C',
           'every site in the inventory has a reach polygon',
           detail='missing '+str(sorted(set(inv['site'])-set(poly['site']))))
    say('')
    say('   buffer source per reach:')
    for _,r in summary.iterrows():
        n_horizon=os.path.exists(os.path.join(cfg.Horizon_folder,
                                              str(r['site'])+'_horizon.npz'))
        say('      '+str(r['site'])+'  '+str(r.get('buffer_source','absent')).ljust(9)
            +'{:>6.0f}'.format(r['buffer_m'])+' m   '+'{:>7.0f}'.format(r['n_pixels'])
            +' px   horizon '+('cached' if n_horizon else 'MISSING'))
        if not n_horizon:
            record('WARN','C',str(r['site'])+' has no cached horizon, so frac_terrain_shadow will '
                   'be null for it - run 01b_Terrain_horizon.py')

    # polygons and inventory current with step 1
    if 'buffer_source' not in summary.columns:
        record('FAIL','C','Reach_summary.csv has no buffer_source column, which the current '
               '01_Reach_polygons.py always writes. The reach polygons and the inventory on disk '
               'were built by an older version of step 1 - re-run 01 and then 02 before step 3')
    else:
        n_flat=int((summary['buffer_source']=='flat').sum())
        expect(n_flat==0,'C','no reach fell back to the flat buffer','WARN',
               str(n_flat)+' reaches are on the flat buffer_m')
    if cfg.buffer_from_width and os.path.exists(cfg.Width_summary_csv):
        # recompute step 1's buffer
        wanted=cfg.width_buffer_table(verbose=False)
        on_disk=summary.set_index('site')['buffer_m']
        stale=[]
        for site,(buffer_now,_note) in wanted.items():
            if site in on_disk.index and abs(float(on_disk.loc[site])-buffer_now)>1.0:
                stale.append(site+' on disk '+'{:.0f}'.format(on_disk.loc[site])
                             +' m, step 1 would now use '+'{:.0f}'.format(buffer_now)+' m')
        expect(not stale,'C','every reach polygon carries the buffer the current config would give '
               'it',detail='; '.join(stale)+'. The polygon sets the STAC bounding box, so BOTH '
               'step 1 and step 2 have to be re-run before step 3 - otherwise the whole pull is '
               'made against the wrong search window')
    # inventory newer than polygons
    if os.path.exists(Reach_gpkg) and os.path.exists(Inventory_all):
        expect(os.path.getmtime(Inventory_all)>=os.path.getmtime(Reach_gpkg),'C',
               'the granule inventory is newer than the reach polygons it was searched from',
               detail='Reach_polygons.gpkg was written after HLS_granule_inventory.csv, so the '
               'inventory was searched from a different set of polygons - re-run 02_HLS_search.py')
    return inv,poly.set_index('site'),line.set_index('site'),summary.set_index('site')


########## D - granule selection
def pick_granules(inv,summary):
    """Chooses granules spanning sensor, sun angle, cloud cover and tile overlap."""
    say('')
    say('   choosing test granules:')
    use=inv[inv['use']&inv['primary']].copy()
    sites=list(dict.fromkeys(use['site']))
    if sites_to_test:
        sites=sites[:sites_to_test]

    picked=[] # (label, granule id)
    for i,site in enumerate(sites):
        here=use[use['site']==site]
        for label,months,product in (('high sun',high_sun_months,'L30' if i%2==0 else 'S30'),
                                     ('low sun ',low_sun_months,'S30' if i%2==0 else 'L30')):
            pool=here[(here['month'].isin(months))&(here['product']==product)
                      &(here['cloud_cover']<=clear_cloud_max)]
            if pool.empty: # least clouded fallback
                pool=here[(here['month'].isin(months))&(here['product']==product)]
            if pool.empty:
                record('WARN','D',site+' has no '+product+' granule in months '+str(months))
                continue
            row=pool.sort_values(['cloud_cover','datetime']).iloc[0]
            picked.append((site+'  '+label+'  '+product,row['granule']))

    # clouded granule
    cloudy=use[(use['cloud_cover']>=cloudy_range[0])&(use['cloud_cover']<=cloudy_range[1])]
    if len(cloudy):
        row=cloudy.sort_values('cloud_cover',ascending=False).iloc[0]
        picked.append(('clouded  '+str(int(row['cloud_cover']))+'% scene cloud',row['granule']))
    else:
        record('WARN','D','no granule in the '+str(cloudy_range)+'% cloud band to test the gate')

    # cross-tile pair
    cross=[]
    both=inv[inv['use']&(inv['cloud_cover']<=clear_cloud_max)
             &(inv['month'].isin(high_sun_months))]
    ranks=both.groupby(['site','product','datetime'])['tile_rank'].agg(['min','max','count'])
    ranks=ranks[(ranks['min']==0)&(ranks['max']>=1)&(ranks['count']>=2)].reset_index()
    if len(ranks):
        if 'totda_sqkm' in summary.columns:
            ranks['totda']=ranks['site'].map(summary['totda_sqkm'])
            best_site=ranks.sort_values('totda',ascending=False)['site'].iloc[0]
            ranks=ranks[ranks['site']==best_site]
        key=tuple(ranks[['site','product','datetime']].iloc[len(ranks)//2]) # mid-record date
        pair=both[(both['site']==key[0])&(both['product']==key[1])&(both['datetime']==key[2])]
        pair=pair.sort_values('tile_rank').head(2)
        for _,row in pair.iterrows():
            label='cross-tile rank '+str(int(row['tile_rank']))+'  '+str(row['tile'])
            picked.append((label,row['granule']))
            cross.append(row['granule'])
    else:
        record('WARN','D','no clear overpass appears on two MGRS tiles, so the cross-tile '
               'agreement check cannot run')

    # dedupe and cap
    seen={}; labels={}
    for label,gid in picked:
        if gid not in seen:
            seen[gid]=True; labels[gid]=label
    ids=list(seen)[:max_granules]
    for gid in ids:
        say('      '+labels[gid].ljust(34)+gid)
    if len(seen)>max_granules:
        record('WARN','D','selection wanted '+str(len(seen))+' granules, capped at '
               +str(max_granules))
    return ids,labels,cross


def load_selected_rows(ids):
    """Reads the inventory rows, assets included, for the chosen granules."""
    want=set(ids)
    keep=[]
    for chunk in pd.read_csv(Inventory_all,chunksize=20000):
        hit=chunk[chunk['granule'].isin(want)]
        if len(hit):
            keep.append(hit)
    out=pd.concat(keep,ignore_index=True)
    out=out[out['use']]
    return out


########## D - real extraction
def run_extraction(step3,sel,poly_gdf,line_gdf):
    """Runs step 3's build_tile_geometry and process_granule over the chosen granules.

    Returns
    -------
    tuple
        (rows, geometry by tile, timings)
    """
    section('D','reading real granules through step 3')
    rows=[]; tile_geom={}; timings=[]
    for tile,tile_df in sel.groupby('tile',sort=False):
        sites=sorted(tile_df['site'].unique())
        reaches=[{'site':s,'poly':poly_gdf.loc[s,'geometry'],'line':line_gdf.loc[s,'geometry']}
                 for s in sites if s in poly_gdf.index]
        if not reaches:
            record('FAIL','D',tile+': no reach polygon for any of its sites')
            continue
        horizons={r['site']:step3.load_horizon(r['site']) for r in reaches}
        n_missing=sum(1 for v in horizons.values() if v is None)

        groups=[g for _,g in tile_df.groupby('granule',sort=False)]
        t0=time.time()
        try:
            sample=step3.parse_assets(groups[0].iloc[0]['assets'])['Fmask']
            geoms,crs,transform,shape=step3.build_tile_geometry(sample,reaches)
        except Exception as err:
            record('FAIL','D',tile+': build_tile_geometry failed - '+str(err))
            continue
        n_on=sum(1 for g in geoms if g is not None)
        # UTM zone from the projection
        epsg=crs.to_epsg()
        if epsg is None:
            try:
                epsg=crs.to_epsg(confidence_threshold=20)
            except Exception:
                epsg=None
        detail=crs.to_dict() if hasattr(crs,'to_dict') else {}
        zone=('UTM '+str(int((detail.get('lon_0',0)+183)/6))
              if detail.get('proj')=='tmerc' else str(detail.get('proj')))
        say('   '+str(tile)+': grid '+str(shape)+'  '
            +('EPSG:'+str(epsg) if epsg else zone+', no epsg code in the file')+', '
            +str(len(reaches))+' reaches ('+str(n_on)+' land on it), '+str(len(groups))
            +' granules, '+str(n_missing)+' without a horizon, geometry in '
            +'{:.1f}'.format(time.time()-t0)+'s')
        expect(n_on>0,'D',tile+': at least one reach lands on the tile grid')
        in_utm=(epsg is not None and (32601<=epsg<=32660 or 32701<=epsg<=32760)) \
               or (detail.get('proj')=='tmerc' and detail.get('units')=='m'
                   and abs(float(detail.get('k',detail.get('k_0',0))or 0)-0.9996)<1e-6)
        expect(in_utm,'D',tile+': the tile grid is a meter UTM projection','WARN',
               detail='projection reads as '+str(detail))
        expect(shape==(3660,3660),'D',tile+': the tile is the standard 3660 x 3660 HLS grid','WARN',
               detail='shape is '+str(shape))
        tile_geom[tile]={'geoms':geoms,'crs':crs,'reaches':reaches,'shape':shape,
                         'horizons':horizons}

        for grows in groups:
            gid=str(grows.iloc[0]['granule'])
            t1=time.time()
            try:
                got=step3.process_granule(grows,reaches,geoms,crs,horizons)
            except Exception as err:
                record('FAIL','D',gid+': process_granule raised - '+type(err).__name__+': '
                       +str(err))
                continue
            dt=time.time()-t1
            timings.append((gid,dt,len(grows)))
            errs=[r['_error'] for r in got if '_error' in r]
            good=[r for r in got if '_error' not in r]
            for message in errs:
                record('FAIL','D',gid+': '+str(message))
            say('      '+gid.ljust(38)+'{:>5.1f}'.format(dt)+'s  '+str(len(good))
                +' rows, '+str(len(errs))+' errors'
                +('  (all reaches clouded out - the Fmask gate did its job)'
                  if not got else ''))
            for r in good:
                r['_granule_seconds']=dt
                rows.append(r)
    say('')
    say('   '+str(len(rows))+' rows from '+str(len(timings))+' granules, '
        +str(step3.limiter.n_throttled)+' throttle penalties')
    expect(step3.limiter.n_throttled==0,'D','the LP DAAC never signaled throttling','WARN',
           str(step3.limiter.n_throttled)+' throttle penalties at '
           +str(step3.requests_per_sec)+' requests/s - lower it before the full run')
    return rows,tile_geom,timings


########## D - row invariants
def check_rows(rows,summary,step3):
    """Invariants every output row must satisfy."""
    section('D','invariants on the extracted rows')
    if not rows:
        record('FAIL','D','no rows were produced at all, so nothing downstream can be checked')
        return None
    df=pd.DataFrame(rows)

    # columns step 4 reads
    needed=['site','comid','granule','product','tile','datetime','date','scene_cloud_cover',
            'n_poly_pixels','n_clear','n_water_raw','n_water_connected','n_water',
            'n_water_on_edge','edge_eroded','connected_applied','buffer_clipped',
            'frac_clear','frac_cloud','frac_cloud_shadow','frac_adjacent','frac_cirrus',
            'frac_snow','frac_snow_on_water','frac_fmask_water','frac_terrain_shadow',
            'frac_water_terrain_shadow','frac_edge_wet','frac_ndvi_positive','frac_swir_bright',
            'frac_whitewater','sun_elevation','sun_zenith','sun_azimuth','view_zenith',
            'view_azimuth','relative_azimuth','aerosol_max','aerosol_high_frac','dswe1_frac',
            'swir_red_ratio','brightness','spectral_cv','fai','ndvi','ndci','Tir1']
    for band in cfg.reflectance_bands:
        needed+=[band,'sd_'+band,'neg_'+band]
    absent=[c for c in needed if c not in df.columns]
    expect(not absent,'D','every column step 4 reads is present in the step 3 output',
           detail='missing '+str(absent))
    say('   '+str(len(df.columns)-1)+' columns per row before step 4 adds its derived features')
    if 'RedEdge1' not in df.columns:
        record('WARN','D',"RedEdge1 is read for every S30 granule and used for ndci, but is never "
               "written as a column")

    # funnel only narrows
    bad=df[~((df['n_poly_pixels']>=df['n_clear'])&(df['n_clear']>=df['n_water_raw'])
             &(df['n_water_raw']>=df['n_water_connected'])
             &(df['n_water_connected']>=df['n_water']))]
    expect(len(bad)==0,'D','the pixel funnel narrows monotonically on every row',
           detail=str(len(bad))+' rows break it, e.g. '
           +str(bad[['granule','site','n_poly_pixels','n_clear','n_water_raw',
                     'n_water_connected','n_water']].head(3).to_dict('records')))
    expect((df['n_water_on_edge']<=df['n_water_connected']).all(),'D',
           'water on the lateral edge is a subset of the connected water')
    expect((df['n_poly_pixels']>0).all(),'D','every row has polygon pixels')

    # fractions
    frac_cols=[c for c in df.columns if c.startswith('frac_')]+['aerosol_high_frac','dswe1_frac']
    for col in frac_cols:
        vals=pd.to_numeric(df[col],errors='coerce').dropna()
        if vals.empty:
            record('WARN','D',col+' is null on every test row')
            continue
        expect(bool((vals>=-1e-6).all() and (vals<=1.0+1e-6).all()),'D',
               col+' stays inside [0, 1]',
               detail='range '+'{:.3f}'.format(vals.min())+' to '+'{:.3f}'.format(vals.max()))
    expect(np.allclose(df['frac_clear'],df['n_clear']/df['n_poly_pixels'],atol=1e-5),'D',
           'frac_clear equals n_clear / n_poly_pixels')

    # sun and view geometry
    sun=df.dropna(subset=['sun_elevation'])
    expect(len(sun)==len(df),'D','every row carries a sun elevation',
           detail=str(len(df)-len(sun))+' rows have a null sun_elevation, which makes good_obs '
           'False regardless of the pixels - check the SZA asset on those granules')
    if len(sun):
        expect(bool(((sun['sun_elevation']>0)&(sun['sun_elevation']<90)).all()),'D',
               'sun elevation is above the horizon and below the zenith',
               detail='range '+'{:.1f}'.format(sun['sun_elevation'].min())+' to '
               +'{:.1f}'.format(sun['sun_elevation'].max()))
        expect(np.allclose(sun['sun_elevation']+sun['sun_zenith'],90.0,atol=1e-3),'D',
               'sun_elevation and sun_zenith sum to 90')
        expect(bool(((sun['sun_azimuth']>=0)&(sun['sun_azimuth']<=360)).all()),'D',
               'sun azimuth is a compass bearing')
        rel=df.dropna(subset=['relative_azimuth'])
        expect(bool(((rel['relative_azimuth']>=0)&(rel['relative_azimuth']<=180)).all()),'D',
               'relative azimuth is folded into 0-180',
               detail='range '+'{:.1f}'.format(rel['relative_azimuth'].min())+' to '
               +'{:.1f}'.format(rel['relative_azimuth'].max()))
        wide=df[pd.to_numeric(df['sun_zenith_sd'],errors='coerce')>1.0]
        expect(len(wide)==0,'D','sun angle is uniform across each reach','WARN',
               str(len(wide))+' rows spread more than 1 degree of SZA across the reach, which '
               'means the reach straddles a granule edge')
        # view zenith vs product
        for product,limit in (('L30',9.0),('S30',13.0)):
            here=df[(df['product']==product)].dropna(subset=['view_zenith'])
            if len(here):
                expect(bool((here['view_zenith']<=limit).all()),'D',
                       product+' view zenith stays inside its field of view','WARN',
                       'max '+'{:.1f}'.format(here['view_zenith'].max())+' degrees')

    # reflectance magnitudes
    wet=df[df['n_water']>0]
    say('')
    say('   reach median reflectance over water, on the rows that found water:')
    say('      '+'granule'.ljust(38)+'site'.ljust(14)+'  n_water  '
        +'  '.join(b[:5].rjust(7) for b in cfg.reflectance_bands))
    for _,r in wet.sort_values(['product','granule']).head(24).iterrows():
        say('      '+str(r['granule']).ljust(38)+str(r['site']).ljust(14)
            +'{:>8.0f}'.format(r['n_water'])+'  '
            +'  '.join('{:>7.4f}'.format(r[b]) if np.isfinite(r[b]) else '    nan'
                       for b in cfg.reflectance_bands))
    expect(len(wet)>0,'D','at least one granule found water in a reach',
           detail='every row came back with n_water=0, so DSWE, connectivity or the band mapping '
           'is broken - nothing downstream can be trusted')
    if len(wet):
        for band in cfg.reflectance_bands:
            vals=pd.to_numeric(wet[band],errors='coerce').dropna()
            if vals.empty:
                record('FAIL','D',band+' is null on every row that found water')
                continue
            expect(bool((vals<=water_band_max[band]).all()),'D',
                   band+' median stays under '+str(water_band_max[band])+' over water','WARN',
                   'max '+'{:.4f}'.format(vals.max())+' - a value near 1000 means the 0.0001 scale '
                   'was not applied, one near 0.5 means bank or cloud in the mask')
            expect(bool((vals>=water_band_min).all()),'D',
                   band+' median is not strongly negative','WARN',
                   'min '+'{:.4f}'.format(vals.min()))
        # water SWIR ordering
        swir_high=wet[pd.to_numeric(wet['Swir1'],errors='coerce')
                      >pd.to_numeric(wet['Red'],errors='coerce')]
        expect(len(swir_high)==0,'D','Swir1 sits below Red on every reach median','WARN',
               str(len(swir_high))+' of '+str(len(wet))+' rows have Swir1 > Red, which means bank '
               'or bed is in the water mask - check frac_swir_bright and the edge shrink')
        expect(bool((pd.to_numeric(wet['sd_Red'],errors='coerce').dropna()>=0).all()),'D',
               'band standard deviations are non-negative')
        for band in cfg.reflectance_bands:
            expect(bool((wet['neg_'+band]<=wet['n_water']).all()),'D',
                   'neg_'+band+' never exceeds n_water')

    # sensor-specific columns
    l30=df[df['product']=='L30']; s30=df[df['product']=='S30']
    if len(l30):
        tir=pd.to_numeric(l30['Tir1'],errors='coerce').dropna()
        expect(len(tir)>0,'D','L30 rows carry a thermal brightness temperature','WARN',
               'Tir1 is null on every L30 row')
        if len(tir):
            expect(bool(((tir>tir_range[0])&(tir<tir_range[1])).all()),'D',
                   'Tir1 is a plausible water temperature in degrees Celsius',
                   detail='range '+'{:.1f}'.format(tir.min())+' to '+'{:.1f}'.format(tir.max())
                   +' - the COG unit tag says Celsius; near 29000 means the 0.01 scale was not '
                   'applied, and near 290 would mean it is Kelvin after all')
        expect(pd.to_numeric(l30['ndci'],errors='coerce').isna().all(),'D',
               'ndci is null on L30 - Landsat has no 705 nm red edge')
        if 'RedEdge1' in l30.columns:
            expect(pd.to_numeric(l30['RedEdge1'],errors='coerce').isna().all(),'D',
                   'RedEdge1 is null on L30')
    if len(s30):
        expect(pd.to_numeric(s30['Tir1'],errors='coerce').isna().all(),'D',
               'Tir1 is null on S30 - Sentinel-2 has no thermal band')
        wet_s30=s30[s30['n_water']>0]
        if len(wet_s30):
            expect(pd.to_numeric(wet_s30['ndci'],errors='coerce').notna().any(),'D',
                   'ndci is populated on S30 rows that found water','WARN',
                   'ndci is null on every S30 row despite water being found')
            if 'RedEdge1' in wet_s30.columns:
                red_edge=pd.to_numeric(wet_s30['RedEdge1'],errors='coerce').dropna()
                expect(len(red_edge)>0,'D','RedEdge1 is populated on S30 rows that found water',
                       'WARN')
                if len(red_edge):
                    expect(bool((red_edge<0.4).all()),'D',
                           'RedEdge1 is a plausible reflectance','WARN',
                           'max '+'{:.4f}'.format(red_edge.max()))
    expect(len(l30)>0 and len(s30)>0,'D','both sensors were exercised','WARN',
           str(len(l30))+' L30 rows and '+str(len(s30))+' S30 rows')

    # quality columns
    expect(bool(df['aerosol_max'].isin([-1,0,1,2,3]).all()),'D',
           'aerosol_max is a 2-bit level or -1 where no water was found',
           detail='values '+str(sorted(df['aerosol_max'].unique())))
    # connectivity flag
    failed=df[(~df['connected_applied'].astype(bool))&(df['n_water_raw']>0)]
    no_water=int(((~df['connected_applied'].astype(bool))&(df['n_water_raw']==0)).sum())
    say('')
    say('   connectivity applied on '+str(int(df['connected_applied'].astype(bool).sum()))+' of '
        +str(len(df))+' rows; '+str(len(failed))+' had water the centerline missed, '+str(no_water)
        +' had no water to filter at all')
    conn_on=bool(df['connected_applied'].astype(bool).any())
    expect(len(failed)==0 or not conn_on,'D','the NHD centerline found the water on every row that had water',
           'WARN',str(len(failed))+' rows kept the UNFILTERED water mask - '
           +', '.join(str(s)+' x'+str(n) for s,n in failed['site'].value_counts().items())
           +' - those reaches get no connectivity filter, so canyon shade can enter the median')
    # edge shrink cost per site
    had_water=df[df['n_water_connected']>0]
    if len(had_water) and step3.water_erode_px>0:  # only when the edge shrink is on
        emptied=had_water[had_water['n_water']==0]
        kept=(had_water['n_water']/had_water['n_water_connected']).replace([np.inf,-np.inf],np.nan)
        say('   the edge shrink keeps a median '+'{:.0%}'.format(float(kept.median()))
            +' of the connected water; it emptied the mask entirely on '+str(len(emptied))+' of '
            +str(len(had_water))+' rows that had any')
        if step3.backout_edge_shrink:
            backed=had_water[~had_water['edge_eroded'].astype(bool)]
            expect(len(backed)==0,'D','the edge shrink was never backed out','WARN',
                   str(len(backed))+' rows kept the un-shrunk mask ('
                   +', '.join(str(s)+' x'+str(n)
                              for s,n in backed['site'].value_counts().items())
                   +'), so those medians include the mixed bank pixels the shrink exists to remove')
        else:
            expect(bool(had_water['edge_eroded'].astype(bool).all()),'D',
                   'the edge shrink was applied to every row that had water, never backed out')
            if len(emptied):
                record('WARN','D','the edge shrink removed all the water on '+str(len(emptied))
                       +' rows ('+', '.join(str(s)+' x'+str(n)
                                            for s,n in emptied['site'].value_counts().items())
                       +'). With backout_edge_shrink=False those observations are recorded with '
                       'n_water=0 and null bands rather than a bank-contaminated median, which is '
                       'the intended trade - but on a channel this narrow it is most of the record, '
                       'so compare n_water_connected against n_water per site before accepting it')
    # shrink only removes pixels
    expect(bool((df['n_water']<=df['n_water_connected']).all()),'D',
           'the edge shrink only ever removes pixels')
    # DSWE vs Fmask water
    both=df[(df['n_water_raw']>0)&pd.to_numeric(df['frac_fmask_water'],errors='coerce').notna()]
    if len(both):
        dswe_frac=both['n_water_raw']/both['n_poly_pixels']
        ratio=(dswe_frac+1e-6)/(pd.to_numeric(both['frac_fmask_water'],errors='coerce')+1e-6)
        say('   DSWE water fraction / Fmask water fraction: median '
            +'{:.2f}'.format(float(ratio.median()))+', range '+'{:.2f}'.format(float(ratio.min()))
            +' to '+'{:.2f}'.format(float(ratio.max()))
            +'   (below 1 means DSWE is the more conservative of the two)')
        expect(bool((ratio<3.0).all()),'D',
               'DSWE never claims much more water than Fmask does','WARN',
               'up to '+'{:.1f}'.format(float(ratio.max()))+'x more - that is the direction that '
               'means shadow is being read as water, so check connected_applied on those rows')

    # buffer
    clipped=int(df['buffer_clipped'].astype(bool).sum())
    say('   buffer_clipped on '+str(clipped)+' of '+str(len(df))+' rows')
    if clipped:
        for site,grp in df[df['buffer_clipped'].astype(bool)].groupby('site'):
            record('WARN','D',str(site)+': water reached the lateral edge on '+str(len(grp))
                   +' of these test rows (buffer '
                   +('{:.0f}'.format(summary.loc[site,'buffer_m']) if site in summary.index
                     else '?')+' m) - widening it means re-running step 2 as well')
    return df


########## E - independent cross-checks
def check_cross(df,tile_geom,poly_gdf,summary,cross_ids,step3,sel):
    """Checks against answers independent of the code being checked."""
    section('E','independent cross-checks')

    # HLS angle bands vs NOAA solar model
    say('   HLS angle bands vs the NOAA solar model in hls_terrain:')
    diffs=[]
    for _,r in df.iterrows():
        site=str(r['site'])
        if site not in poly_gdf.index or not np.isfinite(r['sun_elevation']):
            continue
        centroid=poly_gdf.loc[site,'geometry'].centroid
        elev,azim=terrain.solar_position(pd.Timestamp(r['datetime']),centroid.y,centroid.x)
        diffs.append({'product':str(r['product']),'granule':str(r['granule']),
                      'd_elev':elev-float(r['sun_elevation']),
                      'd_azim':((azim-float(r['sun_azimuth'])+180.0)%360.0)-180.0})
    if not diffs:
        record('WARN','E','no row had a finite sun elevation to compare against the model')
        return
    d=pd.DataFrame(diffs)
    for product,grp in d.groupby('product'):
        say('      '+product+': '+str(len(grp))+' rows, median |elev| '
            +'{:.2f}'.format(float(grp['d_elev'].abs().median()))+' deg, worst '
            +'{:.2f}'.format(float(grp['d_elev'].abs().max()))+' deg; median |azim| '
            +'{:.2f}'.format(float(grp['d_azim'].abs().median()))+' deg, worst '
            +'{:.2f}'.format(float(grp['d_azim'].abs().max()))+' deg')
    worst_elev=float(d['d_elev'].abs().max()); worst_azim=float(d['d_azim'].abs().max())
    expect(worst_elev<tol_solar_elev_deg,'E',
           'the solar model agrees with HLS SZA to better than '+str(tol_solar_elev_deg)
           +' degrees',detail='worst '+'{:.2f}'.format(worst_elev)+' degrees')
    expect(worst_azim<tol_solar_azim_deg,'E',
           'the solar model agrees with HLS SAA to better than '+str(tol_solar_azim_deg)
           +' degrees',detail='worst '+'{:.2f}'.format(worst_azim)+' degrees')
    # timestamp outliers
    off=d[(d['d_elev'].abs()>warn_solar_elev_deg)|(d['d_azim'].abs()>warn_solar_azim_deg)]
    if len(off):
        record('WARN','E',str(len(off))+' of '+str(len(d))+' granules have a stated sensing time '
               'that disagrees with their own angle bands (worst '
               +'{:.2f}'.format(float(off['d_elev'].abs().max()))+' deg elevation, '
               +'{:.2f}'.format(float(off['d_azim'].abs().max()))+' deg azimuth): '
               +', '.join(off['granule'].head(4))+'. An HLS tile can be built from more than one '
               'source acquisition and the stated time is the first. Step 3 is unaffected because '
               'it reads the granule\'s own angles; 01b and 02b model the sun from the timestamp, '
               'so their shadow estimates carry this error on these granules')
    else:
        record('PASS','E','every granule\'s stated sensing time matches its own angle bands')

    # terrain shadow, DEM grid vs reprojected
    say('   modeled terrain shadow, DEM grid vs reprojected onto the HLS grid:')
    n_compared=0; worst=0.0
    for site,grp in df.groupby('site'):
        site=str(site)
        bundle=None
        for tile in tile_geom.values():
            if site in tile['horizons'] and tile['horizons'][site] is not None:
                bundle=tile['horizons'][site]; break
        if bundle is None or site not in poly_gdf.index:
            continue
        stack,azimuths,dem_transform,dem_crs=bundle
        from rasterio.features import rasterize
        poly_local=gpd.GeoSeries([poly_gdf.loc[site,'geometry']],
                                 crs=cfg.Nhd_projection).to_crs(dem_crs).iloc[0]
        poly_mask=rasterize([(poly_local,1)],out_shape=stack.shape[1:],transform=dem_transform,
                            fill=0,dtype='uint8',all_touched=True).astype(bool)
        if not poly_mask.any():
            record('WARN','E',site+': the reach does not land on its cached horizon grid')
            continue
        horizon_reach=stack[:,poly_mask]
        step=360.0/len(azimuths)
        for _,r in grp.iterrows():
            if not np.isfinite(r['frac_terrain_shadow']) or not np.isfinite(r['sun_azimuth']):
                continue
            i0=int(np.floor((float(r['sun_azimuth'])%360.0)/step))%len(azimuths)
            i1=(i0+1)%len(azimuths)
            direct=float((np.maximum(horizon_reach[i0],horizon_reach[i1])
                          >float(r['sun_elevation'])).mean())
            worst=max(worst,abs(direct-float(r['frac_terrain_shadow'])))
            n_compared+=1
    if n_compared:
        say('      worst disagreement '+'{:.3f}'.format(worst)+' over '+str(n_compared)+' rows')
        expect(worst<tol_shadow_frac,'E',
               'the shadow fraction survives the reprojection onto the HLS grid',
               detail='worst '+'{:.3f}'.format(worst)+' absolute, tolerance '
               +str(tol_shadow_frac))
    else:
        record('WARN','E','no row had both a horizon and a finite shadow fraction to compare')

    # n_poly_pixels vs step 1
    say('   polygon pixel count, step 3 (rasterized, all_touched) vs step 1 (area / 900 m2):')
    offsets=[]
    for site,grp in df.groupby('site'):
        site=str(site)
        if site not in summary.index:
            continue
        want=float(summary.loc[site,'n_pixels'])
        got=float(grp['n_poly_pixels'].median())
        rel=(got-want)/max(want,1.0)
        offsets.append(rel)
        say('      '+site+'  step 1 '+'{:.0f}'.format(want)+'  step 3 '+'{:.0f}'.format(got)
            +'  '+'{:+.1%}'.format(rel))
        expect(0.0<=rel<tol_poly_pixels_frac,'E',site+': the two pixel counts agree','WARN',
               '{:+.1%}'.format(rel)+' apart - a negative offset or one far from the others means '
               'the reach polygon is not landing on the grid where step 1 put it')
    if len(offsets)>1:
        spread=max(offsets)-min(offsets)
        expect(spread<0.05,'E','the all_touched offset is consistent across reaches','WARN',
               'it ranges over '+'{:.1%}'.format(spread)+', so one reach is being rasterized '
               'differently from the rest')

    # same overpass on two MGRS tiles
    if len(cross_ids)>=2:
        pair=df[df['granule'].isin(cross_ids)]
        say('   the same overpass read on two overlapping MGRS tiles:')
        for site,grp in pair.groupby('site'):
            if grp['tile'].nunique()<2:
                continue
            wet=grp[grp['n_water']>0]
            if len(wet)<2:
                record('WARN','E',str(site)+': only one of the two tiles found water, so the '
                       'cross-tile medians cannot be compared')
                continue
            say('      '+str(site)+':')
            for _,r in wet.iterrows():
                say('         '+str(r['tile'])+'  n_water '+'{:>5.0f}'.format(r['n_water'])+'  '
                    +'  '.join(b[:3]+' '+'{:.4f}'.format(r[b]) for b in
                               ('Blue','Green','Red','Nir')))
            for band in ('Blue','Green','Red','Nir'):
                vals=pd.to_numeric(wet[band],errors='coerce').dropna()
                if len(vals)<2 or abs(float(vals.mean()))<1e-9:
                    continue
                gap=float(vals.max()-vals.min())
                rel=gap/abs(float(vals.mean()))
                expect(rel<tol_cross_tile_rel or gap<tol_cross_tile_abs,'E',
                       str(site)+': '+band+' agrees between the two tiles','WARN',
                       '{:.4f}'.format(gap)+' reflectance apart ('+'{:.1%}'.format(rel)
                       +') over water masks of '
                       +' and '.join('{:.0f}'.format(n) for n in wet['n_water'])
                       +' pixels - larger than a different gridding of the same radiance should '
                       'give, so check the window and the rasterization')

    # determinism
    first=str(df['granule'].iloc[0])
    grows=sel[sel['granule']==first]
    tile=str(grows.iloc[0]['tile'])
    if tile in tile_geom:
        info=tile_geom[tile]
        again=step3.process_granule(grows,info['reaches'],info['geoms'],info['crs'],
                                    info['horizons'])
        again=[r for r in again if '_error' not in r]
        was=[{k:v for k,v in r.items() if k!='_granule_seconds'}
             for r in df[df['granule']==first].to_dict('records')]
        now=[{k:v for k,v in r.items()} for r in again]
        same=len(was)==len(now)
        if same:
            for a,b in zip(sorted(was,key=lambda r:r['site']),sorted(now,key=lambda r:r['site'])):
                for key in a:
                    va,vb=a[key],b.get(key)
                    if isinstance(va,float) and isinstance(vb,float):
                        if not (np.isnan(va) and np.isnan(vb)) and va!=vb:
                            same=False; break
                    elif va!=vb:
                        same=False; break
                if not same:
                    break
        expect(same,'E','reading one granule twice gives byte-identical rows',
               detail=first+' did not reproduce')


########## E - COG metadata
def check_cog_metadata(sel):
    """Compares one band's COG header against the constants in hls_setup."""
    say('   COG header vs the constants in hls_setup:')
    for product in ('L30','S30'):
        here=sel[sel['product']==product]
        if here.empty:
            continue
        assets=None
        for text in here['assets']:
            assets={p.split('=',1)[0]:p.split('=',1)[1] for p in str(text).split('|') if '=' in p}
            break
        code='B04'
        if assets is None or code not in assets:
            continue
        try:
            with rasterio.open('/vsicurl/'+assets[code]) as src:
                tags=src.tags()
                declared=tags.get('scale_factor',tags.get('SCALE_FACTOR'))
                offset=tags.get('add_offset',tags.get('ADD_OFFSET'))
                say('      '+product+' '+code+': dtype '+str(src.dtypes[0])+', nodata '
                    +str(src.nodata)+', declared scale_factor '+str(declared)+', add_offset '
                    +str(offset)+', '+str(src.width)+'x'+str(src.height)+', blocks '
                    +str(src.block_shapes[0]))
                if declared is not None:
                    expect(abs(float(declared)-cfg.hls_scale)<1e-12,'E',
                           product+': the COG declares the scale factor hls_setup applies',
                           detail='file says '+str(declared)+', hls_setup uses '
                           +str(cfg.hls_scale))
                else:
                    record('WARN','E',product+': the COG declares no scale_factor tag, so '
                           'hls_scale cannot be cross-checked against the file')
                if offset is not None:
                    expect(abs(float(offset))<1e-12,'E',
                           product+': the COG declares no reflectance offset, which is what step 3 '
                           'assumes',detail='add_offset='+str(offset))
                if src.nodata is not None:
                    expect(float(src.nodata)==float(cfg.hls_fill),'E',
                           product+': the COG nodata matches hls_fill','WARN',
                           'file says '+str(src.nodata)+', hls_setup uses '+str(cfg.hls_fill))
                expect(src.block_shapes[0][0]<=512,'E',
                       product+': the COG is internally tiled, so a windowed read is cheap','WARN',
                       'block shape '+str(src.block_shapes[0])+' means a window costs whole rows')
        except Exception as err:
            record('WARN','E','could not read the '+product+' COG header: '+str(err))


########## F - step 4 in a sandbox
def check_step4(df,summary):
    """Writes the test rows as step 3 would, then runs 04_Stack_output.py over them in Verify/."""
    section('F','step 4 over the test rows, in a sandbox')
    real_bands=cfg.Bands_folder; real_stack=cfg.Stacked_feather
    written=[]
    try:
        cfg.Bands_folder=Verify_folder
        cfg.Stacked_feather=os.path.join(Verify_folder,'HLS_reach_bands.feather')
        # clear the sandbox
        import glob as glob
        for old in glob.glob(os.path.join(Verify_folder,'*_HLS.feather')):
            os.remove(old)
        out=df.drop(columns=[c for c in ('_granule_seconds',) if c in df.columns])
        for tile,grp in out.groupby('tile'):
            path=os.path.join(Verify_folder,'tile_'+str(tile)+'_verify_HLS.feather')
            cfg.shrink_dtypes(grp.sort_values(['site','datetime']).reset_index(drop=True)) \
                .to_feather(path,compression='zstd')
            written.append(path)
        say('   wrote '+str(len(written))+' sandbox tile files into '+Verify_folder)

        script=os.path.join(Scripts_folder,'04_Stack_output.py')
        say('')
        runpy.run_path(script,run_name='__main__')
        say('')

        stacked=pd.read_feather(cfg.Stacked_feather)
        say('   stacked output: '+str(len(stacked))+' rows, '+str(len(stacked.columns))+' columns')
        expect(len(stacked)==len(df),'F','step 4 kept every row step 3 produced',
               detail=str(len(stacked))+' out of '+str(len(df)))
        for flag in ('good_obs','worst_neg_frac','low_sun','optically_shallow','terrain_shaded',
                     'duplicate_overpass','month','connectivity_failed'):
            expect(flag in stacked.columns,'F','step 4 adds the '+flag+' column')
        for name in ('NDSSI','NDTI','NSMI','MSR','hue_angle','chroma_x','r_RG','NDWI'):
            expect(name in stacked.columns,'F','step 4 adds '+name)
        expect(len(stacked.columns)>=150,'F','the stacked schema is the documented ~158 columns',
               'WARN','got '+str(len(stacked.columns)))

        # one summary row per reach
        summary_csv=os.path.join(os.path.dirname(cfg.Stacked_feather),'HLS_stack_summary.csv')
        if os.path.exists(summary_csv):
            per_reach=pd.read_csv(summary_csv)
            n_real=stacked[['comid','site']].drop_duplicates().shape[0]
            expect(len(per_reach)==n_real,'F',
                   'the per reach summary has one row per reach',
                   detail=str(len(per_reach))+' rows for '+str(n_real)+' reaches - a categorical '
                   'groupby without observed=True returns every category combination')

        n_good=int(stacked['good_obs'].sum())
        say('   good_obs passes '+str(n_good)+' of '+str(len(stacked))+' test rows')
        if n_good==0:
            # null sun_elevation
            reasons=[]
            for label,mask in (('n_water < 10',stacked['n_water']<10),
                               ('frac_clear < 0.5',stacked['frac_clear']<0.5),
                               ('sun_elevation < 25',stacked['sun_elevation']<25),
                               ('sun_elevation null',stacked['sun_elevation'].isna()),
                               ('aerosol_high_frac > 0.5',
                                stacked['aerosol_high_frac'].fillna(1.0)>0.5),
                               ('worst_neg_frac > 0.2',stacked['worst_neg_frac']>0.2)):
                reasons.append(label+': '+str(int(mask.sum())))
            record('WARN','F','no test row passes good_obs. Failing inputs - '+'; '.join(reasons))
        else:
            record('PASS','F','good_obs passes on real data, so the default cut is not vacuous')

        # derived features finite
        clean=stacked[(stacked['Red']>0)&(stacked['Green']>0)&(stacked['Blue']>0)
                      &(stacked['Nir'].notna())]
        if len(clean):
            for name in ('NDSSI','NDTI','NSMI','MSR','hue_angle'):
                n_bad=int((~np.isfinite(pd.to_numeric(clean[name],errors='coerce'))).sum())
                expect(n_bad==0,'F',name+' is finite on every row with positive visible bands',
                       detail=str(n_bad)+' of '+str(len(clean))+' rows are null or infinite')
            expect(bool(((clean['hue_angle']>=0)&(clean['hue_angle']<360)).all()),'F',
                   'hue angle stays on the compass circle')
            # NDSSI range
            bad_range=clean[(clean['NDSSI']<-1.001)|(clean['NDSSI']>1.001)]
            expect(len(bad_range)==0,'F',
                   'NDSSI stays inside its normalized-difference range','WARN',
                   str(len(bad_range))+' rows are outside [-1, 1] (worst '
                   +'{:.2f}'.format(float(clean['NDSSI'].abs().max()))+'), all with a negative Nir '
                   'median: '+', '.join(str(s) for s in bad_range['site'].unique())
                   +'. '+str(int(bad_range['good_obs'].sum()))+' of them pass good_obs')
            if len(bad_range):
                expect(int(bad_range['good_obs'].sum())==0,'F',
                       'no row with an out-of-range NDSSI survives good_obs',
                       detail=str(int(bad_range['good_obs'].sum()))+' do, so the default quality '
                       'cut is letting a nonsensical index value through')
        # feather round trip
        subset=pd.read_feather(cfg.Stacked_feather,columns=['comid','datetime','Red','NDSSI'])
        expect(len(subset)==len(stacked) and 'NDSSI' in subset.columns,'F',
               'the stacked feather can be read back one column subset at a time')
        return stacked
    except SystemExit as err:
        record('FAIL','F','step 4 exited: '+str(err))
        return None
    except Exception as err:
        record('FAIL','F','step 4 raised '+type(err).__name__+': '+str(err))
        return None
    finally:
        cfg.Bands_folder=real_bands
        cfg.Stacked_feather=real_stack
        if not keep_sandbox:
            for path in written:
                if os.path.exists(path):
                    os.remove(path)


########## G - full run cost
def project_runtime(inv,timings,step3):
    section('G','projected cost of the full run')
    if not timings:
        record('WARN','G','no granule timings, cannot project')
        return
    per_granule=float(np.median([t for _,t,_ in timings]))
    usable=inv[inv['use']&inv['primary']]
    n_granules=usable['granule'].nunique()
    # bands read per granule
    reads_per_granule=12
    request_floor=n_granules*reads_per_granule/float(step3.requests_per_sec)
    latency_estimate=n_granules*per_granule/float(step3.n_workers)
    hours=max(request_floor,latency_estimate)/3600.0
    say('   '+str(n_granules)+' distinct primary granules to read')
    say('   measured '+'{:.1f}'.format(per_granule)+' s per granule, serial, over '
        +str(len(timings))+' granules')
    say('   request-rate floor at '+str(step3.requests_per_sec)+' req/s: '
        +'{:.1f}'.format(request_floor/3600.0)+' h')
    say('   latency estimate at '+str(step3.n_workers)+' workers:      '
        +'{:.1f}'.format(latency_estimate/3600.0)+' h')
    say('   so expect roughly '+'{:.0f}'.format(hours)+' hours, plus whatever the Fmask gate saves '
        'by abandoning clouded reaches early')
    say('')
    # resume
    per_tile=usable.groupby('tile')['granule'].nunique().sort_values(ascending=False)
    say('   granules per tile, which is also step 3\'s resume granularity:')
    for tile,count in per_tile.items():
        say('      '+str(tile).ljust(10)+'{:>6}'.format(int(count))+' granules  ~'
            +'{:.1f}'.format(count*per_granule/float(step3.n_workers)/3600.0)+' h')
    biggest=float(per_tile.iloc[0])*per_granule/float(step3.n_workers)/3600.0
    expect(biggest<2.0,'G','no single tile is more than two hours of unsaved work','WARN',
           'the largest tile is about '+'{:.1f}'.format(biggest)+' h and step 3 writes its feather '
           'only after the whole tile finishes, so an interruption or a crash there loses all of '
           'it. Consider running one tile at a time (python 03_HLS_extract.py '
           +str(per_tile.index[0])+') so each completed tile is banked')


########## report
def write_report():
    n_pass=sum(1 for lvl,_,_ in results if lvl=='PASS')
    n_warn=sum(1 for lvl,_,_ in results if lvl=='WARN')
    n_fail=sum(1 for lvl,_,_ in results if lvl=='FAIL')
    section('','summary')
    say('   '+str(n_pass)+' passed, '+str(n_warn)+' warnings, '+str(n_fail)+' failures')
    if n_fail:
        say('')
        say('   FAILURES - do not start the full run until these are understood:')
        for lvl,sec,message in results:
            if lvl=='FAIL':
                say('      ('+sec+') '+message)
    if n_warn:
        say('')
        say('   WARNINGS - each one is a real property of the data or the setup, worth reading:')
        for lvl,sec,message in results:
            if lvl=='WARN':
                say('      ('+sec+') '+message)
    with open(Report_txt,'w',encoding='utf-8') as handle:
        handle.write('\n'.join(_transcript)+'\n')
    say('')
    say('   wrote '+Report_txt)
    return n_fail


def main():
    t_start=time.time()
    say('')
    say('#'*96)
    say('#  HLS pipeline verification  -  reads a few real granules and checks every mask and flag')
    say('#'*96)

    have_login=check_environment()
    step3=load_step3()

    section('B','masks, DSWE, connectivity, horizon and indices on crafted input')
    check_fmask_bits()
    check_dswe()
    check_connectivity_and_erosion()
    check_terrain()
    check_checkpointing(step3)
    check_dtype_shrink()

    inv,poly_gdf,line_gdf,summary=check_inventory()

    if not have_login:
        record('FAIL','D','skipped every check that reads pixels, because the Earthdata login '
               'does not work')
        return write_report()

    ids,labels,cross_ids=pick_granules(inv,summary)
    if not ids:
        record('FAIL','D','no granule could be selected to test')
        return write_report()
    sel=load_selected_rows(ids)
    rows,tile_geom,timings=run_extraction(step3,sel,poly_gdf,line_gdf)
    df=check_rows(rows,summary,step3)
    if df is not None:
        df.to_csv(Rows_csv,index=False)
        say('   wrote the test rows to '+Rows_csv)
        check_cross(df,tile_geom,poly_gdf,summary,cross_ids,step3,sel)
        check_cog_metadata(sel)
        if run_step4:
            check_step4(df,summary)
    project_runtime(inv,timings,step3)

    say('')
    say('   total verification time '+'{:.1f}'.format(time.time()-t_start)+' s')
    return write_report()


if __name__=='__main__':
    sys.exit(1 if main() else 0)
