# -*- coding: utf-8 -*-
"""
Created on 2026-08-26
"""
# Step 2: search CMR STAC for HLS granules over each reach and write an inventory.
import numpy as np
import pandas as pd
import os
import time
import hls_setup as cfg  # import before geopandas
import geopandas as gpd
import shapely.geometry as sg
import requests

########## code parameters
page_limit=250  # granules per STAC page
request_pause=0.5  # s between pages
max_pages=400  # safety stop
request_timeout=180  # s
retries=4  # attempts per page

Reach_gpkg=os.path.join(cfg.Reach_folder,'Reach_polygons.gpkg')
Inventory_all=os.path.join(cfg.Inventory_folder,'HLS_granule_inventory.csv')
Inventory_summary=os.path.join(cfg.Inventory_folder,'HLS_inventory_summary.csv')

# assets needed downstream
wanted_assets=(set(cfg.l30_band_map)|set(cfg.s30_band_map)|set(cfg.l30_thermal)
               |set(cfg.s30_rededge)|{'Fmask'}|set(cfg.angle_bands))


def _request(session,method,url,**kwargs):
    """One CMR request with retries. Returns the JSON response."""
    for attempt in range(retries):
        try:
            r=session.request(method,url,timeout=request_timeout,**kwargs)
            if r.status_code==200:
                return r.json()
            print('   CMR returned HTTP '+str(r.status_code)+', attempt '
                  +str(attempt+1)+' of '+str(retries))
        except Exception as err:
            print('   CMR request failed ('+str(err)+'), attempt '
                  +str(attempt+1)+' of '+str(retries))
        time.sleep(request_pause*(attempt+2))
    raise RuntimeError('CMR gave up on '+str(url))


def stac_search(bbox,collections,start,end,limit=page_limit):
    """Page through a CMR STAC search for one bounding box, yielding granule features.

    Follows the 'next' link and stops on an empty page.
    """
    body={'collections':collections,
          'bbox':list(bbox),
          'datetime':start+'T00:00:00Z/'+end+'T23:59:59Z',
          'limit':limit}
    session=requests.Session()
    payload=_request(session,'POST',cfg.Stac_url,json=body)

    for page in range(max_pages):
        features=payload.get('features',[])
        for feature in features:
            yield feature
        if not features:  # an empty page ends the search
            return
        nxt=[l for l in payload.get('links',[]) if l.get('rel')=='next']
        if not nxt:
            return
        time.sleep(request_pause)
        payload=_request(session,'GET',nxt[0]['href'])


def parse_granule(feature):
    """Fields step 3 needs from one STAC feature (https hrefs only), or None if unusable."""
    gid=feature.get('id','')
    collection=feature.get('collection','')
    props=feature.get('properties',{})

    if collection.startswith('HLSL30'):
        product='L30'
    elif collection.startswith('HLSS30'):
        product='S30'
    else:
        return None

    # tile is the third field of the granule id
    parts=gid.split('.')
    tile=parts[2] if len(parts)>2 else ''

    hrefs={}
    for name,asset in feature.get('assets',{}).items():
        if name in wanted_assets:
            href=asset.get('href','')
            if href.startswith('https://'):  # https only
                hrefs[name]=href

    # require Fmask and the six harmonized bands
    need=set(cfg.band_map(product))-set(cfg.l30_thermal)-set(cfg.s30_rededge)
    if not need.issubset(hrefs) or 'Fmask' not in hrefs:
        return None

    footprint=None
    if feature.get('geometry') is not None:
        try:
            footprint=sg.shape(feature['geometry'])
        except Exception:
            footprint=None

    return {'granule':gid,'product':product,'tile':tile,'collection':collection,
            'datetime':props.get('datetime',''),
            'cloud_cover':props.get('eo:cloud_cover',np.nan),
            'footprint':footprint,'assets':hrefs}


if not os.path.exists(Reach_gpkg):
    raise SystemExit('no reach polygons found at '+Reach_gpkg+'\nrun 01_Reach_polygons.py first')

gdf_reach=gpd.read_file(Reach_gpkg,layer='reach_polygons')
print('searching HLS for '+str(len(gdf_reach))+' reaches, '+cfg.start_date+' to '+cfg.end_date)

collections=[cfg.collection_ids['L30'],cfg.collection_ids['S30']]
rows=[]; summary=[]
for _,reach in gdf_reach.iterrows():
    site=reach['site']; comid=int(reach['comid'])
    # bbox in lat/long
    bbox=reach.geometry.bounds

    try:
        features=list(stac_search(bbox,collections,cfg.start_date,cfg.end_date))
    except Exception as err:
        print(site+': STAC search failed - '+str(err))
        continue

    granules=[g for g in (parse_granule(f) for f in features) if g is not None]

    # drop granules whose footprint misses the reach
    granules=[g for g in granules
              if g['footprint'] is None or g['footprint'].intersects(reach.geometry)]

    # overlapping MGRS tiles: the primary is the tile the reach sits deepest inside
    for g in granules:
        if g['footprint'] is None:
            g['interior_m']=0.0
        else:
            # approximate m, only used for ranking
            g['interior_m']=reach.geometry.distance(g['footprint'].exterior)*111000.0

    # rank granules within each overpass (product and minute); rank 0 is primary
    by_overpass={}
    for g in granules:
        stamp=str(g['datetime'])[:16]  # to the minute
        by_overpass.setdefault((g['product'],stamp),[]).append(g)
    rank={}
    for key,group in by_overpass.items():
        for i,g in enumerate(sorted(group,key=lambda x:-x['interior_m'])):
            rank[g['granule']]=i
    best={k:sorted(v,key=lambda x:-x['interior_m'])[0] for k,v in by_overpass.items()}

    n_kept=0
    for g in granules:
        keep=(not np.isfinite(g['cloud_cover'])) or (g['cloud_cover']<=cfg.max_cloud_cover)
        primary=(rank[g['granule']]==0)
        rows.append({'site':site,'comid':comid,'granule':g['granule'],'product':g['product'],
                     'tile':g['tile'],'datetime':g['datetime'],
                     'date':g['datetime'][:10],'cloud_cover':g['cloud_cover'],
                     'use':bool(keep),'primary':bool(primary),
                     'tile_rank':rank[g['granule']],'interior_m':round(g['interior_m']),
                     # asset URLs
                     'assets':'|'.join(k+'='+v for k,v in sorted(g['assets'].items()))})
        n_kept+=int(keep and primary)

    n_l30=sum(1 for g in granules if g['product']=='L30')
    n_s30=sum(1 for g in granules if g['product']=='S30')
    dates=sorted({g['datetime'][:10] for g in granules})
    summary.append({'site':site,'comid':comid,'n_granules':len(granules),
                    'n_overpasses':len(best),'n_usable':n_kept,'n_L30':n_l30,'n_S30':n_s30,
                    'n_tiles':len({g['tile'] for g in granules}),
                    'first_date':dates[0] if dates else '','last_date':dates[-1] if dates else ''})

    print(site+' (comid '+str(comid)+'): '+str(len(granules))+' granules over '+str(len(best))
          +' distinct overpasses, '+str(n_kept)+' primary and under '+str(cfg.max_cloud_cover)
          +'% cloud, '+str(n_l30)+' L30 / '+str(n_s30)+' S30, '
          +str(len({g['tile'] for g in granules}))+' tiles, '
          +(dates[0]+' to '+dates[-1] if dates else 'no dates'))

if not rows:
    raise SystemExit('no granules found for any reach, nothing to write')

df_rows=pd.DataFrame(rows).sort_values(['site','datetime','tile']).reset_index(drop=True)
df_rows.to_csv(Inventory_all,index=False)
pd.DataFrame(summary).to_csv(Inventory_summary,index=False)
print('\nwrote '+str(len(df_rows))+' granule records ('+str(int(df_rows['use'].sum()))
      +' usable) -> '+Inventory_all)
print('wrote inventory summary -> '+Inventory_summary)
