# -*- coding: utf-8 -*-
"""
Created on 2026-12-27
"""
# Direct requests to the USGS NLDI and NHDPlusV2 (NHGF) feature services.
import os
import time
import requests
import hls_setup as cfg  # import before geopandas
import geopandas as gpd

Crs='EPSG:4326'
Nav_modes={'upstreamMain':'UM','upstreamTributaries':'UT','downstreamMain':'DM','downstreamDiversions':'DD'}
Retry_codes=(429,500,502,503,504)
Page_size=1000
Id_chunk=500  # ids per NHGF request


def _request_json(url,params=None,cql=None,tries=4):
    """GET, or POST with a CQL2-JSON filter, retrying throttling, server errors and dropped connections.

    Returns
    -------
    dict
        The decoded JSON response.
    """
    headers={}
    key=os.environ.get('API_USGS_PAT')  # optional USGS API key
    if key:
        headers['X-Api-Key']=key
    for attempt in range(tries):
        try:
            if cql is None:
                r=requests.get(url,params=params,headers=headers,timeout=cfg.Usgs_timeout_s)
            else:
                r=requests.post(url,params=params,json=cql,timeout=cfg.Usgs_timeout_s,
                                headers={**headers,'Content-Type':'application/query-cql-json'})
        except (requests.ConnectionError,requests.Timeout):
            if attempt==tries-1:
                raise
            time.sleep(5*2**attempt)
            continue
        if r.status_code in Retry_codes and attempt<tries-1:
            time.sleep(5*2**attempt)
            continue
        r.raise_for_status()
        return r.json()


def _to_gdf(features):
    """GeoJSON features to a GeoDataFrame in EPSG:4326 (empty frame when there are none)."""
    if not features:
        return gpd.GeoDataFrame(geometry=[],crs=Crs)
    return gpd.GeoDataFrame.from_features(features,crs=Crs)


def nldi_feature(fsource,fid):
    """An NLDI feature, such as a USGS gage ('nwissite', 'USGS-09328920'), with its 'comid'."""
    data=_request_json(cfg.Nldi_url+'/'+fsource+'/'+str(fid),{'f':'json'})
    features=[f for f in data.get('features',[])
              if str(f.get('properties',{}).get('identifier',fid))==str(fid)]
    if not features:
        raise ValueError('NLDI has no '+fsource+' feature '+str(fid))
    return _to_gdf(features)


def nldi_navigate(fsource,fid,navigation,distance_km):
    """Flowlines from an NLDI navigation, with 'nhdplus_comid'.

    Parameters
    ----------
    fsource, fid : str
        NLDI feature source and id, e.g. ('nwissite', 'USGS-09328920') or ('comid', '4931806').
    navigation : str
        'upstreamMain', 'upstreamTributaries', 'downstreamMain' or 'downstreamDiversions'.
    distance_km : float
        Navigation distance.
    """
    url=cfg.Nldi_url+'/'+fsource+'/'+str(fid)+'/navigation/'+Nav_modes[navigation]+'/flowlines'
    data=_request_json(url,{'distance':distance_km,'f':'json'})
    return _to_gdf(data.get('features',[]))


def _fabric_items(layer,params=None,cql=None):
    """All pages of features from an NHGF layer."""
    url=cfg.Fabric_url+'/'+layer+'/items'
    features=[]
    offset=0
    while True:
        data=_request_json(url,{'f':'json','limit':Page_size,'offset':offset,**(params or {})},cql)
        page=data.get('features',[])
        features+=page
        if len(page)<Page_size:
            return features
        offset+=Page_size


def fabric_byid(layer,field,ids):
    """NHDPlusV2 features whose field is in ids, e.g. fabric_byid('nhdflowline_network', 'comid', [4931806])."""
    ids=list(dict.fromkeys(int(i) if str(i).isdigit() else i for i in ids))
    features=[]
    for k in range(0,len(ids),Id_chunk):
        cql={'op':'in','args':[{'property':field},ids[k:k+Id_chunk]]}
        features+=_fabric_items(layer,cql=cql)
    return _to_gdf(features)


def fabric_bygeometry(layer,geom):
    """NHDPlusV2 features intersecting a shapely geometry in EPSG:4326."""
    found=_to_gdf(_fabric_items(layer,{'bbox':','.join(str(v) for v in geom.bounds)}))
    if len(found)==0:
        return found
    return found[found.intersects(geom)].reset_index(drop=True)
