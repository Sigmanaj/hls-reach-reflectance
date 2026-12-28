# -*- coding: utf-8 -*-
"""
Created on 2026-08-26
"""
# Step 1: build a reach polygon and context columns for each site in the site list.
import numpy as np
import pandas as pd
import os
import hls_setup as cfg  # import before geopandas
import usgs_services as usgs
import geopandas as gpd
import shapely
from shapely.ops import linemerge
from shapely.ops import unary_union

########## code parameters
dist_km=cfg.dist_km  # km upstream of the site
buffer_m=cfg.buffer_m  # m, default half width
Nhd_projection=cfg.Nhd_projection  # lat/long
Projection=cfg.Projection  # equal-area, for buffering
Reach_gpkg=os.path.join(cfg.Reach_folder,'Reach_polygons.gpkg')
Reach_summary=os.path.join(cfg.Reach_folder,'Reach_summary.csv')
collect_context=True  # dams, waterbodies, channel type and hydraulics
steep_slope=0.002  # m/m, slope threshold for steep_km
trib_da_jump=0.05  # fractional drainage-area jump that counts as a tributary



def read_site_list(path):
    """Read the site list into (entry, kind) pairs; kind is 'gage' (USGS prefix) or 'comid' (digits)."""
    entries=[]
    with open(path,'r') as fh:
        for line_no,raw in enumerate(fh):
            line=raw.strip()
            if not line or line.startswith('#'):
                continue
            if line_no==0 and not line[0].isdigit() and not line.upper().startswith('USGS'):
                continue  # header row
            if line.upper().startswith('USGS'):
                entries.append((line,'gage'))
            elif line.isdigit():
                entries.append((line,'comid'))
            else:
                print('skipping unrecognized site list entry: '+line)
    return entries


def resolve_comid(entry,kind):
    """Turns a site list entry into (comid, nldi source, nldi id, label)."""
    if kind=='gage':
        site_no=entry[4:] if entry.upper().startswith('USGS') and entry[4]!='-' else entry.split('-')[-1]
        site_nldi='USGS-'+site_no
        gage_point=usgs.nldi_feature('nwissite',site_nldi)
        return int(gage_point['comid'].iloc[0]),'nwissite',site_nldi,entry
    return int(entry),'comid',entry,'COMID'+entry


def upstream_centerline(fsource,fid,dist_km):
    """Navigate NLDI upstream and merge the flowlines. Returns (geometry, comids, 'single' or 'multipart')."""
    flw=usgs.nldi_navigate(fsource,fid,'upstreamMain',dist_km)
    if flw.empty:
        raise ValueError('NLDI returned no flowlines')
    flw['nhdplus_comid']=flw['nhdplus_comid'].astype(int)
    flw=flw.drop_duplicates('nhdplus_comid').reset_index(drop=True)

    line=linemerge(list(flw.geometry))
    # multipart means a gap in the flowlines
    merge_used='single' if line.geom_type=='LineString' else 'multipart'
    return line, flw['nhdplus_comid'].tolist(), merge_used


def _bygeom(layer,geom):
    """Query an NHDPlus layer by geometry; empty frame when there are no features."""
    return usgs.fabric_bygeometry(layer,geom)


def load_nid():
    """Load and size-filter the local NID geopackage. Returns None if it is missing."""
    if not os.path.exists(cfg.Nid_gpkg):
        print('no NID geopackage at '+cfg.Nid_gpkg+' - dam columns will be null')
        return None
    dams=gpd.read_file(cfg.Nid_gpkg,engine='pyogrio',
                       columns=['nidId','name','geometry','damHeight','hydraulicHeight',
                                'nidHeight','normalStorage','maxStorage','nidStorage',
                                'drainageArea','primaryPurposeId','operationalStatusId'])
    for col in ('damHeight','hydraulicHeight','nidHeight','normalStorage','maxStorage',
                'nidStorage','drainageArea'):
        dams[col]=pd.to_numeric(dams[col],errors='coerce')
    for col in ('damHeight','normalStorage','drainageArea'):
        dams.loc[dams[col]<=0,col]=np.nan

    dams['effective_height']=dams['damHeight'].fillna(dams['hydraulicHeight']).fillna(dams['nidHeight'])
    dams['effective_storage']=dams['normalStorage'].fillna(dams['nidStorage']).fillna(dams['maxStorage'])
    n_all=len(dams)
    dams=dams[(dams['effective_storage']>=cfg.Nid_min_storage)|
              (dams['effective_height']>=cfg.Nid_min_height)]
    dams=dams.to_crs(cfg.Nid_working_crs)
    dams['name']=dams['name'].astype(str).str.strip()
    dams.sindex  # build the spatial index
    print('NID: '+str(len(dams))+' of '+str(n_all)+' dams pass the size filter')
    return dams


def first_upstream_dam(comid,dams):
    """First dam upstream on the mainstem and its along-channel distance; dict of nulls if none."""
    out={'dam_binary':0,'dam_count':0,'dam_distance_km':np.nan,'dam_height_ft':np.nan,
         'dam_storage_acft':np.nan,'dam_DA_sqmi':np.nan,'dam_storperDA':np.nan,
         'dam_log_storage':np.nan,'dam_purpose':'','dam_status':'','dam_name':'','dam_id':'',
         'dam_major_binary':0,'dam_major_distance_km':np.nan,'dam_major_storage_acft':np.nan,
         'dam_major_name':''}
    if dams is None:
        return out
    try:
        flowlines=usgs.nldi_navigate('comid',comid,'upstreamMain',cfg.Nid_trace_km)
        if flowlines.empty:
            return out
        flowlines=flowlines.to_crs(cfg.Nid_working_crs)

        corridor=unary_union(flowlines.geometry).buffer(cfg.Nid_corridor_m)
        nearby=dams.iloc[dams.sindex.query(corridor,predicate='intersects')].copy()
        if nearby.empty:
            return out
        network=unary_union(flowlines.geometry)
        on_network=nearby[nearby.distance(network)<=cfg.Nid_tolerance_m].copy()
        out['dam_count']=int(len(on_network))
        if on_network.empty:
            return out

        # walk upstream, accumulating length until a dam is met
        if 'hydroseq' in flowlines.columns:
            flowlines=flowlines.sort_values('hydroseq',ascending=False)
        total_km=0.0
        for _,seg in flowlines.iterrows():
            # same tolerance as on_network
            hits=on_network[on_network.distance(seg.geometry)<=cfg.Nid_tolerance_m]
            for _,dam in hits.iterrows():
                storage=dam['effective_storage']; area=dam['drainageArea']
                if not out['dam_binary']:
                    out.update({'dam_binary':1,'dam_distance_km':round(total_km,3),
                                'dam_height_ft':dam['effective_height'],
                                'dam_storage_acft':storage,'dam_DA_sqmi':area,
                                'dam_storperDA':(storage/area if pd.notnull(storage)
                                                 and pd.notnull(area) and area>0 else np.nan),
                                'dam_log_storage':(np.log1p(storage) if pd.notnull(storage)
                                                   else np.nan),
                                'dam_purpose':str(dam.get('primaryPurposeId','')),
                                'dam_status':str(dam.get('operationalStatusId','')),
                                'dam_name':str(dam['name']),'dam_id':str(dam['nidId'])})
                # first dam above Nid_major_storage
                if (not out['dam_major_binary'] and pd.notnull(storage)
                        and storage>=cfg.Nid_major_storage):
                    out.update({'dam_major_binary':1,'dam_major_distance_km':round(total_km,3),
                                'dam_major_storage_acft':storage,
                                'dam_major_name':str(dam['name'])})
            if out['dam_binary'] and out['dam_major_binary']:
                return out
            total_km+=seg.geometry.length/1000.0
    except Exception as err:
        print('   dam trace failed: '+str(err)[:80])
    return out


def reach_context(comid,poly,line,attrs):
    """Channel type, waterbodies in the polygon, and whether the river is mapped as an area."""
    out={'ftype':'','fcode':-1,'is_canal':False,'is_artificial':False,'mapped_as_area':False,
         'n_waterbody':0,'waterbody_frac':np.nan,'waterbody_names':''}

    poly_m=gpd.GeoSeries([poly],crs=Nhd_projection).to_crs(Projection)
    poly_area=float(poly_m.area.iloc[0])

    try:
        out['ftype']=str(attrs['ftype'].iloc[0])
        out['fcode']=int(attrs['fcode'].iloc[0])
        out['is_canal']=out['ftype'].lower().startswith('canalditch')
        out['is_artificial']=out['ftype'].lower().startswith('artificialpath')
    except Exception:
        pass

    try:
        area=_bygeom('nhdarea',poly)
        if len(area):
            out['mapped_as_area']=any('streamriver' in str(f).lower() for f in area.get('ftype',[]))
    except Exception as err:
        print('   nhdarea lookup failed: '+str(err)[:80])

    try:
        wb=_bygeom('nhdwaterbody',poly)
        if len(wb):
            inter=wb.to_crs(Projection).intersection(poly_m.iloc[0])
            out['n_waterbody']=int(len(wb))
            out['waterbody_frac']=round(float(inter.area.sum())/poly_area,4) if poly_area else np.nan
            names=[str(n) for n in wb.get('gnis_name',pd.Series(dtype=str)).dropna().unique()]
            out['waterbody_names']=';'.join(names[:5])
    except Exception as err:
        print('   waterbody lookup failed: '+str(err)[:80])

    return out


def reach_hydraulics(comids,attrs_all,length_km):
    """Slope, velocity, travel time and drainage-area gain along the reach from NHDPlus attributes."""
    out={'slope_mean':np.nan,'slope_max':np.nan,'steep_km':np.nan,
         'velocity_ms':np.nan,'travel_time_hr':np.nan,
         'da_gain_pct':np.nan,'trib_km_upstream':np.nan}
    try:
        a=attrs_all.copy()
        a['comid']=a['comid'].astype(int)
        a=a[a['comid'].isin([int(c) for c in comids])]
        if not len(a):
            return out

        slope=a['slope'].astype(float); slope=slope[slope>-9998]  # -9998 is NHDPlus no data
        if len(slope):
            out['slope_mean']=round(float(slope.mean()),6)
            out['slope_max']=round(float(slope.max()),6)
            # length above the steep threshold
            steep=a[(a['slope'].astype(float)>steep_slope)&(a['slope'].astype(float)>-9998)]
            out['steep_km']=round(float(steep['lengthkm'].astype(float).sum()),2)

        # va_ma: mean annual velocity, ft/s
        vel=a['va_ma'].astype(float); vel=vel[vel>0]
        if len(vel):
            v_ms=float(vel.mean())*0.3048
            out['velocity_ms']=round(v_ms,3)
            out['travel_time_hr']=round(length_km*1000.0/v_ms/3600.0,2)

        # drainage area at the bottom vs top of the reach (hydroseq decreases downstream)
        da=a.set_index(a['hydroseq'].astype(float))['totdasqkm'].astype(float).sort_index()
        if len(da)>1 and da.iloc[-1]>0:
            top=float(da.iloc[-1]); bottom=float(da.iloc[0])
            out['da_gain_pct']=round(100.0*(bottom-top)/bottom,2)
            # first drainage-area jump from the top marks the nearest tributary
            lens=a.set_index(a['hydroseq'].astype(float))['lengthkm'].astype(float).sort_index()
            run=0.0; prev=None
            for hs in da.index[::-1]:  # top to bottom
                if prev is not None and prev>0 and (da[hs]-prev)/prev>trib_da_jump:
                    out['trib_km_upstream']=round(float(length_km-run),2)
                    break
                prev=float(da[hs]); run+=float(lens[hs])
    except Exception as err:
        print('   hydraulics lookup failed: '+str(err)[:80])
    return out


def buffer_reach(line,buffer_m):
    """Buffer the centerline by buffer_m meters with flat end caps. Returns a WGS84 polygon."""
    line_gs=gpd.GeoSeries([line],crs=Nhd_projection).to_crs(Projection)
    poly=line_gs.buffer(buffer_m,cap_style=2)  # flat end cap
    return poly.to_crs(Nhd_projection).iloc[0]


nid_dams=load_nid() if collect_context else None
# per-site buffers from measured widths (empty unless buffer_from_width is on)
width_buffers=cfg.width_buffer_table()

records=[]  # one row per site
polys=[]; lines=[]
entries=read_site_list(cfg.Site_list_file)
print('read '+str(len(entries))+' sites from '+cfg.Site_list_file)

for entry,kind in entries:
    try:
        comid,fsource,fid,label=resolve_comid(entry,kind)
    except Exception as err:  # skip sites NLDI cannot resolve
        print('skipping '+entry+': could not resolve to a comid - '+str(err))
        continue

    try:
        line,comids,merge_used=upstream_centerline(fsource,fid,dist_km)
    except Exception as err:
        print('skipping '+entry+': NLDI navigation failed - '+str(err))
        continue

    # name and drainage area
    try:
        attrs=usgs.fabric_byid('nhdflowline_network','comid',[comid])
        gnis_name=str(attrs['gnis_name'].iloc[0])
        totda_sqkm=float(attrs['totdasqkm'].iloc[0])
        stream_order=int(attrs['streamorde'].iloc[0])
    except Exception:
        gnis_name=''; totda_sqkm=np.nan; stream_order=-1

    # context: dams, waterbodies, channel type, hydraulics
    context={}
    if collect_context:
        try:
            context=reach_context(comid,buffer_reach(line,buffer_m),line,attrs)
        except Exception as err:
            print('   context lookup failed for '+entry+': '+str(err)[:80])
        context.update(first_upstream_dam(comid,nid_dams))
        try:
            # attributes for every COMID in the reach
            attrs_all=usgs.fabric_byid('nhdflowline_network','comid',comids)
            reach_len=gpd.GeoSeries([line],crs=Nhd_projection).to_crs(Projection).length.iloc[0]/1000.0
            context.update(reach_hydraulics(comids,attrs_all,reach_len))
        except Exception as err:
            print('   hydraulics lookup failed for '+entry+': '+str(err)[:80])

    # buffer half width: measured if available, else drainage area, else flat buffer_m
    reach_buffer=buffer_m
    buffer_source='flat'
    buffer_note=''
    if entry in width_buffers:
        reach_buffer,buffer_note=width_buffers[entry]
        buffer_source='measured'
    elif cfg.scale_buffer_by_area and np.isfinite(totda_sqkm) and totda_sqkm>0:
        reach_buffer=max(buffer_m,cfg.buffer_area_coef*totda_sqkm**cfg.buffer_area_exp)
        buffer_source='drainage'
        buffer_note='scaled from '+'{:.0f}'.format(totda_sqkm)+' km2 drainage area'
    elif cfg.buffer_from_width and width_buffers:
        # measured widths on, but none for this site
        buffer_note='no measured width for this site'

    poly=buffer_reach(line,reach_buffer)
    # lengths and areas in the equal-area projection
    length_km=gpd.GeoSeries([line],crs=Nhd_projection).to_crs(Projection).length.iloc[0]/1000.0
    area_km2=gpd.GeoSeries([poly],crs=Nhd_projection).to_crs(Projection).area.iloc[0]/1e6
    n_pixels=int(round(area_km2*1e6/(cfg.hls_res_m**2)))  # approximate HLS pixel count

    polys.append({'site':entry,'label':label,'comid':comid,'gnis_name':gnis_name,
                  'n_comids':len(comids),'len_km':np.round(length_km,3),
                  'area_km2':np.round(area_km2,4),'n_pixels':n_pixels,
                  'buffer_m':round(reach_buffer),'buffer_source':buffer_source,
                  'dist_km':dist_km,'geometry':poly})
    lines.append({'site':entry,'comid':comid,'geometry':line})

    record={'site':entry,'kind':kind,'comid':comid,'gnis_name':gnis_name,
                    'stream_order':stream_order,'totda_sqkm':totda_sqkm,
                    'comids':' '.join(str(c) for c in comids),'n_comids':len(comids),
                    'len_km':np.round(length_km,3),'area_km2':np.round(area_km2,4),
                    'n_pixels':n_pixels,'buffer_m':round(reach_buffer),
                    'buffer_source':buffer_source,'buffer_note':buffer_note,'merge':merge_used,
            'minx':poly.bounds[0],'miny':poly.bounds[1],
            'maxx':poly.bounds[2],'maxy':poly.bounds[3]}
    record.update(context)
    records.append(record)

    print(entry+': comid '+str(comid)+' '+gnis_name+', '+str(len(comids))+' flowlines, '
          +'{:.2f}'.format(length_km)+' km, buffer '+'{:.0f}'.format(reach_buffer)+' m ('
          +buffer_source+'), '+'{:.3f}'.format(area_km2)+' km2 polygon (~'+str(n_pixels)
          +' HLS pixels), '+merge_used)
    if buffer_note:
        print('    buffer: '+buffer_note)
    if context:
        note=context['ftype']
        if context['n_waterbody']:
            note+=', '+str(context['n_waterbody'])+' waterbody in buffer ('                  +'{:.1%}'.format(context['waterbody_frac'])+')'
        if context['mapped_as_area']:
            note+=' (wide river, mapped as NHDArea)'
        if np.isfinite(context.get('travel_time_hr',np.nan)):
            note+=', travel time '+'{:.1f}'.format(context['travel_time_hr'])+' hr'
        if np.isfinite(context.get('da_gain_pct',np.nan)):
            note+=', drainage +'+'{:.1f}'.format(context['da_gain_pct'])+'%'
        if np.isfinite(context.get('trib_km_upstream',np.nan)):
            note+=' (tributary at '+'{:.1f}'.format(context['trib_km_upstream'])+' km up)'
        if np.isfinite(context.get('slope_max',np.nan)):
            note+=', max slope '+'{:.5f}'.format(context['slope_max'])
            if context.get('steep_km',0)>0:
                note+=' ('+'{:.1f}'.format(context['steep_km'])+' km steep)'
        if context.get('dam_binary'):
            note+=', first dam '+'{:.1f}'.format(context['dam_distance_km'])+' km up ('\
                  +context['dam_name']+', '+'{:.0f}'.format(context['dam_storage_acft'])+' ac-ft)'
        elif nid_dams is not None:
            note+=', no dam within '+str(cfg.Nid_trace_km)+' km up'
        print('    '+note)

if not polys:
    raise SystemExit('no reaches were built, nothing to write')

gdf_poly=gpd.GeoDataFrame(polys,geometry='geometry',crs=Nhd_projection)
gdf_line=gpd.GeoDataFrame(lines,geometry='geometry',crs=Nhd_projection)
# polygons and centerlines as two layers
gdf_poly.to_file(Reach_gpkg,layer='reach_polygons',driver='GPKG')
gdf_line.to_file(Reach_gpkg,layer='reach_centerlines',driver='GPKG')

df_records=pd.DataFrame(records)
df_records.to_csv(Reach_summary,index=False)
print('\nwrote '+str(len(gdf_poly))+' reach polygons -> '+Reach_gpkg)
print('wrote reach summary -> '+Reach_summary)
