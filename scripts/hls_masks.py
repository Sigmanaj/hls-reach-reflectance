# -*- coding: utf-8 -*-
"""
Created on 2026-08-26
"""
# Fmask and DSWE masks and spectral indices for scaled HLS reflectance (0-1).
import numpy as np

########## code parameters
# HLS v2.0 Fmask bits (User Guide 6.4): (start bit, width)
fmask_bits={'cirrus':(0,1),
            'cloud':(1,1),
            'adjacent':(2,1),  # adjacent to cloud or cloud shadow
            'cloud_shadow':(3,1),
            'snow_ice':(4,1),
            'water':(5,1),
            'aerosol':(6,2)}  # 0 climatology, 1 low, 2 moderate, 3 high
fmask_fill=255  # Fmask fill value


def unpack(bit_band,starting_bit,bit_width):
    """Extract bit_width bits starting at starting_bit from an integer quality band."""
    return (np.right_shift(bit_band.astype(np.uint16),starting_bit)
            & np.uint16((1<<bit_width)-1))


def unpack_fmask(fmask):
    """Split the raw Fmask band into named boolean arrays, plus the aerosol level and fill."""
    out={}
    for key,(start,width) in fmask_bits.items():
        vals=unpack(fmask,start,width)
        out[key]=vals.astype(np.uint8) if width>1 else vals.astype(bool)  # aerosol stays 0-3
    out['fill']=(fmask==fmask_fill)  # no observation
    # clear the flags on fill pixels
    for key in fmask_bits:
        out[key][out['fill']]=0
    return out


def cloud_mask(fm,use_adjacent=True,use_cirrus=True,use_snow=True,snow_unless_water=True):
    """Combine Fmask flags into one unusable-pixel mask (cloud, shadow and fill always masked).

    Parameters
    ----------
    fm : dict
        Output of unpack_fmask.
    use_adjacent, use_cirrus, use_snow : bool
        Also mask these flags.
    snow_unless_water : bool
        Keep pixels flagged as both snow and water.

    Returns
    -------
    boolean array
    """
    bad=fm['cloud'] | fm['cloud_shadow'] | fm['fill']
    if use_adjacent:
        bad=bad | fm['adjacent']
    if use_cirrus:
        bad=bad | fm['cirrus']
    if use_snow:
        snow=fm['snow_ice'] & ~fm['water'] if snow_unless_water else fm['snow_ice']
        bad=bad | snow
    return bad


def cloud_core(fm):
    """Just cloud and cloud shadow - the flags whose edges bleed and so are worth dilating."""
    return fm['cloud'] | fm['cloud_shadow']


def looks_muddy(b,red_blue=1.7,max_blue=0.2,max_swir1=0.05):
    """Pixels colored like sediment-laden water: redder than blue, not bright, dark in Swir1.

    Parameters
    ----------
    b : dict of reflectance arrays with Blue, Red and Swir1
    red_blue : minimum Red / Blue
    max_blue : maximum Blue reflectance
    max_swir1 : maximum Swir1 reflectance

    Returns
    -------
    boolean array
    """
    with np.errstate(invalid='ignore'):
        return (b['Red']>red_blue*b['Blue'])&(b['Blue']<max_blue)&(b['Swir1']<max_swir1)


def muddy_snow(fm,b):
    """Snow-flagged pixels that look like muddy water; True where the snow flag should be ignored."""
    return fm['snow_ice'] & ~fm['water'] & looks_muddy(b)


########## DSWE
def mndwi(b):
    """Modified Normalized Difference Water Index."""
    return _norm_diff(b['Green'],b['Swir1'])


def mbsrv(b):
    """Multi band Spectral Relationship Visible."""
    return b['Green']+b['Red']


def mbsrn(b):
    """Multi band Spectral Relationship Near infrared."""
    return b['Nir']+b['Swir1']


def ndvi(b):
    """Normalized Difference Vegetation Index."""
    return _norm_diff(b['Nir'],b['Red'])


def awesh(b):
    """Automated Water Extent Shadow index."""
    return b['Blue']+2.5*b['Green']-1.5*mbsrn(b)-0.25*b['Swir2']


def _norm_diff(x,y):
    """(x - y) / (x + y), returning nan rather than raising where the denominator is zero."""
    denom=x+y
    with np.errstate(divide='ignore',invalid='ignore'):
        out=np.where(denom==0,np.nan,(x-y)/denom)
    return out


def dswe(b):
    """Run the DSWE decision tree on scaled reflectance (Blue, Green, Red, Nir, Swir1, Swir2).

    Thresholds from the Landsat Collection 2 DSWE Data Format Control Book.

    Returns
    -------
    uint8 array
        0 not water, 1 high confidence water, 2 moderate confidence water,
        3 potential wetland, 4 low confidence water or wetland
    """
    _mndwi=mndwi(b)
    _mbsrv=mbsrv(b)
    _mbsrn=mbsrn(b)
    _awesh=awesh(b)
    _ndvi=ndvi(b)
    swir1=b['Swir1']; nir=b['Nir']; blue=b['Blue']; swir2=b['Swir2']

    t1=_mndwi>0.124  # MNDWI
    t2=_mbsrv>_mbsrn  # MBSRV > MBSRN
    t3=_awesh>0  # AWESH > 0
    t4=((_mndwi>-0.44)&(swir1<0.09)&(nir<0.15)&(_ndvi<0.7))  # partial surface water test 1
    t5=((_mndwi>-0.5)&(blue<0.1)&(swir1<0.3)&(swir2<0.1)&(nir<0.25))  # partial surface water test 2

    # one decimal digit per test
    t=(t1.astype(np.int32)+t2.astype(np.int32)*10+t3.astype(np.int32)*100
       +t4.astype(np.int32)*1000+t5.astype(np.int32)*10000)

    h_water=np.isin(t,[1111,10111,11011,11101,11110,11111])  # high confidence
    m_water=np.isin(t,[111,1011,1101,1110,10011,10101,10110,11001,11010,11100])  # moderate
    p_wetland=(t==11000)  # potential wetland
    l_water=np.isin(t,[11,101,110,1001,1010,1100,10000,10001,10010,10100])  # low confidence
    # everything else stays 0, not water

    out=np.zeros(t.shape,dtype=np.uint8)
    out[l_water]=4
    out[p_wetland]=3
    out[m_water]=2
    out[h_water]=1  # high confidence takes precedence
    return out


def water_mask(b,dswe_class=None,muddy_rescue=False,min_mndwi=0.3):
    """Water mask: DSWE class 1, plus classes 2-4 that pass a rescue test.

    Parameters
    ----------
    b : dict of scaled reflectance arrays
    dswe_class : array, optional
        Precomputed DSWE classes.
    muddy_rescue : bool
        False: Green > 0.05 and Red < 0.04. True: MNDWI > min_mndwi and looks_muddy.
    min_mndwi : float

    Returns
    -------
    (boolean array, dswe_class)
    """
    if dswe_class is None:
        dswe_class=dswe(b)
    lower_water=(dswe_class>=2)&(dswe_class<=4)  # moderate, wetland and low confidence
    if muddy_rescue:
        rescue=(mndwi(b)>min_mndwi)&looks_muddy(b)
    else:
        rescue=(b['Green']>0.05)&(b['Red']<0.04)
    return ((dswe_class==1)|(lower_water&rescue)), dswe_class


########## algae and floating vegetation
# reported only, not used for masking

def fai(b,wl_red=660.0,wl_nir=830.0,wl_swir=1650.0):
    """Floating Algae Index: NIR height above a red-to-SWIR baseline (wavelengths in nm)."""
    baseline=b['Red']+(b['Swir1']-b['Red'])*(wl_nir-wl_red)/(wl_swir-wl_red)
    return b['Nir']-baseline


def ndvi_water(b):
    """NDVI over pixels already classed as water."""
    return ndvi(b)


def ndci(b):
    """Normalized Difference Chlorophyll Index (705 nm red edge); None without the red edge band (L30)."""
    if 'RedEdge1' not in b:
        return None
    return _norm_diff(b['RedEdge1'],b['Red'])


########## whitewater
def whitewater(b,bands=('Blue','Green','Red','Nir','Swir1')):
    """Per-pixel brightness and spectral flatness, for identifying whitewater.

    Returns
    -------
    mean : array
        Mean reflectance across bands.
    cv : array
        Coefficient of variation across bands; low is spectrally flat.
    """
    stack=np.stack([b[k] for k in bands])
    with np.errstate(divide='ignore',invalid='ignore'):
        mean=np.nanmean(stack,axis=0)
        cv=np.where(mean>0,np.nanstd(stack,axis=0)/mean,np.nan)
    return mean,cv


########## water mask cleanup
def connect_to_centerline(water,centerline_mask):
    """Keep only water blobs that touch the centerline."""
    from scipy import ndimage as ndimage
    if not water.any() or not centerline_mask.any():
        return np.zeros(water.shape,dtype=bool)
    structure=np.ones((3,3),dtype=bool)  # eight-way connectivity
    labels,n_labels=ndimage.label(water,structure=structure)
    if n_labels==0:
        return np.zeros(water.shape,dtype=bool)
    keep=np.unique(labels[centerline_mask & water])  # labels on the centerline
    keep=keep[keep>0]
    if keep.size==0:
        return np.zeros(water.shape,dtype=bool)
    return np.isin(labels,keep)


def shrink_water_edge(water,n_pixels=1):
    """Erode the water mask by n_pixels to drop mixed bank pixels (0 skips it)."""
    from scipy import ndimage as ndimage
    if n_pixels<=0 or not water.any():
        return water
    structure=ndimage.generate_binary_structure(2,1)  # four-way, one pixel per side
    return ndimage.binary_erosion(water,structure=structure,iterations=int(n_pixels),border_value=0)


def dilate_clouds(bad,n_pixels=1):
    """Grow the unusable-pixel mask outward by n_pixels (for cloud and cloud shadow)."""
    from scipy import ndimage as ndimage
    if n_pixels<=0 or not bad.any():
        return bad
    structure=ndimage.generate_binary_structure(2,2)  # eight-way
    return ndimage.binary_dilation(bad,structure=structure,iterations=int(n_pixels))

########## band ratios and indices from reach medians

def band_ratios(d):
    """Simple and three-band ratios from reach median reflectance (scalars or Series)."""
    B,G,R,N,S1,S2=(d['Blue'],d['Green'],d['Red'],d['Nir'],d['Swir1'],d['Swir2'])
    out={}
    # every ordered pair of bands
    bands={'B':B,'G':G,'R':R,'N':N,'S':S1,'S2':S2}
    order=['B','G','R','N','S','S2']
    for i,a in enumerate(order):
        for j,b in enumerate(order):
            if i!=j:
                out[a+b]=_safe_div(bands[a],bands[b])
    # one band over the sum of two others
    triples={'R_GN':(R,G,N),'R_GB':(R,G,B),'R_GS':(R,G,S1),'R_BN':(R,B,N),'R_BS':(R,B,S1),
             'R_NS':(R,N,S1),
             'G_BR':(G,B,R),'G_BN':(G,B,N),'G_BS':(G,B,S1),'G_RN':(G,R,N),'G_RB':(G,R,B),
             'G_NS':(G,N,S1),
             'B_RG':(B,R,G),'B_RN':(B,R,N),'B_RS':(B,R,S1),'B_GN':(B,G,N),'B_GS':(B,G,S1),
             'B_NS':(B,N,S1),
             'N_RG':(N,R,G),'N_RB':(N,R,B),'N_RS':(N,R,S1),'N_GB':(N,G,B),'N_GS':(N,G,S1),
             'N_BS':(N,B,S1)}
    for name,(x,y,z) in triples.items():
        out[name]=_safe_div(x,y+z)
    return out


def water_indices(d):
    """General water and vegetation indices. Sediment specific ones are in sediment_indices."""
    B,G,R,N,S1=(d['Blue'],d['Green'],d['Red'],d['Nir'],d['Swir1'])
    out={}
    out['NDVI']=_safe_div(N-R,N+R)
    out['NDWI']=_safe_div(G-S1,G+S1)
    out['GNDVI']=_safe_div(N-G,N+G)
    out['EVI']=2.5*_safe_div(N-R,N+6.0*R-7.5*B+1.0)
    out['SABI']=_safe_div(N-R,B+G)
    out['KIVU']=_safe_div(B-R,G)
    out['R_minus_G']=R-G
    out['N_S']=N-S1
    out['N_R']=N-R
    return out


def sediment_indices(d):
    """Suspended sediment and turbidity indices from reach median reflectance."""
    B,G,R,N,S1,S2=(d['Blue'],d['Green'],d['Red'],d['Nir'],d['Swir1'],d['Swir2'])
    import numpy as _np
    out={}
    # Normalized Difference Suspended Sediment Index
    out['NDSSI']=_safe_div(B-N,B+N)
    # Normalized Difference Turbidity Index (Lacaux 2007)
    out['NDTI']=_safe_div(R-G,R+G)
    # Normalized Suspended Material Index (Montalvo 2010)
    out['NSMI']=_safe_div(R+G-B,R+G+B)
    # mean visible and NIR reflectance
    out['MSR']=(R+G+B+N)/4.0
    # mean of all six bands
    out['MSR_all']=(B+G+R+N+S1+S2)/6.0
    # additional band combinations
    out['BR_G']=_safe_div(B-R,G)
    out['NS_NR']=_safe_div(N-S1,R-S1)
    out['GCI']=_safe_div(N,G-1.0)
    with _np.errstate(divide='ignore',invalid='ignore'):
        out['KAB']=1.67-3.94*_np.log(_np.where(B>0,B,_np.nan))+3.78*_np.log(_np.where(R>0,R,_np.nan))
    out['KRL']=_safe_div(_safe_div(B,R)*N-98.0,0.75)
    # simple band differences
    out['R_minus_B']=R-B
    out['N_minus_B']=N-B
    return out


def _safe_div(x,y):
    """Divides, returning nan rather than raising or returning an infinity where the divisor is 0."""
    import numpy as _np
    try:
        import pandas as _pd
        if isinstance(x,_pd.Series) or isinstance(y,_pd.Series):
            return (x/y).replace([_np.inf,-_np.inf],_np.nan)
    except ImportError:
        pass
    with _np.errstate(divide='ignore',invalid='ignore'):
        r=_np.divide(x,y)
    return _np.where(_np.isfinite(r),r,_np.nan)


def chromaticity(d):
    """Convert reach median Red, Green and Blue to CIE 1931 chromaticity and hue angle.

    hue_angle is in degrees, counterclockwise from the white point (1/3, 1/3).
    """
    import numpy as _np
    R,G,B=d['Red'],d['Green'],d['Blue']
    X=2.7689*R+1.7517*G+1.1302*B
    Y=1.0000*R+4.5907*G+0.0601*B
    Z=0.0000*R+0.0565*G+5.5943*B
    total=X+Y+Z
    x=_safe_div(X,total); y=_safe_div(Y,total)
    # hue angle from the white point
    hue=(_np.degrees(_np.arctan2(y-1.0/3.0,x-1.0/3.0)))%360.0
    # distance from the white point (saturation)
    sat=_np.sqrt((x-1.0/3.0)**2+(y-1.0/3.0)**2)
    return {'chroma_x':x,'chroma_y':y,'hue_angle':hue,'chroma_saturation':sat,
            'chroma_brightness':(R+G+B)/3.0}
