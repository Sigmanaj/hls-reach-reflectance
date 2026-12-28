# HLS reach reflectance

Extracts **Harmonized Landsat Sentinel-2 (HLS v2.0)** surface reflectance over river reaches and reduces it to one table, with one row per reach per satellite overpass.

Give it a list of USGS gages or NHDPlus COMIDs anywhere in the continental US. For each site it builds a reach polygon upstream of the gage, finds every HLS overpass since 2013, masks clouds, shadow and land, and records the median reflectance of the water pixels with the counts and quality flags behind each value.

- **No Earth Engine and no image downloads.** Pixels are read from NASA's cloud-optimized GeoTIFFs over HTTP, one small window per reach, and only the extracted values are saved.
- **Resumable.** The long step checkpoints as it goes, so an interrupted run picks up where it stopped.
- **Checked before the long run.** A verification step reads about 20 real granules and tests the masks, geometry and outputs before the full extraction starts.

<img src="docs/reach_polygon.jpg" alt="Reach polygon built upstream of a USGS gage on the Green River, shown on 3DEP terrain and at HLS pixel scale" width="750">

*Step 1: the reach polygon for one gage, on 3DEP terrain and at HLS pixel scale.*

## Setup

1. Create the environment:

   ```
   conda env create -f environment.yml
   conda activate hls-reach
   ```

   Activate the environment rather than calling its Python by path; GDAL finds its data files through the active environment.

2. Add a free [NASA Earthdata](https://urs.earthdata.nasa.gov) login to `~/.netrc` (on Windows, `C:\Users\<you>\.netrc`, with no file extension):

   ```
   machine urs.earthdata.nasa.gov login YOUR_USERNAME password YOUR_PASSWORD
   ```

   Only steps 2c and 3 read pixels. To check the login, run this from `scripts/`:

   ```
   python -c "import hls_setup; hls_setup.check_earthdata()"
   ```

3. List your sites in `scripts/Site_list.txt`, one per line: a USGS gage (`USGS09328920`) or an NHDPlus COMID (`4931806`).

## Run order

Run the steps from `scripts/`. Outputs go to `data/`.

| Step | Script | What it does | Login |
|---|---|---|---|
| 1 | `01_Reach_polygons.py` | Traces the mainstem upstream of each site with USGS NLDI and buffers it into a reach polygon. Also records reach context: drainage area, slope, travel time, waterbodies, upstream dams | no |
| 1b | `01b_Terrain_horizon.py` | *(optional)* Downloads a 3DEP DEM around each reach and computes the terrain horizon used for the shadow mask | no |
| 2 | `02_HLS_search.py` | Searches NASA CMR STAC for every HLS granule over each reach | no |
| 2b | `02b_Shadow_impact.py` | *(optional)* Estimates how many observations terrain shadow would affect, before any pixel is read | no |
| 2c | `02c_Verify_extract.py` | Reads about 20 real granules and runs the full set of checks. Run before step 3 | **yes** |
| 3 | `03_HLS_extract.py` | Reads each granule, masks it, and writes per-tile band tables. The long step: roughly a few seconds per granule | **yes** |
| 4 | `04_Stack_output.py` | Stacks the tiles, adds band ratios, indices and quality flags | no |
| 5 | `05_Sun_angle_diagnostics.py` | *(optional)* Plots reflectance against sun elevation to choose a low-sun cutoff | no |

`hls_setup.py` (settings, paths, band tables, login, rate limiting, service addresses), `hls_masks.py` (cloud and water masks, indices), `hls_terrain.py` (horizons, solar position) and `usgs_services.py` (requests to the USGS NLDI and NHDPlusV2 feature services) are imported by the steps.

Step 3 can be limited to certain tiles, for example `python 03_HLS_extract.py T12SWH`. Rerunning steps 3 and 4 skips work already done.

## Settings

Most settings sit at the top of `hls_setup.py` and `03_HLS_extract.py`.

| Setting | Default | Meaning |
|---|---|---|
| `dist_km` | 5 | Reach length upstream of the gage (km) |
| `scale_buffer_by_area` | True | Buffer half width = max(`buffer_m`, `buffer_area_coef` × drainage area^`buffer_area_exp`) |
| `buffer_m` | 400 | Minimum, or flat, buffer half width (m) |
| `buffer_from_width` | False | Size the buffer from measured channel widths instead (see below) |
| `start_date`, `end_date` | 2013-04-01, today | Search window |
| `min_clear_pixels` | 10 | A reach is skipped on a granule with fewer clear pixels |
| `mask_terrain_shadow` | True | Drop water pixels inside the modeled terrain shadow (needs step 1b) |
| `n_workers`, `requests_per_sec` | 6, 12 | Concurrency and request-rate ceiling for step 3 |

Environment variables override settings without editing files:

| Variable | Effect |
|---|---|
| `HLS_SITE_LIST` | Use another site list |
| `HLS_REACH_FOLDER`, `HLS_INVENTORY_FOLDER`, `HLS_BANDS_FOLDER`, `HLS_STACKED_FEATHER`, `HLS_DEM_FOLDER`, `HLS_HORIZON_FOLDER` | Redirect outputs, for example to keep a second set of sites separate |
| `HLS_N_WORKERS`, `HLS_REQUESTS_PER_SEC`, `HLS_CHECKPOINT_EVERY`, `HLS_MAX_FAILED`, `HLS_ADAPTIVE` | Step 3 pacing and checkpointing. `HLS_ADAPTIVE=1` slows the request rate when the server throttles |
| `HLS_MASK_TERRAIN_SHADOW`, `HLS_WATER_ERODE_PX`, `HLS_REQUIRE_CONNECTED`, `HLS_BACKOUT_EDGE_SHRINK`, `HLS_MUDDY_RESCUE`, `HLS_SNOW_COLOR_TEST` | Masking options (`0`/`1`, or a pixel count for the erosion) |
| `HLS_NID_GPKG` | Path to the National Inventory of Dams geopackage |
| `HLS_WIDTH_SUMMARY`, `HLS_CENTERLINE_SUMMARY` | Measured channel widths, for `buffer_from_width` |

### Optional inputs

- **Dams.** With the [National Inventory of Dams](https://nid.sec.usace.army.mil) geopackage set in `HLS_NID_GPKG`, step 1 adds the nearest upstream dam and the nearest major dam to each reach. Without it, those columns are empty.
- **Measured channel widths.** With `buffer_from_width=True`, the buffer is sized per site from measured widths instead of drainage area: 1.25 × (half of `w_part_max` + `thal_off_max_m` + `shift_max_m`), limited to 250–2,000 m. `HLS_WIDTH_SUMMARY` points to a CSV with columns `gage`, `w_part_max` and `thal_off_max_m`. `HLS_CENTERLINE_SUMMARY` points to a CSV with `gage` and `shift_max_m`, the offset between the NHD line and the channel. Sites without a width fall back to the drainage-area rule. `Reach_summary.csv` records the rule used for each reach in `buffer_source`.

## Method

<img src="docs/terrain_shadow.jpg" alt="Modeled terrain shadow compared with HLS imagery in winter and summer, and the effect of shadow on water reflectance" width="750">

*Steps 1b and 3: the modeled terrain shadow against real winter and summer imagery, and how shadow darkens every band.*

**Masking, per granule and reach:**

1. **Fmask gate.** Cloud, cloud shadow, adjacent, cirrus, snow and fill pixels are dropped, and cloud and shadow are dilated by one pixel. Reaches with fewer than `min_clear_pixels` clear pixels are skipped before any reflectance band is read. Pixels flagged as both snow and water are kept, and a color test keeps snow-flagged pixels that look like sediment-laden water.
2. **Reflectance.** Bands are scaled (× 0.0001) and fill (−9999) is removed.
3. **Water.** DSWE class 1 pixels are water. Classes 2–4 are also kept where MNDWI > 0.3 and the pixel passes the sediment color test.
4. **Terrain shadow.** Water pixels inside the modeled shadow are dropped (step 1b).
5. **Reduce.** Median, standard deviation and counts over the remaining water pixels.

Each step's pixel count is kept, so you can see which step removed an observation. Terrain shadow, clipping by the buffer, optically shallow water and whitewater are **recorded as columns, not masked**, so they can be filtered later.

**Band harmonization.** Both sensors are renamed onto common band names. Sentinel-2 uses B8A, the narrow 865 nm band, as `Nir` to match Landsat OLI.

| Common | HLSL30 | HLSS30 |
|---|---|---|
| `Coastal` | B01 | B01 |
| `Blue` | B02 | B02 |
| `Green` | B03 | B03 |
| `Red` | B04 | B04 |
| `Nir` | B05 | B8A |
| `Swir1` | B06 | B11 |
| `Swir2` | B07 | B12 |
| `Tir1` | B10 | — |
| `RedEdge1` | — | B05 |

HLS applies atmospheric correction, co-registration, BRDF normalization and the Sentinel-to-Landsat bandpass adjustment to Blue through Swir2 only, so `Coastal` and `RedEdge1` stay sensor-specific. `Tir1` is in degrees Celsius.

**Overlapping tiles.** One overpass can appear on several MGRS tiles. Step 2 ranks them and step 3 reads only the primary tile, retrying the next tile if the primary yields nothing.

<img src="docs/observation_record.jpg" alt="Timeline of HLS overpasses for one reach from 2013 to 2026, with overpasses per year, revisit interval and scene cloud cover" width="750">

*Step 2: the record for one reach before any pixel is read.*

## Output

| File | One row per | Contents |
|---|---|---|
| `data/HLS_reach_bands.feather` | reach and granule | Identity (`site`, `comid`, `granule`, `product`, `tile`, `datetime`), median and standard deviation of each band, sun and view angles, pixel counts through the masking chain, mask fractions, quality fields, band ratios and indices, and flags including `good_obs` |
| `data/Reaches/Reach_summary.csv` | reach | Reach geometry, buffer and its source, drainage area, stream order, slope, travel time, tributary inflow, waterbodies and dams |

Join the two on `comid`. The feather file is large, so read only the columns you need:

```python
import pandas as pd
df = pd.read_feather("data/HLS_reach_bands.feather", columns=["comid", "datetime", "Red", "Green", "n_water", "good_obs"])
```

`n_water` is the number of water pixels behind each median. `good_obs` is a starting filter built from columns that are all kept, so it can be changed by rerunning step 4 without reading any imagery.

## Notes

- HLS begins in 2013 (Landsat 8) and late 2015 (Sentinel-2). Earlier Landsat is not part of HLS.
- L30 and S30 differ slightly over water. `product` is on every row; check the offset on your own same-day pairs before pooling them.
- The angle bands use a fill value of 40000, which scales to 400°. Step 3 masks it.
- Some granules' timestamps disagree slightly with their own sun-angle bands. Step 3 uses the per-pixel angles; the shadow estimates in steps 1b and 2b use the timestamp.
- The GeoTIFFs' coordinate system has no EPSG code, so compare coordinate systems directly rather than by code.

## License

MIT (see [LICENSE](LICENSE)).
