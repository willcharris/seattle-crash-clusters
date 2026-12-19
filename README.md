# Seattle serious-crash clusters 🗺️ **[Live demo](https://willcharris.github.io/seattle-crash-clusters/)**

A backtested map of where serious vehicle crashes cluster in Seattle. It ranks 929 cells of 500 m by predicted risk for the next year, then lays each ranking next to what actually happened in 2021 to 2025. The model uses SDOT collision history and Overture Maps road layout. A swipe control compares predicted and observed side by side, and a 2027 view shows the same ranking as a scenario.

![Hindcast swipe for 2024: predicted risk classes on the left, observed serious crashes on the right](images/headline.png)

Every layer is labeled **observed**, **backtested** or **scenario**. Hatched cells are predicted. Solid cells are observed.

---

## The question

Where in Seattle will the next serious vehicle crashes cluster?

"Serious" means a serious-injury or fatal collision (SDOT severity code 3 or 4). About half of these involve a pedestrian or bicyclist, and they are included.

I stated the proposed answer before running anything: last year's hotspots predict next year better than road features do. It would be wrong if a road-features-only model ranked next year's crash cells better than last year's counts did on held-out years. It was wrong. See Findings.

---

## The data

- SDOT Collisions All Years. 264,275 collisions, 63 fields, 2003 to 2026, pulled 2026-12-18. 255,853 have coordinates and a date (3.2% have none). 5,005 of those are serious. Source: [SDOT FeatureServer, layer 0](https://services.arcgis.com/ZOyb2t4B0UYuYNYH/arcgis/rest/services/SDOT_Collisions_All_Years_1/FeatureServer). License: custom. The City of Seattle makes no warranty as to accuracy. Not endorsed by the City or SDOT.
- Overture Maps transportation segments, release 2026-12-16.0. 130,745 segments touching the Seattle boundary, of which 29,953 are motor roads. Source: [overturemaps.org](https://overturemaps.org). License: ODbL. © OpenStreetMap contributors, available under the Open Database License. Data from TomTom. Attribution details: [docs.overturemaps.org/attribution](https://docs.overturemaps.org/attribution).
- Overture division_area, one row for the Seattle boundary, same release.
- Basemap: OpenFreeMap (OpenMapTiles, OpenStreetMap contributors).

Grid and analysis in EPSG:32610 (UTM zone 10N). The web map uses WGS 84. 2026 is excluded (partial year). 2025 is shown as provisional because reports keep arriving: the share added more than 90 days after the incident was 19.7% for 2025, against 3 to 5% for 2022 to 2024.

---

## Methodology

1. **Extract.** DuckDB reads the Overture release directly and saves the Seattle boundary and road segments. A Python script pulls the SDOT layer.
2. **Transform.** Collisions and roads are assigned to 929 square cells of 500 m on a fixed grid. For each cell and year the script counts serious crashes. Five models rank the cells for each target year, using only earlier years.
3. **Visualize.** Predictions are precomputed into a GeoJSON of cells with risk classes. All collisions are tiled into a PMTiles file. A static MapLibre page reads both. No server runs.

The models, all scored on the same question: what share of next year's serious crashes fall in the top 10% of cells? Random ranking scores 10%.

- B0: last year's count in the cell (the "nothing changes" baseline).
- B3 and B5: the mean count over the last 3 or 5 years.
- R: road features only, a Poisson regression on log road length by class group plus a count of motor segments.
- B3+R: the 3-year mean plus road features. This is what the map shows.

Choices worth explaining:

- **Cells, not segments or intersections.** At 500 m, 84% of cell-years are empty in the development years. Segments or intersections would be sparser, and the polygon count would exceed the 2,000 a browser handles comfortably.
- **A frozen plan.** The model, features and regularization (alpha 0.01, not tuned) were fixed on 2012 to 2019 data before the 2021 to 2024 holdout was examined. 2020 is never scored. Each year is refit on data through the prior year.
- **Ties** in the top 10% are handled by expected value, not arbitrary order.
- **Speed limits were dropped as a feature.** 98.7% of residential segments carry the same value (20 mph), and today's limits applied to 2004 to 2025 would be anachronistic.
- **The map shows rank classes, not counts.** The model under-predicts the citywide level (186 predicted vs 220 observed in 2021, 205 vs 297 in 2023). Only the ranking is reliable.

---

## Findings

**Road layout alone ranked next-year serious-crash areas as well as three years of crash history did.** In 2021 to 2024, the top 10% of cells captured about 36% of serious crashes by road features alone, 37% by the last three years of crashes, and 39% by both. Random is 10% and last year's locations scored 29%.

Pooled 2021 to 2024, 1,021 serious crashes, backtested. Intervals are 95%, from resampling cells.

| Model                     | Share of serious crashes in top 10% of cells |
| ------------------------- | -------------------------------------------- |
| Last year's count (B0)    | 29% (24% to 34%)                             |
| Road features only (R)    | 36% (30% to 43%)                             |
| Last 3 years (B3)         | 37% (30% to 42%)                             |
| 3 years plus roads (B3+R) | 39% (33% to 46%)                             |

- The proposed answer is not supported. Road features beat last year's counts by 7.1 points (interval +1.8 to +13.0).
- Roads and 3-year history tie: the difference is 0.0 points (-6.6 to +6.6). That means no detectable difference, not identical performance.
- Adding roads to history gained 2.8 points, but the interval (-1.8 to +7.2) includes zero.
- The top 10% of cells held 39% of crashes, the top 20% held 59%, the top 30% held 74%, and the bottom half held 12%.
- In 2025 (provisional), the model's top 10% held 47% of 245 serious crashes, against 34% for last year's locations.
- Without pedestrian and bicycle crashes (535 crashes), road features alone were not detectably better than last year's counts (+6.4 points, interval -0.2 to +13.1), and every model scored lower (31% for B3+R).

---

## Limits

- Intervals reflect resampling of cells only, not year-to-year variation or model choice. The four holdout years share the same cells.
- B3+R was chosen for the map after seeing the holdout. That is a selection step, not a pre-registered one.
- Road features are today's Overture network applied to past years. Redesigns are not captured. There is no traffic volume or lane count in Overture, so road class is a rough proxy for exposure.
- SDOT's data dictionary PDF is stale: the live layer uses MAXSEVERITYCODE with different coding. Counts of injuries and all collisions jump in 2013 and 2020. The causes are unverified. The serious-crash series is stable, which is why it is the target.
- Collisions snap to an intersection or block point. 5,005 serious crashes sit on 3,312 unique coordinates, so a dot on the map is a location, not a crash count.
- Letter codes for intersection, block and alley in the SDOT address field are assumed, not confirmed.
- The 2027 view is a scenario: it assumes past patterns continue. It ranks cells and gives no count.

---

## Tech stack

- Data: DuckDB for the Overture extract, pandas, geopandas and shapely for the spatial work, scikit-learn for the models, Parquet for intermediate files.
- Tiles: tippecanoe v2.82.0 (Felt's fork), compiled in an Ubuntu container, writing a single 1.3 MB PMTiles file.
- Map: MapLibre GL JS 5 and the PMTiles library, plain HTML, no build step.
- Hosting: GitHub Pages from the `docs` folder. GitHub Pages answers byte-range requests (checked with curl: 206 Partial Content), which PMTiles needs.

Monthly cost: $0. Servers running: 0. Predictions are computed once and stored in the data files, so the site needs no backend.

---

## How to reproduce

Requires Python 3.14 with pandas, geopandas, shapely, pyarrow, scikit-learn and duckdb. Tiling needs Docker.

To view the site locally (the cells layer works; the collision points need a server that supports byte ranges, so use the live site for those):

    git clone https://github.com/willcharris/seattle-crash-clusters.git
    cd seattle-crash-clusters
    py -3.14 -m http.server 8000 --directory docs

To rebuild the data, run the pipeline scripts in order. Raw data is not committed.

    py -3.14 scripts/01_fetch_collisions.py
    py -3.14 scripts/07_extract_overture.py
    py -3.14 scripts/08_build_cells.py
    py -3.14 scripts/10_holdout.py
    py -3.14 scripts/11_predictions.py
    py -3.14 scripts/12_export_site_data.py
    py -3.14 scripts/13_export_points.py

Scripts 02 to 06 and 09 are checks and the development-year backtest. The PMTiles file comes from tippecanoe. Felt's repository has no Dockerfile, so I build one:

    FROM ubuntu:24.04
    RUN apt-get update && apt-get -y install build-essential libsqlite3-dev zlib1g-dev
    COPY . /tmp/tippecanoe-src
    WORKDIR /tmp/tippecanoe-src
    RUN make -j4 && make install
    WORKDIR /data

Build it from a clone of `felt/tippecanoe`, then run the tiling:

    docker run --rm -v "$(pwd -W):/data" tippecanoe:latest tippecanoe -o docs/data/collisions.pmtiles -l collisions -Z8 -z14 --drop-densest-as-needed --force -j '{"*":["all",[">=","year",2004]]}' docs/data/collisions.ndjson

---

## What I learned

I expected the road features alone would be weak without traffic volume. They were not: they beat last year's counts in all 8 development years and in the holdout. Last year's count is a noisy ranking at this cell size, and a 3-year average fixes most of that.

The SDOT data dictionary did not match the live layer. The severity field I planned to use did not exist, so I pulled the layer first and read the field list before writing any analysis. That check changed the target definition.

The model ranks well and counts badly. It under-predicted the citywide total in every year, so the map shows risk classes only. And a dot on the map is a location, not a crash: I only noticed this when dark cells showed one dot each.

In an updated map, I would count collisions per point so the dots show stacking exactly, and I would test a second city.

---

## What I'd do differently

Pick the displayed model before looking at the holdout, so its performance is a clean test instead of a selection. Look for traffic volume data (SDOT publishes some; I did not check it) because exposure is the main driver this model cannot see.

---

## Author

William Harris. Map illustrator and cartographer working in geospatial analysis. [Portfolio](https://williamharrismaps.com) · [GitHub](https://github.com/willcharris) · will@williamharrismaps.com

## Attribution and data licenses

- Collisions: SDOT Collisions All Years, City of Seattle Open Data portal. Custom license; the City makes no warranty as to accuracy. Pulled 2026-12-18, 264,275 records. Not endorsed by the City of Seattle or SDOT.
- Roads: Overture Maps Foundation transportation segments, release 2026-12-16.0. © OpenStreetMap contributors, available under the Open Database License (ODbL). Data from TomTom. The road-derived files in this repo (`data/processed/cell_features.csv` and the street names in `docs/data/cells.geojson`) are derived from this data and are offered under ODbL.
- Basemap: OpenFreeMap, © OpenMapTiles, data from OpenStreetMap.
- Code: MIT License (see `LICENSE`). It covers the scripts and the site code, not the data, which keeps the licenses listed above.
