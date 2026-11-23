# spacetimer

Don't want to think about your Zarr chunking scheme? `spacetimer` gives you _geospatial-focused_ chunk and shard recommendations for Zarr (or Icechunk) stores, based on how people will read your data: time series, maps, a mix of both, or web tiles. It reads only metadata and returns an `encoding` dict for `to_zarr`.

## Install

```bash
uv add spacetimer
```

Or with pip: `pip install spacetimer`.

## Usage

```python
import spacetimer
import xarray as xr

ds = xr.open_zarr("in.zarr")
encoding = spacetimer.recommend(ds, "time")  # or "space", "balanced", "web"
spacetimer.report(ds, encoding)  # chunks read per map and per time series
ds.to_zarr("out.zarr", encoding=encoding)
```

See the [docs](https://norlandrhagen.github.io/spacetimer/) for options, bitrounding, and how to read the report.

## Credits

spacetimer builds on the chunking, sharding, and bitrounding work in [dynamical.org's reformatters](https://github.com/dynamical-org/reformatters). Thanks to the dynamical.org team for sharing it openly.

## License

[MIT](https://github.com/norlandrhagen/spacetimer/blob/main/LICENSE)
