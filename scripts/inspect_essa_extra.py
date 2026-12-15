"""Extra checks on one ESSA day: flight ids, stale positions, distance to
Arlanda.

Usage:
    python scripts/inspect_essa_extra.py data/essa/ESSA_20210901.feather
"""
import sys

import numpy as np
import pandas as pd

df = pd.read_feather(sys.argv[1])
k3 = ["icao24", "callsign", "firstseen"]
print("flights by (icao24,callsign):", df.groupby(["icao24","callsign"]).ngroups)
print("flights by (icao24,callsign,firstseen):", df.groupby(k3).ngroups)
print("origin==ESSA:", (df.origin=="ESSA").mean().round(3), " destination==ESSA:", (df.destination=="ESSA").mean().round(3))
f = df.groupby(k3).agg(o=("origin","first"), d=("destination","first"))
print("flights dep/arr/neither:", (f.o=="ESSA").sum(), (f.d=="ESSA").sum(), ((f.o!="ESSA")&(f.d!="ESSA")).sum())
# stale positions: same last_position as previous row in the flight
df = df.sort_values(k3 + ["timestamp"])
same = df.groupby(k3)["last_position"].diff().dt.total_seconds() == 0
print("rows whose position did not update:", same.mean().round(3))
age = (df.timestamp - df.last_position).dt.total_seconds()
print("position age (s) quantiles:", age.quantile([.5,.9,.99]).round(1).to_dict())
# distance to ESSA
lat0, lon0 = 59.6519, 17.9186
dlat = np.radians(df.latitude - lat0); dlon = np.radians(df.longitude - lon0)
a = np.sin(dlat/2)**2 + np.cos(np.radians(lat0))*np.cos(np.radians(df.latitude))*np.sin(dlon/2)**2
dist = 6371*2*np.arcsin(np.sqrt(a))
print("distance to ESSA km quantiles:", dist.quantile([.1,.5,.9,.99]).round(0).to_dict())
print("share of rows within 200 km:", (dist<200).mean().round(3))
print("onground share:", df.onground.mean().round(3))
