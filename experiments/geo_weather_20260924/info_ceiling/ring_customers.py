"""How many customers does the definition of a high load speak of? For the scored forecasts of notes/LOADED_STORMS_SCOPE_20261224_ZH.md: the customers
who live 50-150 km away from the county, and how many of them are out when the forecast is issued. Description of inputs only, no outcome is read.

    python ring_customers.py      writes results/v1/info_ceiling/ring_customers.json"""
import json, sys, warnings; warnings.filterwarnings("ignore")  # noqa: E702
sys.path.insert(0, "../panel_v1")
import numpy as np

import loaded_storms as LS
from frame_common import counties
from probe import RES

c = counties(); c = c[c.customers > 0].reset_index(drop=True); ix = {f: i for i, f in enumerate(c.fips)}; cu = c.customers.to_numpy(float); la, lo = np.radians(c.lat.to_numpy()), np.radians(c.lon.to_numpy())
km = 2 * 6371 * np.arcsin(np.sqrt(np.clip(np.sin((la[:, None] - la) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la) * np.sin((lo[:, None] - lo) / 2) ** 2, 0, 1))); ring = ((km > 50) & (km <= 150)) @ cu
F, _, _, ok, near = LS.rows_of("v1H"); f = np.tile(F["fips"].astype(str), 4); r = np.array([ring[ix[x]] if x in ix else np.nan for x in f]); q = lambda v: [float(x) for x in np.nanquantile(v[ok], [.1, .25, .5, .75, .9])]  # noqa: E731
R = dict(cases=int(ok.sum()), quantiles=[.1, .25, .5, .75, .9], customers_50_to_150_km_away=q(r), share_of_them_out=q(near), customers_out_there=q(r * near), half_a_percent_of_them=q(.005 * r))
(RES / "ring_customers.json").write_text(json.dumps(R, indent=1)); print(json.dumps(R, indent=1))
