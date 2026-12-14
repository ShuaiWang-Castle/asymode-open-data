#!/bin/zsh
# EAGLE-I 2014-2017 county outage records for the third-period replication (J11; notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md).
# Source: figshare 10.6084/m9.figshare.24237376 v4 (CC BY 4.0). Each file is md5-checked against the figshare record and
# logged in data_provenance/downloads.jsonl. Then: python ingest_eaglei_year.py <year> for each year.
set -e
ROOT=${0:A:h:h:h}
PROV=$ROOT/experiments/geo_weather_20260924/data_provenance/downloads.jsonl
for spec in 2014:42547717:c7bfcf4b7fd26292f8d8801a26e8c52f 2015:42547822:774d837e6a0d4f20aab5c82448538d37 \
            2016:42547825:8e4e85e81db474a708278aabef1198ec 2017:42547828:4faaeeb3b3e8e2d13d0e9238617ce3ce; do
  Y=${spec%%:*}; rest=${spec#*:}; FID=${rest%%:*}; MD5=${rest#*:}
  DST=$ROOT/data/raw/eaglei/eaglei_outages_$Y.csv
  [[ -f $DST ]] && { echo "have $Y"; continue; }
  curl -sSL --retry 3 https://ndownloader.figshare.com/files/$FID -o $DST.part
  [[ $(md5 -q $DST.part) == $MD5 ]] || { echo "md5 mismatch $Y"; exit 1; }
  mv $DST.part $DST
  echo "{\"file\": \"data/raw/eaglei/eaglei_outages_$Y.csv\", \"source\": \"figshare 10.6084/m9.figshare.24237376 v4, file $FID\", \"licence\": \"CC BY 4.0\", \"md5\": \"$MD5\", \"bytes\": $(stat -f %z $DST), \"downloaded_utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}" >> $PROV
  echo "saved $Y"
done
echo FETCH_DONE
