"""Summarize a Cboe Option Quote Intervals CSV (or the public sample zip). No ranking."""
import argparse
import csv
import io
import json
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from zipfile import ZipFile

MAX_FILE = 125_000_000
REQUIRED = {'underlying_symbol','quote_datetime','root','expiration','strike','option_type','bid','ask','bid_size','underlying_bid','underlying_ask','delta'}


def audit(handle):
    reader=csv.DictReader(handle)
    if not reader.fieldnames or not REQUIRED.issubset(reader.fieldnames):
        raise ValueError('CSV lacks required columns; choose an export with Calcs')
    symbols, clocks, days=Counter(),set(),set()
    gaps=Counter()
    for row in reader:
        symbols[row['underlying_symbol']]+=1
        stamp=row['quote_datetime'].strip()
        clocks.add(stamp)
        token=stamp.split()[0].split('T')[0]
        d=datetime.strptime(token,'%m/%d/%Y').date() if '/' in token else date.fromisoformat(token)
        days.add(d.isoformat())
        for field in ('bid','ask','bid_size','delta','underlying_bid','underlying_ask'):
            if not row.get(field): gaps[field]+=1
    return {'rows':sum(symbols.values()),'symbols':symbols,'snapshot_timestamps':len(clocks),'dates':sorted(days),'blank_cells':gaps,'ranking_allowed':False,'blockers':['No per-quote event clock established by interval timestamp','Physical 100-share deliverables require separate contract reference']}


def read_zip(z, depth=0):
    for f in z.infolist():
        name=f.filename
        if not name.lower().endswith(('.zip','.csv')): continue
        # The sample offers several product variants; only the Calcs variants include delta.
        if depth == 0 and name.lower().endswith('.zip') and 'calcs' not in name.lower(): continue
        if f.file_size>MAX_FILE: raise ValueError('Archive member is over 125 MB')
        if name.lower().endswith('.csv'):
            with io.TextIOWrapper(z.open(f),encoding='utf-8-sig',newline='') as handle:
                yield (Path(name).name,audit(handle))
        elif depth == 0:
            with ZipFile(io.BytesIO(z.read(f))) as nested:
                yield from read_zip(nested,1)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('file',type=Path)
    a=cli.parse_args()
    if a.file.stat().st_size>MAX_FILE: cli.error('Input is over 125 MB')
    if a.file.suffix.lower()=='.csv':
        with a.file.open(encoding='utf-8-sig',newline='') as f: out={a.file.name:audit(f)}
    else:
        with ZipFile(a.file) as z: out=dict(read_zip(z))
    if not out: cli.error('No supported Calcs CSV found')
    print(json.dumps(out,indent=2))

if __name__=='__main__': main()
