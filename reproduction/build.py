import csv
import datetime
import pathlib
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from source_io import fetch

COLUMNS = ['transaction_id', 'price', 'date_of_transfer', 'postcode', 'property_type', 'old_new', 'duration', 'paon', 'saon', 'street', 'locality', 'town_city', 'district', 'county', 'ppd_category', 'record_status']
TARGET = 'resold_within_36m'
FEATURES = ['price', 'property_type', 'new_build', 'tenure', 'transfer_month', 'price_to_trailing_type_median', 'trailing_type_price_trend']
OUT_COLUMNS = ['transaction_id', 'date_of_transfer'] + FEATURES + [TARGET]
SPLITS = {'train': (pd.Timestamp('2018-01-01'), pd.Timestamp('2020-01-01')), 'eval': (pd.Timestamp('2022-01-01'), pd.Timestamp('2023-01-01')), 'holdout': (pd.Timestamp('2023-01-01'), pd.Timestamp('2023-07-01'))}
SPLIT_ORDER = {'train': 0, 'eval': 1, 'holdout': 2}
YEARS = list(range(2016, 2027))
BASE = 'https://price-paid-data.publicdata.landregistry.gov.uk/pp-{}.csv'
CHUNK = 200000
SALES_MIN_ORD = pd.Timestamp('2017-07-01').date().toordinal()

def _clean(s):
    return s.astype(str).str.strip().str.upper().str.split().str.join(' ')

def _check(checks, name, observed, expected, passed, kind=None, source_file=None):
    item = {'check': name, 'observed': str(observed), 'expected': str(expected), 'passed': bool(passed)}
    if kind is not None:
        item['kind'] = kind
    checks.append(item)
    if not passed:
        msg = name + ' failed. observed: ' + str(observed) + '; expected: ' + str(expected)
        if source_file:
            msg += '; source file: ' + str(source_file)
        raise AssertionError(msg[:4000])

def _month_add(ym, delta):
    y, m = [int(x) for x in ym.split('-')]
    total = y * 12 + (m - 1) + delta
    return str(total // 12).zfill(4) + '-' + str(total % 12 + 1).zfill(2)

def _median_for(ptype, end_ym, months, price_groups, cache):
    key = (ptype, end_ym, months)
    if key in cache:
        return cache[key]
    vals = []
    for k in range(months - 1, -1, -1):
        vals.extend(price_groups.get((ptype, _month_add(end_ym, -k)), ()))
    if not vals:
        med = float('nan')
    else:
        med = float(np.median(np.asarray(vals, dtype=float)))
    cache[key] = med
    return med

def build(output, cache):
    checks = []
    output = pathlib.Path(output)
    cache = pathlib.Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    paths = {}
    for y in YEARS:
        paths[y] = pathlib.Path(fetch(BASE.format(y), cache, 'pp-' + str(y) + '.csv'))
    with paths[2018].open('r', encoding='utf-8', errors='replace') as fh:
        first = fh.readline().rstrip()
    fields = next(csv.reader([first]))
    _check(checks, 'pp-2018 first data row shape', str(len(fields)) + ' fields; starts ' + first[:180], '16 fields matching the documented headerless PPD layout', len(fields) == 16, source_file=str(paths[2018]))
    sales = defaultdict(list)
    prices = defaultdict(list)
    parts = []
    cats = Counter()
    bad_dates = 0
    bad_price_window = 0
    missing_key = 0
    pandemic = 0
    total = 0
    max_sale_ord = -10 ** 18
    for y in YEARS:
        try:
            reader = pd.read_csv(paths[y], names=COLUMNS, header=None, dtype=str, keep_default_na=False, na_values=[], chunksize=CHUNK, low_memory=False)
            for df in reader:
                total += len(df)
                for c in ['transaction_id', 'price', 'date_of_transfer', 'postcode', 'property_type', 'old_new', 'duration', 'paon', 'saon', 'ppd_category', 'record_status']:
                    df[c] = df[c].astype(str).str.strip()
                dt = pd.to_datetime(df['date_of_transfer'], format='%Y-%m-%d %H:%M', errors='coerce')
                price = pd.to_numeric(df['price'].str.replace(',', '', regex=False), errors='coerce')
                cat = df['ppd_category'].str.upper()
                ptype = df['property_type'].str.upper()
                oldnew = df['old_new'].str.upper()
                duration = df['duration'].str.upper()
                postcode = _clean(df['postcode'])
                paon = _clean(df['paon'])
                saon = _clean(df['saon'])
                key = postcode + '|' + paon + '|' + saon
                key = key.where((postcode != '') & (paon != ''), '')
                valid = dt.notna()
                bad_dates += int(((df['date_of_transfer'] != '') & ~valid).sum())
                cats.update(cat.value_counts().to_dict())
                ords = (dt.astype('int64') // 86400000000000 + 719163).astype('int64')
                use = valid & (key != '') & (ords >= SALES_MIN_ORD)
                for k, o in zip(key[use].to_numpy(), ords[use].to_numpy(dtype=np.int64)):
                    oi = int(o)
                    sales[k].append(oi)
                    if oi > max_sale_ord:
                        max_sale_ord = oi
                med = valid & (cat == 'A') & (price > 0) & ptype.isin(['D', 'S', 'T', 'F', 'O'])
                ym = dt.dt.strftime('%Y-%m')
                for pt, mm, pp in zip(ptype[med].to_numpy(), ym[med].to_numpy(), price[med].to_numpy(dtype=float)):
                    prices[(pt, mm)].append(float(pp))
                split_arr = np.full(len(df), '', dtype=object)
                for name, se in SPLITS.items():
                    mask = ((dt >= se[0]) & (dt < se[1])).to_numpy()
                    split_arr[mask] = name
                win = split_arr != ''
                pandemic += int((win & (cat == 'A') & (dt >= pd.Timestamp('2020-01-01')) & (dt < pd.Timestamp('2022-01-01'))).sum())
                missing_key += int((win & (cat == 'A') & (key == '')).sum())
                bad_price_window += int((win & (cat == 'A') & valid & (price.isna() | (price <= 0))).sum())
                cand = win & (cat == 'A') & (key != '') & valid & (price > 0)
                if cand.any():
                    parts.append(pd.DataFrame({
                        'transaction_id': df.loc[cand, 'transaction_id'].to_numpy(),
                        'date': dt[cand].to_numpy(),
                        'date_ord': ords[cand].to_numpy(dtype=np.int64),
                        'key': key[cand].to_numpy(),
                        'price': price[cand].to_numpy(dtype=float),
                        'property_type': ptype[cand].to_numpy(),
                        'old_new': oldnew[cand].to_numpy(),
                        'duration': duration[cand].to_numpy(),
                        'split': split_arr[cand.to_numpy()],
                    }))
        except Exception as exc:
            raise AssertionError(('read failure for ' + str(paths[y]) + ': ' + str(exc))[:4000]) from exc
    other_cats = sum(v for k, v in cats.items() if k not in ('A', 'B'))
    _check(checks, 'category counts', 'A ' + str(cats.get('A', 0)) + '; B ' + str(cats.get('B', 0)) + '; other ' + str(other_cats), 'ppd_category is A or B; A is required and B is recorded but not fatal', cats.get('A', 0) > 0 and other_cats == 0, source_file='all fetched yearly files')
    _check(checks, 'date_of_transfer parse', 'unparseable nonempty dates ' + str(bad_dates), 'zero unparseable Date of Transfer values', bad_dates == 0, source_file='all fetched yearly files')
    _check(checks, 'excluded 2020-2021 index sales', 'Category A window rows in 2020-2021 ' + str(pandemic), 'frozen rule excludes these index sales; count recorded only', True)
    _check(checks, 'property key availability', 'Category A window rows missing postcode or PAON ' + str(missing_key), 'population requires postcode and PAON; these rows are excluded by rule', True)
    _check(checks, 'included price values', 'Category A window rows with null or nonpositive price ' + str(bad_price_window), 'price is a positive GBP amount on every included row', bad_price_window == 0)
    if not parts:
        raise AssertionError('no candidate rows: observed 0 Category A rows in the fixed windows; expected at least one')
    cand = pd.concat(parts, ignore_index=True)
    dup_ids = int(cand['transaction_id'].duplicated().sum())
    _check(checks, 'transaction_id uniqueness', str(dup_ids) + ' duplicate transaction_id values', 'transaction_id is the stable row ID and must be unique', dup_ids == 0, source_file='candidate index rows')
    for col, allowed in [('property_type', {'D', 'S', 'T', 'F', 'O'}), ('old_new', {'Y', 'N'}), ('duration', {'F', 'L', 'U'})]:
        vc = cand[col].value_counts(dropna=False)
        bad = vc[[i for i in vc.index if i not in allowed]]
        observed = '; '.join([str(k) + ' ' + str(v) for k, v in vc.items()])
        _check(checks, 'included ' + col + ' values', 'counts ' + observed, 'values in ' + ', '.join(sorted(allowed)) + ' per publisher field table', len(bad) == 0, source_file='constructed Category A rows in fixed windows')
    cand['horizon_end'] = cand['date'] + pd.DateOffset(months=36)
    cand['horizon_ord'] = (cand['horizon_end'].astype('int64') // 86400000000000 + 719163).astype('int64')
    keys = cand['key'].to_numpy()
    ords = cand['date_ord'].to_numpy(dtype=np.int64)
    hords = cand['horizon_ord'].to_numpy(dtype=np.int64)
    prior_mask = np.zeros(len(cand), dtype=bool)
    labels = np.zeros(len(cand), dtype=np.int8)
    for i in range(len(cand)):
        ds = sales.get(keys[i])
        if not ds:
            continue
        o = int(ords[i])
        h = int(hords[i])
        pr = False
        for d in ds:
            if o - 180 <= d < o:
                pr = True
                break
        if pr:
            prior_mask[i] = True
            continue
        for d in ds:
            if o < d <= h:
                labels[i] = 1
                break
    cand['prior_recent_sale'] = prior_mask
    cand['label'] = labels
    eligible = cand.loc[~prior_mask].copy()
    if eligible.empty:
        raise AssertionError('no eligible rows after the 180-day prior-sale rule; observed 0 rows; expected at least one')
    max_horizon = int(eligible['horizon_ord'].max())
    _check(checks, 'label horizon coverage', 'max included horizon end ' + str(datetime.date.fromordinal(max_horizon)) + '; max observed transfer date ' + str(datetime.date.fromordinal(int(max_sale_ord))), 'the release vintage must extend through every included 36-month horizon so absence can be a true 0', max_sale_ord >= max_horizon, source_file='all fetched yearly files')
    eligible['split_order'] = eligible['split'].map(SPLIT_ORDER)
    eligible.sort_values(['split_order', 'key', 'date', 'transaction_id'], inplace=True, kind='mergesort')
    eligible.drop_duplicates(['split', 'key'], keep='first', inplace=True)
    eligible.reset_index(drop=True, inplace=True)
    dup_keys = int(eligible.duplicated(['split', 'key']).sum())
    _check(checks, 'one row per property per split', str(dup_keys) + ' duplicate split-key rows', 'at most one row per normalised property key in each split', dup_keys == 0, source_file='constructed rows')
    eligible['index_ym'] = eligible['date'].dt.strftime('%Y-%m')
    med_cache = {}
    cur = []
    prev = []
    for pt, ym in zip(eligible['property_type'].to_numpy(), eligible['index_ym'].to_numpy()):
        cur.append(_median_for(pt, _month_add(ym, -1), 12, prices, med_cache))
        prev.append(_median_for(pt, _month_add(ym, -13), 12, prices, med_cache))
    eligible['current_type_median'] = cur
    eligible['previous_type_median'] = prev
    eligible['price_to_trailing_type_median'] = eligible['price'] / eligible['current_type_median']
    eligible['trailing_type_price_trend'] = eligible['current_type_median'] / eligible['previous_type_median'] - 1.0
    eligible['new_build'] = eligible['old_new'].map({'Y': 1, 'N': 0})
    eligible['tenure'] = eligible['duration']
    eligible['transfer_month'] = eligible['date'].dt.month.astype(int)
    eligible['date_of_transfer'] = eligible['date'].dt.strftime('%Y-%m-%d')
    eligible['price'] = eligible['price'].round().astype('int64')
    eligible[TARGET] = eligible['label'].astype(int)
    out = eligible[OUT_COLUMNS + ['split']].copy()
    _check(checks, 'output columns', str(out[OUT_COLUMNS].columns.tolist()), str(OUT_COLUMNS), list(out[OUT_COLUMNS].columns) == OUT_COLUMNS)
    for forbidden in ['postcode', 'paon', 'saon', 'key']:
        _check(checks, 'withheld column ' + forbidden + ' absent', str(forbidden in out.columns), 'address columns and internal property key are withheld', forbidden not in out.columns)
    _check(checks, 'target values', 'unique ' + str(sorted(out[TARGET].unique().tolist())), 'target is binary 0 or 1 with no missing values', set(out[TARGET].unique().tolist()).issubset({0, 1}) and out[TARGET].notna().all())
    counts = out['split'].value_counts().to_dict()
    _check(checks, 'split row counts', 'train ' + str(counts.get('train', 0)) + '; eval ' + str(counts.get('eval', 0)) + '; holdout ' + str(counts.get('holdout', 0)), 'each fixed split window has at least one included row', all(counts.get(s, 0) > 0 for s in SPLITS))
    for col in FEATURES:
        nonnull = int(out[col].notna().sum())
        _check(checks, 'feature nonempty ' + col, str(nonnull) + ' non-null of ' + str(len(out)), 'declared feature has at least one non-null value; missing values remain missing, not zero', nonnull > 0)
    max_h = pd.Timestamp(eligible.loc[eligible['split'] == 'holdout', 'horizon_end'].max())
    _check(checks, '36-month label horizon unit', 'max included holdout horizon end ' + str(max_h.date()), 'frozen holdout ends 2023-06-30, so the 36-month horizon ends no later than 2026-06-30', max_h <= pd.Timestamp('2026-06-30'), kind='unit')
    (output / 'public').mkdir(parents=True, exist_ok=True)
    (output / 'private').mkdir(parents=True, exist_ok=True)
    for split, rel in [('train', 'public/train.csv'), ('eval', 'public/eval.csv'), ('holdout', 'private/holdout.csv')]:
        part = out.loc[out['split'] == split, OUT_COLUMNS].copy()
        part.sort_values(['date_of_transfer', 'transaction_id'], inplace=True, kind='mergesort')
        part.to_csv(output / rel, index=False, float_format='%.10g')
    return checks
