"""
Fill data/watchfinal.csv up to exactly 3000 movies with REAL NEPALI movies from TMDB.

HOW TO USE
    1. Open the file  .env  (in the main folder) and replace PASTE_YOUR_KEY_HERE with your
       TMDB API key (the short "API Key (v3 auth)" from themoviedb.org -> Settings -> API).
    2. Run:   python scripts/add_movies.py       

The new movies are added DIRECTLY into data/watchfinal.csv. Before anything is changed, a copy of
your original is saved as data/final_backup.csv. The file is only replaced once everything
succeeded, so a crash never leaves a half-written CSV.

Every added movie has: title, genre, description, year, rating, director, cast, runtime,
language ("Nepali"), a poster that was checked to really load, and a trailer id when TMDB
has one. Movies already in the file (same title + year) are skipped. New rows reuse the ids
that are missing, so the ids end up as exactly 1..3000.

If TMDB does not have enough Nepali movies WITH a description, a second pass also accepts
movies without one (they get "No description available yet.") so you still reach 3000.
Use --no-placeholder to turn that second pass off.
"""
import argparse, csv, os, shutil, sys, time

try:
    import requests
except ImportError:
    sys.exit('The "requests" package is missing. Run:  python -m pip install requests')

API = 'https://api.themoviedb.org/3'
IMG = 'https://image.tmdb.org/t/p/w500'
FIELDS = ['id', 'title', 'genre', 'description', 'year', 'rating', 'director',
          'cast', 'runtime', 'language', 'poster_url', 'trailer_id']
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CSV = os.path.join(ROOT, 'data', 'watchfinal.csv')
PLACEHOLDER_KEY = 'PASTE_YOUR_KEY_HERE'
PLACEHOLDER_TEXT = 'No description available yet.'


def load_key():
    """TMDB_API_KEY from the environment, else from the .env file in the main folder."""
    key = os.environ.get('TMDB_API_KEY', '').strip()
    env_path = os.path.join(ROOT, '.env')
    if not key and os.path.exists(env_path):
        with open(env_path, encoding='utf-8') as f:
            for line in f:
                name, _, value = line.strip().partition('=')
                if name.strip() == 'TMDB_API_KEY':
                    key = value.strip().strip('"').strip("'")
    if not key or key == PLACEHOLDER_KEY:
        sys.exit('No TMDB API key found. Open the .env file in the main folder and put your key '
                 'after TMDB_API_KEY= (replace PASTE_YOUR_KEY_HERE), then run this again.')
    return key


def get(path, key, **params):
    for attempt in range(4):
        try:
            r = requests.get(f'{API}{path}', params={'api_key': key, **params}, timeout=15)
            if r.status_code == 429:
                time.sleep(2 + attempt * 2); continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            time.sleep(1 + attempt)
    return None


def poster_loads(url):
    try:
        r = requests.get(url, stream=True, timeout=15)
        ok = r.status_code == 200 and r.headers.get('content-type', '').startswith('image')
        r.close()
        return ok
    except requests.RequestException:
        return False


def build_row(movie_id, d, genre_names, placeholder=False):
    """Turn a TMDB movie-details response into one CSV row, or None if unusable."""
    title = (d.get('title') or '').strip()
    overview = (d.get('overview') or '').strip()
    if not overview and placeholder:
        overview = PLACEHOLDER_TEXT
    date = d.get('release_date') or ''
    genres = [g['name'] for g in d.get('genres', [])] or genre_names
    if not (title and overview and date[:4].isdigit() and d.get('poster_path') and genres):
        return None
    year = int(date[:4])
    if year < 1888:
        return None
    crew = d.get('credits', {}).get('crew', [])
    cast = d.get('credits', {}).get('cast', [])
    director = next((c['name'] for c in crew if c.get('job') == 'Director'), '')
    vids = [v for v in d.get('videos', {}).get('results', []) if v.get('site') == 'YouTube']
    vids.sort(key=lambda v: v.get('type') != 'Trailer')
    code = d.get('original_language')
    lang = 'Nepali' if code == 'ne' else next(
        (l['english_name'] for l in d.get('spoken_languages', []) if l.get('iso_639_1') == code), '') or 'Unknown'
    return {
        'id': movie_id, 'title': title, 'genre': '|'.join(genres), 'description': overview,
        'year': year, 'rating': round(float(d.get('vote_average') or 0), 1), 'director': director,
        'cast': '|'.join(c['name'] for c in cast[:4]), 'runtime': d.get('runtime') or '',
        'language': lang, 'poster_url': IMG + d['poster_path'],
        'trailer_id': vids[0]['key'] if vids else '',
    }


SORTS = ('popularity.desc', 'primary_release_date.desc', 'vote_count.desc',
         'primary_release_date.asc', 'revenue.desc')


def collect(key, lang, need, seen, free_ids, placeholder):
    """One pass over TMDB's list of movies in `lang`. Returns the new rows found."""
    added, seen_tmdb = [], set()
    for sort_by in SORTS:  # Nepali films are few, so walk several orderings of the same list
        page, total_pages = 1, 1
        while len(added) < need and page <= min(total_pages, 500):
            params = {'sort_by': sort_by, 'page': page, 'include_adult': 'false'}
            if lang:
                params['with_original_language'] = lang
            listing = get('/discover/movie', key, **params)
            if not listing or not listing.get('results'):
                break
            total_pages = listing.get('total_pages', 1)
            for item in listing['results']:
                if len(added) >= need:
                    break
                if item['id'] in seen_tmdb or not item.get('poster_path'):
                    continue
                seen_tmdb.add(item['id'])
                d = get(f"/movie/{item['id']}", key, append_to_response='credits,videos')
                if not d:
                    continue
                row = build_row(None, d, [], placeholder)
                if not row or (row['title'].lower(), str(row['year'])) in seen:
                    continue
                if not poster_loads(row['poster_url']):
                    continue
                row['id'] = next(free_ids)
                seen.add((row['title'].lower(), str(row['year'])))
                added.append(row)
                if len(added) % 25 == 0:
                    print(f'  ...{len(added)}/{need}')
            page += 1
        if len(added) >= need:
            break
    return added


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv', nargs='?', default=DEFAULT_CSV, help='default: data/watchfinal.csv')
    ap.add_argument('--target', type=int, default=3000)
    ap.add_argument('--lang', default='ne', help='original language to add (default ne = Nepali)')
    ap.add_argument('--no-placeholder', action='store_true',
                    help='never add movies that have no description on TMDB')
    a = ap.parse_args()
    key = load_key()

    if get('/configuration', key) is None:
        sys.exit('TMDB did not accept the request. Check that the key in .env is the short '
                 '"API Key (v3 auth)", is copied completely, and that you are online.')

    with open(a.csv, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    need = a.target - len(rows)
    if need <= 0:
        sys.exit(f'{a.csv} already has {len(rows)} movies, nothing to add.')
    used_ids = {int(r['id']) for r in rows}
    free_ids = iter(i for i in range(1, a.target + len(rows) + 1) if i not in used_ids)
    seen = {(r['title'].strip().lower(), str(r['year'])) for r in rows}
    print(f'{len(rows)} movies in {a.csv}. Adding {need} more Nepali movies (this takes a few minutes)...')

    added = collect(key, a.lang, need, seen, free_ids, placeholder=False)
    if len(added) < need and not a.no_placeholder:
        print(f'Found {len(added)} with full descriptions. Still need {need - len(added)}; '
              f'now also accepting movies without a description...')
        added += collect(key, a.lang, need - len(added), seen, free_ids, placeholder=True)

    if not added:
        sys.exit('No new movies could be added, so the file was left untouched.')

    allrows = sorted(rows + added, key=lambda r: int(r['id']))
    backup = os.path.splitext(a.csv)[0] + '_backup.csv'
    shutil.copyfile(a.csv, backup)
    print(f'Backup of the original saved as {backup}')
    tmp = a.csv + '.tmp'  # write fully first, then swap in
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator='\r\n')
        w.writeheader(); w.writerows(allrows)
    os.replace(tmp, a.csv)

    print(f'Done: added {len(added)} movies. {a.csv} now has {len(allrows)} movies.')
    if len(allrows) < a.target:
        print(f'Note: TMDB has no more new Nepali movies with a working poster, so the file is '
              f'{a.target - len(allrows)} short of {a.target}.')


if __name__ == '__main__':
    main()
