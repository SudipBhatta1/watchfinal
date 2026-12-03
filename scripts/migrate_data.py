import os
import sys
import csv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pymysql
from dotenv import load_dotenv
from werkzeug.security import generate_password_hash

load_dotenv()

DB_CONFIG = dict(
    host=os.environ.get('DB_HOST', 'localhost'),
    port=int(os.environ.get('DB_PORT', 3306)),
    user=os.environ.get('DB_USER', 'root'),
    password=os.environ.get('DB_PASSWORD', ''),
    database=os.environ.get('DB_NAME', 'final'),
    cursorclass=pymysql.cursors.DictCursor,
    charset='utf8mb4',
)

CSV_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'watchfinal.csv')

SEED_ACCOUNTS = [
    ('admin', 'System Admin', 'admin@watch.local', 'Admin',
     os.environ.get('SEED_ADMIN_PASSWORD', 'Admin@123')),
    ('moderator', 'Content Moderator', 'moderator@watch.local', 'Moderator',
     os.environ.get('SEED_MODERATOR_PASSWORD', 'Moderator@123')),
    ('ram', 'ram', 'ram@watch.local', 'User',
     os.environ.get('SEED_USER_PASSWORD', 'User@123')),
]


def migrate_seed_accounts(conn):
    print('--- Seeding initial accounts ---')
    with conn.cursor() as cur:
        for username, name, email, role, password in SEED_ACCOUNTS:
            pw_hash = generate_password_hash(password)
            cur.execute(
                """UPDATE users u JOIN roles r ON r.role_id = u.role_id
                   SET u.password_hash = %s
                   WHERE u.username = %s AND r.role_name = %s""",
                (pw_hash, username, role),
            )
            print(f'  {role:10s} username={username:12s} password={password}')
    conn.commit()
    print('  (change these passwords after first login)\n')


def migrate_movies(conn):
    if not os.path.exists(CSV_PATH):
        print(f'No dataset found at {CSV_PATH}; skipping movie import.')
        return 0

    with open(CSV_PATH, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print(f'--- Migrating {len(rows)} movies from {CSV_PATH} ---')

    # Mirrors the DB's chk_movie_year constraint (watchfinal.sql) so a bad year is
    # caught and logged *before* hitting the DB, instead of surfacing as an
    # opaque IntegrityError that used to kill the whole import run.
    MIN_YEAR, MAX_YEAR = 1888, 2100

    inserted, skipped = 0, 0
    skip_log = []  # (title, reason) pairs for the end-of-run summary

    def skip(title, reason):
        nonlocal skipped
        skipped += 1
        skip_log.append((title or '(blank title)', reason))

    with conn.cursor() as cur:
        for row_num, row in enumerate(rows, start=2):  # +2: header row + 1-indexing
            title = (row.get('title') or '').strip()
            if not title:
                skip(f'row {row_num}', 'blank title')
                continue

            year_raw = (row.get('year') or '').strip()
            try:
                year = int(float(year_raw)) if year_raw else None
            except ValueError:
                year = None
            if year is None or year < MIN_YEAR or year > MAX_YEAR:
                skip(title, f'missing/invalid year ({year_raw!r})')
                continue

            try:
                rating = float(row.get('rating') or 0)
            except ValueError:
                rating = 0.0
            rating = max(0.0, min(10.0, rating))  # clamp to chk_movie_rating (0-10)

            runtime_raw = row.get('runtime') or ''
            try:
                runtime = str(int(float(runtime_raw))) if runtime_raw else ''
            except ValueError:
                runtime = runtime_raw

            cur.execute('SELECT movie_id FROM movies WHERE title=%s AND year=%s', (title, year))
            if cur.fetchone():
                skip(title, f'duplicate (already in DB for year {year})')
                continue

            try:
                cur.execute(
                    """INSERT INTO movies (title, description, year, rating, director, cast_list,
                                            runtime, language, poster_url, trailer_id)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                    (title, row.get('description', ''), year, rating, row.get('director', ''),
                     row.get('cast', ''), runtime, row.get('language', ''),
                     row.get('poster_url', ''), row.get('trailer_id', '')),
                )
            except pymysql.err.IntegrityError as e:
                # Safety net for any other constraint we didn't pre-check (e.g. a
                # future schema change) -- one bad row can never abort the run.
                skip(title, f'DB constraint rejected row ({e})')
                conn.rollback()
                continue
            movie_id = cur.lastrowid

            for genre_name in (row.get('genre') or '').split('|'):
                genre_name = genre_name.strip()
                if not genre_name:
                    continue
                cur.execute('SELECT genre_id FROM genres WHERE genre_name=%s', (genre_name,))
                g = cur.fetchone()
                if g:
                    genre_id = g['genre_id']
                else:
                    cur.execute('INSERT INTO genres (genre_name) VALUES (%s)', (genre_name,))
                    genre_id = cur.lastrowid
                cur.execute('INSERT IGNORE INTO movie_genres (movie_id, genre_id) VALUES (%s,%s)',
                            (movie_id, genre_id))
            inserted += 1

    conn.commit()
    print(f'  Inserted: {inserted}, skipped: {skipped}\n')

    if skip_log:
        print('  --- Skipped rows (grouped by reason) ---')
        by_reason = {}
        for t, reason in skip_log:
            by_reason.setdefault(reason.split(' (')[0], []).append((t, reason))
        for group_reason, items in by_reason.items():
            print(f'  [{group_reason}] {len(items)} row(s)')
            for t, reason in items[:15]:
                print(f'      - {t}: {reason}')
            if len(items) > 15:
                print(f'      ... and {len(items) - 15} more')
        print()

    return inserted


def main():
    try:
        conn = pymysql.connect(**DB_CONFIG)
    except pymysql.err.OperationalError as e:
        print(f'ERROR: could not connect to MySQL ({e}). '
              f'Is XAMPP/MySQL running and has watchfinal.sql been imported?')
        sys.exit(1)

    try:
        migrate_movies(conn)
        migrate_seed_accounts(conn)
        print('Migration complete.')
    finally:
        conn.close()


if __name__ == '__main__':
    main()
