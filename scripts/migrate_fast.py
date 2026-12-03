"""Fast version of migrate_data.py for a remote database (batched inserts)."""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pymysql
import migrate_data as md


def chunks(items, n=200):
    for i in range(0, len(items), n):
        yield items[i:i + n]


def main():
    conn = pymysql.connect(**{**md.DB_CONFIG, 'cursorclass': pymysql.cursors.Cursor})
    cur = conn.cursor()

    with open(md.CSV_PATH, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    print(f'Read {len(rows)} rows from CSV')

    cur.execute('SELECT title, year FROM movies')
    seen = {(t, y) for t, y in cur.fetchall()}

    movie_rows, genres_of, skipped = [], {}, 0
    for row in rows:
        title = (row.get('title') or '').strip()
        try:
            year = int(float((row.get('year') or '').strip()))
        except ValueError:
            year = None
        if not title or year is None or not (1888 <= year <= 2100) or (title, year) in seen:
            skipped += 1
            continue
        seen.add((title, year))
        try:
            rating = max(0.0, min(10.0, float(row.get('rating') or 0)))
        except ValueError:
            rating = 0.0
        rt = row.get('runtime') or ''
        try:
            runtime = str(int(float(rt))) if rt else ''
        except ValueError:
            runtime = rt
        movie_rows.append((title, row.get('description', ''), year, rating,
                           row.get('director', ''), row.get('cast', ''), runtime,
                           row.get('language', ''), row.get('poster_url', ''),
                           row.get('trailer_id', '')))
        genres_of[(title, year)] = [g.strip() for g in (row.get('genre') or '').split('|') if g.strip()]

    print(f'Inserting {len(movie_rows)} movies ({skipped} skipped)...')
    for batch in chunks(movie_rows):
        cur.executemany(
            """INSERT INTO movies (title, description, year, rating, director, cast_list,
                                    runtime, language, poster_url, trailer_id)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""", batch)
        print('  ...', len(batch), 'rows sent')

    cur.execute('SELECT genre_name FROM genres')
    have = {g for (g,) in cur.fetchall()}
    need = sorted({g for gl in genres_of.values() for g in gl} - have)
    if need:
        cur.executemany('INSERT INTO genres (genre_name) VALUES (%s)', [(g,) for g in need])
    cur.execute('SELECT genre_id, genre_name FROM genres')
    gid = {name: i for i, name in cur.fetchall()}
    cur.execute('SELECT movie_id, title, year FROM movies')
    mid = {(t, y): i for i, t, y in cur.fetchall()}

    pairs = [(mid[k], gid[g]) for k, gl in genres_of.items() if k in mid for g in gl]
    for batch in chunks(pairs, 1000):
        cur.executemany('INSERT IGNORE INTO movie_genres (movie_id, genre_id) VALUES (%s,%s)', batch)
    conn.commit()
    print(f'Inserted {len(movie_rows)} movies and {len(pairs)} genre links')
    conn.close()

    conn2 = pymysql.connect(**md.DB_CONFIG)
    md.migrate_seed_accounts(conn2)
    conn2.close()
    print('Migration complete.')


if __name__ == '__main__':
    main()
