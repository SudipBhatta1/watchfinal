import re
import threading
import time

from app import db
import pymysql

# Full-catalogue cache. The recommender and personalised ordering need every
# movie, and with 3000+ titles re-querying + re-attaching genres on every
# request is wasteful. The cache is short-lived and is also cleared on every
# create/update/delete so admin changes show up immediately.
_CATALOG_TTL = 120  # seconds
_catalog = {'data': None, 'at': 0.0}
_catalog_lock = threading.Lock()


def invalidate_catalog_cache():
    with _catalog_lock:
        _catalog['data'] = None
        _catalog['at'] = 0.0


def _genre_rows_to_pipe(genre_rows):
    return '|'.join(r['genre_name'] for r in genre_rows)


def get_all_genres():
    return db.query('SELECT genre_id, genre_name FROM genres ORDER BY genre_name')


def get_or_create_genre(genre_name):
    genre_name = genre_name.strip()
    row = db.query('SELECT genre_id FROM genres WHERE genre_name = %s', (genre_name,), fetchone=True)
    if row:
        return row['genre_id']
    genre_id, _ = db.execute('INSERT INTO genres (genre_name) VALUES (%s)', (genre_name,))
    return genre_id


def set_movie_genres(movie_id, genre_names):
    db.execute('DELETE FROM movie_genres WHERE movie_id = %s', (movie_id,))
    for g in genre_names:
        g = g.strip()
        if not g:
            continue
        genre_id = get_or_create_genre(g)
        db.execute(
            'INSERT IGNORE INTO movie_genres (movie_id, genre_id) VALUES (%s, %s)',
            (movie_id, genre_id),
        )


def _attach_genres(movies):
    if not movies:
        return movies
    ids = [m['movie_id'] for m in movies]
    placeholders = ','.join(['%s'] * len(ids))
    rows = db.query(
        f"""SELECT mg.movie_id, g.genre_name FROM movie_genres mg
            JOIN genres g ON g.genre_id = mg.genre_id
            WHERE mg.movie_id IN ({placeholders})
            ORDER BY g.genre_name""",
        ids,
    )
    by_movie = {}
    for r in rows:
        by_movie.setdefault(r['movie_id'], []).append(r['genre_name'])
    for m in movies:
        m['genre'] = '|'.join(by_movie.get(m['movie_id'], []))
        m['id'] = m['movie_id']  # template compatibility alias
        m['cast'] = m.get('cast_list', '')
    return movies


def get_all_movies():
    """Whole catalogue (cached). Returns shallow copies so callers can't
    corrupt the cache by mutating a movie dict."""
    with _catalog_lock:
        fresh = _catalog['data'] is not None and (time.time() - _catalog['at']) < _CATALOG_TTL
        if fresh:
            return [dict(m) for m in _catalog['data']]
    movies = _attach_genres(db.query('SELECT * FROM movies ORDER BY movie_id'))
    with _catalog_lock:
        _catalog['data'] = movies
        _catalog['at'] = time.time()
    return [dict(m) for m in movies]


def get_movie(movie_id):
    m = db.query('SELECT * FROM movies WHERE movie_id = %s', (movie_id,), fetchone=True)
    if not m:
        return None
    return _attach_genres([m])[0]


def find_by_title_year(title, year, exclude_id=None):
    if exclude_id:
        row = db.query(
            'SELECT movie_id FROM movies WHERE LOWER(title) = LOWER(%s) AND year = %s AND movie_id != %s',
            (title.strip(), year, exclude_id), fetchone=True,
        )
    else:
        row = db.query(
            'SELECT movie_id FROM movies WHERE LOWER(title) = LOWER(%s) AND year = %s',
            (title.strip(), year), fetchone=True,
        )
    return row is not None


def create_movie(data, genre_names, created_by=None):
    movie_id, _ = db.execute(
        """INSERT INTO movies (title, description, year, rating, director, cast_list,
                                runtime, language, poster_url, trailer_id, created_by)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
        (data['title'], data.get('description', ''), data['year'], data.get('rating', 0),
         data.get('director', ''), data.get('cast', ''), data.get('runtime', ''),
         data.get('language', ''), data.get('poster_url', ''), data.get('trailer_id', ''),
         created_by),
    )
    set_movie_genres(movie_id, genre_names)
    invalidate_catalog_cache()
    return movie_id


def update_movie(movie_id, data, genre_names):
    db.execute(
        """UPDATE movies SET title=%s, description=%s, year=%s, rating=%s, director=%s,
               cast_list=%s, runtime=%s, language=%s, poster_url=%s, trailer_id=%s
           WHERE movie_id = %s""",
        (data['title'], data.get('description', ''), data['year'], data.get('rating', 0),
         data.get('director', ''), data.get('cast', ''), data.get('runtime', ''),
         data.get('language', ''), data.get('poster_url', ''), data.get('trailer_id', ''),
         movie_id),
    )
    set_movie_genres(movie_id, genre_names)
    invalidate_catalog_cache()


def delete_movie(movie_id):
    db.execute('DELETE FROM movies WHERE movie_id = %s', (movie_id,))
    invalidate_catalog_cache()


def _escape_like(text):
    """Escape LIKE wildcards so searching for '100%' or 'a_b' is literal."""
    return text.replace('\\', '\\\\').replace('%', '\\%').replace('_', '\\_')


def _build_search(q, genre):
    """
    Returns (from_sql, where_sql, where_params, rank_sql, rank_params).

    Ranking puts the MOVIE NAME first, then the other fields:
      0  title is exactly the query
      1  title starts with the query
      2  a word in the title starts with the query
      3  title contains the query
      4  every query word appears somewhere in the title (any order)
      5  director matches
      6  cast matches
      7  only the description matches
    """
    from_sql = ' FROM movies m'
    conds, params = [], []
    if genre:
        from_sql += (' JOIN movie_genres mg ON mg.movie_id = m.movie_id'
                     ' JOIN genres g ON g.genre_id = mg.genre_id')
        conds.append('g.genre_name = %s')
        params.append(genre)

    rank_sql, rank_params = None, []
    if q:
        esc = _escape_like(q)
        contains, starts, word_start = f'%{esc}%', f'{esc}%', f'% {esc}%'
        tokens = [t for t in re.split(r'\s+', q) if t][:5]
        token_title = ' AND '.join(['m.title LIKE %s'] * len(tokens))
        token_params = [f'%{_escape_like(t)}%' for t in tokens]

        any_match = ['m.title LIKE %s', 'm.director LIKE %s', 'm.cast_list LIKE %s', 'm.description LIKE %s']
        match_params = [contains] * 4
        if len(tokens) > 1:
            any_match.insert(1, f'({token_title})')
            match_params = [contains] + token_params + [contains] * 3
        conds.append('(' + ' OR '.join(any_match) + ')')
        params.extend(match_params)

        rank_sql = (
            'CASE '
            'WHEN m.title = %s THEN 0 '
            'WHEN m.title LIKE %s THEN 1 '
            'WHEN m.title LIKE %s THEN 2 '
            'WHEN m.title LIKE %s THEN 3 '
        )
        rank_params = [q, starts, word_start, contains]
        if len(tokens) > 1:
            rank_sql += f'WHEN {token_title} THEN 4 '
            rank_params += token_params
        rank_sql += ('WHEN m.director LIKE %s THEN 5 '
                     'WHEN m.cast_list LIKE %s THEN 6 '
                     'ELSE 7 END')
        rank_params += [contains, contains]

    where_sql = (' WHERE ' + ' AND '.join(conds)) if conds else ''
    return from_sql, where_sql, params, rank_sql, rank_params


def search_movies_page(q=None, genre=None, sort=None, page=1, per_page=48):
    """
    One page of results, done in SQL (LIMIT/OFFSET) so the app never has to
    load or ship the whole catalogue for a browse/search request.
    Returns (movies, total).
    """
    page = max(1, int(page or 1))
    per_page = max(1, min(int(per_page or 48), 100))
    from_sql, where_sql, params, rank_sql, rank_params = _build_search(q, genre)

    total = db.query('SELECT COUNT(*) AS c' + from_sql + where_sql, params, fetchone=True)['c']

    order_by, order_params = [], []
    # Title relevance always leads for a text search, except an explicit A-Z sort.
    if rank_sql and sort != 'title':
        order_by.append(rank_sql)
        order_params += rank_params
    if sort == 'rating':
        order_by.append('m.rating DESC')
    elif sort == 'year':
        order_by.append('m.year DESC')
    elif sort == 'title':
        order_by.append('m.title ASC')
    order_by.append('m.movie_id ASC')  # stable, deterministic paging

    sql = ('SELECT m.*' + from_sql + where_sql + ' ORDER BY ' + ', '.join(order_by) + ' LIMIT %s OFFSET %s')
    rows = db.query(sql, params + order_params + [per_page, (page - 1) * per_page])
    return _attach_genres(rows), total


def search_movies(q=None, genre=None, sort=None, limit=None):
    """Un-paged search (used for 'did you mean' suggestions). Capped by `limit`."""
    movies, _ = search_movies_page(q=q, genre=genre, sort=sort, page=1, per_page=limit or 100)
    return movies


def stats():
    total_movies = db.query('SELECT COUNT(*) AS c FROM movies', fetchone=True)['c']
    total_genres = db.query('SELECT COUNT(*) AS c FROM genres', fetchone=True)['c']
    total_ratings = db.query('SELECT COUNT(*) AS c FROM ratings', fetchone=True)['c']
    total_reviews = db.query('SELECT COUNT(*) AS c FROM reviews', fetchone=True)['c']
    return {
        'total_movies': total_movies,
        'total_genres': total_genres,
        'total_ratings': total_ratings,
        'total_reviews': total_reviews,
    }
