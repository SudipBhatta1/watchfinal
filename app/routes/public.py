from flask import Blueprint, render_template, request, jsonify, session, make_response

from app.models import movies as movies_repo
from app.models import interactions as interactions_repo
from app import recommender
from app.authz import current_user

public_bp = Blueprint('public', __name__)


PER_PAGE = 48


def _page_arg():
    try:
        return max(1, int(request.args.get('page', 1)))
    except (TypeError, ValueError):
        return 1


def _browse(q, genre, sort, page, user):
    """
    One page of the catalogue, filtered/searched/sorted. Returns
    (movies, total, pages, page).

    - A text search is ranked by MOVIE NAME first (see movies_repo), and that
      order is never overridden by personalisation.
    - With no search and no explicit sort, a logged-in user's catalogue is
      re-ranked by taste. That needs the whole (cached) catalogue in memory, so
      it is sliced in Python; every other case is paged in SQL.
    """
    personalise = bool(user) and not q and not sort
    if personalise:
        pool = movies_repo.get_all_movies()
        if genre:
            pool = [m for m in pool if genre in str(m.get('genre', '')).split('|')]
        pool = recommender.get_personalized_catalog_order(user['user_id'], movies=pool)
        total = len(pool)
        pages = max(1, -(-total // PER_PAGE))
        page = min(page, pages)
        return pool[(page - 1) * PER_PAGE: page * PER_PAGE], total, pages, page

    movies, total = movies_repo.search_movies_page(q=q or None, genre=genre or None, sort=sort,
                                                   page=page, per_page=PER_PAGE)
    pages = max(1, -(-total // PER_PAGE))
    if page > pages:  # asked for a page past the end -> serve the last one
        page = pages
        movies, total = movies_repo.search_movies_page(q=q or None, genre=genre or None, sort=sort,
                                                       page=page, per_page=PER_PAGE)
    return movies, total, pages, page


@public_bp.route('/')
def index():
    user = current_user()
    genres = [g['genre_name'] for g in movies_repo.get_all_genres()]

    for_you = []
    history_count = 0
    if user:
        history_count = len(interactions_repo.get_watch_history_ids(user['user_id'], limit=200))
        for_you = recommender.get_personalised_for_user(user['user_id'], top_n=10)

    # Only ONE page of cards is rendered; the rest load through /search?page=N.
    movies, total, pages, page = _browse('', '', '', _page_arg(), user)

    resp = make_response(render_template(
        'index.html', movies=movies, genres=genres, for_you=for_you,
        username=user['username'] if user else None, history_count=history_count,
        is_guest_personalised=False, total=total, pages=pages, page=page, per_page=PER_PAGE,
    ))
    resp.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    return resp


@public_bp.route('/movie/<int:movie_id>')
def movie_detail(movie_id):
    movie = movies_repo.get_movie(movie_id)
    if not movie:
        return render_template('error.html', code=404, message='Movie not found.'), 404

    recs = recommender.get_similar_movies(movie_id, top_n=6)
    cast_list = [c.strip() for c in str(movie.get('cast_list', '')).split('|') if c.strip()]
    reviews = interactions_repo.get_reviews_for_movie(movie_id)
    avg = interactions_repo.get_movie_average_rating(movie_id)

    user = current_user()
    user_rating = None
    if user:
        interactions_repo.add_watch(user['user_id'], movie_id)
        r = interactions_repo.get_user_rating(user['user_id'], movie_id)
        user_rating = r['rating'] if r else None

    return render_template(
        'movie_detail.html', movie=movie, recommendations=recs, cast_list=cast_list,
        username=user['username'] if user else None, reviews=reviews, avg_rating=avg,
        user_rating=user_rating,
    )


@public_bp.route('/search')
def search():
    q = request.args.get('q', '').strip()[:100]
    genre = request.args.get('genre', '').strip()
    sort = request.args.get('sort', '').strip()
    if sort not in ('', 'rating', 'year', 'title'):
        sort = ''
    user = current_user()

    results, total, pages, page = _browse(q, genre, sort, _page_arg(), user)

    not_found = bool(q) and total == 0
    suggestions = []
    if not_found:
        words = [w for w in q.lower().split() if len(w) >= 3][:4]
        seen = set()
        for w in words:
            for m in movies_repo.search_movies(q=w, limit=6):
                if m['movie_id'] not in seen:
                    seen.add(m['movie_id'])
                    suggestions.append(m)
        suggestions = suggestions[:6]

    return jsonify({'movies': results, 'total': total, 'page': page, 'pages': pages,
                    'per_page': PER_PAGE, 'not_found': not_found, 'query': q,
                    'suggestions': suggestions})


@public_bp.route('/recommend', methods=['POST'])
def recommend():
    data = request.get_json(silent=True) or {}
    movie_id = data.get('movie_id')
    if not movie_id:
        return jsonify({'recommendations': [], 'error': 'movie_id required'}), 400
    try:
        movie_id = int(movie_id)
    except (TypeError, ValueError):
        return jsonify({'recommendations': [], 'error': 'invalid movie_id'}), 400
    recs = recommender.get_similar_movies(movie_id, top_n=6)
    return jsonify({'recommendations': recs})
