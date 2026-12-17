import os
import sys
import time
import json
import statistics
import traceback

ROOT = os.path.dirname(os.path.abspath(__file__))
if os.path.basename(ROOT) == 'tests':
    ROOT = os.path.dirname(ROOT)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from app import create_app                      # noqa: E402
from app.models import users as users_repo      # noqa: E402
from app.models import movies as movies_repo    # noqa: E402
from app import recommender                     # noqa: E402
from app import db                              # noqa: E402

ADMIN_USER, ADMIN_PASS = 'admin', os.environ.get('WN_ADMIN_PASS', 'Admin@123')
MOD_USER, MOD_PASS = 'moderator', os.environ.get('WN_MOD_PASS', 'Moderator@123')

SUFFIX = str(int(time.time()))[-7:]
TEST_PASS = 'Test1234'
TEST_CODE = '4321'

app = create_app()
app.config['TESTING'] = True

results = []          # (tc_id, description, status, detail)
cleanup_user_ids = []
cleanup_movie_ids = []


def record(tc, desc, passed, detail=''):
    results.append((tc, desc, 'Pass' if passed else 'FAIL', detail))
    print(f'  {tc}  {"Pass" if passed else "FAIL"}  {desc}  {detail}', flush=True)


def run(tc, desc, fn):
    try:
        ok, detail = fn()
        record(tc, desc, ok, detail)
    except Exception as e:  # a crash is a failed test, not a crashed script
        record(tc, desc, False, f'ERROR: {e}')
        traceback.print_exc()


def login(client, user, password):
    return client.post('/login', data={'username': user, 'password': password})


def make_user(tag):
    """Create a temporary regular user directly in the database."""
    username = f'{tag}_{SUFFIX}'
    with app.app_context():
        users_repo.create_user(username, TEST_PASS, f'Test {tag}', f'{username}@test.local',
                               role_name=users_repo.ROLE_USER, recovery_code=TEST_CODE)
        uid = users_repo.find_by_username(username)['user_id']
    cleanup_user_ids.append(uid)
    return username, uid


def first_movie_id():
    with app.app_context():
        rows = movies_repo.search_movies(limit=1)
    return rows[0]['movie_id']


# --------------------------------------------------------------------------- #
print('\nWatchNext test run\n' + '=' * 60)
if not recommender.model_files_exist():
    print('WARNING: model files not found. Run "python train_model.py" first. '
          'TC-10, TC-11 and TC-12 will fail without the model.\n')

# ---- TC-01 valid admin login ------------------------------------------------
def tc01():
    c = app.test_client()
    r = login(c, ADMIN_USER, ADMIN_PASS)
    loc = r.headers.get('Location', '')
    return (r.status_code == 302 and 'admin' in loc and 'dashboard' in loc,
            f'HTTP {r.status_code} -> {loc}')
run('TC-01', 'Valid login (Admin)', tc01)

# ---- TC-02 wrong password ---------------------------------------------------
wrong_user, _ = make_user('wrongpw')
def tc02():
    c = app.test_client()
    r = login(c, wrong_user, 'wrongpass1')
    with c.session_transaction() as s:
        has_session = 'user_id' in s
    msg = 'Invalid username/email or password.' in r.get_data(as_text=True)
    return (r.status_code == 200 and msg and not has_session,
            f'HTTP {r.status_code}, message shown={msg}, session={has_session}')
run('TC-02', 'Login with wrong password', tc02)

# ---- TC-03 register with valid data ----------------------------------------
reg_user = f'reg_{SUFFIX}'
def tc03():
    c = app.test_client()
    r = c.post('/register', data={
        'username': reg_user, 'name': 'Reg Tester', 'email': f'{reg_user}@test.local',
        'password': TEST_PASS, 'confirm_password': TEST_PASS,
        'recovery_code': TEST_CODE, 'recovery_code_confirm': TEST_CODE})
    loc = r.headers.get('Location', '')
    with app.app_context():
        row = users_repo.find_by_username(reg_user)
    if row:
        cleanup_user_ids.append(row['user_id'])
    return (r.status_code == 302 and 'login' in loc and row is not None,
            f'HTTP {r.status_code} -> {loc}, stored={row is not None}')
run('TC-03', 'Register with valid data', tc03)

# ---- TC-04 existing username ------------------------------------------------
def tc04():
    c = app.test_client()
    r = c.post('/register', data={
        'username': wrong_user, 'name': 'Dup Tester', 'email': f'dup_{SUFFIX}@test.local',
        'password': TEST_PASS, 'confirm_password': TEST_PASS,
        'recovery_code': TEST_CODE, 'recovery_code_confirm': TEST_CODE})
    ok = 'That username is already taken.' in r.get_data(as_text=True)
    return ok and r.status_code == 200, f'HTTP {r.status_code}, message shown={ok}'
run('TC-04', 'Register with existing username', tc04)

# ---- TC-05 weak password ----------------------------------------------------
def tc05():
    c = app.test_client()
    r = c.post('/register', data={
        'username': f'weak_{SUFFIX}', 'name': 'Weak Pw', 'email': f'weak_{SUFFIX}@test.local',
        'password': 'password', 'confirm_password': 'password',
        'recovery_code': TEST_CODE, 'recovery_code_confirm': TEST_CODE})
    ok = 'at least one letter and one number' in r.get_data(as_text=True)
    with app.app_context():
        created = users_repo.find_by_username(f'weak_{SUFFIX}') is not None
    return ok and not created, f'HTTP {r.status_code}, rule message shown={ok}, account created={created}'
run('TC-05', 'Register with weak password', tc05)

# ---- TC-06 forgot-password flow (3 steps) ----------------------------------
def tc06():
    username, _ = make_user('forgot')
    new_pass = 'NewPass99'
    c = app.test_client()
    r1 = c.post('/forgot-password', data={'identifier': username})
    r2 = c.post('/forgot-password/verify', data={'recovery_code': TEST_CODE})
    r3 = c.post('/forgot-password/reset', data={'password': new_pass, 'confirm_password': new_pass})
    steps = (r1.status_code, r2.status_code, r3.status_code)
    c2 = app.test_client()
    r4 = login(c2, username, new_pass)
    with c2.session_transaction() as s:
        logged_in = 'user_id' in s
    return (steps == (302, 302, 302) and logged_in,
            f'steps={steps}, login with new password={logged_in}')
run('TC-06', 'Forgot-password flow (3 steps)', tc06)

# ---- TC-07 guest opens admin dashboard -------------------------------------
def tc07():
    r = app.test_client().get('/admin/dashboard')
    loc = r.headers.get('Location', '')
    return r.status_code == 302 and 'login' in loc, f'HTTP {r.status_code} -> {loc}'
run('TC-07', 'Guest opens admin dashboard', tc07)

# ---- TC-08 user opens admin dashboard --------------------------------------
user8, _ = make_user('role')
def tc08():
    c = app.test_client()
    login(c, user8, TEST_PASS)
    r = c.get('/admin/dashboard')
    return r.status_code == 403, f'HTTP {r.status_code}'
run('TC-08', 'User opens admin dashboard', tc08)

# ---- TC-09 SQL-injection style search --------------------------------------
def tc09():
    r = app.test_client().get('/search', query_string={'q': "' OR 1=1 --"})
    data = r.get_json(silent=True) or {}
    return (r.status_code == 200 and data.get('total') == 0,
            f'HTTP {r.status_code}, results={data.get("total")}')
run('TC-09', 'SQL-injection style search', tc09)

# ---- TC-10 similar-movie recommendation (top 6) ----------------------------
def tc10():
    mid = 23
    with app.app_context():
        if not movies_repo.get_movie(mid):
            mid = first_movie_id()
    r = app.test_client().post('/recommend', json={'movie_id': mid})
    recs = (r.get_json(silent=True) or {}).get('recommendations', [])
    ok = (r.status_code == 200 and len(recs) == 6 and
          all('similarity_pct' in x and x.get('match_reasons') for x in recs))
    best = f'{recs[0]["title"]} ({recs[0]["similarity_pct"]}%)' if recs else 'none'
    return ok, f'movie_id={mid}, {len(recs)} movies, best match {best}'
run('TC-10', 'Similar-movie recommendation (top 6)', tc10)

# ---- TC-11 recommendation response time ------------------------------------
def tc11():
    c = app.test_client()
    mid = first_movie_id()
    c.post('/recommend', json={'movie_id': mid})        # warm-up (loads model)
    times = []
    for _ in range(200):
        t = time.perf_counter()
        c.post('/recommend', json={'movie_id': mid})
        times.append((time.perf_counter() - t) * 1000)
    times.sort()
    mean, p95, mx = statistics.mean(times), times[int(0.95 * len(times)) - 1], times[-1]
    return mean < 200 and mx < 1000, f'mean {mean:.1f} ms, p95 {p95:.1f} ms, max {mx:.1f} ms (200 requests)'
run('TC-11', 'Recommendation response time', tc11)

# ---- TC-12 feed adapts to thumbs-up ----------------------------------------
def tc12():
    username, uid = make_user('feed')
    c = app.test_client()
    login(c, username, TEST_PASS)
    r = c.get('/search', query_string={'genre': 'Horror', 'sort': 'rating'})
    horror = (r.get_json() or {}).get('movies', [])[:3]
    if len(horror) < 3:
        return False, 'fewer than 3 Horror movies found'
    for m in horror:
        c.get(f'/movie/{m["movie_id"]}')                                   # watch
        c.post('/user/feedback', json={'movie_id': m['movie_id'], 'vote': 'up'})
    with app.app_context():
        feed = recommender.get_personalised_for_user(uid, top_n=10)
        top = recommender.get_top_rated(10)
    count = lambda lst: sum('Horror' in str(m.get('genre', '')).split('|') for m in lst)
    f, t = count(feed), count(top)
    return f > t and f >= 5, f'{f} of {len(feed)} feed movies are Horror (top-rated list had {t})'
run('TC-12', 'Feed adapts to thumbs-up', tc12)

# ---- TC-13 moderator adds a valid movie ------------------------------------
mod = app.test_client()
login(mod, MOD_USER, MOD_PASS)
test_title = f'ZZ Test Movie {SUFFIX}'
t_before_retrain = time.time()
def tc13():
    r = mod.post('/moderator/movie/add', data={
        'title': test_title, 'year': '2025', 'genre': 'Drama|Mystery', 'rating': '7',
        'description': 'A temporary movie created by the automated test script.',
        'director': 'Test Director', 'cast': 'Actor One|Actor Two',
        'runtime': '100', 'language': 'English'})
    with app.app_context():
        row = db.query('SELECT movie_id FROM movies WHERE title = %s AND year = %s',
                       (test_title, 2025), fetchone=True)
    if row:
        cleanup_movie_ids.append(row['movie_id'])
    return r.status_code == 302 and row is not None, f'HTTP {r.status_code}, stored={row is not None}'
run('TC-13', 'Moderator adds a valid movie', tc13)

# ---- TC-14 automatic retrain after adding a movie --------------------------
STATUS = os.path.join(ROOT, 'model', 'last_retrain_status.json')
def wait_for_retrain(since, timeout=180):
    end = time.time() + timeout
    while time.time() < end:
        if os.path.exists(STATUS) and os.path.getmtime(STATUS) >= since - 1:
            try:
                with open(STATUS) as f:
                    st = json.load(f)
                if st.get('status') in ('success', 'failed', 'skipped'):
                    return st, time.time() - since
            except (OSError, ValueError):
                pass
        time.sleep(1)
    return None, timeout

def tc14():
    st, secs = wait_for_retrain(t_before_retrain)
    if not st:
        return False, 'no retrain status within 180 s'
    return st['status'] == 'success', f'status={st["status"]} after about {secs:.0f} s'
run('TC-14', 'Automatic retrain after adding a movie', tc14)

# ---- TC-15 duplicate title and year ----------------------------------------
def tc15():
    r = mod.post('/moderator/movie/add', data={
        'title': test_title, 'year': '2025', 'genre': 'Drama', 'rating': '7',
        'description': 'Duplicate attempt.'})
    ok = 'A movie with this title and year already exists.' in r.get_data(as_text=True)
    return r.status_code == 200 and ok, f'HTTP {r.status_code}, message shown={ok}'
run('TC-15', 'Add duplicate title and year', tc15)

# ---- TC-16 deactivated user loses session ----------------------------------
def tc16():
    username, uid = make_user('deact')
    c = app.test_client()
    login(c, username, TEST_PASS)
    before = c.get('/user/dashboard').status_code
    adm = app.test_client()
    login(adm, ADMIN_USER, ADMIN_PASS)
    adm.post(f'/admin/users/{uid}/status', data={'status': 'inactive'})
    r = c.get('/user/dashboard')
    loc = r.headers.get('Location', '')
    return (before == 200 and r.status_code == 302 and 'login' in loc,
            f'before: HTTP {before}; after: HTTP {r.status_code} -> {loc}')
run('TC-16', 'Deactivated user loses session', tc16)

# ---- TC-17 end-to-end user journey -----------------------------------------
def tc17():
    username = f'e2e_{SUFFIX}'
    c = app.test_client()
    steps = {}
    steps['register'] = c.post('/register', data={
        'username': username, 'name': 'E2E Tester', 'email': f'{username}@test.local',
        'password': TEST_PASS, 'confirm_password': TEST_PASS,
        'recovery_code': TEST_CODE, 'recovery_code_confirm': TEST_CODE}).status_code
    with app.app_context():
        row = users_repo.find_by_username(username)
    if row:
        cleanup_user_ids.append(row['user_id'])
    steps['login'] = login(c, username, TEST_PASS).status_code
    mid = first_movie_id()
    steps['movie'] = c.get(f'/movie/{mid}').status_code
    steps['rate'] = c.post('/user/rate', json={'movie_id': mid, 'rating': 5}).status_code
    steps['thumbs'] = c.post('/user/feedback', json={'movie_id': mid, 'vote': 'up'}).status_code
    steps['dashboard'] = c.get('/user/dashboard').status_code
    steps['home'] = c.get('/').status_code
    expected = {'register': 302, 'login': 302, 'movie': 200, 'rate': 200,
                'thumbs': 200, 'dashboard': 200, 'home': 200}
    return steps == expected, ', '.join(f'{k}={v}' for k, v in steps.items())
run('TC-17', 'End-to-end user journey', tc17)

# --------------------------------------------------------------------------- #
# CLEAN-UP: remove the temporary movie and users created by this script.
# The movie is deleted through the moderator route so the model retrains and
# no longer contains the test movie.
# --------------------------------------------------------------------------- #
print('\nCleaning up test data ...')
try:
    for mid in cleanup_movie_ids:
        t0 = time.time()
        mod.post(f'/moderator/movie/delete/{mid}')
        wait_for_retrain(t0)
    with app.app_context():
        for uid in cleanup_user_ids:
            try:
                users_repo.delete_user(uid)
            except Exception as e:
                print(f'  could not delete user {uid}: {e}')
except Exception as e:
    print(f'  clean-up problem: {e}')

# --------------------------------------------------------------------------- #
passed = sum(1 for r in results if r[2] == 'Pass')
print('\n' + '=' * 60)
print(f'{"TC":7}{"Status":8}Description')
for tc, desc, status, detail in results:
    print(f'{tc:7}{status:8}{desc}')
print('=' * 60)
print(f'Total {len(results)}   Passed {passed}   Failed {len(results) - passed}')
sys.exit(0 if passed == len(results) else 1)
