"""Check one restored container set from the development container, and record it.

For each site: HTTP 200, then a BrowserGym ui_login in a fresh headless browser and a check
that the session is really logged in. The host-side report of host/restore_site.py (row
counts) is merged in, and the result is written to restore_checks/set_<set>.json, which
run.py requires before an arm starts.

  python experiments/webarena_baselines/check_login.py --set a \
      --host_report experiments/webarena_baselines/host/restore_report_set_a.json
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

from common import RESTORE_DIR, SITES, atomic, configure_sites, host_site_ok, now, site_url

LOGIN_CHECK = {  # (path to open after login, predicate on the page -> logged in)
    'shopping': ('/customer/account/', lambda pg: '/customer/account/login' not in pg.url),
    'shopping_admin': ('/dashboard/', lambda pg: pg.locator('#username').count() == 0),
    'gitlab': ('/-/profile', lambda pg: '/users/sign_in' not in pg.url),
    'reddit': ('/', lambda pg: pg.get_by_role('link', name='Log in').count() == 0),
}


def http_code(url):
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception:  # noqa: BLE001
        return 0


def check_site(site, site_set):
    from browsergym.webarena.instance import WebArenaInstance
    from playwright.sync_api import sync_playwright
    base = site_url(site, site_set)
    out = dict(url=base, http=http_code(base))
    try:
        inst = WebArenaInstance()
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            ctx = browser.new_context(viewport=dict(width=1500, height=1280))
            page = ctx.new_page()
            inst.ui_login(site=site, page=page)
            path, pred = LOGIN_CHECK[site]
            page.goto(base.rstrip('/') + path, timeout=60000)
            out['login'] = bool(pred(page))
            out['login_check_url'] = page.url
            browser.close()
    except Exception as exc:  # noqa: BLE001
        out['login'] = False
        out['login_error'] = f'{type(exc).__name__}: {str(exc)[:300]}'
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--set', required=True, choices=('a', 'b', 'c'))
    p.add_argument('--sites', default=','.join(SITES))
    p.add_argument('--host_report', type=Path, default=None, help='JSON written by host/restore_site.py')
    p.add_argument('--no_host_report', action='store_true', help='record without row counts (not for real runs)')
    p.add_argument('--host_checked_by', default=None,
                   help='the set was restored and its row counts verified by another tool (e.g. jitrl site_restore.py); '
                        'recorded in place of a host report')
    args = p.parse_args()
    configure_sites(args.set)
    host = None
    if args.host_report:
        host = json.loads(args.host_report.read_text())
        assert host['set'] == args.set, f"host report is for set {host['set']}"
    elif not (args.no_host_report or args.host_checked_by):
        sys.exit('Pass --host_report (restore_site.py output), --host_checked_by or --no_host_report.')

    rec = dict(set=args.set, checked_utc=now(), claimed_by=None, sites={},
               restored_utc=(host or {}).get('finished_utc'), host_checked_by=args.host_checked_by)
    for site in [s for s in args.sites.split(',') if s]:
        r = check_site(site, args.set)
        h = (host or {}).get('sites', {}).get(site)
        if host is not None:
            r['host'] = h
        r['ok'] = r['http'] == 200 and r['login'] and (host is None or host_site_ok(site, h))
        print(f"{site:15s} http={r['http']} login={r['login']} host_ok={host_site_ok(site, h) if host is not None else None} -> "
              f"{'OK' if r['ok'] else 'FAIL'} {r.get('login_error', '')}", flush=True)
        rec['sites'][site] = r
    rec['ok'] = all(r['ok'] for r in rec['sites'].values())
    atomic(RESTORE_DIR / f'set_{args.set}.json', rec)
    print(f"recorded {RESTORE_DIR / f'set_{args.set}.json'} ok={rec['ok']}")
    sys.exit(0 if rec['ok'] else 1)


if __name__ == '__main__':
    main()
