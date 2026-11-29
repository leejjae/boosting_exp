#!/usr/bin/env python3
"""Restore one WebArena container set to the baseline images (run on the Docker host).

Set a serves shopping 7770 / shopping_admin 7780 / gitlab 8023 / reddit 9999; set b uses the
same ports + 10000. For every site of the set:

  1. stop the existing container and keep it, renamed to <name>_before_restore_<UTC timestamp>
  2. create a new container from the baseline image
       shopping        webarenaimages/shopping_final_0712
       shopping_admin  webarenaimages/shopping_admin_final_0719
       gitlab          webarenaimages/gitlab-populated-final
       reddit          webarenaimages/postmill-populated-exposed-withimg
  3. rewrite the base URL to http://<site_host>:<port> (Magento store config + DB, GitLab external_url)
  4. verify: HTTP 200 and the row counts of key tables

Standard library only, so it runs with the host's python3. Docker commands run locally, or on
the host through --ssh user@host[:port] when started from the development container.

  python3 restore_site.py --set a                       # all four sites of set a
  python3 restore_site.py --set b --sites gitlab        # one site
  python3 restore_site.py --set a --verify_only         # checks only, no restore
  python3 restore_site.py --set a --record_baseline     # store row counts as the reference

The JSON report (--report, default restore_report_set_<set>.json) is what check_login.py in
the development container reads; copy it there if the two do not share a filesystem.
"""
import argparse
import json
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE_PORTS = dict(shopping=7770, shopping_admin=7780, gitlab=8023, reddit=9999)
SET_OFFSET = dict(a=0, b=10000)
IMAGES = dict(shopping='webarenaimages/shopping_final_0712',
              shopping_admin='webarenaimages/shopping_admin_final_0719',
              gitlab='webarenaimages/gitlab-populated-final',
              reddit='webarenaimages/postmill-populated-exposed-withimg')
SHM = dict(shopping='2g', shopping_admin='2g', gitlab='2g', reddit='1g')
CHECK_PATH = dict(shopping='/', shopping_admin='/admin', gitlab='/explore', reddit='/')
MYSQL = 'mysql -u magentouser -pMyPassword magentodb -N -e'
ROW_QUERIES = {
    'shopping': {t: f"{MYSQL} 'SELECT COUNT(*) FROM {t}'" for t in
                 ('customer_entity', 'catalog_product_entity', 'sales_order', 'review')},
    'shopping_admin': {t: f"{MYSQL} 'SELECT COUNT(*) FROM {t}'" for t in
                       ('customer_entity', 'catalog_product_entity', 'sales_order', 'review')},
    'gitlab': {t: f"gitlab-psql -d gitlabhq_production -tAc 'SELECT COUNT(*) FROM {t}'" for t in
               ('users', 'projects', 'issues', 'merge_requests', 'notes')},
    'reddit': {t: f"psql -U postmill -d postmill -tAc 'SELECT COUNT(*) FROM {t}'" for t in
               ('users', 'submissions', 'comments')},
}
# Known reference counts (reddit from the reference setup). Others come from --record_baseline.
EXPECTED = {'reddit': dict(users=661782, submissions=127391, comments=2551513)}
HERE = Path(__file__).resolve().parent


def utc():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')


class Host:
    def __init__(self, ssh=None):
        self.ssh = ssh

    def sh(self, cmd, check=True, timeout=1800):
        if self.ssh:
            target, _, port = self.ssh.partition(':')
            full = ['ssh'] + (['-p', port] if port else []) + [target, cmd]
        else:
            full = ['bash', '-c', cmd]
        r = subprocess.run(full, capture_output=True, text=True, timeout=timeout)
        if check and r.returncode != 0:
            raise RuntimeError(f'command failed ({r.returncode}): {cmd}\n{r.stderr[-2000:]}')
        return r.stdout.strip()

    def exists(self, name):
        return bool(self.sh(f'docker ps -a --filter name=^/{name}$ --format {{{{.Names}}}}', check=False))


def container_name(site, site_set):
    return f'wa_{site_set}_{site}'


def http_code(url, timeout=20):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception:  # noqa: BLE001
        return 0


def wait_http(url, budget, log):
    start = time.time()
    while time.time() - start < budget:
        code = http_code(url)
        if code == 200:
            return code
        time.sleep(10)
    log(f'  {url} not 200 after {budget}s (last {http_code(url)})')
    return http_code(url)


def docker_run(host, name, args, log, tries=10, wait=30):
    """docker run, retried while the stopped predecessor's port has not been released yet."""
    for i in range(1, tries + 1):
        try:
            return host.sh(f'docker run --name {name} -d {args}')
        except RuntimeError as exc:
            if 'port is already allocated' not in str(exc) or i == tries:
                raise
            host.sh(f'docker rm -f {name}', check=False)  # the failed run leaves a Created container
            log(f'  port still held by the old container, retry {i}/{tries - 1} in {wait} s')
            time.sleep(wait)


def restore(host, site, site_set, site_host, log):
    name, port = container_name(site, site_set), BASE_PORTS[site] + SET_OFFSET[site_set]
    out = dict(container=name, port=port, image=IMAGES[site])
    if host.exists(name) and host.sh(f'docker inspect -f {{{{.State.Status}}}} {name}', check=False) == 'created':
        host.sh(f'docker rm {name}')  # leftover of a failed docker run: holds no data
        log(f'  removed leftover {name} (Created by a failed run)')
    if host.exists(name):
        kept = f'{name}_before_restore_{utc()}'
        host.sh(f'docker stop {name}', check=False)
        host.sh(f'docker rename {name} {kept}')
        out['kept_previous_as'] = kept
        log(f'  stopped {name}, kept as {kept}')
    if site == 'gitlab':
        # GitLab's nginx listens on the external_url port, so map the port to itself.
        docker_run(host, name, f'-p {port}:{port} --shm-size={SHM[site]} {IMAGES[site]} '
                   f'/opt/gitlab/embedded/bin/runsvdir-start', log)
        log('  waiting 300 s for GitLab to boot'); time.sleep(300)
        url = f'http://{site_host}:{port}'
        host.sh(f'docker exec {name} sed -i "s|^external_url.*|external_url \'{url}\'|" /etc/gitlab/gitlab.rb')
        host.sh(f'docker exec {name} gitlab-ctl reconfigure', timeout=3600)
        log('  waiting 180 s for GitLab to settle'); time.sleep(180)
    else:
        docker_run(host, name, f'-p {port}:80 --shm-size={SHM[site]} {IMAGES[site]}', log)
        log('  waiting 75 s for the services'); time.sleep(75)
        if site in ('shopping', 'shopping_admin'):
            base = f'http://{site_host}:{port}'
            host.sh(f'docker exec {name} /var/www/magento2/bin/magento setup:store-config:set --base-url="{base}"')
            host.sh(f'docker exec {name} {MYSQL} "UPDATE core_config_data SET value=\'{base}/\' '
                    f'WHERE path = \'web/secure/base_url\';"')
            host.sh(f'docker exec {name} /var/www/magento2/bin/magento cache:flush')
    out['restored_utc'] = utc()
    return out


def verify(host, site, site_set, site_host, baseline, log):
    name, port = container_name(site, site_set), BASE_PORTS[site] + SET_OFFSET[site_set]
    url = f'http://{site_host}:{port}{CHECK_PATH[site]}'
    code = wait_http(url, 900 if site == 'gitlab' else 300, log)
    expected = baseline.get(site) or EXPECTED.get(site)
    # GitLab's background jobs keep changing row counts for several minutes after boot
    # (merge_requests read 134336 right after a restore and 134338 later), so a mismatch is
    # re-counted every 60 s for up to 15 min before it counts as a failure.
    deadline = time.time() + 900
    while True:
        counts, errors = {}, {}
        for table, q in ROW_QUERIES[site].items():
            try:
                counts[table] = int(host.sh(f'docker exec {name} {q}').split()[-1])
            except Exception as exc:  # noqa: BLE001
                errors[table] = str(exc)[-300:]
        mismatch = {t: (counts.get(t), v) for t, v in (expected or {}).items() if counts.get(t) != v}
        if not mismatch or time.time() > deadline:
            break
        log(f'  {site}: rows still differ {mismatch}, recounting in 60 s')
        time.sleep(60)
    ok = code == 200 and not errors and not mismatch
    log(f'  {site}: http {code} rows {counts} ' + (f'MISMATCH {mismatch} ' if mismatch else '')
        + (f'ERRORS {list(errors)} ' if errors else '') + ('OK' if ok else 'FAIL'))
    return dict(url=url, http=code, rows=counts, row_errors=errors, expected_rows=expected,
                row_mismatch=mismatch, ok=ok)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--set', required=True, choices=('a', 'b'))
    p.add_argument('--sites', default='shopping,shopping_admin,gitlab,reddit')
    p.add_argument('--site_host', default='172.17.0.1', help='address the browser uses to reach the sites')
    p.add_argument('--ssh', default=None, help='user@host[:port]; default runs docker locally')
    p.add_argument('--verify_only', action='store_true')
    p.add_argument('--record_baseline', action='store_true', help='save the row counts as the reference')
    p.add_argument('--baseline', type=Path, default=HERE / 'row_baseline.json')
    p.add_argument('--report', type=Path, default=None)
    p.add_argument('--merge', action='store_true',
                   help='keep the other sites of the existing report (re-run only the sites that failed)')
    args = p.parse_args()

    host = Host(args.ssh)
    sites = [s for s in args.sites.split(',') if s]
    baseline = json.loads(args.baseline.read_text()) if args.baseline.exists() and not args.record_baseline else {}
    report = dict(set=args.set, site_host=args.site_host, started_utc=utc(), sites={})
    log = lambda m: print(m, flush=True)  # noqa: E731
    for site in sites:
        log(f'== {site} (set {args.set})')
        entry = {} if args.verify_only else restore(host, site, args.set, args.site_host, log)
        entry.update(verify(host, site, args.set, args.site_host, baseline, log))
        report['sites'][site] = entry
    dest = args.report or HERE / f'restore_report_set_{args.set}.json'
    if args.merge and dest.exists():
        old = json.loads(dest.read_text())
        if old.get('set') == args.set:
            report['sites'] = {**{k: v for k, v in old['sites'].items() if k not in report['sites']},
                               **report['sites']}
            report['started_utc'] = old.get('started_utc', report['started_utc'])
            log(f'merged with {dest}: kept {[k for k in old["sites"] if k not in sites]}')
    report['finished_utc'] = utc()
    report['ok'] = all(e['ok'] for e in report['sites'].values())
    if args.record_baseline:
        old = json.loads(args.baseline.read_text()) if args.baseline.exists() else {}
        old.update({s: e['rows'] for s, e in report['sites'].items() if not e['row_errors']})
        args.baseline.write_text(json.dumps(old, indent=1) + '\n')
        log(f'row baseline written to {args.baseline}')
    dest.write_text(json.dumps(report, indent=1) + '\n')
    log(f'report: {dest}  ok={report["ok"]}')
    sys.exit(0 if report['ok'] else 1)


if __name__ == '__main__':
    main()
