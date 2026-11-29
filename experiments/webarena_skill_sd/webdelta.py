"""Web version of the rule-only parts of specification_skill.md: page lines, action text, reaction Δs.

The accessibility tree (BrowserGym flatten_axtree_to_str) is normalized into content lines:
bids, icon glyphs (private-use code points), `clickable` / `focused` flags and empty
containers are removed, and a StaticText that repeats its parent's name is dropped. Bids
change on every page load, so actions are recorded with the element they hit
(`click [button 'Search']`), never with the bare bid.

A reaction (Δs) has two layers:
  key     kind + URL path + hash of the content change, used for duplicate detection (D, E_k)
          and for the no-change rule; it does not depend on anything outside the two pages.
  detail  what the skill writer reads: for `navigated`, the new page's content lines minus the
          task's boilerplate (lines seen on most pages: menus, headers); for `changed`, the added
          and removed lines; for `error`, the error message. Clipped to DETAIL_CHARS.
  short   one line for the follow window.
Kinds: navigated (URL or title changed) | changed (same page, content differs) |
       no change (identical content) | error (BrowserGym last_action_error).
`no change` and `error` count as "did not work" (spec 3.5).
"""
import hashlib
import re
import urllib.parse

NO_CHANGE = 'no change'
DETAIL_CHARS = 6000  # covers the answer-bearing content in the smoke pages (2000 lost 4 of 6)
LINE_CHARS = 200
TERMINAL = ('send_msg_to_user', 'report_infeasible')
START_ACTION = '(start page)'

_BID_LINE = re.compile(r"^\[([^\]]+)\]\s*(.*)$")
_PUA = re.compile(r'[\ue000-\uf8ff]|\\u[eEfF][0-9a-fA-F]{3}')  # icon glyphs, raw or written as \uXXXX
_FLAGS = re.compile(r",\s*(clickable|focused)\b")
_EMPTY = re.compile(r"^[A-Za-z]+(?: '')?$")
_ROLE_NAME = re.compile(r"""^([A-Za-z]+) (['"])(.*?)\2(?=,|$)(.*)$""")
_KEEP_PROPS = re.compile(r"\b(value|checked|selected|expanded|disabled|pressed)=('[^']*'|\"[^\"]*\"|\w+)")
_CALL = re.compile(r"^\s*([a-z_]+)\((.*)\)\s*$", re.S)
_FIRST_ARG = re.compile(r"""^\s*(['"])([^'"]+)\1\s*(?:,\s*(.*))?$""", re.S)


def _clean(text):
    return ' '.join(_PUA.sub('', text).split())


def parse_tree(ax):
    """axtree text -> (lines, labels, title).

    lines  : normalized content lines in page order (role 'name' props | plain text for StaticText)
    labels : bid -> "role 'name'" of that element (name falls back to its first text child)
    title  : RootWebArea name
    """
    lines, labels, title = [], {}, ''
    pending = None  # (bid, depth) of an unnamed element: its first text child becomes its label
    for raw in (ax or '').splitlines():
        s = raw.strip()
        if not s:
            continue
        depth = len(raw) - len(raw.lstrip('\t'))
        if pending and depth <= pending[1]:
            pending = None
        bid = None
        m = _BID_LINE.match(s)
        if m:
            bid, s = m.group(1), m.group(2)
        s = _clean(_FLAGS.sub('', s))
        if not s:
            continue
        if s.startswith('RootWebArea'):
            rn = _ROLE_NAME.match(s)
            title = rn.group(3) if rn else ''
            continue
        rn = _ROLE_NAME.match(s)
        role, name = (rn.group(1), _clean(rn.group(3))) if rn else (s, '')
        rest = ', '.join(m.group(0) for m in _KEEP_PROPS.finditer(rn.group(4))) if rn else ''
        if role == 'StaticText':
            if not name:
                continue
            if pending:
                labels[pending[0]] = f"{labels[pending[0]]} '{name[:60]}'"
                pending = None
            if lines and name in lines[-1]:
                continue
            lines.append(name[:LINE_CHARS])
            continue
        if bid:
            labels[bid] = f"{role} '{name[:60]}'" if name else role
            pending = None if name else (bid, depth)
        if _EMPTY.match(s) or (not name and not rest):
            continue
        line = f"{role} '{name}'" + (f' {rest}' if rest else '') if name else f'{role} {rest}'
        lines.append(line[:LINE_CHARS])
    return lines, labels, title


def url_path(url):
    u = urllib.parse.urlsplit(url or '')
    path = u.path or '/'
    return (path + (f'?{u.query}' if u.query else ''))[:160]


def state_key(url, title):
    return f'{url_path(url)} | {title}'[:220]


def action_text(action, labels):
    """click('42') -> click [button 'Search']; fill('7', 'abc') -> fill [textbox 'Name'] 'abc'."""
    m = _CALL.match(action or '')
    if not m:
        return (action or '').strip()[:200]
    name, args = m.group(1), m.group(2)
    if name in TERMINAL:
        return f'{name}({args[:150]})'
    a = _FIRST_ARG.match(args)
    if a and a.group(2) in labels:
        target = labels[a.group(2)]
        if "'" not in target:  # unnamed element (icon link, empty textbox): keep the bid to tell them apart
            target += f' #{a.group(2)}'
        rest = a.group(3)
        return f'{name} [{target}]' + (f' {rest.strip()[:120]}' if rest else '')
    return f'{name}({args[:150]})'


def bids_in(action):
    m = _CALL.match(action or '')
    if not m:
        return []
    a = _FIRST_ARG.match(m.group(2))
    return [a.group(2)] if a and m.group(1) not in TERMINAL and m.group(1) not in ('scroll', 'noop') else []


def _hash(items):
    return hashlib.sha1('\n'.join(items).encode()).hexdigest()[:12]


def _diff(prev_lines, lines):
    """Multiset diff in page order: (added, removed)."""
    from collections import Counter
    pc, nc = Counter(prev_lines), Counter(lines)
    added, removed = [], []
    budget = nc - pc
    for x in lines:
        if budget[x] > 0:
            added.append(x)
            budget[x] -= 1
    budget = pc - nc
    for x in prev_lines:
        if budget[x] > 0:
            removed.append(x)
            budget[x] -= 1
    return added, removed


def reaction(prev_url, prev_tree, url, tree, error):
    """prev_tree / tree are parse_tree() outputs. Returns a dict with kind, key and the raw parts."""
    (pl, _, pt), (nl, _, nt) = prev_tree, tree
    path = url_path(url)
    if error:
        err = _clean(error)[:300]
        return dict(kind='error', path=path, title=nt, error=err, added=[], removed=[], page=[],
                    key=f'error | {url_path(prev_url)} | {_hash([err.split(chr(10))[0][:120]])}')
    if url_path(prev_url) != path or pt != nt:
        return dict(kind='navigated', path=path, title=nt, error='', added=[], removed=[], page=nl,
                    key=f'navigated | {path} | {_hash(nl)}')
    added, removed = _diff(pl, nl)
    if not added and not removed:
        return dict(kind=NO_CHANGE, path=path, title=nt, error='', added=[], removed=[], page=[],
                    key=f'{NO_CHANGE} | {path}')
    return dict(kind='changed', path=path, title=nt, error='', added=added, removed=removed, page=[],
                key=f'changed | {path} | {_hash(["+" + x for x in added] + ["-" + x for x in removed])}')


def did_not_work(r):
    return r['kind'] in (NO_CHANGE, 'error')


class Boilerplate:
    """Menu / header lines of one site: lines found on many distinct URL paths.

    Every distinct path counts once (its first visit), so revisiting or scrolling a page never
    turns that page's own content into boilerplate. Site level (one stream = one site), persisted
    with the stream; it only filters what the skill writer reads and never enters a decision.
    Until SITE_MIN_PATHS paths are known, the distinct paths of the current trial are used
    (at least TRIAL_MIN_PATHS of them, else nothing is removed).
    """
    SITE_MIN_PATHS, SITE_FRAC = 5, 0.3
    TRIAL_MIN_PATHS, TRIAL_FRAC = 3, 0.5

    def __init__(self, path=None):
        import json
        from collections import Counter
        self.file = path
        data = json.loads(path.read_text()) if path and path.exists() else {}
        self.paths = set(data.get('paths', []))
        self.counts = Counter(data.get('counts', {}))

    @staticmethod
    def _by_path(pages):
        out = {}
        for path, lines in pages:
            out.setdefault(path, set(lines))
        return out

    def lines(self, trial_pages):
        """trial_pages: [(path, lines)] of the current trial."""
        from collections import Counter
        if len(self.paths) >= self.SITE_MIN_PATHS:
            need = max(2, self.SITE_FRAC * len(self.paths))
            return {x for x, n in self.counts.items() if n >= need}
        by = self._by_path(trial_pages)
        if len(by) < self.TRIAL_MIN_PATHS:
            return set()
        c = Counter(x for ls in by.values() for x in ls)
        return {x for x, n in c.items() if n >= max(2, self.TRIAL_FRAC * len(by))}

    def update(self, trial_pages):
        import json
        for path, ls in self._by_path(trial_pages).items():
            if path not in self.paths:
                self.paths.add(path)
                self.counts.update(ls)
        if self.file:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.file.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(paths=sorted(self.paths), counts=dict(self.counts))))
            tmp.replace(self.file)


def _join(lines, budget):
    out, used = [], 0
    for x in lines:
        if used + len(x) + 3 > budget:
            out.append(f'... (+{len(lines) - len(out)} more lines)')
            break
        out.append(x)
        used += len(x) + 3
    return ' | '.join(out)


def detail(r, boiler, budget=DETAIL_CHARS):
    if r['kind'] == 'error':
        return f"error: {r['error']}"
    if r['kind'] == NO_CHANGE:
        return '(no change)'
    if r['kind'] == 'navigated':
        body = [x for x in r['page'] if x not in boiler]
        return f"navigated to {r['path']} (title '{r['title']}'); page shows: " + (_join(body, budget) or '(only menus)')
    add = [x for x in r['added'] if x not in boiler]
    rem = [x for x in r['removed'] if x not in boiler]
    parts = []
    if add:
        parts.append('appeared: ' + _join(add, budget * 2 // 3))
    if rem:
        parts.append('disappeared: ' + _join(rem, budget - sum(len(p) for p in parts)))
    return 'same page changed; ' + ('; '.join(parts) if parts else 'only menus/headers changed')


def short(r):
    if r['kind'] == 'navigated':
        return f"navigated to {r['path']} ('{r['title'][:60]}')"
    if r['kind'] == 'error':
        return f"error: {r['error'][:100]}"
    if r['kind'] == NO_CHANGE:
        return '(no change)'
    return f"same page changed (+{len(r['added'])}/-{len(r['removed'])} lines)"
