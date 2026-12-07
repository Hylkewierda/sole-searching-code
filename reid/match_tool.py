"""Ground truth for the real test of research question 4: which passage at the entrance camera is the same
walker as a passage at the exit camera (passages from reid/clips.py).

    python -m reid.match_tool serve <dir> [--max-dwell 60]    # http://localhost:8771, labels saved as you go
    python -m reid.match_tool log <dir> walks.csv               # from a walk log (own walks / volunteers)

serve: one exit passage at a time with its crops; below it every entrance passage of the --max-dwell minutes
before, newest first. Candidates are in time order and the tool shows no model scores, so the hand labels do
not lean on the model they will test. Click every entrance passage of the same walker (a walker can be cut
into pieces) and press Enter; or press n (not seen at the entrance), u (unsure) or j (no walker / two walkers
in one passage); arrow keys move between passages.

log: a CSV with code,camera,time (time as HH:MM:SS on the day of the clips, or ISO), one row per walk past a
camera; code = one identity (one person in one outfit). Every passage of that camera that spans the time
(--slack s) gets the code (a walk can be cut into pieces), so walks need a few seconds between them. An exit
passage with a code matches every entrance passage with the same code.

Labels go to <dir>/matches.json: {exit passage: {"label": "match" | "none" | "unsure" | "junk", "match": [ids]}}.
"""

import argparse
import csv
import json
import mimetypes
import random
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = """<!doctype html><meta charset="utf-8"><title>Koppelen</title>
<style>
body{font:14px system-ui;margin:0;background:#f6f6f4;color:#222}
#head{position:sticky;top:0;z-index:2;background:#fff;padding:8px 12px;box-shadow:0 1px 4px #0003}
#top{color:#555;font-size:12px;margin-bottom:4px}
#q{white-space:nowrap;overflow-x:auto}
#q img{height:90px;margin:0 3px 0 0;border-radius:3px;background:#ddd}
#bar{margin-top:6px;display:flex;flex-wrap:wrap;gap:6px;align-items:center}
button{font:13px system-ui;padding:5px 9px;border:1px solid #bbb;border-radius:5px;background:#fff;cursor:pointer}
button.go{background:#1baf7a;border-color:#1baf7a;color:#fff}
button.go:disabled{background:#cfe9df;border-color:#cfe9df;cursor:default}
#msg{font-size:12px;color:#555;margin-top:4px;min-height:15px}
#cands{display:flex;flex-wrap:wrap;gap:6px;align-items:flex-start;padding:10px 12px}
.c{background:#fff;padding:4px;border-radius:6px;cursor:pointer;border:3px solid transparent}
.c:hover{border-color:#999}.c.sel{border-color:#1baf7a;background:#e3f6ef}
.c img{height:80px;margin-right:2px;border-radius:3px;background:#ddd;pointer-events:none}
.meta{color:#666;font-size:12px}
</style>
<div id="head"><div id="top"></div><div id="q"></div>
<div id="bar"><button class="go" id="ok" onclick="put('match')">Zelfde persoon (Enter)</button>
<button onclick="put('none')">Niet gezien (n)</button><button onclick="put('unsure')">Twijfel (u)</button>
<button onclick="put('junk')">Rommel (j)</button><button onclick="move(-1)">&larr; terug</button>
<button onclick="move(1)">volgende &rarr;</button></div><div id="msg"></div></div>
<div id="cands"></div>
<script>
let S, i = 0, sel = [];
const NAMES = {match: 'zelfde persoon', none: 'niet gezien', unsure: 'twijfel', junk: 'rommel'};
const fmt = t => new Date(t * 1000).toLocaleString('nl-NL', {weekday: 'short', hour: '2-digit', minute: '2-digit'});
const imgs = (p, n) => p.crops.D.slice(0, n).map(s => `<img src="/crops/${s}">`).join('');
const $ = id => document.getElementById(id);
async function load() {
  S = await (await fetch('/api/state')).json();
  const f = S.queries.findIndex(q => !S.labels[q.id]);
  go(f < 0 ? 0 : f);
}
function show() {
  const q = S.queries[i], lab = S.labels[q.id], all = Object.values(S.labels);
  $('top').innerHTML = `Uitgang ${i + 1} / ${S.queries.length} &middot; bekeken ${all.length} &middot;
    <b>gevonden paren ${all.filter(l => l.label === 'match').length}</b> &middot; ${fmt(q.t0)}
    ${q.max_shoes > 2 ? '&middot; <b>meer dan twee schoenen</b>' : ''} ${lab ? '&middot; nu: ' + NAMES[lab.label] : ''}`;
  $('q').innerHTML = imgs(q, 3);
  const c = S.gallery.filter(g => g.t1 <= q.t0 - S.min_dwell && g.t0 >= q.t0 - S.max_dwell * 60)
    .sort((a, b) => S.blind ? a.order - b.order : b.t0 - a.t0);
  $('cands').innerHTML = c.length ? c.map(g => `<div class="c ${sel.includes(g.id) ? 'sel' : ''}" data-id="${g.id}">
    <div class="meta">${S.blind ? '' : Math.round((q.t0 - g.t0) / 60) + ' min eerder'}</div>${imgs(g, 2)}</div>`).join('')
    : '<p class="meta">geen passages bij de ingang in dit uur: druk n</p>';
  bar();
}
function bar() { $('ok').disabled = !sel.length; }
function go(k) { i = k; sel = ((S.labels[S.queries[i].id] || {}).match || []).slice(); show(); scrollTo(0, 0); }
function move(d) { $('msg').textContent = ''; go(Math.max(0, Math.min(i + d, S.queries.length - 1))); }
$('cands').onclick = e => {
  const c = e.target.closest('.c');
  if (!c) return;
  const id = c.dataset.id;
  sel = sel.includes(id) ? sel.filter(x => x !== id) : [...sel, id];
  c.classList.toggle('sel');
  bar();
  $('msg').textContent = sel.length ? `${sel.length} gekozen, druk Enter om op te slaan` : '';
};
async function put(label) {
  if (label === 'match' && !sel.length) { $('msg').textContent = 'Klik eerst hieronder op dezelfde persoon, of druk n als die er niet tussen staat'; return; }
  const q = S.queries[i];
  S.labels[q.id] = {label, match: label === 'match' ? sel : null};
  await fetch('/api/label', {method: 'POST', body: JSON.stringify({id: q.id, ...S.labels[q.id]})});
  $('msg').textContent = `Opgeslagen: ${NAMES[label]}`;
  go(Math.min(i + 1, S.queries.length - 1));
}
onkeydown = e => {
  const k = {Enter: () => put('match'), n: () => put('none'), u: () => put('unsure'), j: () => put('junk'),
             ArrowRight: () => move(1), ArrowLeft: () => move(-1)}[e.key];
  if (k) { e.preventDefault(); document.activeElement.blur(); k(); }
};
load();
</script>"""


def load(root):
    passages = json.loads((root / "passages.json").read_text())
    f = root / "matches.json"
    return passages, (json.loads(f.read_text()) if f.exists() else {})


def spread(queries):
    """Exit passages in a fixed random order, so labels stopped halfway still cover the whole recording."""
    queries = list(queries)
    random.Random(0).shuffle(queries)
    return queries


def blind(gallery):
    """A fixed random place per entrance passage, so the screen doesn't lead the eye to the newest ones."""
    places = list(range(len(gallery)))
    random.Random(1).shuffle(places)
    return [{**g, "order": k} for g, k in zip(gallery, places)]


def serve(root, port, max_dwell, min_dwell, entrance, exit_, shuffle=False, hide_time=False):
    passages, labels = load(root)
    slim = lambda p: {k: p[k] for k in ("id", "t0", "t1", "n_frames", "max_shoes", "crops")}  # noqa: E731
    state = {"queries": [slim(p) for p in passages if p["camera"] == exit_],
             "gallery": [slim(p) for p in passages if p["camera"] == entrance],
             "labels": labels, "max_dwell": max_dwell, "min_dwell": min_dwell, "blind": hide_time}
    if shuffle:
        state["queries"] = spread(state["queries"])
    if hide_time:
        state["gallery"] = blind(state["gallery"])

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, ctype):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.send(PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/api/state":
                self.send(json.dumps(state).encode(), "application/json")
            elif self.path.startswith("/crops/"):
                f = (root / "crops" / self.path[len("/crops/"):]).resolve()
                if (root / "crops").resolve() in f.parents and f.exists():
                    self.send(f.read_bytes(), mimetypes.guess_type(f.name)[0] or "image/jpeg")
                else:
                    self.send_error(404)
            else:
                self.send_error(404)

        def do_POST(self):
            d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            labels[d["id"]] = {"label": d["label"], "match": d.get("match")}
            (root / "matches.json").write_text(json.dumps(labels, indent=1))
            self.send(b"{}", "application/json")

    print(f"http://localhost:{port}  ({len(state['queries'])} exit passages, {len(state['gallery'])} entrance)")
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


def from_log(root, log_csv, entrance, exit_, slack):
    passages, labels = load(root)
    day = datetime.fromtimestamp(min(p["t0"] for p in passages)).date()
    code_of = {}
    for row in csv.DictReader(open(log_csv)):
        t = row["time"].strip()
        ts = (datetime.fromisoformat(t) if "T" in t or "-" in t else
              datetime.combine(day, datetime.strptime(t, "%H:%M:%S").time())).timestamp()
        hits = [p for p in passages if p["camera"] == row["camera"].strip() and p["t0"] - slack <= ts <= p["t1"] + slack]
        if not hits:
            print(f"{row}: no passage at this time")
        for h in hits:
            if code_of.get(h["id"], row["code"].strip()) != row["code"].strip():
                print(f"{h['id']}: two codes ({code_of[h['id']]}, {row['code'].strip()}), walks too close")
            code_of[h["id"]] = row["code"].strip()
    by_id = {p["id"]: p for p in passages}
    n = 0
    for pid, code in code_of.items():
        q = by_id[pid]
        if q["camera"] != exit_:
            continue
        ins = sorted(g for g, c in code_of.items() if c == code and by_id[g]["camera"] == entrance)
        labels[pid] = {"label": "match" if ins else "none", "match": ins or None, "source": "log", "code": code}
        n += 1
    (root / "matches.json").write_text(json.dumps(labels, indent=1))
    print(f"{n} exit passages labelled from {log_csv}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("dir", type=Path)
    s.add_argument("--port", type=int, default=8771)
    s.add_argument("--max-dwell", type=float, default=60, help="minutes before the exit passage")
    s.add_argument("--min-dwell", type=float, default=0, help="seconds before the exit passage")
    s.add_argument("--shuffle", action="store_true", help="exit passages in random order, not in time order")
    s.add_argument("--blind", action="store_true", help="entrance passages in random order, without their time")
    lg = sub.add_parser("log")
    lg.add_argument("dir", type=Path)
    lg.add_argument("csv", type=Path)
    lg.add_argument("--slack", type=float, default=2.0, help="seconds around a logged time")
    for p in (s, lg):
        p.add_argument("--entrance", default="in")
        p.add_argument("--exit", default="out")
    args = ap.parse_args()
    if args.cmd == "serve":
        serve(args.dir, args.port, args.max_dwell, args.min_dwell, args.entrance, args.exit, args.shuffle, args.blind)
    else:
        from_log(args.dir, args.csv, args.entrance, args.exit, args.slack)


if __name__ == "__main__":
    main()
