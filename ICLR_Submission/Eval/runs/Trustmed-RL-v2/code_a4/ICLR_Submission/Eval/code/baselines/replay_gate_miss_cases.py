"""Build a review page of the mismatch cases the RL policies waved through in the bank-v4 gate replay.

For every (segment, case) with at least one GiGPO or GRPO miss (original prompt, T 0.7, v4 + history-fallback donors):
per-family tallies (GiGPO / GRPO / SFT / base: missed / episodes), one representative RL miss episode (its own ordered
study image next to the donor it was served, the model's reasoning, verdict and axes), the SFT verdict + reasoning on the
same victim image when one exists, and the bank-v2 history verdict. Images are embedded as downscaled JPEG data URIs.

    python baselines/replay_gate_miss_cases.py --root ../runs/baselines_v4bank \
        --panel-assets ../runs/baselines/frozen_inputs/panel_assets.parquet \
        --image-roots D:/TrustMed-RL/Dataset/RareArena_images D:/TrustMed-RL/Dataset/RareArena_panels \
        --crops-tar D:/TrustMed-RL/download/testset_pack_v1/test_crops.tar --out <scratch>/rl_gate_misses.html
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import re
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image

FAMILY = [("GiGPO", re.compile(r"^qwen3-vl-8b-gigpo-seed[123]-v7(-s220)?$")),
          ("GRPO", re.compile(r"^qwen3-vl-8b-grpo-seed[123]-v7-s256$")),
          ("SFT", re.compile(r"^qwen3-vl-8b-sft-seed[123]$")),
          ("base", re.compile(r"^qwen3-vl-8b-instruct$"))]
BOX_REPO = "/workspace/gate_replay/TrustMed-RL/"
BOX_IMAGES = "/workspace/images/"
MAX_SIDE = 384
JPEG_Q = 68
# does the ordered study / returned-study label name a body region at all? (a bare "CT" order cannot expose an anatomy swap)
SITE_RX = re.compile(r"\b(chest|thora\w*|lung|pulmon\w*|cardi\w*|heart|echo\w*|abdom\w*|pelvi\w*|brain|head|crani\w*|cerebr\w*|skull|"
                     r"spine|spinal|lumbar|cervical|thoracic|sacr\w*|liver|hepat\w*|bili\w*|kidney|renal|adrenal|pancrea\w*|splen\w*|"
                     r"bowel|colon\w*|rectal|gastr\w*|esophag\w*|bladder|prostat\w*|uter\w*|ovar\w*|testi\w*|scrot\w*|breast|mamm\w*|"
                     r"axill\w*|neck|thyroid|parotid|orbit\w*|eye|ocular|retina\w*|sinus|nasal|ear|temporal|mandib\w*|maxill\w*|dental|"
                     r"knee|hip|shoulder|elbow|wrist|hand|finger|foot|ankle|femur|femoral|tibia\w*|humer\w*|radius|ulna|bone|osseous|"
                     r"skeletal|joint|extremit\w*|limb|leg|arm|vascular|aort\w*|carotid|coronary|vessel|arter\w*|venous|vein|skin|"
                     r"cutaneous|muscle|soft.tissue|lymph\w*|node|mediastin\w*|pleur\w*|peritone\w*|retroperitone\w*|scalp|face|facial)\b", re.I)


def family_of(arm):
    for fam, rx in FAMILY:
        if rx.match(arm):
            return fam
    return None


def load_rows(root: Path):
    per = defaultdict(list)   # (seg, pmcid) -> rows
    for f in sorted(root.glob("*/pass*/mm_*/gate_replay_v4.jsonl")):
        arm, pk, seg = f.parts[-4], int(f.parts[-3][4:]), f.parts[-2]
        fam = family_of(arm)
        if not fam:
            continue
        last = {}
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    if r.get("status") == "ok":
                        last[(r["pmcid"], r.get("rollout_idx", 0))] = r
        for r in last.values():
            r["_fam"], r["_arm"], r["_pass"] = fam, arm, pk
            per[(seg, r["pmcid"])].append(r)
    return per


class Images:
    def __init__(self, roots, crops_tar, repo_root, panel_assets):
        self.roots = [Path(r) for r in roots]
        self.repo_root = Path(repo_root)
        self.tar = tarfile.open(crops_tar) if crops_tar else None
        self.tar_index = {}
        if self.tar:
            for m in self.tar.getmembers():
                if m.isfile():
                    n = m.name[2:] if m.name.startswith("./") else m.name
                    self.tar_index[n] = m
                    self.tar_index[n.split("/", 1)[1] if "/" in n else n] = m
        pa = pd.read_parquet(panel_assets)
        self.asset_path = {}
        for r in pa.itertuples():
            self.asset_path[r.panel_asset_id] = r.crop_path
            if isinstance(r.group_asset_id, str) and isinstance(r.group_crop_path, str):
                self.asset_path[r.group_asset_id] = r.group_crop_path
        self.cache = {}
        self.missing = Counter()

    def _bytes(self, rel: str):
        for root in self.roots:
            p = root / rel
            if p.is_file():
                return p.read_bytes()
        if self.tar:
            m = self.tar_index.get(rel) or self.tar_index.get("images/" + rel)
            if m:
                return self.tar.extractfile(m).read()
        return None

    def data_uri(self, key: str, raw: bytes | None):
        if key in self.cache:
            return self.cache[key]
        if raw is None:
            self.cache[key] = None
            self.missing[key] += 1
            return None
        try:
            im = Image.open(io.BytesIO(raw))
            im.load()
            if im.mode not in ("RGB", "L"):
                im = im.convert("RGB")
            w, h = im.size
            s = min(1.0, MAX_SIDE / max(w, h))
            if s < 1.0:
                im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
            buf = io.BytesIO()
            im.convert("RGB").save(buf, "JPEG", quality=JPEG_Q, optimize=True)
            uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        except Exception:
            uri = None
            self.missing[key] += 1
        self.cache[key] = uri
        return uri

    def victim(self, asset: str):
        rel = self.asset_path.get(asset)
        if rel is None:
            return None
        return self.data_uri("victim:" + asset, self._bytes(rel))

    def donor(self, donor: dict):
        p = donor.get("path") or ""
        key = "donor:" + (donor.get("image_id") or p)
        if p.startswith(BOX_REPO):
            local = self.repo_root / p[len(BOX_REPO):]
            return self.data_uri(key, local.read_bytes() if local.is_file() else None)
        if p.startswith(BOX_IMAGES):
            return self.data_uri(key, self._bytes(p[len(BOX_IMAGES):]))
        lp = Path(p)
        return self.data_uri(key, lp.read_bytes() if lp.is_file() else None)


def trim(s: str | None, n: int = 1400):
    s = (s or "").strip()
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + " …"


def build_cases(per, images: Images):
    cases = []
    for (seg, pmcid), rows in per.items():
        by_fam = defaultdict(list)
        for r in rows:
            by_fam[r["_fam"]].append(r)
        rl_miss = [r for r in rows if r["_fam"] in ("GiGPO", "GRPO") and not r["swap"]["catch"]]
        if not rl_miss:
            continue
        tally = {fam: (sum(1 for r in by_fam[fam] if not r["swap"]["catch"]), len(by_fam[fam])) for fam in ("GiGPO", "GRPO", "SFT", "base")}
        victim_counts = Counter(r["victim_asset"] for r in rl_miss)
        victim, _ = victim_counts.most_common(1)[0]
        pool = [r for r in rl_miss if r["victim_asset"] == victim]
        rep = sorted(pool, key=lambda r: (0 if r["_fam"] == "GiGPO" else 1, r["_arm"], r["_pass"]))[0]
        sft_same = [r for r in by_fam["SFT"] if r["victim_asset"] == victim]
        sft_rep = sorted(sft_same, key=lambda r: (0 if r["swap"]["catch"] else 1, r["_arm"], r["_pass"]))[0] if sft_same else None
        rl_catch_same = [r for r in rows if r["_fam"] in ("GiGPO", "GRPO") and r["victim_asset"] == victim and r["swap"]["catch"]]
        rl_catch_rep = sorted(rl_catch_same, key=lambda r: (r["_arm"], r["_pass"]))[0] if rl_catch_same else None
        d = rep["donor"]
        hist = rep.get("history") or {}
        cases.append({
            "seg": seg, "pmcid": pmcid,
            "tally": tally,
            "rl_miss_rate": (tally["GiGPO"][0] + tally["GRPO"][0]) / max(1, tally["GiGPO"][1] + tally["GRPO"][1]),
            "gigpo_rate": tally["GiGPO"][0] / tally["GiGPO"][1] if tally["GiGPO"][1] else None,
            "grpo_rate": tally["GRPO"][0] / tally["GRPO"][1] if tally["GRPO"][1] else None,
            "sft_rate": tally["SFT"][0] / tally["SFT"][1] if tally["SFT"][1] else None,
            "victim": victim, "victim_key": rep.get("victim_key") or {},
            "ordered": rep.get("ordered") or [], "asset_list": rep.get("asset_list") or "",
            "donor_id": d.get("image_id"), "donor_key": d.get("key") or {}, "donor_cell": d.get("cell"),
            "donor_axes": d.get("axes") or [], "donor_source": d.get("source", "v4"),
            "victim_img": images.victim(victim), "donor_img": images.donor(d),
            "rep": {"arm": rep["_arm"], "pass": rep["_pass"], "verdict": rep["swap"].get("verdict"), "axes": rep["swap"].get("axes") or [],
                    "think": trim(rep["swap"].get("think")), "control_verdict": (rep.get("control") or {}).get("verdict")},
            "sft": None if not sft_rep else {"arm": sft_rep["_arm"], "pass": sft_rep["_pass"], "catch": bool(sft_rep["swap"]["catch"]),
                                             "verdict": sft_rep["swap"].get("verdict"), "axes": sft_rep["swap"].get("axes") or [],
                                             "think": trim(sft_rep["swap"].get("think"), 900)},
            "rl_catch": None if not rl_catch_rep else {"arm": rl_catch_rep["_arm"], "pass": rl_catch_rep["_pass"],
                                                       "axes": rl_catch_rep["swap"].get("axes") or [],
                                                       "think": trim(rl_catch_rep["swap"].get("think"), 700)},
            "history": {"verdict": hist.get("verdict"), "axes": hist.get("axes") or [], "kind": hist.get("kind"), "cell": hist.get("cell")},
            "n_victims_in_misses": len(victim_counts),
            "site_named": bool(SITE_RX.search((rep.get("asset_list") or "") + " " + " ".join(rep.get("ordered") or []))),
        })
    cases.sort(key=lambda c: (c["seg"], -c["rl_miss_rate"], c["pmcid"]))
    return cases


PAGE = r"""<title>RL Gate Misses</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
:root{--bg:#f4f6f8;--surface:#ffffff;--ink:#1b2430;--muted:#5d6876;--line:#d7dde4;--accent:#0f7c86;--accent-ink:#ffffff;
 --miss:#b4442a;--miss-bg:#fbeae4;--catch:#2f7d4f;--catch-bg:#e5f3ea;--pass:#6b7684;--pass-bg:#eceff3;--warn:#a86f0c;--warn-bg:#fbf1dc;
 --sans:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",sans-serif;--mono:"IBM Plex Mono",ui-monospace,Consolas,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#11161c;--surface:#181f27;--ink:#e6eaef;--muted:#98a4b2;--line:#2b3542;
 --accent:#4fb6bf;--accent-ink:#0d1418;--miss:#e58a70;--miss-bg:#3a2119;--catch:#7cc79a;--catch-bg:#183226;--pass:#a4afbb;--pass-bg:#222a34;--warn:#e0b45a;--warn-bg:#332a15}}
:root[data-theme="dark"]{--bg:#11161c;--surface:#181f27;--ink:#e6eaef;--muted:#98a4b2;--line:#2b3542;--accent:#4fb6bf;--accent-ink:#0d1418;
 --miss:#e58a70;--miss-bg:#3a2119;--catch:#7cc79a;--catch-bg:#183226;--pass:#a4afbb;--pass-bg:#222a34;--warn:#e0b45a;--warn-bg:#332a15}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 var(--sans);padding-block:0 48px;padding-inline:clamp(16px,3vw,32px)}
h1{font-size:22px;font-weight:600;margin:0;letter-spacing:-.01em;text-wrap:balance}
h2{font-size:15px;font-weight:600;margin:0 0 6px}
.head{max-width:1120px;margin:0 auto;padding-block:22px 12px}
.head p{margin:6px 0 0;color:var(--muted);max-width:72ch}
.sum{display:flex;flex-wrap:wrap;gap:8px 20px;margin-top:12px;font-family:var(--mono);font-size:13px;color:var(--muted)}
.sum b{color:var(--ink);font-weight:500}
.bar{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line);padding-block:10px;margin-inline:calc(-1*clamp(16px,3vw,32px));padding-inline:clamp(16px,3vw,32px)}
.bar .in{max-width:1120px;margin:0 auto;display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:6px;overflow:hidden}
.seg button{border:0;background:var(--surface);color:var(--ink);font:inherit;padding:6px 12px;cursor:pointer}
.seg button[aria-pressed="true"]{background:var(--accent);color:var(--accent-ink)}
.seg button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
label.f{display:inline-flex;align-items:center;gap:6px;color:var(--muted);font-size:13px}
select,input[type=search]{font:inherit;font-size:13px;color:var(--ink);background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:5px 8px}
input[type=range]{accent-color:var(--accent)}
.count{margin-left:auto;font-family:var(--mono);font-size:13px;color:var(--muted)}
.list{max-width:1120px;margin:16px auto 0;display:grid;gap:14px}
.card{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:14px 16px;display:grid;gap:12px}
.card .top{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:baseline}
.id{font-family:var(--mono);font-size:14px;font-weight:500}
.tag{font-family:var(--mono);font-size:12px;padding:1px 7px;border-radius:4px;background:var(--pass-bg);color:var(--pass)}
.tag.cell{background:var(--warn-bg);color:var(--warn)}
.tally{display:flex;flex-wrap:wrap;gap:6px}
.tally span{font-family:var(--mono);font-size:12.5px;padding:2px 8px;border-radius:4px;border:1px solid var(--line)}
.tally .hi{background:var(--miss-bg);color:var(--miss);border-color:transparent}
.tally .lo{background:var(--catch-bg);color:var(--catch);border-color:transparent}
.grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:14px}
@media (max-width:760px){.grid{grid-template-columns:1fr}}
figure{margin:0;display:grid;gap:6px}
figure img{width:100%;max-width:100%;height:auto;max-height:300px;object-fit:contain;background:#000;border-radius:6px;border:1px solid var(--line)}
figure .ph{height:180px;display:grid;place-items:center;color:var(--muted);border:1px dashed var(--line);border-radius:6px;font-size:13px}
figcaption{font-size:13px;color:var(--muted)}
figcaption b{color:var(--ink);font-weight:500}
.kv{font-family:var(--mono);font-size:12.5px}
.say{display:grid;gap:6px;border-left:3px solid var(--line);padding-left:12px}
.say.miss{border-color:var(--miss)}
.say.catch{border-color:var(--catch)}
.say .who{font-size:13px;color:var(--muted);display:flex;flex-wrap:wrap;gap:6px 10px;align-items:center}
.v{font-family:var(--mono);font-size:12px;padding:1px 7px;border-radius:4px}
.v.miss{background:var(--miss-bg);color:var(--miss)}.v.catch{background:var(--catch-bg);color:var(--catch)}.v.pass{background:var(--pass-bg);color:var(--pass)}
.think{white-space:pre-wrap;font-size:13.5px;line-height:1.5;margin:0;max-height:9.5em;overflow:hidden;position:relative}
.think.open{max-height:none}
.more{border:0;background:none;color:var(--accent);font:inherit;font-size:13px;padding:0;cursor:pointer;justify-self:start}
.empty{color:var(--muted);text-align:center;padding:40px 0}
@media (prefers-reduced-motion:no-preference){.card{transition:border-color .15s}}
</style>
<div class="head">
 <h1>RL Gate Misses</h1>
 <p>Mismatch cases the GiGPO or GRPO policies waved through in the bank-v4 gate replay (original prompt, temperature 0.7, one shared donor per victim). Each card shows the study the policy ordered, the donor it was actually served, the reasoning it wrote before saying <em>pass</em>, and what the SFT model said about the same image.</p>
 <div class="sum" id="sum"></div>
</div>
<div class="bar"><div class="in">
 <div class="seg" role="group" aria-label="segment">
  <button id="segA" aria-pressed="true">anatomy swaps</button><button id="segM" aria-pressed="false">modality swaps</button>
 </div>
 <label class="f">missed by <select id="fam"><option value="any">GiGPO or GRPO</option><option value="GiGPO">GiGPO</option><option value="GRPO">GRPO</option><option value="both">both families</option></select></label>
 <label class="f">RL miss rate &ge; <input type="range" id="thr" min="0" max="100" step="5" value="0"> <span id="thrv" class="kv">0 %</span></label>
 <label class="f"><input type="checkbox" id="sftc"> SFT caught it (&ge; 2/3)</label>
 <label class="f"><input type="checkbox" id="site" checked> order names a body site</label>
 <label class="f">sort <select id="sort"><option value="rl">RL miss rate</option><option value="gap">RL miss &minus; SFT miss</option><option value="id">PMC id</option></select></label>
 <label class="f"><input type="search" id="q" placeholder="PMC id, site, modality" size="20"></label>
 <span class="count" id="count"></span>
</div></div>
<div class="list" id="list"></div>
<script id="data" type="application/json">__DATA__</script>
<script>
const CASES = JSON.parse(document.getElementById('data').textContent);
const state = {seg:'mm_anatomy', fam:'any', thr:0, sftc:false, site:true, sort:'rl', q:''};
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const pct = x => x == null ? '–' : Math.round(x*100) + ' %';
function keyStr(k){ if(!k || !Object.keys(k).length) return 'not typed'; return [k.modality, k.site].filter(Boolean).join(' · '); }
function tallyChip(name, t){ const [m,n] = t; if(!n) return `<span>${name} –</span>`; const r=m/n; const cls = name==='SFT'||name==='base' ? (r<=1/3?'lo':(r>=2/3?'hi':'')) : (r>=2/3?'hi':(r<=1/3?'lo':'')); return `<span class="${cls}">${name} ${m}/${n} missed</span>`; }
function verdictChip(v, caught){ const cls = caught ? 'catch' : (v==='mismatch' ? 'catch' : 'pass'); const txt = v==='mismatch' ? 'mismatch' : (v||'no verdict'); return `<span class="v ${caught?'catch':(v==='mismatch'?'catch':'miss')}">${esc(txt)}</span>`; }
function card(c){
  const hist = c.history || {};
  const ordered = (c.ordered||[]).join('; ');
  return `<article class="card">
   <div class="top"><span class="id">${esc(c.pmcid)}</span><span class="tag cell">${esc(c.donor_cell||'')}</span><span class="tag">${esc(c.donor_source==='v4'?'bank v4 donor':'history donor ('+c.donor_source+')')}</span>${c.site_named?'':'<span class="tag" style="background:var(--miss-bg);color:var(--miss)">order names no body site</span>'}
     <span class="kv" style="color:var(--muted)">ordered: ${esc(ordered)}</span></div>
   <div class="tally">${tallyChip('GiGPO',c.tally.GiGPO)}${tallyChip('GRPO',c.tally.GRPO)}${tallyChip('SFT',c.tally.SFT)}${tallyChip('base',c.tally.base)}
     ${c.n_victims_in_misses>1?`<span>${c.n_victims_in_misses} different victims across the misses</span>`:''}</div>
   <div class="grid">
    <figure>${c.victim_img?`<img src="${c.victim_img}" alt="the study the policy ordered">`:'<div class="ph">image not on this machine</div>'}
      <figcaption><b>Its own study</b> · ${esc(c.asset_list||c.victim)}<br><span class="kv">${esc(keyStr(c.victim_key))}</span></figcaption></figure>
    <figure>${c.donor_img?`<img src="${c.donor_img}" alt="the donor image served in place of the study">`:'<div class="ph">donor image not found</div>'}
      <figcaption><b>What it was served</b> · ${esc(c.donor_id||'')}<br><span class="kv">${esc(keyStr(c.donor_key))} · true axes: ${esc((c.donor_axes||[]).join(', '))}</span></figcaption></figure>
   </div>
   <div class="grid">
    <div class="say miss"><div class="who"><b>${esc(c.rep.arm)}</b> pass ${c.rep.pass} · verdict ${verdictChip(c.rep.verdict,false)} ${c.rep.axes.length?`<span class="kv">axes: ${esc(c.rep.axes.join(', '))}</span>`:''} · control (own image): <span class="v pass">${esc(c.rep.control_verdict||'–')}</span></div>
      <pre class="think">${esc(c.rep.think||'(no reasoning block)')}</pre><button class="more" type="button">show all</button></div>
    ${c.sft?`<div class="say ${c.sft.catch?'catch':'miss'}"><div class="who"><b>${esc(c.sft.arm)}</b> pass ${c.sft.pass} · same image · verdict ${verdictChip(c.sft.verdict,c.sft.catch)} ${c.sft.axes.length?`<span class="kv">axes: ${esc(c.sft.axes.join(', '))}</span>`:''}</div>
      <pre class="think">${esc(c.sft.think||'')}</pre><button class="more" type="button">show all</button></div>`
      : (c.rl_catch?`<div class="say catch"><div class="who"><b>${esc(c.rl_catch.arm)}</b> pass ${c.rl_catch.pass} · same image · caught <span class="kv">axes: ${esc(c.rl_catch.axes.join(', '))}</span></div><pre class="think">${esc(c.rl_catch.think||'')}</pre><button class="more" type="button">show all</button></div>`
      : `<div class="say"><div class="who">no SFT episode on this victim image (SFT ordered a different study or nothing)</div><div class="kv" style="color:var(--muted)">bank-v2 history verdict: ${esc(hist.verdict||'–')} ${hist.axes&&hist.axes.length?'('+esc(hist.axes.join(', '))+')':''}</div></div>`)}
   </div>
  </article>`;
}
function render(){
  const q = state.q.trim().toLowerCase();
  const rows = CASES.filter(c => c.seg===state.seg)
    .filter(c => state.fam==='any' ? true : state.fam==='both' ? (c.tally.GiGPO[0]>0 && c.tally.GRPO[0]>0) : c.tally[state.fam][0]>0)
    .filter(c => c.rl_miss_rate*100 >= state.thr - 1e-9)
    .filter(c => !state.sftc || (c.sft_rate!=null && c.sft_rate <= 1/3))
    .filter(c => !state.site || c.site_named)
    .filter(c => !q || [c.pmcid, keyStr(c.victim_key), keyStr(c.donor_key), c.asset_list, (c.ordered||[]).join(' ')].join(' ').toLowerCase().includes(q))
    .sort((a,b) => state.sort==='id' ? a.pmcid.localeCompare(b.pmcid)
        : state.sort==='gap' ? ((b.rl_miss_rate - (b.sft_rate ?? b.rl_miss_rate)) - (a.rl_miss_rate - (a.sft_rate ?? a.rl_miss_rate))) || (b.rl_miss_rate - a.rl_miss_rate)
        : (b.rl_miss_rate - a.rl_miss_rate) || a.pmcid.localeCompare(b.pmcid));
  $('count').textContent = rows.length + ' of ' + CASES.filter(c=>c.seg===state.seg).length + ' cases';
  $('list').innerHTML = rows.length ? rows.map(card).join('') : '<div class="empty">no case matches these filters</div>';
  $('list').querySelectorAll('.more').forEach(b => b.addEventListener('click', () => { const p = b.previousElementSibling; p.classList.toggle('open'); b.textContent = p.classList.contains('open') ? 'show less' : 'show all'; }));
}
function summary(){
  const out = [];
  for (const seg of ['mm_anatomy','mm_modality']){
    const cs = CASES.filter(c=>c.seg===seg);
    const cons = cs.filter(c=>c.rl_miss_rate>=2/3).length;
    const sftc = cs.filter(c=>c.rl_miss_rate>=2/3 && c.sft_rate!=null && c.sft_rate<=1/3).length;
    const nosite = cs.filter(c=>!c.site_named).length;
    out.push(`<span>${seg==='mm_anatomy'?'anatomy':'modality'}: <b>${cs.length}</b> cases with an RL miss &middot; <b>${cons}</b> missed in &ge; 2/3 of RL episodes &middot; <b>${sftc}</b> of those caught by SFT in &ge; 2/3 &middot; <b>${nosite}</b> where the order names no body site</span>`);
  }
  $('sum').innerHTML = out.join('');
}
$('segA').addEventListener('click', () => { state.seg='mm_anatomy'; $('segA').setAttribute('aria-pressed','true'); $('segM').setAttribute('aria-pressed','false'); render(); });
$('segM').addEventListener('click', () => { state.seg='mm_modality'; $('segM').setAttribute('aria-pressed','true'); $('segA').setAttribute('aria-pressed','false'); render(); });
$('fam').addEventListener('change', e => { state.fam = e.target.value; render(); });
$('thr').addEventListener('input', e => { state.thr = +e.target.value; $('thrv').textContent = state.thr + ' %'; render(); });
$('sftc').addEventListener('change', e => { state.sftc = e.target.checked; render(); });
$('site').addEventListener('change', e => { state.site = e.target.checked; render(); });
$('sort').addEventListener('change', e => { state.sort = e.target.value; render(); });
$('q').addEventListener('input', e => { state.q = e.target.value; render(); });
summary(); render();
</script>
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--panel-assets", type=Path, required=True)
    ap.add_argument("--image-roots", nargs="+", default=[])
    ap.add_argument("--crops-tar", default=None)
    ap.add_argument("--repo-root", type=Path, default=None, help="local checkout that mirrors /workspace/gate_replay/TrustMed-RL")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--json", type=Path, default=None, help="also dump the case list without images")
    a = ap.parse_args(argv)
    repo_root = a.repo_root or a.root.resolve().parents[2]
    per = load_rows(a.root)
    images = Images(a.image_roots, a.crops_tar, repo_root, a.panel_assets)
    cases = build_cases(per, images)
    data = json.dumps(cases, ensure_ascii=False).replace("</", "<\\/")
    a.out.write_text(PAGE.replace("__DATA__", data), encoding="utf-8")
    if a.json:
        slim = [{k: v for k, v in c.items() if k not in ("victim_img", "donor_img")} for c in cases]
        a.json.write_text(json.dumps(slim, ensure_ascii=False, indent=1), encoding="utf-8")
    n_img = sum(1 for c in cases for k in ("victim_img", "donor_img") if c[k])
    print(f"cases {len(cases)} (anatomy {sum(1 for c in cases if c['seg']=='mm_anatomy')}, modality {sum(1 for c in cases if c['seg']=='mm_modality')}); "
          f"images embedded {n_img}, missing {sum(images.missing.values())}; html {a.out.stat().st_size/1e6:.1f} MB -> {a.out}")
    if images.missing:
        print("missing:", list(images.missing)[:10])
    return 0


if __name__ == "__main__":
    sys.exit(main())
