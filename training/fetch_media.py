"""The public videos behind the training records: where an annotation's video is, its duration, and the downloads.

packages  Downloads the archive packages from Hugging Face and unpacks each archive under <media>/<org>_<repo>/x/:
          LLaVA-Video-178K (the 30-60 s, 1-2 min and 2-3 min youtube, academic and activitynetqa videos), TimeLens-100K
          (video_shards), VideoMind-Dataset (activitynet, didemo, qvhighlights, tacos, youcook2), Video-o3-Selfbuilt,
          ViSpeak-Instruct (self_collected_data) and FunQA (raw). Several TB; the selection rule needs them unpacked.
          --only <jsonl> ...: only the packages and package folders that the listed records' videos (repo, file) are in.
files     Fetches the selected records' videos from the per-file sources to their local paths: OneStreamer-Core-SourceVideo
          (each video read out of its tar part with one HTTP range request; tar header and SHA-256 checked against the
          manifest), COIN_Dataset and EgoExoLearn (one file each, SHA-256 checked against the repository's LFS record).
locate    Adds the video (media, video) to records that name it by package and file (repo, file, offset; the shipped
          data/train files), for prepare_frames.py.

Resolver (used by the selection scripts) maps an annotation to its video: OneStreamer-Core records by the Core manifests'
hf_video_path; the other records by their video's name in the packages of their source (SOURCES, first match in that
order), a "<name>-<a>s_<b>s" clip as <name> from second a, a name without a file of its own by the first file "<name>-*".
duration() reads the container header (MP4: the video track's mdhd, else mvhd; AVI: the video stream header, else avih;
Matroska: Segment Info), from the local file or by HTTP range requests. Resolver.locate() finds a named file: a Core
video by its tar member, a COIN or EgoExoLearn video by its repository path, an unpacked video by its file name (the
candidate sharing the longest path suffix with the given path).
usage: python training/fetch_media.py packages --media <dir> [--only <jsonl> ...]
       python training/fetch_media.py files --media <dir> --records <selected jsonl> [--workers 16]
       python training/fetch_media.py locate --media <dir> --records <jsonl> --out <jsonl>
"""
import argparse
import collections
import concurrent.futures as cf
import fnmatch
import glob
import hashlib
import json
import os
import re
import shlex
import struct
import subprocess
import time
import urllib.request

HF = "https://huggingface.co/datasets"
CORE = "yyd7/OneStreamer-Core-SourceVideo"
LLAVA, TIMELENS, VIDEOMIND = "lmms-lab/LLaVA-Video-178K", "TencentARC/TimeLens-100K", "yeliudev/VideoMind-Dataset"
VIDEO_O3, COIN, EGOEXO = "ZZQ987/Video-o3-Selfbuilt", "ttyue/COIN_Dataset", "hyf015/EgoExoLearn"
VISPEAK, FUNQA = "fushh7/ViSpeak-Instruct", "fesvhtr/FunQA"
ARCHIVES = {                                     # repo -> the archives to download and unpack
    LLAVA: [f"{d}_{k}/*_videos_*.tar.gz" for d in ("30_60_s", "1_2_m", "2_3_m") for k in ("youtube_v0_1", "academic_v0_1", "activitynetqa")],
    TIMELENS: ["video_shards/*/*.tar.gz"],
    VIDEOMIND: [f"{d}/videos.tar.gz*" for d in ("activitynet", "didemo", "qvhighlights", "tacos", "youcook2")],
    VIDEO_O3: ["Video_o3_Selfbuilt.tar.part-*"],
    VISPEAK: ["self_collected_data/*.zip"],
    FUNQA: ["raw/train.zip", "raw/val.zip", "raw/test.zip"],
}
PER_FILE = {COIN: "videos", EGOEXO: ""}          # repo -> folder listed for single-file downloads
SOURCES = {                                       # an annotation's "source" -> the packages searched, in order
    "LLaVA_Video": [LLAVA], "ActivityNet": [LLAVA, VIDEOMIND], "DiDeMo": [TIMELENS, VIDEOMIND], "QuerYD": [TIMELENS],
    "QVHighlights": [VIDEOMIND], "TACoS": [VIDEOMIND], "YouCook2": [VIDEOMIND], "COIN": [COIN], "JoyVL": [TIMELENS],
    "YouTube-Collected": [VIDEO_O3], "EgoExoLearn": [EGOEXO], "ViSpeak-Instruct": [VISPEAK], "FunQA": [FUNQA],
}
VIDEO_EXT = (".mp4", ".avi", ".mkv", ".webm", ".mov")
HEAD = 65536


def local_dir(media, repo):
    return os.path.join(media, repo.replace("/", "_"))


def http(url, lo=None, hi=None, tries=6):
    headers = {"Range": f"bytes={lo}-{hi}"} if lo is not None else {}
    if os.environ.get("HF_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120).read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 ** k)


# ---- container durations ----------------------------------------------------------------------------------------------

def _boxes(buf, off, end):
    """(type, start, header length, size) of the MP4 boxes in buf[off:end] (size may run past the buffer)."""
    while off + 8 <= end:
        size, typ = struct.unpack(">I4s", buf[off:off + 8])
        hl = 8
        if size == 1:
            if off + 16 > end:
                return
            size, hl = struct.unpack(">Q", buf[off + 8:off + 16])[0], 16
        elif size == 0:
            size = None
        yield typ.decode("latin1"), off, hl, size
        if size is None or size < hl:
            return
        off += size


def _mdhd(buf, s, h):
    v, p = buf[s + h], s + h + 4
    ts, du = struct.unpack(">IQ", buf[p + 16:p + 28]) if v == 1 else struct.unpack(">II", buf[p + 8:p + 16])
    return du / ts if ts else None


def _mp4(buf):
    out = {}
    for typ, s, hl, size in _boxes(buf, 0, len(buf)):
        if typ != "moov":
            continue
        end = min(len(buf), s + (size or len(buf)))
        for t2, s2, h2, z2 in _boxes(buf, s + hl, end):
            if t2 == "mvhd" and s2 + h2 + 32 <= len(buf):
                d = _mdhd(buf, s2, h2)
                if d:
                    out.setdefault("mvhd", d)
            if t2 == "trak":
                for t3, s3, h3, z3 in _boxes(buf, s2 + h2, min(len(buf), s2 + (z2 or len(buf)))):
                    if t3 != "mdia":
                        continue
                    dur = hdl = None
                    for t4, s4, h4, z4 in _boxes(buf, s3 + h3, min(len(buf), s3 + (z3 or len(buf)))):
                        if t4 == "mdhd" and s4 + h4 + 32 <= len(buf):
                            dur = _mdhd(buf, s4, h4)
                        if t4 == "hdlr" and s4 + h4 + 12 <= len(buf):
                            hdl = buf[s4 + h4 + 8:s4 + h4 + 12].decode("latin1")
                    if hdl == "vide" and dur:
                        out.setdefault("vide", dur)
        break
    return out.get("vide") or out.get("mvhd")


def _mp4_moov_offset(buf, size):
    """The moov box's offset when it is not in buf (it follows the media data), or None."""
    off = 0
    for typ, s, hl, n in _boxes(buf, 0, len(buf)):
        if typ == "moov":
            return None
        off = s + (n or size)
    return off if off + 8 <= size else None


def _avi(buf):
    if buf[:4] != b"RIFF" or buf[8:12] != b"AVI ":
        return None
    i, best = buf.find(b"avih"), None
    if i >= 0 and i + 28 <= len(buf):
        us, _, _, _, frames = struct.unpack("<IIIII", buf[i + 8:i + 28])
        if us and frames:
            best = frames * us / 1e6
    j = 0
    while True:
        j = buf.find(b"strh", j)
        if j < 0 or j + 44 > len(buf):
            break
        if buf[j + 8:j + 12] == b"vids":
            scale, rate, _, length = struct.unpack("<IIII", buf[j + 28:j + 44])
            if rate and length:
                return length * scale / rate
        j += 4
    i = buf.find(b"dmlh")
    if i >= 0 and i + 12 <= len(buf) and best:
        total = struct.unpack("<I", buf[i + 8:i + 12])[0]
        us = struct.unpack("<I", buf[buf.find(b"avih") + 8:buf.find(b"avih") + 12])[0]
        if total and us:
            return total * us / 1e6
    return best


def _vint(buf, p, mask=True):
    b, n = buf[p], 1
    while n <= 8 and not (b & (0x80 >> (n - 1))):
        n += 1
    if n > 8:
        raise ValueError("bad vint")
    v = b & ((0xFF >> n) if mask else 0xFF)
    for k in range(1, n):
        v = (v << 8) | buf[p + k]
    return v, n


def _mkv(buf):
    if buf[:4] != b"\x1a\x45\xdf\xa3":
        return None
    p, scale, dur = 0, 1_000_000, None
    try:
        while p < len(buf) - 8:
            eid, n = _vint(buf, p, mask=False)
            size, m = _vint(buf, p + n)
            q = p + n + m
            if eid in (0x18538067, 0x1549A966):          # Segment, Info: descend
                p = q
                continue
            if eid == 0x2AD7B1:
                scale = int.from_bytes(buf[q:q + size], "big")
            elif eid == 0x4489:
                dur = struct.unpack(">f" if size == 4 else ">d", buf[q:q + size])[0]
            p = q + size
            if dur is not None and scale:
                break
    except (ValueError, IndexError, struct.error):
        pass
    return dur * scale / 1e9 if dur else None


def duration(video):
    """Seconds (3 decimals) from the container header of a resolved video (Resolver.resolve), or None."""
    if os.path.exists(video["path"]):
        size = os.path.getsize(video["path"])
        f = open(video["path"], "rb")

        def read(off, n):
            f.seek(off)
            return f.read(n)
    elif video.get("url"):
        size, start = video["bytes"], video["start"]

        def read(off, n):
            return http(video["url"], start + off, start + min(off + n, size) - 1)
    else:
        return None
    buf = read(0, min(size, HEAD))
    d = _avi(buf) or _mkv(buf) or _mp4(buf)
    if d is None:
        nxt = _mp4_moov_offset(buf, size)
        if nxt is not None:
            d = _mp4(read(nxt, min(HEAD, size - nxt)))
    return round(d, 3) if d else None


# ---- where an annotation's video is -------------------------------------------------------------------------------------

class Resolver:
    def __init__(self, media):
        self.media, self._core, self._files, self._names = media, None, {}, {}

    def core(self):
        """hf_video_path and member name -> the video's tar part, data offset, size, SHA-256 and member (Core manifests)."""
        if self._core is None:
            from huggingface_hub import HfApi, hf_hub_download
            self._core = {}
            parts = sorted(f.path for f in HfApi().list_repo_tree(CORE, repo_type="dataset", recursive=True)
                           if f.path.endswith(".manifest.json"))
            for mp in parts:
                off = 0                                     # members lie in manifest order, each a 512-byte header + data
                for a in json.load(open(hf_hub_download(CORE, mp, repo_type="dataset")))["assets"]:
                    c = dict(archive=a["archive_path"], start=off + 512, bytes=a["bytes"], sha256=a["sha256"], member=a["archive_member"])
                    self._core[a["hf_video_path"]] = self._core["member:" + a["archive_member"]] = c
                    off += 512 + (a["bytes"] + 511) // 512 * 512
        return self._core

    def files(self, repo):
        """(path in the package, size, SHA-256 or None) of every video file, sorted: listed on Hugging Face for the per-file
        sources, found on disk for the unpacked packages."""
        if repo not in self._files:
            if repo in PER_FILE:
                from huggingface_hub import HfApi
                found = HfApi().list_repo_tree(repo, path_in_repo=PER_FILE[repo] or None, repo_type="dataset", recursive=True)
                rows = [(f.path, getattr(f, "size", None), getattr(getattr(f, "lfs", None), "sha256", None))
                        for f in found if f.path.lower().endswith(VIDEO_EXT)]
            else:
                root = local_dir(self.media, repo)
                rows = [(os.path.relpath(os.path.join(d, n), root), None, None) for d, _, fs in os.walk(root)
                        for n in fs if n.lower().endswith(VIDEO_EXT)]
            self._files[repo] = sorted(rows)
        return self._files[repo]

    def names(self, repo):
        """Video file stem -> (path in the package, size, SHA-256 or None), first path in sorted order."""
        if repo not in self._names:
            idx = {}
            for path, size, sha in self.files(repo):
                idx.setdefault(os.path.splitext(os.path.basename(path))[0], (path, size, sha))
            self._names[repo] = idx
        return self._names[repo]

    def _video(self, repo, path, size, sha, offset):
        out = dict(path=os.path.join(local_dir(self.media, repo), path), offset=offset)
        if repo in PER_FILE:
            out.update(url=f"{HF}/{repo}/resolve/main/{path}", start=0, bytes=size, sha256=sha)
        return out

    def _core_video(self, c):
        return dict(path=os.path.join(local_dir(self.media, CORE), c["member"]), offset=0.0,
                    url=f"{HF}/{CORE}/resolve/main/{c['archive']}", **{k: c[k] for k in ("start", "bytes", "sha256", "member")})

    def locate(self, repo, file, offset):
        """The video a shipped record names (see the module docstring), or None."""
        if repo == CORE:
            c = self.core().get("member:" + file)
            return None if c is None else dict(self._core_video(c), offset=offset)
        parts = file.split("/")
        best, score = None, 0
        for path, size, sha in self.files(repo):
            p = path.split("/")
            if p[-1] != parts[-1]:
                continue
            n = next((k for k in range(1, min(len(p), len(parts)) + 1) if p[-k] != parts[-k]), min(len(p), len(parts)) + 1) - 1
            if n > score:
                best, score = (path, size, sha), n
        return None if best is None else self._video(repo, *best, offset)

    def resolve(self, rec):
        """dict(path=local path, offset=media offset in s[, url, start, bytes, sha256, member for a per-file download]), or None."""
        if rec["ref"].split("/")[1] == "OneStreamer-Core":
            c = self.core().get(rec.get("video_path"))
            return None if c is None else self._core_video(c)
        name = rec.get("video_name") or os.path.basename((rec.get("video_path") or "").rstrip("/"))
        stem = name.rsplit(".", 1)[0] if name.lower().endswith(VIDEO_EXT) else name
        keys = [(stem, 0.0)]
        m = re.match(r"^(.*)-(\d+)s_(\d+)s$", stem)        # a clip of a longer video
        if m:
            keys.append((m.group(1), float(m.group(2))))
        for repo in SOURCES.get(rec.get("source"), []):
            idx = self.names(repo)
            hit = next(((idx[k], off) for k, off in keys if k in idx), None)
            if hit is None and stem:
                pre = sorted(k for k in idx if k.startswith(stem + "-"))
                hit = (idx[pre[0]], 0.0) if pre else None
            if hit is None:
                continue
            (path, size, sha), off = hit
            return self._video(repo, path, size, sha, off)
        return None


# ---- downloads ----------------------------------------------------------------------------------------------------------

def needed(repo, patterns, files):
    """The patterns whose folder holds one of files (all of them when no folder matches); none without files."""
    def holds(pattern):
        d = os.path.dirname(pattern)
        return not d or any(fnmatch.fnmatch("/".join(f.split("/")[:d.count("/") + 1]), d) for f in files)
    return ([p for p in patterns if holds(p)] or patterns) if files else []


def packages(args):
    from huggingface_hub import snapshot_download
    only = collections.defaultdict(list)
    for f in args.only or []:
        for line in open(f):
            r = json.loads(line)
            only[r["repo"]].append(r["file"])
    for repo, patterns in ARCHIVES.items():
        if args.only:
            patterns = needed(repo, patterns, only[repo])
            if not patterns:
                continue
        dl = os.path.join(args.media, "downloads", repo.replace("/", "_"))
        snapshot_download(repo, repo_type="dataset", allow_patterns=patterns, local_dir=dl, max_workers=8)
        groups = collections.defaultdict(list)            # split archives (x.tar.gz.00, x.tar.part-00) unpack as one
        for f in sorted(p for pat in patterns for p in glob.glob(os.path.join(dl, pat))):
            groups[re.sub(r"(\.\d\d|\.part-\d+)$", "", f)].append(f)
        for base, parts in sorted(groups.items()):
            dest = os.path.join(local_dir(args.media, repo), "x", os.path.dirname(os.path.relpath(base, dl)))
            done = os.path.join(dest, "." + os.path.basename(base) + ".unpacked")
            if os.path.exists(done):
                continue
            os.makedirs(dest, exist_ok=True)
            cat = "cat " + " ".join(shlex.quote(p) for p in parts)
            if base.endswith(".zip"):
                cmd = f"unzip -q -o {shlex.quote(parts[0])} -d {shlex.quote(dest)}"
            else:
                cmd = f"{cat} | tar x{'z' if base.endswith(('.gz', '.tgz')) else ''}f - -C {shlex.quote(dest)}"
            subprocess.run(cmd, shell=True, check=True)
            open(done, "w").close()
            print("unpacked", base, "->", dest, flush=True)


def fetch(v):
    if os.path.exists(v["path"]) and os.path.getsize(v["path"]) == v["bytes"]:
        return "kept"
    if v.get("member"):                                     # a Core video: its tar header, then its bytes
        buf = http(v["url"], v["start"] - 512, v["start"] + v["bytes"] - 1)
        name = buf[:100].rstrip(b"\0").decode(errors="replace")
        size = int(buf[124:136].rstrip(b"\0 ").decode() or "0", 8)
        if name != v["member"] or size != v["bytes"]:
            raise RuntimeError(f"tar header mismatch for {v['member']}: {name} {size}")
        buf = buf[512:]
    else:
        buf = http(v["url"])
    if len(buf) != v["bytes"] or (v.get("sha256") and hashlib.sha256(buf).hexdigest() != v["sha256"]):
        raise RuntimeError(f"size or SHA-256 mismatch: {v['path']}")
    os.makedirs(os.path.dirname(v["path"]), exist_ok=True)
    with open(v["path"] + ".part", "wb") as fo:
        fo.write(buf)
    os.replace(v["path"] + ".part", v["path"])
    return "fetched"


def locate(args):
    resolver, out, missing = Resolver(args.media), [], []
    for line in open(args.records):
        r = json.loads(line)
        v = resolver.locate(r["repo"], r["file"], float(r.get("offset") or 0.0))
        if v is None:
            missing.append(r["ref"])
            continue
        out.append(dict(r, media=v["path"], offset=v["offset"], video=v))
    with open(args.out, "w") as fo:
        fo.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in out)
    print(f"locate: {len(out)} records -> {args.out}; not found: {len(missing)} {missing[:3]}")


def files(args):
    todo = {}
    for line in open(args.records):
        v = json.loads(line).get("video") or {}
        if v.get("url"):
            todo[v["path"]] = v
    stat = collections.Counter()
    with cf.ThreadPoolExecutor(args.workers) as ex:
        futures = {ex.submit(fetch, v): v for v in todo.values()}
        for i, f in enumerate(cf.as_completed(futures), 1):
            try:
                stat[f.result()] += 1
            except Exception as e:
                stat["failed"] += 1
                print("FAILED", futures[f]["path"], str(e)[:200], flush=True)
            if i % 200 == 0 or i == len(futures):
                print(f"{i}/{len(futures)} {dict(stat)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("packages")
    p.add_argument("--media", required=True)
    p.add_argument("--only", nargs="+", default=None)
    f = sub.add_parser("files")
    f.add_argument("--media", required=True)
    f.add_argument("--records", required=True)
    f.add_argument("--workers", type=int, default=16)
    lo = sub.add_parser("locate")
    lo.add_argument("--media", required=True)
    lo.add_argument("--records", required=True)
    lo.add_argument("--out", required=True)
    a = ap.parse_args()
    dict(packages=packages, files=files, locate=locate)[a.cmd](a)
