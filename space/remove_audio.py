"""Make a video-only copy of an LTX-2.x transformer by leaving out its audio weights.

    python tools/remove_audio.py INPUT OUTPUT        # .safetensors or .gguf
    python tools/remove_audio.py INPUT --check       # only report sizes, write nothing

INPUT is a file or an https:// link. From a link, only the video weights are
downloaded. Video weights are copied byte for byte, never changed or re-compressed.

The result matches LTX's own video-only model (LTXVideoOnlyModelConfigurator).
It makes silent video. The LTX-2.x Community License still applies to it.
Needs only the Python standard library.
"""
import argparse
import json
import re
import struct
import sys
import time
import urllib.request
from pathlib import Path

# audio_* : the audio stream     a2v / v2a / av_ca : the links between audio and video
AUDIO = re.compile(r"audio|a2v|v2a|av_ca")
NOTE = "Modified from LTX-2.x: audio weights removed (video-only). LTX-2.x Community License applies."
CHUNK = 16 << 20


class Source:
    """Reads byte ranges from a local file or a link."""

    def __init__(self, location):
        self.url = str(location) if str(location).startswith(("http://", "https://")) else None
        self.file = None if self.url else open(location, "rb")

    def stream(self, start, length):
        """Yield `length` bytes from `start`, resuming if a download is cut off."""
        end, failures = start + length, 0
        while start < end:
            try:
                if self.file:
                    self.file.seek(start)
                    reader = self.file
                else:
                    req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end - 1}"})
                    reader = urllib.request.urlopen(req, timeout=60)
                    if reader.status != 206:
                        sys.exit("ERROR: this server can't send parts of a file; download it first")
                while start < end:
                    data = reader.read(min(CHUNK, end - start))
                    if not data:
                        raise EOFError("file ended early")
                    start, failures = start + len(data), 0
                    yield data
            except (OSError, EOFError) as e:
                code = getattr(e, "code", None)
                if self.file or failures >= 5 or code in (401, 403, 404):
                    sys.exit(f"ERROR: could not read the input: {e}")
                failures += 1
                time.sleep(2 ** failures)

    def read(self, start, length):
        return b"".join(self.stream(start, length))


def read_safetensors(src):
    size = struct.unpack("<Q", src.read(0, 8))[0]
    header = json.loads(src.read(8, size))
    meta = header.pop("__metadata__", {})
    base = 8 + size
    tensors = [(name, info, base + info["data_offsets"][0], info["data_offsets"][1] - info["data_offsets"][0])
               for name, info in header.items()]
    return meta, tensors


def safetensors_header(meta, kept):
    header, offset = {"__metadata__": {**meta, "modification_notice": NOTE}}, 0
    for name, info, _, length in kept:
        header[name] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [offset, offset + length]}
        offset += length
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw, 1


GGUF_SCALARS = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
GGUF_STRING, GGUF_ARRAY, GGUF_U32 = 8, 9, 4


def gguf_string(text):
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def read_gguf(src, total):
    want = 8 << 20
    while True:  # the header's length isn't stored, so read more until it all fits
        try:
            return parse_gguf(src.read(0, min(want, total)), total)
        except (struct.error, IndexError):
            if want >= total:
                sys.exit("ERROR: this GGUF file looks damaged")
            want *= 4


def parse_gguf(buf, total):
    pos = 0

    def take(fmt):
        nonlocal pos
        value = struct.unpack_from("<" + fmt, buf, pos)[0]
        pos += struct.calcsize("<" + fmt)
        return value

    def string():
        nonlocal pos
        n = take("Q")
        if pos + n > len(buf):
            raise IndexError
        pos += n
        return buf[pos - n:pos].decode()

    def skip(kind):
        nonlocal pos
        if kind == GGUF_STRING:
            string()
        elif kind == GGUF_ARRAY:
            item, n = take("I"), take("Q")
            if item in GGUF_SCALARS:
                pos += n * GGUF_SCALARS[item]
            else:
                for _ in range(n):
                    skip(item)
        else:
            pos += GGUF_SCALARS[kind]
        if pos > len(buf):
            raise IndexError

    if buf[:4] != b"GGUF":
        sys.exit("ERROR: this is not a GGUF file")
    pos = 4
    version, n_tensors, n_kv = take("I"), take("Q"), take("Q")
    kv_start, align = pos, 32
    for _ in range(n_kv):
        key, kind = string(), take("I")
        if key == "general.alignment" and kind == GGUF_U32:
            align = struct.unpack_from("<I", buf, pos)[0]
        skip(kind)
    kv = buf[kv_start:pos]
    infos = []
    for _ in range(n_tensors):
        name, dims = string(), take("I")
        shape = [take("Q") for _ in range(dims)]
        infos.append((name, {"shape": shape, "type": take("I")}, take("Q")))
    base = -(-pos // align) * align
    # A tensor's length is the gap to the next one (padding included, which is harmless).
    order = sorted(infos, key=lambda t: t[2])
    ends = [t[2] for t in order[1:]] + [total - base]
    length = {t[0]: end - t[2] for t, end in zip(order, ends)}
    return (version, n_kv, kv, align), [(n, i, base + off, length[n]) for n, i, off in infos]


def gguf_header(meta, kept):
    version, n_kv, kv, align = meta
    kv += gguf_string("ltx.modification_notice") + struct.pack("<I", GGUF_STRING) + gguf_string(NOTE)
    out, offset = [b"GGUF", struct.pack("<IQQ", version, len(kept), n_kv + 1), kv], 0
    for name, info, _, length in kept:
        shape = info["shape"]
        out.append(gguf_string(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, info["type"], offset))
        offset += -(-length // align) * align
    raw = b"".join(out)
    return raw + b"\0" * (-len(raw) % align), align


def input_size(src, location):
    if not src.url:
        return Path(location).stat().st_size
    req = urllib.request.Request(src.url, headers={"Range": "bytes=0-0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            if r.status == 206:
                return int(r.headers["Content-Range"].rsplit("/", 1)[1])
    except OSError as e:
        sys.exit(f"ERROR: could not open the link: {e}")
    sys.exit("ERROR: this server can't send parts of a file; download it first")


def main():
    p = argparse.ArgumentParser(description="Remove the audio weights from an LTX-2.x transformer")
    p.add_argument("input")
    p.add_argument("output", nargs="?")
    p.add_argument("--check", action="store_true", help="report sizes without writing a file")
    a = p.parse_args()
    if not a.output and not a.check:
        p.error("give an OUTPUT file, or use --check")
    if not a.input.startswith(("http://", "https://")) and not Path(a.input).is_file():
        p.error(f"no such file: {a.input}")

    kind = Path(a.input.split("?")[0]).suffix
    if kind not in (".safetensors", ".gguf"):
        p.error("INPUT must be a .safetensors or .gguf file")
    src = Source(a.input)
    total = input_size(src, a.input)
    meta, tensors = read_safetensors(src) if kind == ".safetensors" else read_gguf(src, total)

    kept = [t for t in tensors if not AUDIO.search(t[0])]
    if len(kept) == len(tensors):
        sys.exit("ERROR: no audio weights found; is this an LTX-2.x transformer, or already video-only?")
    if not any("transformer_blocks" in t[0] for t in kept):
        sys.exit("ERROR: no video blocks found; this is not an LTX transformer file")
    before, after = (sum(t[3] for t in x) for x in (tensors, kept))
    print(f"weights: {len(tensors)} -> {len(kept)}   size: {before / 1e9:.2f} GB -> {after / 1e9:.2f} GB "
          f"({100 * (1 - after / before):.0f}% smaller)")
    if a.check:
        return

    out = Path(a.output)
    if out.suffix != kind:
        p.error(f"OUTPUT must also end in {kind}")
    if out.exists():
        p.error(f"{out} already exists; choose another name")
    out.parent.mkdir(parents=True, exist_ok=True)
    head, align = (safetensors_header if kind == ".safetensors" else gguf_header)(meta, kept)
    part = out.with_name(out.name + ".part")  # an interrupted run never looks finished
    done = shown = 0
    with open(part, "wb") as f:
        f.write(head)
        for _, _, start, length in kept:
            for data in src.stream(start, length):
                f.write(data)
                done += len(data)
                if done - shown >= after / 20:
                    shown = done
                    print(f"  {100 * done / after:3.0f}%", flush=True)
            f.write(b"\0" * (-length % align))
    part.rename(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
