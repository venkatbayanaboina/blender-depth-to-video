"""Draw the graphs in the README from the measured results in docs/results.

    python3 docs/make_charts.py

Needs nothing but Python. The few numbers that are not in a result file are listed in NOTED, with where they come from.
"""
import json
from decimal import ROUND_HALF_UP, Decimal
from html import escape
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
OUT = HERE / "charts"
rounded = lambda v, step: str(Decimal(str(v)).quantize(Decimal(step), ROUND_HALF_UP))   # 12.95 -> 13.0, as people expect
load = lambda name: json.loads((HERE / "results" / f"{name}.json").read_text())
audio, block, depth, talk = (load(n) for n in ("audio_test", "block_test", "depth_video", "talking_video"))
ranking, groups = load("block_ranking"), load("block_groups")

NOTED = {
    # Counted from the header of LTX-2.5's full-quality file, in billions of parameters
    "parts": [("Video blocks", 12.90), ("Audio only", 6.27), ("Text connector", 1.61), ("Other", 0.22)],
    # From the file headers, GB with and without the audio part. Only the 12.0 GB one was cut and run.
    "sizes": [("Full quality (16-bit)", 42.0, 29.5), ("Compressed, about 4-bit", 14.0, 10.2), ("Compressed more (the one used)", 12.0, 8.7)],
    # From the crash message: 14.53 GiB in use of 14.56 GiB
    "crash_gb": 15.6,
}

SURFACE, INK, SOFT, GRID = "#ffffff", "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, YELLOW, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#b8b8b8"
GOOD, WARN, BAD = "#0aac23", "#fbb315", "#dc3c3d"
FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
W = 900


def text(x, y, s, size=14, fill=INK, anchor="start", weight=400, halo=False):
    edge = f' stroke="{SURFACE}" stroke-width="5" paint-order="stroke" stroke-linejoin="round"' if halo else ""   # keeps grid lines off the words
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}"{edge}>{escape(str(s))}</text>'


def rect(x, y, w, h, fill, r=0, extra=""):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{fill}" {extra}/>'


def line(x1, y1, x2, y2, stroke=GRID, width=1, extra=""):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{width}" {extra}/>'


def bar_right(x, y, w, h, fill):   # square at the baseline, round at the end
    r = min(4, w / 2)
    return f'<path d="M{x:.1f},{y:.1f}h{w - r:.1f}q{r},0 {r},{r}v{h - 2 * r:.1f}q0,{r} -{r},{r}h-{w - r:.1f}z" fill="{fill}"/>'


def bar_up(x, base, w, h, fill):
    r = min(3, w / 2, h / 2)
    return f'<path d="M{x:.1f},{base:.1f}v-{h - r:.1f}q0,-{r} {r},-{r}h{w - 2 * r:.1f}q{r},0 {r},{r}v{h - r:.1f}z" fill="{fill}"/>'


def legend(x, y, items):
    out = []
    for name, colour in items:
        out += [rect(x, y - 10, 12, 12, colour, 3), text(x + 18, y, name, 13, SOFT)]
        x += 18 + 7.2 * len(name) + 22
    return "".join(out)


def save(name, height, title, subtitle, body, alt):
    head = text(24, 36, title, 19, weight=600) + text(24, 58, subtitle, 13.5, SOFT)
    (OUT / f"{name}.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" width="{W}" height="{height}" font-family="{FONT}" role="img" '
        f'aria-label="{escape(alt, quote=True)}"><title>{escape(alt)}</title>{rect(0.5, 0.5, W - 1, height - 1, SURFACE, 10, f"stroke={chr(34)}{GRID}{chr(34)}")}{head}{body}</svg>\n')


def bars(name, title, subtitle, rows, top, unit, ticks, notes=(), legend_items=None, left=300, digits=2):
    """Horizontal bars. rows: (label, value, colour, extra words after the number)"""
    right, y0, step = W - 90, 84 + (24 if legend_items else 0), 40
    scale = (right - left) / top
    end = y0 + step * len(rows)
    out = [legend(24, 84, legend_items)] if legend_items else []
    for t in ticks:
        out += [line(left + t * scale, y0, left + t * scale, end), text(left + t * scale, end + 18, f"{t:g}", 12, SOFT, "middle")]
    out.append(text(right, end + 18, unit, 12, SOFT, "start") if ticks[-1] * scale + left < right - 5 else text(right + 14, end + 18, unit, 12, SOFT))
    for i, (label, value, colour, extra) in enumerate(rows):
        y = y0 + i * step + 9
        out += [text(left - 12, y + 16, label, 14, anchor="end"), bar_right(left, y, value * scale, 22, colour),
                text(left + value * scale + 8, y + 16, f"{value:.{digits}f}{extra}", 14, weight=600, halo=True)]
    height = end + 34
    for n in notes:
        height += 19
        out.append(text(24, height - 10, n, 12.5, SOFT))
    save(name, height + 10, title, subtitle, "".join(out), title + ". " + "; ".join(f"{r[0]} {r[1]:.{digits}f} {unit}" for r in rows))


def segments(name, title, subtitle, parts, total, unit, note):
    colours, x, out = [BLUE, ORANGE, AQUA, YELLOW], 24, []
    width = W - 48
    for (label, value), colour in zip(parts, colours):
        w = width * value / total
        out.append(rect(x, 82, max(w - 2, 2), 28, colour, 4))
        if w > 60:
            out.append(text(x + 10, 101, f"{100 * value / total:.0f}%", 14, "#ffffff" if colour == BLUE else INK, weight=600))
        x += w
    y = 140
    for (label, value), colour in zip(parts, colours):
        out += [rect(24, y - 11, 12, 12, colour, 3), text(44, y, label, 14), text(330, y, f"{value:g} {unit}", 14, anchor="end", weight=600),
                text(345, y, f"{100 * value / total:.0f}%", 14, SOFT)]
        y += 24
    out.append(text(24, y + 8, note, 12.5, SOFT))
    save(name, y + 26, title, subtitle, "".join(out), title + ". " + "; ".join(f"{a} {b:g} {unit}" for a, b in parts))


def pipeline():
    def card(x, y, w, h, title, lines, colour):
        return (rect(x, y, w, h, "#f7f8fa", 8) + rect(x, y, 5, h, colour, 2) + text(x + 18, y + 25, title, 15, weight=600)
                + "".join(text(x + 18, y + 46 + 18 * i, s, 12.5, SOFT) for i, s in enumerate(lines)))

    def arrow(d):
        return f'<path d="{d}" fill="none" stroke="{SOFT}" stroke-width="1.8" marker-end="url(#a)"/>'

    body = (f'<defs><marker id="a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L8,4L0,8z" fill="{SOFT}"/></marker></defs>'
            + text(24, 92, "YOU GIVE", 11.5, SOFT, weight=600) + text(330, 92, "THE SYSTEM DOES", 11.5, SOFT, weight=600) + text(676, 92, "YOU GET", 11.5, SOFT, weight=600)
            + card(24, 104, 236, 74, "Text prompt", ["How it should look"], BLUE)
            + card(24, 196, 236, 74, "Blender scene", ["Shape, movement and camera,", "exported as a depth map"], BLUE)
            + card(24, 306, 236, 74, "Voice recording", ["Lips and sound (optional)"], BLUE)
            + card(330, 104, 276, 166, "Smaller LTX-2.5", ["Audio part removed: 12.0 to 8.7 GB", "All 48 blocks kept", "+ 0.65 GB depth add-on", f"Peak {max(v['video_peak_gpu_gb'] for k, v in talk.items() if 'video_peak_gpu_gb' in v)} GB of GPU memory", "About 11 min for 4 seconds"], ORANGE)
            + card(330, 306, 276, 74, "Lip sync (LatentSync 1.5)", ["Redraws only the mouth area", f"Peak {max(v['lip_sync_peak_gpu_gb'] for v in talk.values() if 'lip_sync_peak_gpu_gb' in v)} GB, 2 to 3 min"], ORANGE)
            + card(676, 150, 200, 74, "Silent video", ["Follows your scene"], AQUA) + card(676, 306, 200, 74, "Talking video", ["Matching lips and voice"], AQUA)
            + arrow("M260,141H326") + arrow("M260,233H326") + arrow("M260,343H326") + arrow("M606,187H672") + arrow("M606,343H672")
            + arrow("M776,224V274Q776,282 768,282H476Q468,282 468,290V302"))
    save("pipeline", 404, "How the system works", "Three inputs, two models, one finished video", body, "Pipeline: text and a Blender depth map go into the smaller LTX-2.5, which makes a silent video. Lip sync adds the voice.")


def journey():
    steps = [
        (BAD, "x", "Freeze layers or use dropout", "First idea. Neither one makes a model smaller, so it was dropped."),
        (WARN, "!", "Kaggle's free GPU", "Place 2,715 in the queue and still waiting 4 hours later. Moved to Colab."),
        (BAD, "x", "TPU instead of GPU", "LTX's code has no TPU support."),
        (WARN, "!", "First GPU run crashed: out of memory", "The T4 fell back to an attention method that needs huge tables. Fixed in the loader."),
        (GOOD, "ok", "Remove the audio part", "12.0 to 8.7 GB, 25% less peak memory, no visible loss in three clips."),
        (BAD, "x", "Remove some of the 48 blocks", "4 removed: nearly intact. 8: hazy. 12: broken. All 48 were kept."),
        (GOOD, "ok", "Follow a Blender depth map", "A ready-made add-on fitted the smaller model. No training needed."),
        (WARN, "!", "Newest lip-sync model too big", "Version 1.6 needs 18 GB. Version 1.5 runs in 6.9 GB."),
        (GOOD, "ok", "Talking video, start to finish", "Depth map + text + voice to finished video in one notebook."),
        (WARN, "!", "Skin turned slightly pink", "Lip sync dropped the video's colour label. Fixed without redoing the video."),
    ]
    out = [line(44, 128, 44, 128 + 54 * (len(steps) - 1), GRID, 2)]
    x = 24
    for colour, mark, words in ((GOOD, "ok", "Worked"), (WARN, "!", "Problem, then solved"), (BAD, "x", "Did not work")):
        out += [icon(x + 8, 84, 8, colour, mark), text(x + 23, 89, words, 13, SOFT)]
        x += 60 + 7.2 * len(words)
    for i, (colour, mark, title, words) in enumerate(steps):
        y = 128 + 54 * i
        out += [f'<circle cx="44" cy="{y}" r="17" fill="{SURFACE}"/>', icon(44, y, 14, colour, mark), text(76, y - 3, title, 15, weight=600), text(76, y + 16, words, 13, SOFT)]
    save("journey", 128 + 54 * len(steps) - 14, "What was tried, in order", "Ten steps: three worked, four were problems that got solved, three did not work", "".join(out),
         "Timeline of what was tried. " + " ".join(f"{t}: {w}" for _, _, t, w in steps))


def icon(x, y, r, colour, mark):
    ink = INK if colour == WARN else "#ffffff"
    k = r * 0.42
    shape = {"ok": f"M{x - k:.1f},{y:.1f}l{k * .75:.1f},{k * .8:.1f}l{k * 1.3:.1f},-{k * 1.6:.1f}", "x": f"M{x - k * .8:.1f},{y - k * .8:.1f}l{k * 1.6:.1f},{k * 1.6:.1f}m0,-{k * 1.6:.1f}l-{k * 1.6:.1f},{k * 1.6:.1f}",
             "!": f"M{x:.1f},{y - k * 1.15:.1f}v{k * 1.3:.1f}m0,{k * .85:.1f}v0.1"}[mark]
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{colour}"/><path d="{shape}" fill="none" stroke="{ink}" stroke-width="{max(1.6, r / 5.5):.1f}" stroke-linecap="round" stroke-linejoin="round"/>'


def sizes():
    left, right, y0, out = 270, W - 90, 112, [legend(24, 84, [("With audio", GREY), ("Audio removed", BLUE)])]
    scale = (right - left) / 45
    rows = NOTED["sizes"]
    end = y0 + 66 * len(rows)
    for t in (0, 10, 20, 30, 40):
        out += [line(left + t * scale, y0 - 6, left + t * scale, end), text(left + t * scale, end + 18, t, 12, SOFT, "middle")]
    out.append(text(right + 14, end + 18, "GB", 12, SOFT))
    for i, (label, a, b) in enumerate(rows):
        y = y0 + 66 * i + 4
        out += [text(left - 12, y + 26, label, 14, anchor="end")]
        for j, (v, c) in enumerate(((a, GREY), (b, BLUE))):
            out += [bar_right(left, y + 22 * j, v * scale, 20, c), text(left + v * scale + 8, y + 22 * j + 15, f"{v:.1f}", 13.5, weight=600)]
    save("model_size", end + 40, "Removing the audio part saves 27 to 30% at every quality level", "Size of the video model file", "".join(out),
         "Model size with and without audio: " + "; ".join(f"{r[0]} {r[1]} to {r[2]} GB" for r in rows))


def importance():
    score = [mean(ranking[p]["changes"][m][b] for p in ranking for m in (0, 1)) for b in range(48)]
    lowest = set(sorted(range(48), key=score.__getitem__)[:12])
    assert lowest == set(groups["wanted"]["cuts"][2][2])
    left, base, top, limit = 62, 372, 122, 0.8
    step, scale = (W - 24 - left) / 48, (base - top) / limit
    out = [legend(24, 84, [("Matters more", BLUE), ("The 12 that matter least", ORANGE)])]
    for t in (0, 0.2, 0.4, 0.6, 0.8):
        out += [line(left, base - t * scale, W - 24, base - t * scale), text(left - 8, base - t * scale + 4, f"{t:.1f}", 12, SOFT, "end")]
    for b, s in enumerate(score):
        x = left + b * step + 2
        out.append(bar_up(x, base, step - 4, min(s, limit) * scale, ORANGE if b in lowest else BLUE))
        if b % 5 == 0 or b == 47:
            out.append(text(x + (step - 4) / 2, base + 18, b, 12, SOFT, "middle"))
    x = left + 47 * step
    out += [f'<path d="M{x - 1:.1f},{top + 24}l{step + 2:.1f},-7v5l-{step + 2:.1f},7z" fill="{SURFACE}"/>', text(W - 24, top - 10, f"Block 47: {score[47]:.2f} (cut off, 3 times taller than this graph)", 13, anchor="end", weight=600),
            text(left + 2, base - score[0] * scale - 8, f"{score[0]:.2f}", 12.5, weight=600), text((W + left) / 2, base + 40, "Block number", 12.5, SOFT, "middle")]
    save("block_importance", 430, "The first three blocks and the last one matter most", "How much the model's answer changes when one block is skipped (average of 6 prompts, early and late step)", "".join(out),
         "Change when each of 48 blocks is skipped: " + ", ".join(f"{b}: {s:.2f}" for b, s in enumerate(score)))


def removed():
    cuts = groups["wanted"]["cuts"]
    value = {(kind, n): mean(groups["changes"][p][m][i] for p in groups["changes"] for m in (0, 1)) for i, (kind, n, _) in enumerate(cuts)}
    left, right, base, top, limit = 62, W - 190, 350, 118, 0.6
    X = lambda n: left + 40 + (n - 4) / 12 * (right - left - 60)
    Y = lambda v: base - v / limit * (base - top)
    out = [legend(24, 84, [("Remove the lowest-ranked blocks", BLUE), ("Remove evenly spaced blocks", ORANGE)])]
    for t in (0, 0.2, 0.4, 0.6):
        out += [line(left, Y(t), right, Y(t)), text(left - 8, Y(t) + 4, f"{t:.1f}", 12, SOFT, "end")]
    for n in (4, 8, 12, 16):
        out.append(text(X(n), base + 20, n, 12.5, SOFT, "middle"))
    for kind, colour in (("evenly spaced", ORANGE), ("ranked", BLUE)):
        out.append(f'<path d="M{" L".join(f"{X(n):.1f},{Y(value[kind, n]):.1f}" for n in (4, 8, 12, 16))}" fill="none" stroke="{colour}" stroke-width="2" stroke-linejoin="round"/>')
        for n in (4, 8, 12, 16):
            above = value[kind, n] >= value["ranked" if kind != "ranked" else "evenly spaced", n]
            out += [f'<circle cx="{X(n):.1f}" cy="{Y(value[kind, n]):.1f}" r="5" fill="{colour}" stroke="{SURFACE}" stroke-width="2"/>',
                    text(X(n), Y(value[kind, n]) + (-13 if above else 23), f"{value[kind, n]:.2f}", 13, anchor="middle", weight=600, halo=True)]
    out += [text((left + right) / 2, base + 42, "Number of blocks removed", 12.5, SOFT, "middle"), text(right + 14, Y(0.448) + 2, "At 12, our ranking", 13), text(right + 14, Y(0.448) + 20, "becomes the worse", 13), text(right + 14, Y(0.448) + 38, "choice.", 13)]
    save("blocks_removed", 410, "Damage grows quickly as blocks are removed", "Change in the model's answer (0 = same as the full model; lower is better)", "".join(out),
         "Change by blocks removed. " + "; ".join(f"{k} {n}: {v:.3f}" for (k, n), v in value.items()))


def scores():
    clips, out = ("talking", "car", "walking"), [legend(24, 84, [("With audio", GREY), ("Audio removed", BLUE)])]
    for k, (key, title, limit, ticks) in enumerate((("sharpness", "Sharpness", 15, (0, 5, 10, 15)), ("motion", "Motion", 6, (0, 2, 4, 6)))):
        left, base, top = 62 + 430 * k, 330, 140
        out.append(text(left, 118, title, 14.5, weight=600))
        for t in ticks:
            y = base - t / limit * (base - top)
            out += [line(left, y, left + 360, y), text(left - 8, y + 4, t, 12, SOFT, "end")]
        for i, clip in enumerate(clips):
            x = left + 38 + 118 * i
            for j, (version, colour) in enumerate((("original", GREY), ("smaller", BLUE))):
                v = audio[f"{clip} / {version}"][key]
                h = v / limit * (base - top)
                out += [bar_up(x + 26 * j, base, 24, h, colour), text(x + 26 * j + 12, base - h - 7, rounded(v, "0.1"), 12.5, anchor="middle", weight=600)]
            out.append(text(x + 25, base + 20, clip.capitalize(), 13, SOFT, "middle"))
    save("audio_scores", 366, "Picture scores did not drop when the audio part was removed", "Same prompt and same starting noise, one try per clip", "".join(out),
         "Sharpness and motion, with audio and without: " + "; ".join(f"{c} {k} {audio[c + ' / original'][k]} to {audio[c + ' / smaller'][k]}" for c in clips for k in ("sharpness", "motion")))


OUT.mkdir(exist_ok=True)
three = ("talking", "car", "walking")
clip_time = lambda version: mean(audio[f"{c} / {version}"]["seconds"] for c in three) / 60
talks = [v for v in talk.values() if "video_seconds" in v]
depth_time = mean([v["seconds"] for k, v in depth.items() if k.startswith("demo")] + [v["video_seconds"] for v in talks]) / 60
pipeline()
journey()
segments("model_parts", "30% of LTX-2.5 only handles sound", "What the 21 billion parameters are for", NOTED["parts"], sum(v for _, v in NOTED["parts"]), "billion",
         "The text connector prepares the text for the video part. It is needed, so it stays.")
sizes()
bars("memory", "Peak GPU memory: from crashing to well inside the limit", "Highest GPU memory used, at 768×448 and 97 frames", [
    ("First try, with audio", NOTED["crash_gb"], BAD, "  crashed"),
    ("With audio, loader fixed", audio["talking / original"]["peak_gpu_gb"], GREY, ""),
    ("Audio removed", audio["talking / smaller"]["peak_gpu_gb"], BLUE, ""),
    ("Audio removed + Blender depth", talks[0]["video_peak_gpu_gb"], BLUE, ""),
    ("Reading the text (separate step)", audio["text encoder"]["peak_gpu_gb"], AQUA, ""),
    ("Lip sync (separate step)", talks[0]["lip_sync_peak_gpu_gb"], AQUA, "")], 16.5, "GB", (0, 4, 8, 12, 16),
    legend_items=[("Out of memory", BAD), ("With audio", GREY), ("Our model", BLUE), ("Separate steps", AQUA)],
    notes=("The GPU used (T4) has 15.6 GB. The steps run one after another, so only the largest one has to fit.",))
bars("time", "Making a 4-second clip takes 8 to 11 minutes", "Average minutes per clip on a T4 GPU", [
    ("With audio", clip_time("original"), GREY, ""), ("Audio removed", clip_time("smaller"), BLUE, ""),
    ("Audio removed + Blender depth", depth_time, BLUE, ""), ("Lip sync (extra step)", mean(v["lip_sync_seconds"] for v in talks) / 60, AQUA, "")],
    12, "min", (0, 3, 6, 9, 12), digits=1)
scores()
importance()
removed()
one = talks[0]
segments("time_split", "Where the time goes for one talking clip", f"{(talk['text encoder']['seconds'] + one['video_seconds'] + one['lip_sync_seconds']) / 60:.0f} minutes in total, not counting downloads and loading",
         [("Making the video", one["video_seconds"]), ("Lip sync", one["lip_sync_seconds"]), ("Reading the text", talk["text encoder"]["seconds"])],
         one["video_seconds"] + one["lip_sync_seconds"] + talk["text encoder"]["seconds"], "seconds", "Reading the text happens once, however many clips use it.")
print("drawn:", ", ".join(sorted(p.name for p in OUT.glob("*.svg"))))
