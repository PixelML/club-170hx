#!/usr/bin/env python3
"""Generate deterministic 1 image + 1 short video and run multimodal sanity check against /v1/chat/completions."""
import argparse, base64, json, os, subprocess, time, urllib.request
from PIL import Image, ImageDraw, ImageFont


def make_assets(asset_dir):
    os.makedirs(asset_dir, exist_ok=True)
    img_path = os.path.join(asset_dir, "sanity_image.png")
    vid_path = os.path.join(asset_dir, "sanity_video.mp4")

    # 1. Image: white canvas, red circle on left, blue square on right, clear label
    im = Image.new("RGB", (640, 360), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    dr.ellipse((50, 80, 230, 260), fill=(220, 30, 30), outline=(0, 0, 0), width=4)
    dr.rectangle((400, 80, 580, 260), fill=(30, 80, 220), outline=(0, 0, 0), width=4)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 36)
    except Exception:
        font = ImageFont.load_default()
    dr.text((150, 290), "CODE: 7492", fill=(0, 0, 0), font=font)
    im.save(img_path)

    # 2. Short 2-second 4fps video (8 frames): green box moves from left to right, counter 1..8
    fdir = os.path.join(asset_dir, "frames")
    os.makedirs(fdir, exist_ok=True)
    for i in range(8):
        fr = Image.new("RGB", (480, 272), (245, 245, 245))
        d = ImageDraw.Draw(fr)
        x = 20 + i * 50
        d.rectangle((x, 90, x + 70, 160), fill=(20, 160, 60), outline=(0, 0, 0), width=3)
        d.text((160, 200), f"STEP {i+1}", fill=(0, 0, 0), font=font)
        fr.save(os.path.join(fdir, f"f_{i:02d}.png"))
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-framerate", "4",
            "-i", os.path.join(fdir, "f_%02d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", vid_path,
        ],
        check=True,
    )
    return img_path, vid_path


def post_mm(url, model, content_items):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content_items}],
        "max_tokens": 256,
        "temperature": 0.0,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=60))
    dt = round(time.time() - t0, 2)
    return {
        "ok": True,
        "sec": dt,
        "usage": d.get("usage"),
        "reply": d["choices"][0]["message"].get("content") or "",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18000")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--engine", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    img_path, vid_path = make_assets("/scratch/mm_assets")
    img_b64 = base64.b64encode(open(img_path, "rb").read()).decode()
    vid_b64 = base64.b64encode(open(vid_path, "rb").read()).decode()

    out = {"engine": a.engine}
    try:
        out["image"] = post_mm(
            a.url,
            a.model,
            [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                {"type": "text", "text": "Describe the two shapes, their colors, and read the exact code text at the bottom."},
            ],
        )
        print(f"[{a.engine}] IMAGE OK ({out['image']['sec']}s): {out['image']['reply'][:180]!r}", flush=True)
    except Exception as e:
        out["image"] = {"ok": False, "error": repr(e)}
        print(f"[{a.engine}] IMAGE ERR: {e!r}", flush=True)

    try:
        out["video"] = post_mm(
            a.url,
            a.model,
            [
                {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{vid_b64}"}},
                {"type": "text", "text": "In this short video clip, what color is the moving box, which direction does it move, and what step numbers appear?"},
            ],
        )
        print(f"[{a.engine}] VIDEO OK ({out['video']['sec']}s): {out['video']['reply'][:180]!r}", flush=True)
    except Exception as e:
        out["video"] = {"ok": False, "error": repr(e)}
        print(f"[{a.engine}] VIDEO ERR: {e!r}", flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
