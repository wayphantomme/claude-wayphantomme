# Langkah 4 (pengganti faster-whisper): potong per kalimat + transkrip pakai transformers Whisper.
# Dijalankan di kernel notebook latih-suaraku: butuh variabel `ok` dan `W` dari langkah 2–3.
import json, pathlib
import numpy as np, soundfile as sf, librosa, torch
from transformers import pipeline

CLIPS = pathlib.Path("/tmp/clips"); CLIPS.mkdir(exist_ok=True)
META = pathlib.Path("/tmp/clips.jsonl")
done = set()
if META.exists():
    done = {json.loads(l)["src"] for l in META.read_text().splitlines()}
todo = [it for it in ok if it["id"] not in done]

if todo:
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo",
                   torch_dtype=torch.float16, device="cuda:0")
    with open(META, "a") as fo:
        for n, it in enumerate(todo, 1):
            audio, sr = sf.read(W/"voc"/f'{it["id"]}.wav', dtype="float32")
            if audio.ndim > 1: audio = audio.mean(1)
            a16 = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            total = len(a16) / 16000
            try:
                out = asr({"raw": a16, "sampling_rate": 16000}, return_timestamps=True,
                          chunk_length_s=30, batch_size=8,
                          generate_kwargs={"language": "indonesian", "task": "transcribe"})
            except Exception as e:
                print(f"  ⚠️ {it['id']}: {e}"); continue
            segs = []
            for c in out.get("chunks", []):
                s, e = c["timestamp"]
                t = c["text"].strip()
                if s is None or not t: continue
                segs.append((float(s), float(e if e is not None else total), t))
            groups, cur = [], []
            for s in segs:
                if cur and (s[1] - cur[0][0] > 12 or s[0] - cur[-1][1] > 0.6):
                    groups.append(cur); cur = []
                cur.append(s)
            if cur: groups.append(cur)
            k = 0
            for g in groups:
                a, b = max(0, g[0][0] - 0.1), min(total, g[-1][1] + 0.15)
                if not (2.5 <= b - a <= 15): continue
                clip = librosa.resample(audio[int(a*sr):int(b*sr)], orig_sr=sr, target_sr=24000)
                pk = np.abs(clip).max()
                if pk < 1e-3: continue
                clip = clip / pk * 0.9
                cid = f'{it["id"]}_{k:03d}'; k += 1
                sf.write(CLIPS/f"{cid}.wav", clip, 24000)
                fo.write(json.dumps({"id": cid, "src": it["id"], "text": " ".join(x[2] for x in g),
                                     "dur": round(b - a, 2)}, ensure_ascii=False) + "\n")
            fo.flush()
            print(f"  {n}/{len(todo)} {it['id']}: {k} potongan")
    del asr; torch.cuda.empty_cache()

rows = [json.loads(l) for l in META.read_text().splitlines()]
print(f"✅ {len(rows)} potongan, {sum(r['dur'] for r in rows)/60:.1f} menit")
