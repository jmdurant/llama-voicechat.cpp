#!/usr/bin/env python3
"""End-to-end smoke test for llama-voicechat --serve.

Runs the real models (cpu by default, so it never competes with a live
engine for the gpu) and checks what unit tests cannot: an answer that uses
the system prompt, speech that is not silent, cancel_turn, cancel_say and
recall after reset_system + context. Question audio is made by the engine's
own say command, so no audio fixtures are needed.

  python3 tools/voicechat/smoke.py --models DIR [--bin PATH | --build DIR] [--device CUDA0]

Exit 0 when every check passes. A json summary goes to stdout.
"""

import argparse
import array
import json
import math
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import wave

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

SYSTEM = ("You are the receptionist for a small clinic. The office opens at eight AM and closes at "
          "five PM, Monday through Friday. Keep answers short.")
Q_HOURS = "What time does the office open?"
Q_NAME = "Sorry, can you remind me what my name is?"
RECAP = ("This call was restarted to free memory and the same caller is still on the line. Earlier in this "
         "call: You said: Thank you, Maria Lopez. I can help you with that. Continue from there and do not "
         "greet the caller again.")
LONG_SAY = ("Our office is open Monday through Friday from eight in the morning until five in the evening, "
            "and we are closed on weekends and public holidays.")


def build(build_dir):
    # cpu only and incremental; the first build takes a few minutes
    if not os.path.exists(os.path.join(build_dir, "CMakeCache.txt")):
        subprocess.run(["cmake", "-S", ROOT, "-B", build_dir, "-DCMAKE_BUILD_TYPE=Release",
                        "-DGGML_CUDA=OFF", "-DGGML_CCACHE=OFF", "-DLLAMA_CURL=OFF"], check=True)
    subprocess.run(["cmake", "--build", build_dir, "--target", "llama-voicechat", "-j", str(os.cpu_count() or 4)],
                   check=True)
    return os.path.join(build_dir, "bin", "llama-voicechat")


def wav_stats(paths):
    samples, rate = 0, 0
    acc = 0.0
    for path in paths:
        with wave.open(path, "rb") as w:
            rate = w.getframerate()
            pcm = array.array("h", w.readframes(w.getnframes()))
        samples += len(pcm)
        acc += sum(float(s) * s for s in pcm)
    if samples == 0:
        return 0.0, 0.0
    return samples / rate, math.sqrt(acc / samples)


class Engine:
    def __init__(self, argv, env, log_path):
        self.log = open(log_path, "w")
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                     env=env, text=True, bufsize=1)
        self.events = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            line = line.strip()
            if line:
                try:
                    self.events.put(json.loads(line))
                except ValueError:
                    self.events.put({"kind": "bad_line", "text": line[:200]})
        self.events.put(None)

    def send(self, **cmd):
        self.proc.stdin.write(json.dumps(cmd) + "\n")
        self.proc.stdin.flush()

    def until(self, kind, deadline, seen):
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("timed out waiting for " + kind)
            ev = self.events.get(timeout=left)
            if ev is None:
                raise RuntimeError("engine exited while waiting for " + kind)
            seen.append(ev)
            if ev.get("kind") == kind:
                return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=os.environ.get("VC_SMOKE_MODELS", ""))
    ap.add_argument("--bin", default="")
    ap.add_argument("--build", default="")
    ap.add_argument("--device", default="cpu", help="cpu, or a gpu name such as CUDA0")
    ap.add_argument("--threads", type=int, default=min(12, os.cpu_count() or 4))
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--keep", action="store_true", help="keep the work directory")
    args = ap.parse_args()

    if not args.models:
        ap.error("--models (or VC_SMOKE_MODELS) is required")
    binary = args.bin or (build(args.build) if args.build else os.path.join(ROOT, "build", "bin", "llama-voicechat"))
    m = args.models
    argv = [binary, "-m", os.path.join(m, "nemotron_voicechat_11b-stt-llm-Q4_0.gguf"),
            "--mmproj", os.path.join(m, "mmproj-voicechat-perception-Q4_0.gguf"),
            "--tts", os.path.join(m, "voicechat-tts-Q4_0.gguf"),
            "--serve", "--session-seconds", "240", "--tts-seconds", "60", "--extra-decoding-seconds", "20",
            "--threads", str(args.threads)]
    if args.device != "cpu":
        argv += ["--device", args.device, "--tts-device", args.device, "-ngl", "99"]
    env = dict(os.environ, VC_NO_BARGE="1", VC_FORCE_BOS="1", VC_QUIET="6", VC_TTS_SKIP_LISTEN="1",
               GGML_CUDA_DISABLE_GRAPHS="1")

    work = tempfile.mkdtemp(prefix="voicechat-smoke-")
    q_hours, q_name = os.path.join(work, "q-hours.wav"), os.path.join(work, "q-name.wav")
    checks = []

    def check(name, ok, detail=""):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    t0 = time.monotonic()
    deadline = t0 + args.timeout
    eng = Engine(argv, env, os.path.join(work, "engine.log"))
    seen = []
    try:
        ready = eng.until("ready", deadline, seen)
        check("ready", ready.get("tts") is True, json.dumps(ready))

        eng.send(cmd="system", text=SYSTEM)
        eng.send(cmd="say", id=1, text=Q_HOURS, out=q_hours)
        eng.send(cmd="say", id=2, text=Q_NAME, out=q_name)
        # turn 1 answers; turn 2 is cancelled while still queued behind it
        eng.send(cmd="turn", audio=q_hours, out=os.path.join(work, "a1.wav"), stream_frames=12, initial_stream_frames=18)
        eng.send(cmd="turn", audio=q_hours, out=os.path.join(work, "a2.wav"))
        eng.send(cmd="cancel_turn", turn=2)
        eng.send(cmd="say", id=3, text=LONG_SAY, out=os.path.join(work, "s3.wav"), stream_frames=12)
        eng.send(cmd="cancel_say", id=3)
        eng.send(cmd="reset_system")
        eng.send(cmd="context", text=RECAP)
        eng.send(cmd="turn", audio=q_name, out=os.path.join(work, "a3.wav"))
        eng.send(cmd="ping")
        eng.until("pong", deadline, seen)
        eng.send(cmd="quit")
        eng.until("bye", deadline, seen)
        code = eng.proc.wait(timeout=60)
        check("clean exit", code == 0, "exit %d" % code)
    except Exception as e:  # report what was seen so far
        check("protocol", False, repr(e))
        eng.proc.kill()

    ends = [e for e in seen if e.get("kind") == "turn_end"]
    says = {e.get("say_id"): e for e in seen if e.get("kind") == "say_end"}
    errors = [e.get("message") for e in seen if e.get("kind") == "error"]
    check("no error events", not errors, "; ".join(map(str, errors)))
    check("question audio made", os.path.exists(q_hours) and os.path.exists(q_name))

    a1 = ends[0] if len(ends) > 0 else {}
    text1 = str(a1.get("text", "")).lower()
    check("answer uses the system prompt", "eight" in text1 or "8" in text1, a1.get("text", ""))
    parts = [e["path"] for e in seen if e.get("kind") == "audio" and e.get("turn") == 1 and "path" in e
             and e.get("source") != "say" and os.path.exists(e["path"])]
    secs, rms = wav_stats(parts)
    check("answer speech is not silent", secs > 1.0 and rms > 300, "%.2f s, rms %.0f, %d parts" % (secs, rms, len(parts)))

    a2 = ends[1] if len(ends) > 1 else {}
    check("queued turn cancelled by id", a2.get("turn") == 2 and a2.get("cancelled") is True, json.dumps(a2))
    s3 = says.get(3, {})
    check("say cancelled", s3.get("cancelled") is True, json.dumps(s3))

    a3 = ends[2] if len(ends) > 2 else {}
    check("recall after reset_system + context", "maria" in str(a3.get("text", "")).lower(), a3.get("text", ""))

    ok = all(c["ok"] for c in checks)
    print(json.dumps({"passed": ok, "seconds": round(time.monotonic() - t0), "work": work, "checks": checks}, indent=1))
    if ok and not args.keep:
        subprocess.run(["rm", "-rf", work])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
