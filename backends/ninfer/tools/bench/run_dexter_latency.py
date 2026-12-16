"""Step latency of a Dexter server, from the observation that asks to the actions it answers with.

Any server of the protocol answers: ninfer-serve with a Dexter-1 artifact, or the release's
dexter-server. Two loads, both over one connection as the release's client uses it:

  * back to back: every observation asks, and the next one leaves when the actions arrive (its time
    stamp stays on the 30 Hz grid);
  * paced: 30 observations a second with a frame each, every fourth asks (the release's schedule).

With --post the same loads go through ninfer-serve's synchronous POST /v1/step: a call brings the
captures since the last one, with the two frames that steps read, and waits for the actions.

Each runs over new screens (every frame differs and the cursor moves), over one screen with a moving
cursor (a step reads a new crop around the cursor only), and over one screen with a resting cursor.

    python run_dexter_latency.py --url ws://127.0.0.1:8000/ws --frames DIR

DIR holds screenshots as JPEG files; the largest group of one size is used. The key, if the server
has one, comes from --key-file. Needs `websockets` and `msgpack`.
"""

import argparse
import http.client
import json
import statistics
import time
from pathlib import Path
from urllib.parse import urlsplit

import msgpack
from websockets.sync.client import connect

PROTOCOL_VERSION = 106
CAPTURE_HZ = 30
REQUEST_STRIDE = 4
SESSION = "latency"
SCREENS = ("new screens", "moving cursor", "resting cursor")


def jpeg_size(data: bytes) -> tuple[int, int]:
    """Width and height from the frame header."""

    at = 2
    while at + 9 < len(data):
        marker, length = data[at + 1], int.from_bytes(data[at + 2:at + 4], "big")
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            height, width = (int.from_bytes(data[at + i:at + i + 2], "big") for i in (5, 7))
            return width, height
        at += 2 + length
    raise ValueError("not a JPEG file")


def read_frames(folder: Path) -> tuple[tuple[int, int], list[bytes]]:
    groups: dict[tuple[int, int], dict[bytes, None]] = {}
    for path in sorted(folder.glob("*.jpg")):
        data = path.read_bytes()
        groups.setdefault(jpeg_size(data), {})[data] = None
    if not groups:
        raise SystemExit(f"{folder} holds no .jpg files")
    size, frames = max(groups.items(), key=lambda item: len(item[1]))
    return size, list(frames)


class Client:
    def __init__(self, url: str, key: str | None, size: tuple[int, int], frame: bytes):
        headers = {"Authorization": f"Bearer {key}"} if key else None
        self.socket = connect(url, compression=None, max_size=None, additional_headers=headers)
        self.frame_id = 0
        area = {"x": 0, "y": 0, "w": size[0], "h": size[1]}
        self.send("config", protocol_version=PROTOCOL_VERSION, package_version="bench",
                  platform="linux", features=[])
        self.expect("server_config")
        self.send("view", display=area, wanted=area)
        capture = self.expect("view_set")["capture"]
        if capture != area:
            raise SystemExit(f"the server captures {capture}, not the frames' {area}")
        self.send("warmup", frame=frame)
        self.expect("warmup_done")

    def send(self, kind: str, **fields) -> None:
        self.socket.send(msgpack.packb({"type": kind, **fields}))

    def receive(self, timeout: float | None = 60) -> dict:
        return msgpack.unpackb(self.socket.recv(timeout=timeout))

    def expect(self, kind: str) -> dict:
        message = self.receive()
        if message["type"] != kind:
            raise SystemExit(f"expected {kind}, the server sent {message}")
        return message

    def begin(self) -> None:
        self.frame_id = 0
        self.send("session_begin", session_id=SESSION)
        self.expect("session_ready")
        self.send("instruction", session_id=SESSION, text="Click the Save button", frame_id=0)

    def end(self) -> None:
        self.send("session_end", session_id=SESSION)
        while self.receive()["type"] != "session_ended":
            pass

    def observe(self, frame: bytes, state: list[float], request: bool) -> None:
        self.send("obs", session_id=SESSION, frame=frame, state=state, frame_id=self.frame_id,
                  t=self.frame_id / CAPTURE_HZ, request=request)
        self.frame_id += 1


def cursor(step: int, moving: bool) -> list[float]:
    """A cursor that walks over the screen, or rests."""

    x, y = ((0.1 + step * 0.037) % 0.8 + 0.1, (0.3 + step * 0.023) % 0.8 + 0.1)
    return [x, y, 0.0, 0.0, 0.0] if moving else [0.5, 0.5, 0.0, 0.0, 0.0]


def capture_at(frames: list[bytes], screens: str, index: int) -> tuple[bytes, list[float]]:
    frame = frames[index % len(frames)] if screens == "new screens" else frames[0]
    return frame, cursor(index, screens != "resting cursor")


def back_to_back(client: Client, frames: list[bytes], steps: int, screens: str):
    for step in range(steps):
        frame, state = capture_at(frames, screens, step)
        sent = time.perf_counter()
        client.observe(frame, state, True)
        while (message := client.receive())["type"] != "actions":
            pass
        yield (time.perf_counter() - sent) * 1e3, message["inference_ms"]


def paced(client: Client, frames: list[bytes], steps: int, screens: str):
    sent, answers = {}, {}
    due = time.perf_counter()
    for capture in range(steps * REQUEST_STRIDE):
        while (left := due - time.perf_counter()) > 0:
            try:
                message = client.receive(timeout=left)
            except TimeoutError:
                break
            if message["type"] == "actions":
                answers[message["read_frame_id"]] = (time.perf_counter(), message["inference_ms"])
        asks = capture % REQUEST_STRIDE == 0
        frame, state = capture_at(frames, screens, capture)
        if asks:
            sent[client.frame_id] = time.perf_counter()
        client.observe(frame, state, asks)
        due += 1 / CAPTURE_HZ
    while max(answers, default=-1) < max(sent):
        message = client.receive()
        if message["type"] == "actions":
            answers[message["read_frame_id"]] = (time.perf_counter(), message["inference_ms"])
    for frame_id, (arrived, inference) in answers.items():
        if frame_id in sent:
            yield (arrived - sent[frame_id]) * 1e3, inference


class PostClient:
    """POST /v1/step over one kept connection."""

    def __init__(self, url: str, key: str | None):
        self.connection = http.client.HTTPConnection(urlsplit(url).netloc, timeout=60)
        self.headers = {"Content-Type": "application/msgpack"}
        if key:
            self.headers["Authorization"] = f"Bearer {key}"

    def call(self, method: str, path: str, body: bytes = b"") -> bytes:
        self.connection.request(method, path, body, self.headers)
        response = self.connection.getresponse()
        answer = response.read()
        if response.status >= 300:
            raise SystemExit(f"{method} {path}: {response.status} {answer.decode()}")
        return answer

    def begin(self) -> None:
        pass

    def end(self) -> None:
        self.call("DELETE", f"/v1/step/{SESSION}")

    def step(self, seen: list[dict]) -> dict:
        body = msgpack.packb({"session_id": SESSION, "instruction": "Click the Save button",
                              "observations": seen})
        return msgpack.unpackb(self.call("POST", "/v1/step", body))


def post_back_to_back(client: PostClient, frames: list[bytes], steps: int, screens: str):
    for step in range(steps):
        frame, state = capture_at(frames, screens, step)
        sent = time.perf_counter()
        answer = client.step([{"frame": frame, "state": state, "t": step / CAPTURE_HZ}])
        yield (time.perf_counter() - sent) * 1e3, answer["inference_ms"]


def post_paced(client: PostClient, frames: list[bytes], steps: int, screens: str):
    due, seen = time.perf_counter(), []
    for capture in range(steps * REQUEST_STRIDE):
        time.sleep(max(0.0, due - time.perf_counter()))
        due += 1 / CAPTURE_HZ
        frame, state = capture_at(frames, screens, capture)
        seen.append({"state": state, "t": capture / CAPTURE_HZ})
        # A step reads its own capture and the one six before it.
        if capture % REQUEST_STRIDE in (0, 2):
            seen[-1]["frame"] = frame
        if capture % REQUEST_STRIDE == 0:
            sent = time.perf_counter()
            answer = client.step(seen)
            yield (time.perf_counter() - sent) * 1e3, answer["inference_ms"]
            seen = []


LOADS = {"back_to_back": back_to_back, "paced": paced}
POST_LOADS = {"back_to_back": post_back_to_back, "paced": post_paced}


def summary(samples: list[tuple[float, float]], warm: int) -> dict:
    """Milliseconds; the first `warm` steps of a session fill its history and are left out."""

    total = sorted(a for a, _ in samples[warm:])
    return {"steps": len(total), "median": round(statistics.median(total), 2),
            "p95": round(total[min(len(total) - 1, int(len(total) * 0.95))], 2),
            "max": round(total[-1], 2),
            "server_median": round(statistics.median(b for _, b in samples[warm:]), 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--warm", type=int, default=20)
    parser.add_argument("--screens", choices=SCREENS, nargs="+", default=SCREENS)
    parser.add_argument("--loads", choices=tuple(LOADS), nargs="+", default=tuple(LOADS))
    parser.add_argument("--post", action="store_true", help="the synchronous POST /v1/step")
    args = parser.parse_args()
    size, frames = read_frames(args.frames)
    key = args.key_file.read_text().strip() if args.key_file else None
    client = PostClient(args.url, key) if args.post else Client(args.url, key, size, frames[0])
    report = {"size": f"{size[0]}x{size[1]}", "frames": len(frames)}
    for load in args.loads:
        run = (POST_LOADS if args.post else LOADS)[load]
        for screens in args.screens:
            client.begin()
            samples = list(run(client, frames, args.steps, screens))
            client.end()
            name = f"{load}, {screens}"
            report[name] = summary(samples, args.warm)
            print(f"{name}: {report[name]}", flush=True)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
