"""Compare Qwen4 generation with and without the standalone DSpine2-b8 drafter."""

import argparse
import json
import socket
import subprocess
import threading
import urllib.request


def generate(args, draft):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    cmd = [args.server, args.target, '--host', '127.0.0.1', '--port', str(port),
           '--ngram-table', args.ngram, '--ngram-residency', 'disk', '--kv-dtype', 'bf16',
           '--kv-resident', 'all', '--max-context', '4096', '--prefill-chunk', '256',
           '--expert-residency', 'disk', '--expert-cache-mib', '512']
    if args.gumbel:
        cmd.append('--gumbel-sampling')
    if draft:
        cmd += ['--spec', 'dspine', '--draft-model', args.draft, '--draft-tokens', str(args.steps)]
    else:
        cmd += ['--spec', 'none']
    ready = threading.Event()
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors='replace') as server:
        def read_logs():
            for line in server.stdout:
                if 'listening on' in line:
                    ready.set()
                if 'ERROR' in line:
                    print(line.rstrip())
            ready.set()

        reader = threading.Thread(target=read_logs, daemon=True)
        reader.start()
        try:
            if not ready.wait(120) or server.poll() is not None:
                raise RuntimeError('ninfer-serve failed to start')
            long_prompt = ' blue' * 2050 + '\nThe number after 41 is'
            cases = [('The capital of France is', 0), ('The capital of France is', 0.7),
                     ('def fibonacci(n):\n    ', 0), ('请用中文介绍北京的三个著名景点。', 0),
                     (long_prompt, 0), (long_prompt, 0)]
            results = []
            accepted = 0
            for prompt, temperature in cases:
                data = dict(prompt=prompt, temperature=temperature, seed=42, max_tokens=16)
                request = urllib.request.Request(f'http://127.0.0.1:{port}/v1/completions',
                                                 json.dumps(data).encode(),
                                                 {'Content-Type': 'application/json'})
                with urllib.request.urlopen(request, timeout=180) as response:
                    answer = json.load(response)
                timings = answer['timings']
                text = answer['choices'][0]['text']
                if not text or (draft and not timings.get('draft_n')):
                    raise RuntimeError(f'empty generation or no speculative round: {answer}')
                accepted += timings.get('draft_n_accepted', 0)
                print('draft' if draft else 'base', timings['prompt_n'], timings['cache_n'],
                      timings.get('draft_n_accepted'), timings.get('draft_n'), ascii(text))
                results.append(text)
            if draft and not accepted:
                raise RuntimeError('no draft accepted')
            return results
        finally:
            server.terminate()
            server.wait()
            reader.join()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('server', 'target', 'draft', 'ngram'):
        parser.add_argument(arg)
    parser.add_argument('--gumbel', action='store_true')
    parser.add_argument('--steps', type=int, choices=range(1, 8), default=7)
    options = parser.parse_args()
    if generate(options, False) != generate(options, True):
        raise SystemExit('DSpine2 changed target text')
    print('DSpine2 generation: PASS')
