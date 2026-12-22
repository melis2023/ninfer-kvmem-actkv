"""Compare short and long prompts on three tasks after a separate warmup."""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path
from urllib.request import Request, urlopen

REVISION = '7c39f7749efdf3a0ea5ab4181e3912ec9a0fb409'
TASKS = {
    'warmup': ('docs/maintainer/*.md', 'Explain the main engineering constraints to a new contributor.'),
    'guide': ('docs/*.md', 'Write a practical guide for a new user. Explain the main choices and give examples.'),
    'review': ('src/runtime/engine/*.cpp', 'Review the C++ implementation. Explain the control flow and propose tests for the most important state transitions.'),
    'python': ('tools/bench/*.py', 'Write Python unit tests for the first complete function in the excerpt. Include concrete inputs, expected results and edge cases.'),
}
WINDOW = 32


def sources():
    """Read published files in tree order, with the CLI guide first. Never use local changes as test data."""
    result = {}
    for task, (pattern, _) in TASKS.items():
        names = subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', REVISION,
                                         pattern.split('*')[0]], text=True)
        chunks = []
        size = 0
        for name in sorted(names.splitlines(), key=lambda x: x != 'docs/cli.md'):
            if not Path(name).match(pattern):
                continue
            text = subprocess.check_output(['git', 'show', f'{REVISION}:{name}']).decode()
            chunks.append(f'File: {name}\n{text}')
            size += len(text)
            if size > 260000:
                break
        result[task] = '\n\n'.join(chunks)
    return result


def unique_prefix(ids, count):
    """Drop a paragraph if it repeats a token window. Keep source order."""
    result = []
    seen = set()
    for block in ids:
        start = max(0, len(result) - WINDOW + 1)
        tail = result[start:] + block[:count - len(result)]
        candidate = set()
        for i in range(len(tail) - WINDOW + 1):
            window = tuple(tail[i:i + WINDOW])
            if window in seen or window in candidate:
                break
            candidate.add(window)
        else:
            result.extend(tail[len(result) - start:])
            seen.update(candidate)
            if len(result) == count:
                return result
    raise ValueError(f'Only {len(result)} distinct tokens available for {count} positions')


def prompts(post, texts):
    def tokenize(text, special=False):
        return post('/tokenize', dict(content=text, parse_special=special))['tokens']

    cases = {}
    for task, (_, instruction) in TASKS.items():
        marker = 'SOURCE_EXCERPT_HERE'
        content = (f'Use this excerpt from NInfer. Some sections are omitted.\n\n{marker}\n\n'
                   f'{instruction} Aim for 400 words.')
        template = post('/apply-template', dict(messages=[dict(role='user', content=content)],
                                                enable_thinking=False))['prompt']
        before, after = (tokenize(part, True) for part in template.split(marker))
        pieces = post('/tokenize', dict(content=texts[task], parse_special=False,
                                        with_pieces=True))['tokens']
        blocks = []
        block = []
        for piece in pieces:
            block.append(piece['id'])
            text = piece['piece']
            if isinstance(text, str) and '\n\n' in text:
                blocks.append(block)
                block = []
        if block:
            blocks.append(block)
        overhead = len(before) + len(after)
        body = unique_prefix(blocks, 32768 - overhead)
        for n in (512, 32768):
            ids = before + body[:n - overhead] + after
            windows = {tuple(ids[i:i + WINDOW]) for i in range(n - WINDOW + 1)}
            if len(ids) != n or len(windows) != n - WINDOW + 1:
                raise ValueError(f'Invalid length or duplicate {WINDOW}-token span in {task}')
            cases[task, n] = ids
    return cases


def measure(post, cases):
    for index, task in enumerate(TASKS):
        for n in ((32768, 512) if index % 2 else (512, 32768)):
            ids = cases[task, n]
            start = time.time()
            response = post('/v1/completions', dict(prompt=ids, max_tokens=129, temperature=0,
                                                     ignore_eos=True, stream=False))
            end = time.time()
            timing = response['timings']
            if (timing['prompt_n'], timing['cache_n'], timing['predicted_n']) != (n, 0, 129):
                raise ValueError(f'Incomplete request for {task} at {n} tokens: {timing}')
            choice = response['choices'][0]
            yield dict(task=task, n=n, rep=index, timing=timing, wall=end-start, begin=start,
                       prompt=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                       output=hashlib.sha256(choice['text'].encode()).hexdigest(),
                       finish=choice['finish_reason'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:18431')
    args = parser.parse_args()

    def post(path, body):
        req = Request(args.url + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
        with urlopen(req, timeout=3600) as response:
            return json.load(response)

    for sample in measure(post, prompts(post, sources())):
        print(json.dumps(sample), flush=True)


if __name__ == '__main__':
    main()
