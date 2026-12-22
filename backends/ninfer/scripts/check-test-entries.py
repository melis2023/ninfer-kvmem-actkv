#!/usr/bin/env python3
"""Every test and benchmark program's main() ends with a return statement.

A bundle (cmake/NinferBundles.cmake) compiles each program with `main` renamed, which loses main's
implicit `return 0`; the compiler then rejects a main() that falls off its end. A standalone build
of the same source accepts it, so this check reports it before a bundle is built.
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN = re.compile(r'^int main\([^)]*\)\s*\{.*?^\}', re.S | re.M)


def falls_off(source):
    """Whether main()'s last statement is a plain statement other than return or throw."""
    entry = MAIN.search(source)
    if entry is None:
        return False
    body = re.sub(r'//[^\n]*|/\*.*?\*/', '', entry[0], flags=re.S)[:-1].rstrip()
    if not body.endswith(';'):
        return body.endswith('{')
    last = re.split(r'[;{}]', body[:-1])[-1]
    return not re.match(r'\s*(return|throw)\b', last) and not re.search(r'\breturn\b[^;]*$', body[:-1])


def main():
    missing = []
    for top in ('tests', 'bench'):
        for folder, _, names in os.walk(os.path.join(ROOT, top)):
            for name in names:
                if name.endswith(('.cpp', '.cu')):
                    path = os.path.join(folder, name)
                    with open(path, encoding='utf-8', errors='replace') as source:
                        if falls_off(source.read()):
                            missing.append(os.path.relpath(path, ROOT))
    for path in sorted(missing):
        print(f'{path}: main() ends without a return statement')
    if missing:
        return 1
    print('ok: every test and benchmark main() returns')
    return 0


if __name__ == '__main__':
    sys.exit(main())
