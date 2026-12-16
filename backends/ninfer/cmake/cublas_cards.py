#!/usr/bin/env python3
"""Copy cuBLAS's static archives without the members that only unsupported cards use.

nvprune removes device code from a member's .nv_fatbin section. cuBLASLt also carries members that
serve Hopper and data-center Blackwell cards alone: kernel binaries in .cask_resource sections and
the host code of kernels whose device code is for those cards. This script leaves such a member out
of the copy when the rest of the library refers to it as a kernel binary or through a table of
kernel functions. A member that other code calls stays, because the call may run on every card.

No object file is changed. The generated C source defines the symbols the copies still refer to: an
empty binary for a kernel binary, and a function that ends the process for a kernel function.
"""
import argparse
import struct
from pathlib import Path

FATBIN_MAGIC = b'\x50\xed\x55\xba'
SHT_RELA, SHT_NOBITS = 4, 8
STT_OBJECT, STT_FUNC = 1, 2


def archive_members(data):
    """Offset, length (header and padding included) and contents of every object of an archive."""
    if data[:8] != b'!<arch>\n':
        raise ValueError('not an ar archive')
    position = 8
    while position < len(data):
        name = bytes(data[position:position + 16]).rstrip()
        size = int(bytes(data[position + 48:position + 58]))
        length = 60 + size + size % 2
        yield name, position, length, data[position + 60:position + 60 + size]
        position += length


class Object:
    def __init__(self, data):
        self.data = data
        table = struct.unpack_from('<Q', data, 0x28)[0]
        entry, count, names = struct.unpack_from('<HHH', data, 0x3A)
        if count == 0 and table:
            count = struct.unpack_from('<Q', data, table + 32)[0]
        heads = [struct.unpack_from('<IIQQQQIIQQ', data, table + i * entry) for i in range(count)]
        if names == 0xFFFF:
            names = heads[0][6]
        self.sections = [(self.string(heads[names][4] + head[0]), head) for head in heads]
        self.symbols = next((head for _, head in self.sections if head[1] == 2), None)

    def string(self, offset):
        end = offset
        while self.data[end]:
            end += 1
        return bytes(self.data[offset:end]).decode()

    def symbol(self, index):
        name, info, _, section, value, _ = struct.unpack_from('<IBBHQQ', self.data,
                                                              self.symbols[4] + 24 * index)
        strings = self.sections[self.symbols[6]][1][4]
        return strings + name, info >> 4, info & 15, section, value

    def definitions(self):
        for index in range(1, self.symbols[5] // 24 if self.symbols else 0):
            name, binding, kind, section, value = self.symbol(index)
            if binding and section:
                yield self.string(name), kind, section, value

    def binary_pointer(self, section, value):
        """Whether the object at this place is a pointer to a kernel binary's begin or end."""
        for _, head in self.sections:
            if head[1] != SHT_RELA or head[7] != section:
                continue
            for offset in range(head[4], head[4] + head[5], 24):
                place, info = struct.unpack_from('<QQ', self.data, offset)
                if place == value:
                    target = self.symbol(info >> 32)[3]
                    return (target < len(self.sections) and
                            self.sections[target][0].startswith('.cask_resource'))
        return False

    def references(self):
        """Undefined symbols of the relocations, each with whether code (not data) refers to it."""
        seen = {}
        for _, head in self.sections:
            if head[1] != SHT_RELA:
                continue
            code = bool(self.sections[head[7]][1][2] & 4)  # SHF_EXECINSTR
            for offset in range(head[4], head[4] + head[5], 24):
                index = struct.unpack_from('<Q', self.data, offset + 8)[0] >> 32
                if index not in seen:
                    name, binding, _, section, _ = self.symbol(index)
                    seen[index] = [self.string(name) if binding and not section else None, set()]
                seen[index][1].add(code)
        return {(name, code) for name, uses in seen.values() if name for code in uses}

    def architectures(self):
        """Architectures of the member's device images, and whether it is a kernel binary."""
        found, resource = set(), False
        for name, head in self.sections:
            if head[1] == SHT_NOBITS or not (name == '.nv_fatbin' or name.startswith('.cask_resource')):
                continue
            resource |= name != '.nv_fatbin'
            data = bytes(self.data[head[4]:head[4] + head[5]])
            module = data.find(FATBIN_MAGIC)
            while module >= 0:
                version, header, payload = struct.unpack_from('<HHQ', data, module + 4)
                if version != 1 or header != 16:
                    raise ValueError('unknown CUDA fatbinary framing')
                position, end = module + header, module + header + payload
                while position < end:
                    kind, _, head_size, size = struct.unpack_from('<HHIQ', data, position)
                    if kind not in (1, 2):
                        raise ValueError('unknown CUDA fatbinary entry')
                    if kind == 2:
                        found.add(struct.unpack_from('<I', data, position + 28)[0])
                    position += head_size + size
                module = data.find(FATBIN_MAGIC, end)
        return found, resource


def unsupported(architectures, cards):
    """Whether every image is for Hopper or a later major version that no listed card has."""
    majors = {card // 10 for card in cards}
    return bool(architectures) and all(a >= 90 and a // 10 not in majors for a in architectures)


def select(objects, cards):
    """Indices of the objects to leave out, and the symbols the others still need from them."""
    definers, binaries, dropped = {}, set(), set()
    for index, item in enumerate(objects):
        for name, *rest in item.definitions():
            definers.setdefault(name, []).append((index, *rest))
        architectures, resource = item.architectures()
        if unsupported(architectures, cards):
            dropped.add(index)
            if resource:
                binaries.add(index)
    references = [item.references() for item in objects]
    while True:
        needed, called = {}, set()
        for index, names in enumerate(references):
            if index in dropped:
                continue
            for name, code in names:
                owners = definers.get(name, ())
                if not owners or any(owner[0] not in dropped for owner in owners):
                    continue
                owner, kind, section, value = owners[0]
                if owner in binaries and kind == STT_OBJECT and objects[owner].binary_pointer(section, value):
                    needed[name] = 'binary'
                elif owner not in binaries and kind == STT_FUNC and not code:
                    needed[name] = 'function'
                else:
                    called.add(owner)
        if not called:
            return dropped, needed
        dropped -= called


def source(needed):
    lines = ['/* Generated by cmake/cublas_cards.py. */', '#include <stdio.h>', '#include <stdlib.h>',
             '#pragma GCC visibility push(hidden)',
             'static const unsigned long long ninfer_no_binary = 0;',
             '__attribute__((noreturn, used)) static void ninfer_no_kernel(void) {',
             '    fputs("ninfer: cuBLAS selected a kernel for a card this build does not support\\n", stderr);',
             '    abort();', '}']
    # A binary's two pointers, begin and end, are equal: the range is empty.
    forms = {'binary': 'const void* {0} = &ninfer_no_binary;',
             'function': 'void {0}(void) __attribute__((alias("ninfer_no_kernel")));'}
    lines += [forms[kind].format(name) for name, kind in sorted(needed.items())]
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--cards', required=True, help='comma-separated architectures, such as 80,86,120')
    parser.add_argument('--source', type=Path, required=True, help='generated C source')
    parser.add_argument('--output', type=Path, required=True, help='directory of the archive copies')
    parser.add_argument('archives', type=Path, nargs='+')
    args = parser.parse_args()
    cards = [int(card) for card in args.cards.split(',')]
    layouts, objects = [], []
    for path in args.archives:
        data = memoryview(path.read_bytes())
        layout = []
        for name, position, length, contents in archive_members(data):
            index = None
            if bytes(contents[:4]) == b'\x7fELF':
                index = len(objects)
                objects.append(Object(contents))
            # The symbol index names member offsets that change; the caller runs ranlib on the copy.
            if name not in (b'/', b'/SYM64/'):
                layout.append((position, length, index))
        layouts.append((path, data, layout))
    dropped, needed = select(objects, cards)
    args.output.mkdir(parents=True, exist_ok=True)
    for path, data, layout in layouts:
        with (args.output / path.name).open('wb') as target:
            target.write(data[:8])
            for position, length, index in layout:
                if index not in dropped:
                    target.write(data[position:position + length])
    args.source.write_text(source(needed))
    size = sum(len(objects[index].data) for index in dropped)
    print(f'cuBLAS: left out {len(dropped)} of {len(objects)} objects ({size / 2**20:.0f} MiB) '
          f'for cards other than {args.cards}; {len(needed)} symbols stand in')


if __name__ == '__main__':
    main()
