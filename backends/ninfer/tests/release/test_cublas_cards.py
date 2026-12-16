"""Filter a small stand-in for cuBLAS's archives, link the copy and run it."""
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / 'cmake/cublas_cards.py'

# An image entry of a fatbinary: kind 2, a 64-byte header with the architecture at byte 28.
PRELUDE = '''
struct Image { unsigned magic; unsigned short version, header; unsigned long long payload;
               unsigned short kind, pad; unsigned head; unsigned long long size;
               unsigned fields[3], arch, rest[8]; };
#define IMAGE(name, where, sm) __attribute__((section(where), used)) static struct Image name = \\
    {0xBA55ED50, 1, 16, 64, 2, 0, 64, 0, {0}, sm, {0}};
'''
MEMBERS = {
    'table': '''void hopper(void); void ampere(void); void server(void);
                void (*kernels[])(void) = {ampere, hopper, server};
                void choose(int i) { kernels[i](); }''',
    'ampere': 'IMAGE(image, ".nv_fatbin", 80) int runs; void ampere(void) { runs++; }',
    'hopper': 'IMAGE(image, ".nv_fatbin", 90) void hopper(void) {}',
    'server': 'IMAGE(image, ".nv_fatbin", 100) void server(void) {}',
    'blackwell': 'IMAGE(image, ".nv_fatbin", 120) int blackwell(void) { return 120; }',
    # Other code calls this one, so it may run on every card.
    'factory': 'IMAGE(image, ".nv_fatbin", 100) int factory(void) { return 7; }',
    'binary100': '''IMAGE(image, ".cask_resource", 100)
                    const void *begin100 = &image, *end100 = &image + 1;''',
    'binary120': '''IMAGE(image, ".cask_resource", 120)
                    const void *begin120 = &image, *end120 = &image + 1;''',
    'uses': '''extern const char *begin100, *end100, *begin120, *end120; int factory(void);
               long size100(void) { return end100 - begin100; }
               long size120(void) { return end120 - begin120; }
               int made(void) { return factory(); }''',
}
MAIN = '''#include <stdio.h>
#include <stdlib.h>
void choose(int); long size100(void), size120(void); int made(void); extern int runs;
int main(int count, char **args) {
    choose(atoi(args[1]));
    printf("%d %ld %ld %d\\n", runs, size100(), size120(), made());
}'''


@unittest.skipUnless(sys.platform == 'linux' and platform.machine() == 'x86_64' and shutil.which('cc'),
                     'needs a Linux x86-64 C compiler')
class CublasCardsTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.dir = Path(temporary.name)
        for name, text in MEMBERS.items():
            (self.dir / f'{name}.c').write_text(PRELUDE + text)
            self.run_tool('cc', '-fPIC', '-c', f'{name}.c')
        self.run_tool('ar', 'rcs', 'libfake.a', *(f'{name}.o' for name in MEMBERS))
        (self.dir / 'main.c').write_text(MAIN)

    def run_tool(self, *command):
        return subprocess.run(command, cwd=self.dir, check=True, text=True, capture_output=True).stdout

    def build(self, cards):
        self.run_tool(sys.executable, '-B', str(TOOL), '--cards', cards, '--source', 'absent.c',
                      '--output', 'copy', 'libfake.a')
        self.run_tool('ranlib', 'copy/libfake.a')
        self.run_tool('cc', 'main.c', 'copy/libfake.a', 'absent.c', '-o', 'program')
        return set(self.run_tool('ar', 't', 'copy/libfake.a').split())

    def test_only_objects_of_unsupported_cards_leave(self):
        left = {f'{name}.o' for name in MEMBERS} - self.build('80,86,120')
        self.assertEqual(left, {'hopper.o', 'server.o', 'binary100.o'})
        self.assertEqual(self.run_tool('./program', '0').split(), ['1', '0', '80', '7'])

    def test_consumer_blackwell_leaves_a_build_without_it(self):
        left = {f'{name}.o' for name in MEMBERS} - self.build('70,80')
        self.assertEqual(left, {'hopper.o', 'server.o', 'binary100.o', 'binary120.o', 'blackwell.o'})
        self.assertEqual(self.run_tool('./program', '0').split(), ['1', '0', '0', '7'])

    def test_a_missing_kernel_ends_the_process_with_a_message(self):
        self.build('80')
        result = subprocess.run(['./program', '1'], cwd=self.dir, text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('a card this build does not support', result.stderr)


if __name__ == '__main__':
    unittest.main()
