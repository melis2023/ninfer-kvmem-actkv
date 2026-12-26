"""Check build admission with Git history and isolated registry/API responses."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('change_scopes', ROOT / '.github/scripts/change_scopes.py')
SCOPES = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCOPES)


class ChangeScopesTest(unittest.TestCase):
    def test_empty_and_documentation_changes_have_no_work(self):
        for paths in ([], ['README.md', 'docs/guide.md', 'AGENTS.md'], ['src/models/README.md']):
            self.assertFalse(any(SCOPES.classify(paths).values()))

    def test_release_notes_and_pipeline_controls_do_not_compile(self):
        result = SCOPES.classify(['.github/scripts/render-native-release-notes.py',
                                  '.github/scripts/publish-native-release.sh',
                                  '.github/workflows/native-release.yml',
                                  '.github/scripts/change_scopes.py', 'tests/release/test_native_publication.py'])
        for scope in ['changed', 'native', 'docker']:
            self.assertFalse(result[scope])
        self.assertTrue(result['release_tools'])

    def test_product_sources_and_compiler_inputs_build_both(self):
        for path in ['src/ops/foo.cu', 'include/ninfer/engine.h', 'apps/launcher/main.cpp',
                     'third_party/ggml/a.cpp', 'cmake/NinferRuntime.cmake', 'CMakePresets.json',
                     '.github/scripts/configure-linux-build.sh', '.github/workflows/native-linux.yml',
                     'scripts/fetch-media-sources.sh', 'cmake/MediaSources.cmake', 'bench/inference/ninfer_bench.cpp', 'bench/inference/benchmarks.cmake']:
            with self.subTest(path=path):
                result = SCOPES.classify([path])
                self.assertTrue(result['native'])
                self.assertTrue(result['changed'])

    def test_data_compiled_into_a_host_unit_builds_both(self):
        for path, unit in SCOPES.HOST_DATA.items():
            with self.subTest(path=path):
                self.assertTrue((ROOT / path).is_file() and (ROOT / unit).is_file())
                result = SCOPES.classify([path])
                self.assertTrue(result['native'] and result['changed'] and result['host'])
                self.assertEqual(SCOPES.object_shards([path], []), 0)

    def test_shipped_files_select_packaging_without_object_jobs(self):
        for path in ['docs/release-archive-linux.md', 'docs/release-archive-windows.md', 'LICENSE',
                     'configs/model.json', 'scripts/nvidia-application-profile.json', 'scripts/package-release.sh']:
            with self.subTest(path=path):
                scopes = SCOPES.classify([path])
                self.assertTrue(scopes['native'])
                self.assertFalse(scopes['changed'])
                self.assertFalse(SCOPES.object_shards([path], []))

    def test_catalog_and_chat_updates_reach_the_release_and_launcher_checks(self):
        for name in ('model-catalog.txt', 'chat-models.txt', 'chat.sh', 'chat.bat', 'setup-chat.sh', 'setup-chat.ps1'):
            path = 'scripts/' + name
            result = SCOPES.classify([path])
            with self.subTest(path=path):
                for key in ('native', 'linux_scripts', 'linux_runtime', 'release_tools'):
                    self.assertTrue(result[key])
                self.assertFalse(result['changed'])
                self.assertEqual(SCOPES.object_shards([path], []), 0)

    def test_object_jobs_follow_the_include_graph(self):
        includes = [('src/ops/a/kernel.cu', 'ops/a/kernel.cuh'), ('src/ops/a/kernel.cuh', '../common/shape.h'),
                    ('src/serving/server.cpp', 'serving/server.h'), ('src/serving/server.h', 'ninfer/engine.h')]
        for paths, needed in [
                (['src/serving/server.cpp'], False), (['include/ninfer/engine.h'], False),
                (['src/runtime/engine/device_profiles.json', 'scripts/run.sh', 'docs/guide.md'], False),
                (['src/ops/common/shape.h'], False), (['src/ops/a/kernel.cu'], False),
                (['src/ops/a/new.cuh'], True), (['src/ops/a/sources.cmake'], True),
                (['cmake/runtime_dispatch.cpp.in'], True), (['CMakeLists.txt'], True),
                (['third_party/ggml-quants/a.h'], True)]:
            with self.subTest(paths=paths):
                self.assertEqual(SCOPES.object_shards(paths, includes), 8 if needed else 0)

    def test_host_work_uses_the_smallest_matrix_with_capacity(self):
        for multiple, expected in [(1, 0), (2, 2), (4, 4), (5, 8)]:
            count = SCOPES.PACKAGE_SECONDS * multiple // SCOPES.DEFAULT_HOST_SECONDS
            includes = [(f'src/serving/{index}.cpp', 'ninfer/engine.h') for index in range(count)]
            self.assertEqual(SCOPES.object_shards(['include/ninfer/engine.h'], includes), expected)
        heavy = sorted(SCOPES.HOST_WEIGHTS, key=SCOPES.HOST_WEIGHTS.get, reverse=True)
        self.assertEqual(SCOPES.object_shards(heavy, []), 2)
        self.assertEqual(SCOPES.object_shards(heavy + ['CMakeLists.txt'], []), 8)

    def test_cuda_cost_follows_includes_and_counts_each_unit_once(self):
        paths = ['src/ops/common/shape.h', 'src/ops/a/kernel.cuh']
        includes = [('src/ops/a/kernel.cuh', '../common/shape.h')]
        for count, expected in ((1, 0), (5, 2), (9, 4), (17, 8)):
            users = [(f'src/ops/a/unit_{i}.cu', 'kernel.cuh') for i in range(count)]
            self.assertEqual(SCOPES.object_shards(paths, includes + users + users), expected)
        slow = max(SCOPES.CUDA_WEIGHTS, key=SCOPES.CUDA_WEIGHTS.get)
        self.assertGreater(SCOPES.object_shards([slow], []), 0)
        self.assertEqual(SCOPES.object_shards(['src/ops/generated.cu.in'], []), 8)

    def test_repository_include_graph_reaches_cuda_units(self):
        includes = list(SCOPES.include_lines())
        self.assertTrue(SCOPES.object_shards(['src/ops/common/device_route.h'], includes))
        self.assertFalse(SCOPES.object_shards(['apps/launcher/selection.h'], includes))

    def test_tests_and_python_tools_do_not_repackage_native(self):
        for path in ['tests/test_sampling.cpp', 'tests/fixtures/media/vp9.mkv', 'tests/cmake/CoreTests.cmake',
                     'bench/ops/kernel_bench.cu', 'tools/tp_probe.cu']:
            with self.subTest(path=path):
                result = SCOPES.classify([path])
                self.assertTrue(result['changed'])
                self.assertFalse(result['native'])
        for path in ['scripts/build-native.bat', 'scripts/build.ps1']:
            self.assertFalse(SCOPES.classify([path])['native'])
        self.assertFalse(SCOPES.object_shards(['configs/model.json', 'bench/ops/kernel_bench.cu'], []))
        result = SCOPES.classify(['tools/convert/foo.py', 'tests/convert/test_foo.py'])
        self.assertTrue(result['python'])
        self.assertFalse(result['changed'])
        self.assertFalse(result['native'])

    def test_windows_scopes_keep_both_compilers_and_limit_test_only_changes(self):
        for unit in ('tests/ops/test_a.cu', 'tests/models/test_b.cpp'):
            scopes = SCOPES.classify([unit, 'docs/guide.md'])
            self.assertTrue(scopes['host'] and scopes['changed'])
            self.assertFalse(scopes['msvc_full'])
            for other in ('src/kernel.cu', 'include/ninfer/model.h', 'tests/CMakeLists.txt',
                          'tests/common/helpers.h', 'bench/ops/a.cu', 'scripts/check-host-compile.py'):
                self.assertTrue(SCOPES.classify([unit, other])['msvc_full'])
        fixtures = SCOPES.classify(['tests/fixtures/media/video.mp4'])
        self.assertTrue(fixtures['changed'])
        self.assertFalse(fixtures['host'])

    def test_runtime_and_calculator_changes_select_their_checks(self):
        result = SCOPES.classify(['scripts/run.sh'])
        self.assertTrue(result['native'])
        self.assertTrue(result['linux_scripts'])
        self.assertFalse(result['changed'])
        result = SCOPES.classify(['docs/config-calculator.html'])
        self.assertTrue(result['calculator'])
        self.assertFalse(result['changed'])


class BuildInputsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.git('init', '-q')
        self.git('config', 'user.name', 'test')
        self.git('config', 'user.email', 'test@example.invalid')
        self.git('commit', '--allow-empty', '-qm', 'base')
        self.base = self.git('rev-parse', 'HEAD').strip()
        bindir = self.root / 'bin'
        bindir.mkdir()
        gh = bindir / 'gh'
        gh.write_text('''#!/usr/bin/env python3.11
import json, os, sys
route = next(arg for arg in sys.argv if arg.startswith("repos/"))
if "/pulls?" in route:
    sha = route.split("/")[-2]
    tip = json.loads(os.environ.get("TEST_PRS", "{}")).get(sha)
    print(json.dumps([[dict(merge_commit_sha=tip, merged_at="now",
          base=dict(ref="master", repo=dict(full_name="test/ninfer")))]] if tip else [[]]))
elif route.endswith("/commits/master"):
    print(os.environ["TEST_HEAD"])
elif route.endswith("/releases/latest"):
    print(os.environ["TEST_BASE"])
else:
    raise SystemExit("Unexpected API call: " + route)
''')
        gh.chmod(0o755)
        self.git('remote', 'add', 'origin', str(self.root))
        self.env = dict(os.environ, PATH=f'{bindir}:{os.environ["PATH"]}', TEST_BASE=self.base,
                        GITHUB_EVENT_NAME='push', GITHUB_REF='refs/heads/master', GITHUB_REPOSITORY='test/ninfer')

    def git(self, *args):
        return subprocess.check_output(['git', *args], cwd=self.root, text=True)

    def commit(self, path):
        file = self.root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text('changed\n')
        self.git('add', path)
        self.git('commit', '-qm', path)
        return self.git('rev-parse', 'HEAD').strip()

    def scopes(self, native=False):
        p = subprocess.run(['bash', str(ROOT / '.github/scripts/build-inputs.sh'), *(['--native'] if native else [])],
                           cwd=self.root, env=self.env, text=True, capture_output=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        return dict(line.split('=') for line in p.stdout.splitlines())

    def test_forks_can_use_the_public_build_image_without_a_registry_login(self):
        docker = self.root / 'bin/docker'
        docker.write_text('#!/bin/bash\n[[ "$1 $2 $3" == "buildx imagetools inspect" && "$4" == *:cuda12.9.2-* ]]\n')
        docker.chmod(0o755)
        env = self.env | {'FORK': 'true'}
        env.pop('GH_TOKEN', None)
        output = subprocess.check_output(['bash', str(ROOT / '.github/scripts/linux-toolchain.sh'), 'resolve'],
                                         cwd=self.root, env=env, text=True, stderr=subprocess.PIPE)
        images = json.loads(output.removeprefix('images='))
        self.assertEqual(list(images), ['12.9.2'])
        self.assertTrue(images['12.9.2'].startswith('ghcr.io/test/ninfer-linux-build:cuda12.9.2-'))

    def test_public_cache_key_follows_cuda_sources_headers_toolchain_and_toolkit(self):
        def key(cuda='12.9.2'):
            return subprocess.check_output(['bash', str(ROOT / '.github/scripts/linux-toolchain.sh'), 'cache-key'],
                                           cwd=self.root, env=self.env | {'CUDA_VERSION': cuda}, text=True)

        first = key()
        self.commit('docs/guide.md')
        self.assertEqual(key(), first)
        keys = {first, key('13.4.3')}
        for path in ('src/kernel.cu', 'src/common.h', '.github/linux-toolchain/Dockerfile'):
            self.commit(path)
            keys.add(key())
        self.assertEqual(len(keys), 5)

    def test_empty_pr_and_documentation_skip_all_jobs(self):
        self.git('commit', '--allow-empty', '-qm', 'empty')
        self.env.update(GITHUB_EVENT_NAME='pull_request', GITHUB_REF='refs/pull/1/merge')
        outputs = self.scopes()
        self.assertEqual(outputs.pop('shard_count'), '0')
        self.assertEqual(json.loads(outputs.pop('shards')), [0])
        self.assertEqual(outputs, dict.fromkeys(SCOPES.SCOPES, 'false'))

    def route(self, before, after, prs=None, head=None):
        env = self.env | dict(TEST_PRS=json.dumps(prs or {}), TEST_HEAD=head or after)
        run = subprocess.run(['python3.11', str(ROOT / '.github/scripts/master_push.py'),
                              'route', before, after], cwd=self.root, env=env, text=True, capture_output=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        result = dict(line.split('=', 1) for line in run.stdout.splitlines())
        return result['ci'] == 'true', result['release'] == 'true', json.loads(result['scopes'])

    def test_guide_during_code_build_does_not_replace_it(self):
        code = self.commit('src/kernel.cu.in')
        guide = self.commit('docs/guide.md')
        self.assertEqual(self.route(self.base, code, {code: code}, head=guide)[:2], (False, True))
        self.assertEqual(self.route(code, guide)[:2], (False, False))
        config = self.commit('configs/model.json')
        self.assertEqual(self.route(self.base, code, {code: code}, head=config)[:2], (False, False))
        self.assertTrue(self.route(guide, config)[1])
        self.assertEqual(self.scopes(native=True)['objects'], 'true')
        self.env['TEST_BASE'] = code
        self.assertEqual(self.scopes(native=True)['objects'], 'false')

    def test_catalog_update_admits_release_and_supersedes_older_catalog(self):
        code = self.commit('src/kernel.cu')
        catalog = self.commit('scripts/model-catalog.txt')
        self.assertFalse(self.route(self.base, code, head=catalog)[1])
        self.assertTrue(self.route(code, catalog)[1])
        self.env['TEST_BASE'] = code
        self.assertEqual(self.scopes(native=True)['shard_count'], '0')

    def test_direct_and_rebased_pr_in_one_push(self):
        direct = self.commit('tools/convert/model.py')
        first = self.commit('src/kernel.cu')
        last = self.commit('src/engine.cpp')
        associations = {first: last, last: last}
        ci, release, scopes = self.route(self.base, last, associations)
        self.assertTrue(ci and release and scopes['python'])
        self.assertFalse(scopes['changed'])
        self.assertEqual(self.route(direct, last, associations)[:2], (False, True))
        doc = self.commit('README.md')
        ci, release, scopes = self.route(direct, doc)  # direct multi-commit push ending in a guide
        self.assertTrue(ci and release and scopes['changed'])

    def test_merge_and_squash_get_no_second_ci(self):
        self.git('checkout', '-qb', 'feature')
        self.commit('tests/ops/test.cpp')
        self.git('checkout', '-q', '--detach', self.base)
        self.git('merge', '--no-ff', '-qm', 'custom subject', 'feature')
        merge = self.git('rev-parse', 'HEAD').strip()
        self.assertEqual(self.route(self.base, merge, {merge: merge})[:2], (False, False))
        self.git('checkout', '-q', '--detach', self.base)
        self.git('merge', '--squash', 'feature')
        self.git('commit', '-qm', 'custom subject')
        squash = self.git('rev-parse', 'HEAD').strip()
        self.assertEqual(self.route(self.base, squash, {squash: squash})[:2], (False, False))
        self.assertEqual(self.route(self.base, squash)[:2], (True, False))
        self.assertEqual(self.route(squash, self.base)[:2], (True, False))

    def test_manual_dispatch_forces_all_and_missing_base_does_not_build(self):
        self.env['GITHUB_EVENT_NAME'] = 'workflow_dispatch'
        outputs = self.scopes()
        self.assertEqual(outputs.pop('shard_count'), '8')
        self.assertEqual(json.loads(outputs.pop('shards')), list(range(8)))
        self.assertEqual(outputs, dict.fromkeys(SCOPES.SCOPES, 'true'))
        self.env.update(GITHUB_EVENT_NAME='push', TEST_BASE='')
        p = subprocess.run(['bash', str(ROOT / '.github/scripts/build-inputs.sh'), '--native'],
                           cwd=self.root, env=self.env, text=True, capture_output=True)
        self.assertNotEqual(p.returncode, 0)
        self.assertNotIn('=true', p.stdout)
