"""저장소의 SwitchGate 파일에 개인 홈 경로가 없는지 (기계별 경로는 config/paths.yaml 로)"""
import os
import re
import unittest

SG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOME_RE = re.compile('/' + 'home' + r'/[A-Za-z0-9_.-]+')          # 이 파일 자체가 걸리지 않게 나눠 씀
SKIP_DIRS = {'__pycache__', '.pytest_cache', 'build', 'install', 'log'}


class NoHomePaths(unittest.TestCase):
    def test_no_home_paths(self):
        bad = []
        for root, dirs, files in os.walk(SG):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            for f in files:
                p = os.path.join(root, f)
                if os.path.relpath(p, SG) == os.path.join('config', 'paths.yaml'):
                    continue                     # 기계별 설정 (커밋하지 않는 파일)
                try:
                    text = open(p, encoding='utf-8').read()
                except (UnicodeDecodeError, OSError):
                    continue
                for n, line in enumerate(text.splitlines(), 1):
                    if HOME_RE.search(line):
                        bad.append(f'{os.path.relpath(p, SG)}:{n}')
        self.assertEqual(bad, [])


if __name__ == '__main__':
    unittest.main()
