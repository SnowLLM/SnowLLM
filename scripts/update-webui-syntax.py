# SPDX-License-Identifier: Apache-2.0
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
from urllib.request import urlopen
import zipfile

STATIC = Path(__file__).resolve().parents[1] / 'src/snowllm/daemon/static'
SCITE = 'https://www.scintilla.org/scite570.zip'
SCITE_SHA256 = 'ada5f87a6721b51f162709b339a8d15e11a566e14a6ee80ab7eafbba5a0dbd88'
PRIMER = 'https://registry.npmjs.org/@primer/primitives/-/primitives-11.10.1.tgz'
PRIMER_SHA256 = '759ed504b1bf0ec1017428dfbe5cb84359b6a767a6c954941b4d1150d772510d'


def download(url, digest):
    with urlopen(url, timeout=30) as response:
        data = response.read(16 * 1024 * 1024)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Unexpected archive digest for {url}')
    return io.BytesIO(data)


def languages(archive):
    profiles = []
    props = {}
    for name in ('cpp', 'python', 'bash', 'json', 'rust', 'sql', 'yaml'):
        source = archive.read(f'scite/src/{name}.properties').decode().replace('\r\n', '\n')
        props[name] = dict(line.split('=', 1) for line in source.replace('\\\n', '').splitlines()
                           if '=' in line and not line.startswith('#'))

    def add(name, aliases, source, keys, *, comments=None, extra='', multiline=(), quotes="'\"", fold=False):
        words = set(extra.split())
        for key in keys.split():
            words.update(props[source][key].split())
        if source == 'sql':
            words.difference_update({'end-exec', 'some|'})
            words.update(('some', 'limit', 'offset', 'returning'))
        if not all(re.fullmatch(r'[A-Za-z_]\w{0,63}', w, re.ASCII) for w in words):
            raise ValueError(f'Unexpected keyword in {name}')
        profile = dict(name=name, aliases=aliases.split(), keywords=' '.join(sorted(words)), quotes=quotes)
        if comments:
            data = props[comments]
            line = data['comment.block.' + comments].removesuffix('~')
            if line not in ('//', '#', '--'):
                raise ValueError(line)
            profile['line'] = line
            if 'comment.stream.start.' + comments in data:
                pair = [data['comment.stream.' + end + '.' + comments] for end in ('start', 'end')]
                if pair != ['/*', '*/']:
                    raise ValueError(pair)
                profile['block'] = pair
        if multiline:
            profile['multiline'] = multiline
        if fold:
            profile['caseInsensitive'] = True
        profiles.append(profile)

    add('Python', 'py python python3 py3', 'python', 'keywordclass.python3', comments='python',
        extra='async await', multiline=("'''", '"""'))
    cpp = 'keywordclass.cpp'
    add('C / C++', 'c h cpp c++ cxx cc hpp', 'cpp', cpp, comments='cpp')
    add('HIP / CUDA', 'hip hipcpp cuda cu', 'cpp', cpp, comments='cpp',
        extra='__device__ __host__ __global__ __shared__ __constant__ __forceinline__ __restrict__')
    add('C#', 'csharp cs c#', 'cpp', 'keywordclass.cs', comments='cpp')
    add('Java', 'java', 'cpp', 'keywordclass.java', comments='cpp')
    add('Go', 'go golang', 'cpp', 'keywordclass.go', comments='cpp', multiline=('`',))
    add('JavaScript', 'js javascript jsx mjs', 'cpp', 'keywordclass.javascript', comments='cpp', multiline=('`',))
    add('TypeScript', 'ts typescript tsx', 'cpp', 'keywordclass.javascript', comments='cpp', multiline=('`',),
        extra='interface type implements declare enum keyof readonly string number boolean unknown never any')
    add('Rust', 'rust rs', 'rust', 'keywords.$(file.patterns.rust) keywords2.$(file.patterns.rust)',
        comments='rust', extra='async await dyn move where Self usize isize')
    add('Bash', 'bash sh shell zsh', 'bash', 'bash_keywords1 bash_keywords2', comments='bash')
    add('JSON', 'json', 'json', 'keywords.$(file.patterns.json)', quotes='"')
    add('YAML', 'yaml yml', 'yaml', 'keywords.$(file.patterns.yaml)', comments='yaml', extra='null', fold=True)
    add('SQL', 'sql', 'sql', 'keywords.$(file.patterns.sql)', comments='sql', fold=True)
    return json.dumps(profiles, indent=2) + '\n'


def palette(archive, theme):
    data = archive.extractfile(f'package/dist/css/functional/themes/{theme}.css').read().decode()
    colors = dict(re.findall(r'--([\w-]+): (#[0-9a-fA-F]{6});', data))
    names = {'bg': 'bgColor-default', 'fg': 'fgColor-default', 'header': 'bgColor-muted',
             'border': 'borderColor-default'}
    for token in ('keyword', 'string', 'constant', 'comment', 'entity'):
        names[token] = 'prettylights-syntax-' + token
    return ''.join(f'  --syntax-{name}: {colors[key]};\n' for name, key in names.items())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='compare pinned data without writing')
    args = parser.parse_args()
    with zipfile.ZipFile(download(SCITE, SCITE_SHA256)) as scite:
        profiles = languages(scite)
        license_text = scite.read('scite/License.txt').decode()
    with tarfile.open(fileobj=download(PRIMER, PRIMER_SHA256)) as primer:
        dark, light = palette(primer, 'dark'), palette(primer, 'light')
        mit = primer.extractfile('package/LICENSE').read().decode()
    css = ('/* Generated by scripts/update-webui-syntax.py. See syntax-LICENSE.txt. */\n'
           ':root {\n' + dark + '}\n@media (prefers-color-scheme: light) {\n  :root {\n'
           + ''.join('  ' + line for line in light.splitlines(True)) + '  }\n}\n')
    notices = f'syntax.json — SciTE properties\n{SCITE}\n\n{license_text}\n\nsyntax.css — GitHub Primer\n{PRIMER}\n\n{mit}'
    notices = '\n'.join(line.rstrip() for line in notices.splitlines()) + '\n'
    for file, data in [('syntax.json', profiles), ('syntax.css', css), ('syntax-LICENSE.txt', notices)]:
        path = STATIC / file
        if args.check:
            if path.read_text(encoding='utf-8') != data:
                raise SystemExit(f'Out of date: {path}')
        else:
            path.write_text(data, encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
