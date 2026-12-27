// SPDX-License-Identifier: Apache-2.0

let profiles;

async function loadProfiles() {
  const response = await fetch('/ui/syntax.json');
  if (!response.ok) throw new Error('Missing syntax profiles');
  const languages = new Map();
  for (const profile of await response.json()) {
    const { name, aliases, keywords, quotes, line, block, multiline = [], caseInsensitive } = profile;
    if (!/^[A-Za-z0-9 +#\/]{1,32}$/.test(name) ||
        !['"', "'\""].includes(quotes) || ![undefined, '#', '//', '--'].includes(line) ||
        (block && (block[0] !== '/*' || block[1] !== '*/')) ||
        !multiline.every(mark => ['`', "'''", '"""'].includes(mark))) continue;
    const language = { name, keywords: new Set(keywords.split(' ')), quotes, line, block, multiline, caseInsensitive };
    for (const alias of aliases) languages.set(alias, language);
  }
  return languages;
}

const identifier = /[\p{ID_Start}_$][\p{ID_Continue}$]*/uy;
const number = /(?:0[xX][\da-fA-F_]+|0[bB][01_]+|0[oO][0-7_]+|(?:\d[\d_]*(?:\.[\d_]*)?|\.\d[\d_]*)(?:[eE][+-]?\d+)?)/y;
const call = /[ \t]*\(/y;
const constants = new Set(['true', 'false', 'null', 'nil', 'nullptr', 'True', 'False', 'None']);

function stringEnd(text, start, mark, multiline) {
  let i = start + mark.length;
  while (i < text.length) {
    if (!multiline && text[i] === '\n') break;
    if (text.startsWith(mark, i)) return i + mark.length;
    i += text[i] === '\\' ? 2 : 1;
  }
  return Math.min(i, text.length);
}

function highlight(code, text, language) {
  const { keywords, line, block, quotes, multiline, caseInsensitive } = language;
  const fragment = document.createDocumentFragment();
  let end = 0, count = 0;
  for (let i = 0; i < text.length;) {
    const start = i;
    let kind;
    const mark = multiline.find(m => text.startsWith(m, i));
    identifier.lastIndex = number.lastIndex = i;
    if (line && text.startsWith(line, i)) {
      const newline = text.indexOf('\n', i);
      i = newline < 0 ? text.length : newline;
      kind = 'comment';
    } else if (block && text.startsWith(block[0], i)) {
      const close = text.indexOf(block[1], i + block[0].length);
      i = close < 0 ? text.length : close + block[1].length;
      kind = 'comment';
    } else if (mark || quotes.includes(text[i])) {
      i = stringEnd(text, i, mark || text[i], Boolean(mark));
      kind = 'string';
    } else if (identifier.test(text)) {
      i = identifier.lastIndex;
      const word = text.slice(start, i);
      const key = caseInsensitive ? word.toLowerCase() : word;
      call.lastIndex = i;
      if (keywords.has(key)) kind = constants.has(key) ? 'constant' : 'keyword';
      else if (call.test(text)) kind = 'entity';
    } else if (number.test(text)) {
      i = number.lastIndex;
      kind = 'constant';
    } else i++;
    if (!kind) continue;
    // Keep the original text if a dense block would create too many DOM nodes.
    if (++count > 2048) return;
    if (start > end) fragment.append(text.slice(end, start));
    const token = document.createElement('span');
    token.className = 'syntax-' + kind;
    token.textContent = text.slice(start, i);
    fragment.append(token);
    end = i;
  }
  if (!count) return;
  fragment.append(text.slice(end));
  code.replaceChildren(fragment);
}

export async function highlightCode(code, label, text, alias) {
  if (!alias || !text || text.length > 65536) return;
  profiles ??= loadProfiles().catch(() => new Map());
  const language = (await profiles).get(alias.toLowerCase());
  if (!language) return;
  label.textContent = language.name;
  highlight(code, text, language);
}
