// Put the team members (scripts/cells/team.md) and the Results Report (scripts/cells/report.md)
// into the executed notebook. Only those two markdown cells change; every code cell and output
// is copied as executed.
// Usage: node scripts/finalize.js <executed.ipynb> <out.ipynb>
const fs = require('fs');
const path = require('path');

const [inp, out] = process.argv.slice(2);
const nb = JSON.parse(fs.readFileSync(inp, 'utf8'));
const text = c => (Array.isArray(c.source) ? c.source.join('') : c.source);
const read = f => fs.readFileSync(path.join(__dirname, 'cells', f), 'utf8');
const toSource = s => s.replace(/\n+$/, '').split(/(?<=\n)/);

const changed = [];
for (const [heading, file] of [['### Team Members', 'team.md'], ['## Results Report', 'report.md']]) {
  const i = nb.cells.findIndex(c => c.cell_type === 'markdown' && text(c).startsWith(heading));
  if (i < 0) throw new Error(heading + ' cell not found');
  nb.cells[i].source = toSource(read(file));
  changed.push(i);
}

const before = JSON.parse(fs.readFileSync(inp, 'utf8'));
nb.cells.forEach((c, k) => {
  if (!changed.includes(k) && JSON.stringify(c) !== JSON.stringify(before.cells[k])) throw new Error('cell changed: ' + k);
});
fs.mkdirSync(path.dirname(out), { recursive: true });
fs.writeFileSync(out, JSON.stringify(nb, null, 1) + '\n');
console.log('wrote', out);
