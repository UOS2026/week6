// Build the working notebook from the instructor's AILAB_w6 notebook:
// fill in the Encoder / Decoder / greedy-decoding / training TODO cells, replace the STEP 7
// hyperparameter cell, and add a sanity-check cell after greedy decoding.
// The fixed Attention block and every other instructor code cell are checked to be byte-identical.
// Usage: node scripts/build_template.js [out.ipynb]
const fs = require('fs');
const path = require('path');

const root = path.join(__dirname, '..');
const src = path.join(root, 'AILAB_w6.ipynb');
const out = process.argv[2] || path.join(root, 'AILAB_w6_template.ipynb');
const cellDir = path.join(__dirname, 'cells');

const nb = JSON.parse(fs.readFileSync(src, 'utf8'));
const orig = JSON.parse(fs.readFileSync(src, 'utf8'));
const text = c => (Array.isArray(c.source) ? c.source.join('') : c.source);
const toSource = s => s.replace(/\n+$/, '').split(/(?<=\n)/);
const read = f => fs.readFileSync(path.join(cellDir, f), 'utf8');
const code = s => ({ cell_type: 'code', execution_count: null, metadata: {}, outputs: [], source: toSource(s) });
const isCode = (c, s) => c.cell_type === 'code' && text(c).includes(s);
const find = s => {
  const i = nb.cells.findIndex(c => isCode(c, s));
  if (i < 0) throw new Error('cell not found: ' + s);
  return i;
};

const KEYS = {
  enc: '# 15 points — IMPLEMENT THE ENCODER (GRU)',
  dec: '# 15 points — IMPLEMENT THE DECODER (GRU)',
  greedy: '# 25 points — IMPLEMENT GREEDY DECODING.',
  hp: '# STEP 7: CHOOSE TRAINING HYPERPARAMETERS (EDITABLE).',
  train: '# 25 points — TRAIN THE MODEL AND SELECT BY VALIDATION BLEU.',
};

// Lines of the instructor skeleton that must survive unchanged in our version of a cell
// (everything except TODO comments, `= None` placeholders and `raise NotImplementedError`).
function keptLines(s) {
  return s.split('\n').filter(l => l.trim() && !/TODO|NotImplementedError/.test(l)
    && !/^\s*#\s*(After implementing|log_probs = |return log_probs|The GRU output should|Use encoder_outputs|Initialize decoder_hidden|At each step|Stop at EOS|Store each output|Decoder initial|If teacher|Otherwise|Do not use the|best_val_bleu, best_step|best_encoder_state =|best_decoder_state =|NLLLoss, backward|and pass through|Return \(output)/.test(l));
}
function replaceCell(key, file, editable = false) {
  const i = find(KEYS[key]);
  const before = text(nb.cells[i]);
  const after = read(file);
  for (const l of editable ? [] : keptLines(before)) {
    if (!after.includes(l)) throw new Error(`${file}: instructor line missing: ${l}`);
  }
  nb.cells[i].source = toSource(after);
  return i;
}

replaceCell('enc', 'encoder.py');
{
  const i = find(KEYS.dec);
  const before = text(nb.cells[i]);
  const a = before.indexOf('        # FIXED ATTENTION: DO NOT MODIFY.\n');
  const b = before.indexOf('\n', before.indexOf('combined = F.relu(self.attn_combine(combined)).unsqueeze(1)')) + 1;
  if (a < 0 || b <= a) throw new Error('fixed attention markers');
  if (!read('decoder.py').includes(before.slice(a, b))) throw new Error('fixed attention block changed');
  replaceCell('dec', 'decoder.py');
}
const g = replaceCell('greedy', 'greedy.py');
nb.cells.splice(g + 1, 0, code(read('check.py')));
replaceCell('hp', 'hp.py', true);  // the whole STEP 7 cell is editable
replaceCell('train', 'train.py');

// Team members (markdown) and the added Validation-only analysis right after the qualitative
// Validation cell, i.e. still before the FINAL TEST EVALUATION section.
{
  const t = nb.cells.findIndex(c => c.cell_type === 'markdown' && text(c).includes('### Team Members'));
  if (t < 0) throw new Error('team cell not found');
  nb.cells[t].source = toSource(read('team.md'));
  const q = find('evaluate_randomly_from_validation(num_examples=5)');
  if (!/^## Final Test Evaluation/m.test(text(nb.cells[q + 1]))) throw new Error('expected FINAL section after qualitative cell');
  nb.cells.splice(q + 1, 0,
    { cell_type: 'markdown', metadata: {}, source: toSource(read('analysis_header.md')) },
    code(read('analysis.py')));
}

// Every other code cell must be byte-identical to the instructor's version.
for (const c of orig.cells) {
  if (c.cell_type !== 'code' || Object.values(KEYS).some(k => text(c).includes(k))) continue;
  if (!nb.cells.some(d => d.cell_type === 'code' && text(d) === text(c))) {
    throw new Error('instructor cell changed: ' + text(c).split('\n')[0]);
  }
}
const finalCell = c => isCode(c, 'FINAL TEST EVALUATION — DO NOT MODIFY THIS CELL');
if (text(nb.cells.find(finalCell)) !== text(orig.cells.find(finalCell))) throw new Error('FINAL cell changed');

for (const c of nb.cells) if (c.cell_type === 'code') { c.outputs = []; c.execution_count = null; }
fs.writeFileSync(out, JSON.stringify(nb, null, 1) + '\n');
console.log('wrote', out, nb.cells.length, 'cells');
