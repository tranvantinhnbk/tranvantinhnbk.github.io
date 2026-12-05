import { test, expect } from 'bun:test';
import { mkdtemp, mkdir, writeFile, rm, readdir, stat } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createRequire } from 'node:module';
import { EventEmitter } from 'node:events';
import { promisify } from 'node:util';
import { glob, globSync } from 'glob';

const require = createRequire(import.meta.url);
const FileList = require('karma/lib/file-list');
const { createPatternObject } = require('karma/lib/config');
const rimraf = require('rimraf');

async function fixture(run) {
  const root = await mkdtemp(join(tmpdir(), 'ge-glob-'));
  try { await run(root); } finally { await rm(root, { recursive: true, force: true }); }
}

test('absolute ignores work when cwd and root contain braces (GHSA-c6wh-w8c3-cv3g)', async () => {
  await fixture(async (base) => {
    const root = join(base, 'root{7,8}');
    await mkdir(root);
    await writeFile(join(root, 'keep.txt'), 'keep');
    await writeFile(join(root, 'skip.log'), 'skip');
    const options = { cwd: root, root, ignore: ['/skip.log'] };
    expect(await glob('*', options)).toEqual(['keep.txt']);
    expect(globSync('*', options)).toEqual(['keep.txt']);
  });
});

test('Karma discovers files with timestamps, excludes files and deduplicates overlapping patterns', async () => {
  await fixture(async (root) => {
    const keep = join(root, 'keep.js');
    const skip = join(root, 'skip.js');
    await writeFile(keep, 'keep');
    await writeFile(skip, 'skip');
    const patterns = [join(root, '*.js'), keep].map(pattern => createPatternObject({
      pattern, included: true, served: true, watched: false, nocache: true
    }));
    const list = new FileList(patterns, [skip], new EventEmitter(), async () => {}, 0);
    const files = await list.refresh();
    expect(files.served.map(file => file.path)).toEqual([keep]);
    expect(files.included.map(file => file.path)).toEqual([keep]);
    expect(files.served[0].mtime.getTime()).toBe((await stat(keep)).mtime.getTime());
  });
});

test('legacy rimraf supports callback and synchronous wildcard cleanup with modern glob', async () => {
  await fixture(async (root) => {
    await writeFile(join(root, 'keep.txt'), 'keep');
    await writeFile(join(root, 'async.tmp'), 'remove');
    await promisify(rimraf)(join(root, '*.tmp'));
    expect(await readdir(root)).toEqual(['keep.txt']);
    await writeFile(join(root, 'sync.tmp'), 'remove');
    rimraf.sync(join(root, '*.tmp'));
    expect(await readdir(root)).toEqual(['keep.txt']);
  });
});
