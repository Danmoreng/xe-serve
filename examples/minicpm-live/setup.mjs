// SPDX-License-Identifier: Apache-2.0
// Optional asset preparation only. The base UI needs no npm dependencies.
import { createHash } from 'node:crypto';
import { copyFile, mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { build } from 'esbuild';
import { createKernel, directBackend, fetchDistro } from 'unkernel/node';

const { values } = parseArgs({ options: {
  web: { type: 'boolean' }, image: { type: 'string' },
} });
const root = import.meta.dirname;
const dist = dirname(fileURLToPath(import.meta.resolve('unkernel/node')));
const vendor = join(root, 'web/vendor');
const sha = data => createHash('sha256').update(data).digest('hex');

async function verified(file, source, expected) {
  const data = await readFile(source);
  if (sha(data) !== expected) throw Error('Unexpected SHA-256 for ' + file);
  await writeFile(join(vendor, file), data);
}

async function prepareCurl(image) {
  // A fresh build-time guest with no host mounts. No browser or model input.
  // Fetch current signed packages from the distro's configured repositories.
  console.log('Preparing curl in a temporary Alpine guest...');
  const vm = await createKernel({ distro: image, memoryMiB: 256, net: directBackend() });
  try {
    const script = [
      'mkdir /tmp/packages && cd /tmp/packages',
      'apk fetch --recursive --output . curl ca-certificates-bundle >&2',
      'tar cf - ./*.apk',
    ].join('\n');
    const result = await vm.exec('/bin/sh', ['-ec', script], {
      user: 'root', encoding: 'buffer', signal: AbortSignal.timeout(90000),
      maxBuffer: 16 * 1024 * 1024,
    });
    if (result.exitCode !== 0 || !result.stdout.length)
      throw Error('Alpine package download failed. ' + Buffer.from(result.stderr).toString().slice(-800));
    const file = join(vendor, 'curl-alpine.tar');
    await writeFile(file, result.stdout);
    await writeFile(file + '.sha256', sha(result.stdout) + '\n');
  } finally {
    await vm.stop();
  }
}

await mkdir(join(vendor, '_chunks'), { recursive: true });
const image = values.image ? resolve(values.image) :
  await fetchDistro('alpine', { signal: AbortSignal.timeout(90000) });
await verified('alpine.erofs', image, '562fe5903b78ff621cb06ba89c16a07a62eb951fbbad3a2873975a09541c28bc');
await verified('unkernel.wasm', join(dist, 'unkernel.wasm'),
  '462be42ae29e3b0797dbb49fd55bf1a092d8b7f31c4dcd781c42038edd52d61b');
for (const name of ['web.mjs', '_chunks/core.mjs'])
  await copyFile(join(dist, name), join(vendor, name));
for (const name of ['LICENSE', 'LICENSE-MIT', 'THIRD-PARTY.md'])
  await copyFile(join(dist, '..', name), join(vendor, name));
await build({
  stdin: { contents: "export { Parser } from 'htmlparser2';", resolveDir: root },
  bundle: true, format: 'esm', platform: 'browser', outfile: join(vendor, 'htmlparser.mjs'),
});
// Preserve the bundled parser's MIT/BSD notices along with Unkernel's.
const notices = [];
for (const name of ['htmlparser2', 'entities', 'domelementtype', 'domhandler', 'dom-serializer', 'domutils']) {
  const license = await readFile(join(root, 'node_modules', name, 'LICENSE'), 'utf8');
  notices.push(name + '\n' + license);
}
await writeFile(join(vendor, 'PARSER-LICENSES.txt'), notices.join('\n\n'));
if (values.web) await prepareCurl(join(vendor, 'alpine.erofs'));
console.log('Assets ready. Run node server.mjs ' + (values.web ? '--allow-web' : '--agent'));
