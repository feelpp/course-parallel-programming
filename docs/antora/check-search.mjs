import assert from 'node:assert/strict'
import { readFileSync, readdirSync, statSync } from 'node:fs'
import { dirname, join, relative } from 'node:path'
import { gunzipSync } from 'node:zlib'

const mount = new URL('https://feelpp.github.io/course-parallel-programming/')
const read = file => readFileSync(join('public', file), 'utf8')
const urls = new Set([...read('sitemap.xml').matchAll(/<loc>([^<]+)<\/loc>/g)].map(m => m[1]))
const { languages } = JSON.parse(read('pagefind/pagefind-entry.json'))
const index = languages.en
assert(index?.page_count > 0)
for (const asset of ['pagefind.js', 'pagefind-worker.js', `pagefind.${index.hash}.pf_meta`, `wasm.${index.wasm}.pagefind`]) {
  assert(statSync(join('public/pagefind', asset)).size, asset)
}
assert(read('404.html').includes('href="/course-parallel-programming/parallel-programming/index.html"'))
const fragments = 'public/pagefind/fragment'
let foundSection = false
let count = 0
for (const file of readdirSync(fragments).filter(name => name.endsWith('.pf_fragment'))) {
  const data = gunzipSync(readFileSync(join(fragments, file))).toString()
  const page = JSON.parse(data.slice('pagefind_dcd'.length))
  const path = page.url.replace(/^\//, '')
  assert(path.startsWith('parallel-programming/'), path)
  assert(urls.delete(mount.href + path), `Unexpected or duplicate result: ${path}`)
  const html = read(path)
  assert.equal(html.match(/id="search-query"/g)?.length, 1, path)
  assert.match(html, /data-search="pagefind"/, path)
  assert.doesNotMatch(html, /Unresolved directive in|\/js\/vendor\/lunr\.js/, path)
  const root = html.match(/data-site-root-path="([^"]+)"/)?.[1]
  assert.equal(root, relative(dirname(path), '.') || '.', path)
  const entry = new URL(root + '/pagefind/pagefind-entry.json', new URL(path, mount))
  assert.equal(entry.href, mount.href + 'pagefind/pagefind-entry.json')
  if (path === 'parallel-programming/PPChapter2_OpenMP2.html') {
    const id = '_example_calculating_the_mandelbrot_fractal_in_parallel_host_computer'
    assert.match(page.content, /Mandelbrot/i)
    assert(page.anchors.some(anchor => anchor.id === id) && html.includes(`id="${id}"`))
    foundSection = true
  }
  count++
}
assert(foundSection, 'Missing the Mandelbrot section')
assert.equal(count, index.page_count)
// Pagefind omits empty pages. Only allow blank or commented-out sources.
for (const url of urls) {
  assert(url.startsWith(mount.href + 'parallel-programming/'), url)
  const parts = url.slice(mount.href.length + 'parallel-programming/'.length).replace(/\.html$/, '.adoc').split('/')
  const module = parts.length === 1 ? 'ROOT' : parts.shift()
  const source = readFileSync(join('docs/modules', module, 'pages', ...parts), 'utf8')
  assert.equal(source.replace(/^\s*\/\/.*$/gm, '').trim(), '', `Missing from Pagefind: ${url}`)
}
console.log(`Verified ${count} searchable pages under ${mount.pathname}`)
