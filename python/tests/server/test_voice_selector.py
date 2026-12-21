"""Run the embedded voice playground offline, including its startup and shared WS/RTC hello."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is required for playground JavaScript tests")
def test_live_selector_and_pipeline_languages():
    html = (Path(__file__).parents[2] / "timbal/server/voice.html").read_text(encoding="utf-8")
    harness = r"""
const assert = require('node:assert/strict');
const html = require('node:fs').readFileSync(0, 'utf8');
const elements = new Map();
function element() {
  return {
    value: '', dataset: {}, style: {}, options: [], classList: {add() {}, toggle() {}},
    addEventListener(type, fn) { this['on' + type] = fn; },
    setAttribute() {}, removeAttribute() {}, append() {}, appendChild() {},
    closest() { return this.parentElement ??= element(); },
    prepend(...items) { for (const item of items) item.parentElement = this; },
  };
}
function get(id) {
  if (!elements.has(id)) elements.set(id, element());
  return elements.get(id);
}
for (const [, id, body] of html.matchAll(/<select id="([^"]+)"[^>]*>([\s\S]*?)<\/select>/g)) {
  get(id).tagName = 'SELECT';
  get(id).options = [...body.matchAll(/<option value="([^"]*)".*?>(.*?)<\/option>/g)]
    .map(([, value, textContent]) => ({value, textContent}));
}
const voice = get('live-voice-select'), language = get('live-language-select'), pipeline = get('pipeline-select');
assert.equal(new Set(voice.options.map(o => o.value).filter(v => v && v !== 'custom')).size, 48);
assert.equal(language.options[0].value, '');
assert.equal(language.options[0].textContent, 'Server default');
assert.equal(language.options.find(o => o.textContent === 'Auto (follow the caller)').value, 'follow');

get('timbal-voice-runnable-meta').textContent = JSON.stringify({
  voice_config: {pipeline: 'live', language: 'es', reply_language: 'en-GB', live_voice: 'senda'},
});
const saved = new Map([['timbal-voice-language', 'fr']]);
const page = {
  document: {getElementById: get, querySelector: get, querySelectorAll: () => [], createElement: element},
  localStorage: {getItem: k => saved.get(k), setItem: (k, v) => saved.set(k, v)},
  location: {search: ''}, URLSearchParams, navigator: {mediaDevices: element()}, fetch: async () => ({ok: false}),
};
require('node:vm').runInNewContext(html.split('<script>')[1].split('</script>')[0], page);
const hello = () => JSON.parse(JSON.stringify(page.sessionConfigPayload()));
assert.equal(get('btn-session').dataset.mode, 'start'); // no auto-start before choosing the voice
assert.equal(get('foot-status-title').textContent, 'Ready');
assert.equal(voice.closest().parentElement, get('.live-voice-slot'));
assert.equal(voice.options[0].textContent, 'Server default · senda');
assert.equal(language.options[0].textContent, 'Server default · en-GB');
assert.equal(get('language-input').disabled, true);
assert.deepEqual(hello(), {direction: 'inbound'});
language.value = 'follow';
voice.value = 'lino';
assert.deepEqual(hello(), {direction: 'inbound', live_language: 'follow', live_voice: 'lino'});

pipeline.value = 'cascaded';
pipeline.onchange();
assert.equal(language.disabled, true);
assert.deepEqual(hello(), {direction: 'inbound', pipeline: 'cascaded', language: 'fr'});
pipeline.value = '';
pipeline.onchange();
language.value = 'es-MX';
page.applyMeta({voice_config: {pipeline: 'cascaded'}});
assert.equal(hello().language, 'fr');
assert.equal(hello().reply_language, undefined);
page.applyMeta(null); // standalone target: either pipeline is possible
assert.deepEqual(hello(), {direction: 'inbound', cascaded_language: 'fr', live_language: 'es-MX', live_voice: 'lino'});
page.applyMeta({voice_config: {}});
language.value = '';
assert.deepEqual(hello(), {direction: 'inbound', cascaded_language: 'fr', live_voice: 'lino'});
pipeline.value = 'live';
pipeline.onchange();
language.value = 'es-MX';
assert.deepEqual(hello(), {direction: 'inbound', pipeline: 'live', live_language: 'es-MX', live_voice: 'lino'});
voice.value = 'custom';
voice.onchange();
get('live-voice-custom-input').value = ' voice_saved ';
assert.equal(get('live-voice-custom-field').hidden, false);
assert.equal(hello().live_voice, 'voice_saved');
"""
    result = subprocess.run(
        [shutil.which("node"), "-e", harness], input=html, capture_output=True, encoding="utf-8", timeout=60
    )
    assert result.returncode == 0, result.stderr
