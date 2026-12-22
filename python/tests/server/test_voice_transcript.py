"""Execute the playground's real transcript handlers with a minimal DOM in Node."""

import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node is required for playground JavaScript tests")


def _run_playground(checks: str) -> None:
    html = (Path(__file__).parents[2] / "timbal/server/voice.html").read_text(encoding="utf-8")
    helpers = html[html.index("const VOICE_ACTING_TAGS") : html.index("async function populateDevices")]
    handler = html[html.index("function handleServerMessage(msg)") : html.index("const LIVEKIT_CLIENT_ESM")]
    harness = r"""
const assert = require('node:assert/strict');
const window = {_sawUserCommit: true};
const document = {createElement: tag => ({
  tag, textContent: '', children: [],
  appendChild(el) {
    this.children = this.children.filter(child => child !== el);
    this.children.push(el);
    el.isConnected = true;
  },
  remove() {this.removed = true; this.isConnected = false;},
})};
const transcriptEl = document.createElement('div');
transcriptEl.querySelectorAll = selector => transcriptEl.children.filter(el =>
  el.isConnected && selector.split('.').filter(Boolean).every(c => el.className.split(' ').includes(c)));
let suppressAssistantAudio = false;
let live = false;
function updateEmptyState() {}
function stopThinkingSound() {}
function stopAssistantAudio() {}
function isLivePipeline() { return live; }
"""
    result = subprocess.run(
        [shutil.which("node"), "-e", harness + helpers + handler + checks],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_assistant_acting_tags_across_deltas_and_interruptions():
    _run_playground(r"""
for (const tag of ['relieved', 'laughs', 'curious', 'sighs']) {
  const text = `[${tag}] Good, that's what matters.`;
  for (let split = 1; split < text.length; split++) {
    window._assistantEl = null;
    window._replyDone = true;
    handleServerMessage({type: 'agent_text_delta', text: text.slice(0, split)});
    if (split <= tag.length + 2) assert.equal(window._assistantEl.textContent, '');
    handleServerMessage({type: 'agent_text_delta', text: text.slice(split)});
    assert.equal(window._assistantEl.textContent, "Good, that's what matters.");
    handleServerMessage({type: 'agent_text_done', text});
    assert.equal(window._lastAssistantEl.textContent, "Good, that's what matters.");
  }
}
assert.equal(assistantTranscriptText('Hi [laughs] there [sighs].'), 'Hi there .');
assert.equal(assistantTranscriptText('Order [901] and [customer]'), 'Order [901] and [customer]');
assert.equal(assistantTranscriptText('[warm](https://example.com)'), '[warm](https://example.com)');
assert.equal(log('user', '[laughs] literal user speech').textContent, '[laughs] literal user speech');
assert.equal(log('assistant filler', '[curious] Let me check.').textContent, 'Let me check.');
window._assistantEl = null;
window._replyDone = true;
handleServerMessage({type: 'agent_text_delta', text: '[rel'});
assert.equal(window._assistantEl.textContent, '');
handleServerMessage({type: 'agent_text_done', text: '[rel'});
assert.equal(window._lastAssistantEl.textContent, '[rel'); // incomplete literal is not lost
window._replyDone = true;
handleServerMessage({type: 'agent_text_delta', text: '[relieved] Hello there.'});
handleServerMessage({type: 'interrupted', heard_text: '[relieved] Hello'});
assert.equal(transcriptEl.children.at(-1).textContent, 'Hello');
window._replyDone = true;
handleServerMessage({type: 'agent_text_delta', text: '[relieved] Hello there.'});
handleServerMessage({type: 'interrupted', heard_text: '[relieved]'});
assert.equal(transcriptEl.children.at(-1).removed, true);
window._replyDone = true;
handleServerMessage({type: 'agent_text_delta', text: '[laugh'});
handleServerMessage({type: 'interrupted', heard_text: ''});
handleServerMessage({type: 'agent_text_delta', text: 'A fresh reply.'});
assert.equal(window._assistantEl.textContent, 'A fresh reply.');
""")


def test_live_late_fragments_update_both_speakers_in_place():
    _run_playground(r"""
live = true;
const rows = () => transcriptEl.querySelectorAll('.msg').map(el => el.textContent);
handleServerMessage({type: 'transcript_committed', text: 'I live in'});
handleServerMessage({type: 'agent_text_delta', text: 'Nice'});
handleServerMessage({type: 'agent_text_done', text: 'Nice'});
for (const text of ['I live in Barce', 'I live in Barcelona']) {
  handleServerMessage({type: 'transcript_partial', text, replace: true});
  assert.deepEqual(rows(), [text, 'Nice']);
}
handleServerMessage({type: 'transcript_committed', text: 'I live in Barcelona', replace: true});
// Repeating the same words on a fresh turn must still get a separate caption.
handleServerMessage({type: 'transcript_partial', text: 'I live in'});
handleServerMessage({type: 'agent_text_delta', text: '!', continues: true});
assert.deepEqual(rows(), ['I live in Barcelona', 'Nice!', '… I live in']);
handleServerMessage({type: 'agent_text_done', text: 'Nice!'});
handleServerMessage({type: 'transcript_committed', text: 'I live in Madrid'});
assert.deepEqual(rows(), ['I live in Barcelona', 'Nice!', 'I live in Madrid']);
""")


def test_live_trace_links_belong_to_delegations_on_the_dialed_platform():
    _run_playground(r"""
live = true;
const result = {type: 'delegation_result', delegation_id: 'd1', text: 'Available', run_id: 'r1', spoken: true};
const platform = {api: 'https://api.dev.timbal.ai', org: '1', project: '2', token: 'private'};
sessionRunsUrl = studioRunsUrl(platform);
platform.project = '3';
handleServerMessage({type: 'delegation_created', delegation_id: 'd1'});
handleServerMessage({type: 'delegation_created', delegation_id: 'd2'});
handleServerMessage({...result, delegation_id: 'd2', run_id: 'r2', spoken: false, stale: true});
handleServerMessage(result);
const [, , second, first] = transcriptEl.children;
assert.match(second.textContent, /d2.*stale.*quiet/);
assert.match(first.textContent, /d1.*sent to voice/);
assert.equal(second.children[0].href, 'https://sandbox.timbal.ai/org/1/project/2/studio/runs?run=r2');
assert.equal(first.children[0].href, 'https://sandbox.timbal.ai/org/1/project/2/studio/runs?run=r1');
assert.equal(first.children[0].rel, 'noopener noreferrer');
sessionRunsUrl = studioRunsUrl({...platform, api: 'https://api.timbal.ai'});
handleServerMessage({...result, run_id: 'r&other=1'});
assert.equal(transcriptEl.children.at(-1).children[0].href,
  'https://app.timbal.ai/org/1/project/3/studio/runs?run=r%26other%3D1');
handleServerMessage({...result, run_id: null, spoken: false});
assert.match(transcriptEl.children.at(-1).textContent, /quiet/);
assert.equal(transcriptEl.children.at(-1).children.length, 0);
for (const target of [null, {...platform, api: 'https://api.timbal.ai.example.org'}]) {
  sessionRunsUrl = studioRunsUrl(target);
  handleServerMessage(result);
  const local = transcriptEl.children.at(-1);
  assert.equal(local.children.length, 0);
  assert.match(local.textContent, /r1/);
}
""")
