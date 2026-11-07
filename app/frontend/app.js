'use strict';
const $ = id => document.getElementById(id);
let controller = null, lastAnswer = '';
const settings = $('settings');
$('settings-open').addEventListener('click', () => settings.showModal());
$('k').addEventListener('input', () => $('k-value').textContent = $('k').value);
$('question').addEventListener('input', () => $('counter').textContent = `${$('question').value.length.toLocaleString()} / 2,000`);
document.querySelectorAll('.suggestions button').forEach(button => button.addEventListener('click', () => {
  $('question').value = button.textContent;
  $('question').dispatchEvent(new Event('input'));
  $('question').focus();
}));
function element(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content !== undefined) node.textContent = content;
  return node;
}
function safeUrl(value) {
  try { const url = new URL(value); return ['http:', 'https:'].includes(url.protocol) ? url.href : null; }
  catch { return null; }
}
function pages(source) {
  return source.page_start === source.page_end ? `p. ${source.page_start}` : `pp. ${source.page_start}–${source.page_end}`;
}
function sourceLink(source) {
  const url = safeUrl(source.url);
  if (!url) return null;
  const a = element('a', 'source-link', `Open source [${source.number}] ↗`);
  a.href = url; a.target = '_blank'; a.rel = 'noopener noreferrer';
  return a;
}
function addSourceLink(container, source) { const link = sourceLink(source); if (link) container.append(link); }
function render(result) {
  lastAnswer = result.answer;
  $('asked').textContent = result.question;
  $('answer').classList.toggle('declined', result.declined_by_gate);
  $('answer').style.whiteSpace = '';
  // Never insert untrusted model HTML directly. Fall back to plain text offline.
  if (window.marked && window.DOMPurify && !result.declined_by_gate) {
    $('answer').innerHTML = DOMPurify.sanitize(marked.parse(result.answer), {FORBID_TAGS:['img','style','iframe','form','input','button','video','audio']});
    $('answer').querySelectorAll('a').forEach(a => {
      const url = safeUrl(a.getAttribute('href'));
      if (!url) a.removeAttribute('href');
      else { a.href = url; a.target = '_blank'; a.rel = 'noopener noreferrer'; }
    });
  } else {
    $('answer').textContent = result.answer;
    $('answer').style.whiteSpace = 'pre-wrap';
  }
  $('metrics').replaceChildren();
  const metrics = [
    ['Dense similarity', Number(result.gate_similarity).toFixed(3)],
    ['Retrieval', `${Number(result.latency_seconds.retrieve).toFixed(2)}s`],
    ['Generation', `${Number(result.latency_seconds.generate).toFixed(2)}s`],
    ['Response', result.declined_by_gate ? 'Declined by gate' : 'Generated']
  ];
  metrics.forEach(([label,value]) => { const node = element('div','metric',label); node.append(element('strong','',value)); $('metrics').append(node); });
  $('citation-count').textContent = `(${result.citations.length})`;
  $('passage-count').textContent = `(${result.source_passages.length})`;
  $('citations').replaceChildren();
  if (!result.citations.length) $('citations').append(element('p','muted','No citations were returned for this response.'));
  result.citations.forEach(source => {
    const card = element('article','source-card');
    card.append(element('h4','',`[${source.number}] ${source.title}`),element('div','meta',`${source.year} · ${pages(source)} · Report ID: ${source.doc_id}`));
    addSourceLink(card,source); $('citations').append(card);
  });
  $('passages').replaceChildren();
  if (!result.source_passages.length) $('passages').append(element('p','muted','No source passages were returned.'));
  result.source_passages.forEach(source => {
    const details = element('details');
    const summary = element('summary','',`[${source.number}] ${source.title} (${source.year}), ${pages(source)}`);
    if (source.cited) summary.append(element('span','cited','CITED'));
    details.append(summary,element('p','meta',`Report ID: ${source.doc_id}`),element('div','passage-text',source.text));
    addSourceLink(details,source); $('passages').append(details);
  });
  $('empty').hidden = true; $('results').hidden = false;
}
function validate(result) {
  if (!result || typeof result.answer !== 'string' || typeof result.question !== 'string' ||
      typeof result.declined_by_gate !== 'boolean' || !Array.isArray(result.citations) ||
      !Array.isArray(result.source_passages) || typeof result.gate_similarity !== 'number' ||
      !result.latency_seconds || typeof result.latency_seconds.retrieve !== 'number' ||
      typeof result.latency_seconds.generate !== 'number') throw new Error('The API returned an unexpected response format. Check that the API URL points to your Mars research backend.');
}
$('cancel').addEventListener('click', () => controller?.abort());
$('copy').addEventListener('click', async () => {
  try { await navigator.clipboard.writeText(lastAnswer); $('copy').textContent = 'Copied ✓'; }
  catch { $('copy').textContent = 'Select the answer to copy'; }
  setTimeout(() => $('copy').textContent = 'Copy answer ↗', 2500);
});
$('question-form').addEventListener('submit', async event => {
  event.preventDefault();
  if (controller) return;
  const question = $('question').value.trim();
  $('error').hidden = true; $('results').hidden = true; lastAnswer = '';
  if (!question) { $('error').textContent = 'Enter a question before submitting.'; $('error').hidden = false; $('empty').hidden = false; return; }
  let base = $('api-url').value.trim().replace(/\/+$/, '');
  if (base && !safeUrl(base)) { $('error').textContent = 'Enter a valid HTTP or HTTPS API base URL.'; $('error').hidden = false; return; }
  controller = new AbortController();
  let timedOut = false;
  const timeout = setTimeout(() => { timedOut = true; controller?.abort(); }, 905000);
  const started = performance.now();
  const updateStatus = () => $('status').textContent = `Retrieving reports and generating an answer… ${Math.floor((performance.now()-started)/1000)}s elapsed. The first request may take longer while models load.`;
  updateStatus(); const clock = setInterval(updateStatus, 1000);
  $('submit').disabled = true; $('cancel').hidden = false; $('empty').hidden = true; $('question-form').setAttribute('aria-busy','true');
  try {
    const response = await fetch(`${base}/ask`, {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question,k:Number($('k').value)}),signal:controller.signal});
    if (!response.ok) {
      let detail = '';
      try { const body = await response.json(); detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail || ''); } catch {}
      throw new Error(`API error ${response.status}${detail ? ': '+detail : ''}`);
    }
    const result = await response.json(); validate(result); render(result);
    $('status').textContent = 'Response ready. Check the citations and source passages below.';
    $('results').scrollIntoView({behavior:matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth',block:'start'});
  } catch (error) {
    $('empty').hidden = false;
    if (error.name === 'AbortError' && !timedOut) $('status').textContent = 'Request cancelled. The server may still finish processing it.';
    else {
      $('status').textContent = '';
      $('error').textContent = timedOut ? 'The request timed out after about 15 minutes. Check the backend and model service, then try again.' : error instanceof TypeError ? 'Could not reach the API. Check that FastAPI is running and the API URL is correct. A separate API origin also needs CORS enabled.' : error.message;
      $('error').hidden = false;
    }
  } finally {
    clearTimeout(timeout); clearInterval(clock); controller = null;
    $('submit').disabled = false; $('cancel').hidden = true; $('question-form').removeAttribute('aria-busy');
  }
});
