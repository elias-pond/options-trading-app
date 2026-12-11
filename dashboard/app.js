'use strict';
const $ = id => document.getElementById(id);
const esc = value => String(value ?? '—').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const number = (value, digits=2) => value == null || !Number.isFinite(Number(value)) ? '—' : Number(value).toLocaleString('en-US',{minimumFractionDigits:digits,maximumFractionDigits:digits});
const money = value => value == null ? '—' : '$' + number(value);
const pct = value => value == null ? '—' : number(Number(value)*100) + '%';
const metric = (label, value) => `<div class="metric"><span>${esc(label)}</span><strong>${esc(value)}</strong></div>`;
const messages = data => (data.messages || []).map(m => `<div class="message">${esc(m)}</div>`).join('');
const strategies = {put:'Cash-secured put',owned:'Covered call', 'buy-write':'Buy-write'};
document.querySelectorAll('.tab').forEach(button => button.addEventListener('click', () => {
  document.querySelectorAll('.tab').forEach(tab => { const selected = tab === button; tab.classList.toggle('active', selected); tab.setAttribute('aria-selected', String(selected)); });
  document.querySelectorAll('.panel').forEach(panel => panel.hidden = panel.id !== button.dataset.tab);
}));
$('strategy').addEventListener('change', () => { $('shares-wrap').hidden = $('strategy').value !== 'owned'; });
async function post(path, payload) {
  const response = await fetch(path, {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  let data; try { data = await response.json(); } catch { throw new Error('The server returned an unreadable response.'); }
  if (!response.ok) throw new Error(data.message || data.error || `Request failed (${response.status}).`);
  return data;
}
function parseShares(text) {
  const shares = {};
  for (const pair of text.split(',').map(x => x.trim()).filter(Boolean)) {
    const match = /^([A-Za-z]+)\s*:\s*(\d+)$/.exec(pair);
    if (!match) throw new Error('Enter shares as TICKER:number, separated by commas.');
    shares[match[1].toUpperCase()] = Number(match[2]);
  }
  return shares;
}
function optional(payload, key, id) { if ($(id).value !== '') payload[key] = Number($(id).value); }
function resultCard(r) {
  return `<article class="result"><div class="result-title"><h3>${esc(r.symbol)} <span>${esc(strategies[r.strategy] || r.strategy)} · ${esc(r.code)}</span></h3><span>SCORE ${esc(number(r.score))}</span></div><div class="metrics">${metric('Spot',money(r.spot))}${metric('Strike',money(r.strike))}${metric('Expiration',r.expiry)}${metric('Premium',money(r.premium))}${metric('Return on capital',pct(r.return_on_capital))}${metric('Annualized return',pct(r.annualized_return))}${metric('Annualized premium',pct(r.premium_annualized))}${metric('Breakeven',money(r.breakeven))}${metric('ITM probability',pct(r.itm_probability))}${metric('Expected profit',money(r.expected_profit))}${metric('CVaR 95%',money(r.cvar95))}${metric('Worst loss',money(r.worst_loss))}</div><p class="detail">${esc(r.why)}</p><p class="warnings">${(r.warnings || []).map(esc).join(' · ')}</p><div class="detail">Source: ${esc(r.source)} &nbsp; · &nbsp; Quote time: ${esc(r.quote_time)}</div></article>`;
}
$('scan-form').addEventListener('submit', async event => {
  event.preventDefault(); const output=$('scan-output'), status=$('scan-status'), button=event.submitter;
  try {
    const payload={tickers:$('tickers').value.trim(),strategy:$('strategy').value,max_dte:Number($('max-dte').value),demo:$('scan-demo').checked};
    optional(payload,'max_strike','max-strike'); optional(payload,'capital_available','capital'); optional(payload,'max_per_stock','per-stock');
    if (payload.strategy === 'owned') { payload.shares=parseShares($('shares').value); if (!Object.keys(payload.shares).length) throw new Error('Enter available shares for owned-share covered calls.'); }
    button.disabled=true; status.textContent='SCANNING'; output.innerHTML='<div class="message">Running research scan…</div>';
    const data=await post('/api/scan',payload); status.textContent=data.status_label || data.status || 'COMPLETE';
    const results=Array.isArray(data.results) ? data.results : [];
    const rejection=Object.entries(data.rejections || {}).map(([reason,count]) => `${esc(reason)}: ${esc(count)}`).join(' · ');
    output.innerHTML=messages(data)+(results.length ? results.map(resultCard).join('') : '<div class="empty"><h3>No results to display</h3><p>Check the coverage and messages above before drawing conclusions.</p></div>')+(rejection ? `<div class="message"><strong>Rejections</strong><br>${rejection}</div>` : '');
  } catch(error) { status.textContent='UNAVAILABLE'; output.innerHTML=`<div class="message">${esc(error.message)}</div>`; } finally { button.disabled=false; }
});
$('position-form').addEventListener('submit', async event => {
  event.preventDefault(); const output=$('position-output'), status=$('position-status'), button=event.submitter;
  const payload={symbol:$('position-symbol').value.trim().toUpperCase(),strategy:$('position-strategy').value,expiry:$('expiry').value,strike:Number($('strike').value),premium:Number($('premium').value),demo:$('position-demo').checked};
  try { button.disabled=true; status.textContent='REVIEWING'; output.innerHTML='<div class="message">Reviewing position…</div>';
    const data=await post('/api/position',payload); status.textContent=data.status_label || data.status || 'COMPLETE';
    output.innerHTML=messages(data)+`<article class="result"><div class="result-title"><h3>${esc(data.action || 'Review unavailable')}</h3><span>${esc(payload.symbol)}</span></div><p class="detail">${esc(data.explanation)}</p><div class="metrics">${metric('Opening premium',money(data.premium))}${metric('50% premium goal',money(payload.premium * .5))}${metric('Net close',money(data.net_close))}${metric('Hold vs close delta',money(data.hold_vs_close_delta))}</div><div class="detail">Source: ${esc(data.source)} &nbsp; · &nbsp; Quote time: ${esc(data.quote_time)}</div></article>`;
  } catch(error) { status.textContent='UNAVAILABLE'; output.innerHTML=`<div class="message">${esc(error.message)}</div>`; } finally { button.disabled=false; }
});
