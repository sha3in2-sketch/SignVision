// script.js
const POLL_MS = 500;
let currentFilter = 'all';

async function jsonFetch(url, opts) {
  try {
    let r = await fetch(url, opts);
    return await r.json();
  } catch (e) {
    console.error('fetch error', url, e);
    return null;
  }
}

async function startScript(name) {
  await jsonFetch('/start_script', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({script_name:name})});
  updateStatus();
}

async function stopScript(name) {
  await jsonFetch('/stop_script', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({script_name:name})});
  updateStatus();
}

async function updateStatus(){
  const s = await jsonFetch('/script_status');
  // set UI
  document.getElementById('signvision-status').textContent = (s && s['test.py']==='running') ? 'Running' : 'Offline';
  document.getElementById('airpen-status').textContent = (s && s['air_pen.py']==='running') ? 'Running' : 'Offline';
  // enable/disable buttons
  document.getElementById('start-signvision').disabled = (s && s['test.py']==='running');
  document.getElementById('stop-signvision').disabled = !(s && s['test.py']==='running');
  document.getElementById('start-airpen').disabled = (s && s['air_pen.py']==='running');
  document.getElementById('stop-airpen').disabled = !(s && s['air_pen.py']==='running');
}

async function pollOutput(){
  const resp = await jsonFetch('/get_output?filter=' + encodeURIComponent(currentFilter));
  const out = (resp && resp.output) ? resp.output : [];
  const container = document.getElementById('transcript-output');
  container.innerHTML = '';
  if (out.length===0){
    container.innerHTML = '<div class="transcript-message">No transcript yet...</div>';
  } else {
    for (let line of out.slice(-200)){
      const d = document.createElement('div');
      d.className = 'transcript-message';
      d.textContent = line;
      container.appendChild(d);
    }
    container.scrollTop = container.scrollHeight;
  }
}

window.addEventListener('DOMContentLoaded', () => {
  document.getElementById('start-signvision').addEventListener('click', () => startScript('test.py'));
  document.getElementById('stop-signvision').addEventListener('click', () => stopScript('test.py'));
  document.getElementById('start-airpen').addEventListener('click', () => startScript('air_pen.py'));
  document.getElementById('stop-airpen').addEventListener('click', () => stopScript('air_pen.py'));

  document.getElementById('script-filter').addEventListener('change', (e) => {
    currentFilter = e.target.value;
  });

  document.getElementById('clear-console').addEventListener('click', () => {
    document.getElementById('console-output').innerHTML = '';
  });

  // initial status + repeated polling
  updateStatus();
  setInterval(updateStatus, 2000);
  setInterval(pollOutput, POLL_MS);
});
