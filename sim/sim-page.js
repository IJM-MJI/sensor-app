/* Sim v16 page: loads the Python reader (py/) in Pyodide and passes photographs to py/sim_api.handle.
   ?test=1 runs the browser check on test/browser_test_set.json (frames saved by check_photos.py). */
'use strict';
(function () {
  const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v314.0.7/full/';
  const $ = (id) => document.getElementById(id);
  let handle = null;

  async function load() {
    const { loadPyodide } = await import(PYODIDE + 'pyodide.mjs');
    const py = await loadPyodide({ indexURL: PYODIDE });
    await py.loadPackage(['numpy', 'opencv-python']);
    const files = await (await fetch('py/files.json')).json();
    py.FS.mkdirTree('/app/dual_sensor');
    for (const name of files) {
      py.FS.writeFile('/app/' + name, new Uint8Array(await (await fetch('py/' + name)).arrayBuffer()));
    }
    py.runPython("import sys; sys.path.insert(0, '/app'); import sim_api");
    const api = py.globals.get('sim_api');
    window.simReaderVersion = api.version();
    $('foot').textContent += ' · ' + window.simReaderVersion;
    return (action, body) => JSON.parse(api.handle(action, JSON.stringify(body)));
  }

  const readFile = (f) => new Promise((ok, bad) => {
    const r = new FileReader();
    r.onload = () => ok(r.result);
    r.onerror = () => bad(r.error);
    r.readAsDataURL(f);
  });
  const pause = () => new Promise((ok) => setTimeout(ok, 30));

  function bars(p, keys, unit) {
    const best = Math.max(...keys.map((k) => p[k]));
    return '<div class="bar">' + keys.map((k) => `<span title="${k}${unit} ${(p[k] * 100).toFixed(0)} %"><i style="width:${(p[k] / best * 100).toFixed(0)}%"></i></span>`).join('') +
      '</div><div class="lab">' + keys.map((k) => `<b>${k}</b>`).join('') + '</div>';
  }

  async function onReference(files) {
    const st = $('refStatus');
    st.className = 'status';
    st.textContent = `기준 사진 ${files.length}장 처리 중…`;
    await pause();
    const photos = [];
    for (const f of files) photos.push(await readFile(f));
    const a = handle('reference', { photos });
    if (a.status !== 'ok') {
      $('measBtn').classList.add('disabled');
      st.className = 'status bad';
      st.textContent = '기준 사진을 쓸 수 없습니다: ' + a.reason;
      return;
    }
    st.className = a.n < 5 ? 'status bad' : 'status ok';
    st.textContent = `기준 설정됨: ${a.n}/${a.total}장 사용` + (a.rejected.length ? ` (${a.rejected.length}장 정합 실패로 제외)` : '') +
      (a.n < 5 ? ' · 기준 사진이 적으면 H₂ 판독이 나빠집니다(1장이면 평가 정확도 0.83→0.77). 10장 정도를 권장합니다.' : '');
    $('measBtn').classList.remove('disabled');
  }

  async function onMeasure(files) {
    const st = $('measStatus');
    const tb = $('results').querySelector('tbody');
    $('results').hidden = false;
    for (const [i, f] of [...files].entries()) {
      st.textContent = `측정 사진 ${i + 1}/${files.length} 판독 중…`;
      await pause();
      const url = await readFile(f);
      const a = handle('read', { photo: url });
      const tr = document.createElement('tr');
      const name = f.name.length > 22 ? f.name.slice(0, 20) + '…' : f.name;
      if (a.status === 'ok') {
        tr.innerHTML = `<td><img class="thumb" src="${url}"></td><td>${name}</td>` +
          `<td class="big">RH ${a.RH} %${bars(a.p_rh, ['40', '50', '60', '70', '80'], ' %')}</td>` +
          `<td class="big">${a.H2} %${bars(a.p_h2, ['0', '1', '2', '3', '4'], ' %')}</td>`;
      } else {
        tr.innerHTML = `<td><img class="thumb" src="${url}"></td><td>${name}</td><td colspan="2" style="color:var(--bad)">판독 불가 (${a.reason})</td>`;
      }
      tb.prepend(tr);
    }
    st.textContent = '';
  }

  async function selfTest() {
    const set = await (await fetch('test/browser_test_set.json')).json();
    const out = { version: window.simReaderVersion, chips: {}, rows: [] };
    const toUrl = async (p) => {
      const b = await (await fetch('test/' + p)).blob();
      return readFile(b);
    };
    for (const s of [...new Set(set.map((r) => r.series))]) {
      const photos = [];
      for (let t = 20; t <= 30; t++) photos.push(await toUrl(`${s}/ref_RH40_${t}s.png`));
      out.chips[s] = handle('reference', { photos, mask_index: 5 });
      for (const r of set.filter((x) => x.series === s)) {
        const a = handle('read', { photo: await toUrl(r.file) });
        out.rows.push({ series: s, RH: r.RH, H2: r.H2, t: r.t, desktop: r.desktop, browser: a });
        $('measStatus').textContent = `self-test ${out.rows.length}/${set.length}`;
        await pause();
      }
    }
    const same = (r) => r.browser.status === 'ok' && r.browser.RH === r.desktop.RH && r.browser.H2 === r.desktop.H2;
    const maxdiff = (r) => r.browser.status !== 'ok' ? null :
      Math.max(...Object.keys(r.desktop.features).map((k) => Math.abs(r.browser.features[k] - r.desktop.features[k])));
    out.summary = { n: out.rows.length, same_reading: out.rows.filter(same).length,
      same_features: out.rows.filter((r) => maxdiff(r) !== null && maxdiff(r) < 5e-4).length,
      max_feature_diff: Math.max(...out.rows.map((r) => maxdiff(r) ?? 99)) };
    window.simSelfTest = out;
    $('measStatus').textContent = `self-test: 판독 같음 ${out.summary.same_reading}/${out.summary.n}, 특징 같음 ${out.summary.same_features}/${out.summary.n}`;
  }

  load().then((h) => {
    handle = h;
    $('loader').remove();
    $('refBtn').classList.remove('disabled');
    $('refFiles').addEventListener('change', (e) => e.target.files.length && onReference(e.target.files));
    $('measFiles').addEventListener('change', (e) => e.target.files.length && onMeasure(e.target.files));
    if (new URLSearchParams(location.search).get('test')) selfTest();
  }).catch((e) => { $('loader').textContent = '판독기를 불러오지 못했습니다: ' + e.message; });
})();
