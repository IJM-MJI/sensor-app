/* Runs the package's Python photo reader in the browser (Pyodide) for a static page.
   Requests to the three photo routes of serve_app_v70.py are answered by
   pyodide_api.handle; every other request goes to the network as before. */
'use strict';
(function(){
  const PYODIDE='https://cdn.jsdelivr.net/pyodide/v314.0.7/full/';
  const ROUTES=['/api/align-photo-pair','/api/locate-sensor','/api/read-pair-h2-consensus'];
  const nativeFetch=window.fetch.bind(window);
  const status=document.createElement('div');
  status.id='pyodideStatus';
  status.style.cssText='position:fixed;left:8px;bottom:8px;z-index:9999;padding:6px 10px;border-radius:8px;'+
    'background:rgba(0,0,0,.72);color:#fff;font:12px/1.4 sans-serif;max-width:80vw';
  function show(text){status.textContent=text;if(!status.isConnected&&document.body)document.body.appendChild(status);}
  async function load(){
    show('Loading the photo reader (first visit: about 30 MB)...');
    const {loadPyodide}=await import(PYODIDE+'pyodide.mjs');
    const pyodide=await loadPyodide({indexURL:PYODIDE});
    await pyodide.loadPackage(['numpy','opencv-python','pandas','joblib']);
    const files=await (await nativeFetch('py/files.json')).json();
    pyodide.FS.mkdirTree('/app');
    for(const name of files){
      const data=new Uint8Array(await (await nativeFetch('py/'+name)).arrayBuffer());
      const dir=name.split('/').slice(0,-1).join('/');
      if(dir)pyodide.FS.mkdirTree('/app/'+dir);
      pyodide.FS.writeFile('/app/'+name,data);
    }
    pyodide.runPython("import sys; sys.path.insert(0, '/app'); import os; os.chdir('/app'); import pyodide_api");
    window.pyodideMemoryMB=function(){return Math.round(pyodide._module.HEAP8.length/1e6);};
    window.pyodideReaderVersion=pyodide.runPython("import cv2, numpy; f'Pyodide {__import__(\"pyodide\").__version__}, OpenCV {cv2.__version__}, NumPy {numpy.__version__}'");
    status.remove();
    return pyodide.globals.get('pyodide_api').handle;
  }
  // An earlier browser-only version of the site registered a caching service worker;
  // this page uses none, so remove any that is still registered, with its caches.
  if('serviceWorker' in navigator){
    navigator.serviceWorker.getRegistrations().then(function(registrations){
      registrations.forEach(function(registration){registration.unregister();});
    }).catch(function(){});
    if(window.caches)caches.keys().then(function(keys){keys.forEach(function(key){caches.delete(key);});}).catch(function(){});
  }
  const ready=load().catch(function(error){show('Photo reader failed to load: '+error.message);throw error;});
  window.pyodideReady=ready;
  window.fetch=async function(resource,init){
    const url=new URL(typeof resource==='string'?resource:resource.url,location.href);
    const route=ROUTES.find(function(r){return url.pathname.endsWith(r);});
    if(!route||!init||init.method!=='POST')return nativeFetch(resource,init);
    const handle=await ready;
    show('Reading the photographs...');
    await new Promise(function(resolve){setTimeout(resolve,30);});  // let the message paint
    try{
      const answer=handle(route,init.body);
      return new Response(answer,{status:200,headers:{'Content-Type':'application/json'}});
    }finally{status.remove();}
  };
})();
