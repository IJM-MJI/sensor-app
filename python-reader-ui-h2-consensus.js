/* Preserve the original UI and automatic state/presence classifier.
   Python readers supply concentrations only after automatic state routing. */
'use strict';
var pythonInitialPhoto=null,pythonEpoch=0,pythonPresenceEvidence=null;
var originalClearCal=clearCal,originalRetake=retake;
clearCal=function(){pythonEpoch++;pythonInitialPhoto=null;originalClearCal();};
retake=function(){pythonEpoch++;originalRetake();};
async function pythonReading(r,photo,token){
  // A missing sensor or uncertain classification is never assigned a gas route.
  if(r.state==='no_sensor')return;
  var route='auto';
  if(!route)return;
  // Hide legacy numbers before requesting the new model; never leave stale
  // concentrations visible when the server or region registration fails.
  r.h2Quant=null;r.rhQuant=null;r.h2SimPending=false;r.rhSimPending=false;
  document.getElementById('resArea').classList.add('hidden');
  if(!pythonInitialPhoto)throw Error('Retake the initial photograph.');
  var response=await fetch('/api/read-pair-h2-consensus',{
    method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({condition:route,state_hint:r.state,h2_expert_probability:r.h2Expertp,evaluation_case_id:window.trialEvaluationCaseId||null,evaluation_mode:window.trialEvaluationMode||null,initial:pythonInitialPhoto.split(',')[1],reaction:photo.split(',')[1]})
  });
  if(!response.ok)throw Error('Python reader server unreachable: '+response.status);
  var answer=await response.json();
  if(token!==pythonEpoch)return;
  r.pythonReading=answer;r.pythonRoute=answer.automatic_route||route;
  if(answer.status==='ok'){route=answer.automatic_route;r.state=answer.automatic_state;r.h2=r.state==='H2_only'||r.state==='simultaneous';r.rh=r.state==='H2O_only'||r.state==='simultaneous';}
  if(answer.status!=='ok'){
    r.pythonError=answer.reason||'Photo reading failed';
    r.dbg=(r.dbg||'')+' · '+r.pythonError;
    return;
  }
  if(route==='simultaneous'){
    r.h2Quant={text:String(answer.h2_stage),outside:false};
    r.rhQuant={text:answer.rh_band,outside:false};
    // Reconcile the displayed condition with the replacement reader's bands.
    // The route records which model ran; it is not the final condition label.
    var dry=answer.rh_band==='<45',hydrogen=answer.h2_stage>0;
    r.state=dry?(hydrogen?'H2_only':'initial'):(hydrogen?'simultaneous':'H2O_only');
    r.h2=hydrogen;r.rh=!dry;
  }else if(route==='h2_only'){
    r.h2Quant={text:String(answer.h2_stage),outside:false};
    if(answer.h2_stage===0){r.state='initial';r.h2=false;r.rh=false;}
  }else{
    r.h2Quant={text:'0',outside:false};
    r.rhQuant={text:answer.band,outside:false};
  }
  r.dbg=(r.dbg||'')+' · Python '+route+' · '+(answer.model_sha256||'').slice(0,12);
}
function showPythonValues(r){
  if(r.state==='no_sensor'||r.state==='undecided')return;
  var h2=document.getElementById('h2Val'),rh=document.getElementById('rhVal');
  // A failed reading is reported as such in every state; it is never shown as 0% H2.
  if(r.pythonError){
    h2.textContent='Unreadable';rh.textContent='Unreadable';document.getElementById('stTxt').textContent=r.pythonError;
    lastResultText=(SN[r.state]||r.state)+' | '+h2.textContent+' | '+rh.textContent;
    return;
  }
  if(r.state==='initial'){
    h2.textContent='0% H₂';
    if(r.pythonReading&&r.pythonReading.rh_band)rh.textContent=r.pythonReading.rh_band+'% RH';
    lastResultText=(SN[r.state]||r.state)+' | '+h2.textContent+' | '+rh.textContent;
    return;
  }
  var answer=r.pythonReading;
  if(!answer)return;
  h2.textContent=(r.pythonRoute==='rh_only'?0:answer.h2_stage)+'% H₂';
  rh.textContent=r.pythonRoute==='h2_only'?'<45% RH':(r.pythonRoute==='rh_only'?answer.band:answer.rh_band)+'% RH';
  document.getElementById('stTxt').textContent='Automatic state · Python concentration reading (research use)';
  lastResultText=(SN[r.state]||r.state)+' | '+h2.textContent+' | '+rh.textContent;
}
// Retry a photo geometry failure using the existing Python symbol-pair
// locator. Its circle still has to pass the original flame shape gate; no
// segmentation exception is converted into proof of a sensor or gas response.
async function pythonLocateRecovery(r,photo,token){
  if(r.state!=='no_sensor'||manualROI)return r;
  try{
    var g=r._dbgGeo;
    var hint=g&&g.w&&g.h?{cx:g.cx/g.w,cy:g.cy/g.h,rPct:100*g.r/Math.min(g.w,g.h)}:null;
    var response=await fetch('/api/locate-sensor',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({initial:photo.split(',')[1],circle_hint:hint})});
    if(!response.ok)return r;
    var found=await response.json();
    if(token!==pythonEpoch||found.status!=='ok'||found.quarter_turns!==0)return r;
    var previous=manualROI,previousEvidence=pythonPresenceEvidence;
    try{
      manualROI=found.circle;
      pythonPresenceEvidence=found.symbol_presence||null;
      var retried=processFrame();
      retried.roiRecovery={before:r.dbg,beforeGeometry:r._dbgGeo||null,
        beforePresence:r._presence||null,afterGeometry:retried._dbgGeo?
          {cx:retried._dbgGeo.cx,cy:retried._dbgGeo.cy,r:retried._dbgGeo.r,w:retried._dbgGeo.w,h:retried._dbgGeo.h}:null,
        afterPresence:retried._presence||null,circle:found.circle,
        isolatedPresence:found.symbol_presence||null,rectangles:found.rectangles||null,
        roiSource:found.roi_source||'automatic-circle',
        recovered:retried.state!=='no_sensor'};
      return retried.state==='no_sensor'?Object.assign(r,{roiRecovery:retried.roiRecovery}):retried;
    }
    finally{manualROI=previous;pythonPresenceEvidence=previousEvidence;}
  }catch(error){return r;}
}
