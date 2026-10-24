'use strict';
// Geometry runs before both browser state classification and Python readings.
async function preparePairPhoto(photo, token){
  if(calMode || !pythonInitialPhoto)return photo;
  const response=await fetch('/api/align-photo-pair',{
    method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({initial:pythonInitialPhoto.split(',')[1],reaction:photo.split(',')[1]})
  });
  if(!response.ok)throw Error('Photo alignment server unreachable: '+response.status);
  const answer=await response.json();
  if(token!==pythonEpoch)throw Error('Photo request cancelled.');
  if(answer.status!=='ok')throw Error(answer.reason||'Photo alignment failed');
  window.lastPairGeometry=answer.geometry;
  if(!answer.reaction)return photo;
  const normalized='data:image/png;base64,'+answer.reaction;
  const image=new Image();image.src=normalized;await image.decode();
  if(token!==pythonEpoch)throw Error('Photo request cancelled.');
  cvs.width=image.naturalWidth;cvs.height=image.naturalHeight;
  ctx2d.drawImage(image,0,0);
  return normalized;
}
