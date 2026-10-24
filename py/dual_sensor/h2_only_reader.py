"""H2-only reader: droplet ink is optional background exclusion, never a target."""
import cv2
import numpy as np
from .reference_regions import ReferenceRegions, printed_ink
from .segment import resize
from .h2_balanced_reader import BalancedH2Reader

def ink_mask(lab, box, name):
    x0,y0,x1,y1=box
    local=printed_ink(lab,box)
    count,labels,stats,_=cv2.connectedComponentsWithStats(local,8)
    if count<2:raise LookupError(f'no reference ink in {name}')
    largest=stats[1:,cv2.CC_STAT_AREA].max()
    dominant=stats[1:,cv2.CC_STAT_AREA].argmax()+1
    left,top,width,height,_=stats[dominant]
    touched=sum([left==0,top==0,left+width==local.shape[1],top+height==local.shape[0]])
    if touched>=2:raise LookupError(f'{name} reference component touches multiple ROI edges; review mask')
    keep=[i for i in range(1,count) if stats[i,cv2.CC_STAT_AREA]>=max(12,.05*largest)
          and stats[i,cv2.CC_STAT_WIDTH]<.95*local.shape[1]
          and stats[i,cv2.CC_STAT_HEIGHT]<.95*local.shape[0]]
    local=cv2.erode(np.isin(labels,keep).astype(np.uint8),np.ones((3,3),np.uint8))
    mask=np.zeros(lab.shape[:2],np.uint8);mask[y0:y1,x0:x1]=local
    if mask.sum()<20:raise LookupError(f'insufficient reference ink in {name}')
    return mask

class H2OnlyRegions(ReferenceRegions):
    def __init__(self,frame,rectangles):
        small=resize(frame);self.shape=small.shape[:2];height,width=self.shape
        lab=cv2.cvtColor(small,cv2.COLOR_BGR2LAB).astype(float)
        self.boxes={};self.masks={};self.auxiliary_reason='not provided'
        for name in ('flame','drop'):
            if name=='drop' and name not in rectangles:continue
            box=tuple(np.rint(np.array(rectangles[name])*[width,height,width,height]).astype(int))
            x0,y0,x1,y1=box
            if not(0<=x0<x1<=width and 0<=y0<y1<=height):raise ValueError('reference rectangle outside image')
            self.boxes[name]=box
            try:
                self.masks[name]=ink_mask(lab,box,name)
                if name=='drop':self.auxiliary_reason='optional ink exclusion'
            except LookupError as error:
                if name=='flame':raise
                # Keep possible humidity ink out of the card background without
                # requiring it to be segmented or measured for H2 classification.
                mask=np.zeros(self.shape,np.uint8);mask[y0:y1,x0:x1]=1
                self.masks[name]=mask
                self.auxiliary_reason='rectangle exclusion fallback: '+str(error)
        boxes=list(self.boxes.values())
        x0=max(0,min(b[0] for b in boxes)-8);y0=max(0,min(b[1] for b in boxes)-8)
        x1=min(width,max(b[2] for b in boxes)+8);y1=min(height,max(b[3] for b in boxes)+8)
        self.bounds=(x0,y0,x1,y1);self.template=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
        support=np.zeros(self.shape,np.uint8);support[y0:y1,x0:x1]=1
        excluded=self.masks['flame'].copy()
        if 'drop' in self.masks:excluded|=self.masks['drop']
        ink=cv2.dilate(excluded,np.ones((9,9),np.uint8))
        chroma=np.hypot(lab[:,:,1]-128,lab[:,:,2]-128)
        self.background=((support>0)&(ink==0)&(chroma<12)).astype(np.uint8)
        if self.background.sum()<50:raise LookupError('insufficient reference card background')

    def measure(self,frame):
        small=resize(frame)
        if small.shape[:2]!=self.shape:return None,dict(reason='image_size_changed')
        height,width=self.shape;gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
        x0,y0,x1,y1=self.bounds;patch=self.template[y0:y1,x0:x1];best=None
        for factor in np.linspace(.7,1.3,13):
            candidate=cv2.resize(patch,None,fx=factor,fy=factor)
            if candidate.shape[0]>=height or candidate.shape[1]>=width:continue
            _,confidence,_,position=cv2.minMaxLoc(cv2.matchTemplate(gray,candidate,cv2.TM_CCOEFF_NORMED))
            if best is None or confidence>best[0]:best=(confidence,factor,position,candidate.shape)
        if best is None:return None,dict(reason='registration_patch_too_large')
        confidence,factor,(px,py),(ph,pw)=best
        matrix=np.float32([[factor,0,px-factor*x0],[0,factor,py-factor*y0]])
        registration_mask=np.zeros(self.shape,np.uint8);registration_mask[py:py+ph,px:px+pw]=255
        try:
            score,matrix=cv2.findTransformECC(self.template,gray,matrix,cv2.MOTION_AFFINE,
                (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,60,1e-5),registration_mask,5)
        except cv2.error:return None,dict(reason='registration_failed')
        scale=float(np.linalg.det(matrix[:,:2]))
        info=dict(score=float(score),warp=matrix.tolist(),area_scale=scale,match_score=float(confidence))
        if not np.isfinite(matrix).all() or not np.isfinite(score) or score<.85 or not .5<scale<2:
            return None,dict(**info,reason='tracking_unreliable')
        flame=cv2.warpAffine(self.masks['flame'],matrix,(width,height),flags=cv2.INTER_NEAREST).astype(bool)
        background=cv2.warpAffine(self.background,matrix,(width,height),flags=cv2.INTER_NEAREST).astype(bool)
        if flame.sum()<.90*scale*self.masks['flame'].sum():return None,dict(**info,reason='mask_clipped')
        if background.sum()<50:return None,dict(**info,reason='insufficient_background')
        lab=cv2.cvtColor(small,cv2.COLOR_BGR2LAB).astype(float)
        values=lab[flame].mean(axis=0)-lab[background].mean(axis=0)
        reading={f'flame_{c}':float(v) for c,v in zip(('L','a','b'),values)}
        reading['flame_area']=int(flame.sum())
        return reading,dict(**info,reason='ok')

    def overlay(self,frame,info):
        out=resize(frame).copy();matrix=np.float32(info.get('warp',[[1,0,0],[0,1,0]]))
        mask=cv2.warpAffine(self.masks['flame'],matrix,(out.shape[1],out.shape[0]))
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out,contours,-1,(0,0,255),1)
        return out

class H2OnlyReader(BalancedH2Reader):
    def __init__(self,initial,rectangles):
        if initial is None or initial.dtype!=np.uint8:raise ValueError('initial must be readable uint8 BGR')
        self.tracker=H2OnlyRegions(initial,rectangles)
        self.initial,self.initial_quality=self.measure(initial)

    def read(self,reaction,model):
        answer=super().read(reaction,model)
        answer['reader_version']='h2-only-optional-droplet-v1'
        answer['auxiliary_background_exclusion']=self.tracker.auxiliary_reason
        return answer
