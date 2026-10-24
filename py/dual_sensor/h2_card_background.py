"""Initial-only card background hypotheses; fixed uint8 balanced correction."""
import cv2
import numpy as np
from .h2_extraction_candidate import ExtractionReader
from .segment import resize

def card_background(initial, tracker, policy='connected_card'):
    lab=cv2.cvtColor(resize(initial),cv2.COLOR_BGR2LAB).astype(float)
    original=tracker.background.astype(bool)
    if original.sum()<50:raise LookupError('insufficient original background')
    centre=np.median(lab[original],axis=0)
    # Neutral card is locally consistent in chromaticity. Restrict brightness
    # relative to its initial median to discard bright tape and chamber metal.
    consistent=(np.abs(lab[:,:,0]-centre[0])<=15)&(np.abs(lab[:,:,1]-centre[1])<=4)&(np.abs(lab[:,:,2]-centre[2])<=4)
    candidate=(original&consistent).astype(np.uint8)
    if policy=='colour_consistent':result=candidate
    elif policy=='connected_card':
        # Closing joins tiny holes within a card patch; measurements are still
        # taken only from original neutral support, never from filled pixels.
        joined=cv2.morphologyEx(candidate,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        count,labels,stats,_=cv2.connectedComponentsWithStats(joined,8)
        if count<2:raise LookupError('no connected reference card')
        largest=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
        result=(candidate&(labels==largest)).astype(np.uint8)
    elif policy=='card_interior':
        joined=cv2.morphologyEx(candidate,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        count,labels,stats,_=cv2.connectedComponentsWithStats(joined,8)
        if count<2:raise LookupError('no connected reference card')
        largest=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
        component=(labels==largest).astype(np.uint8)
        component=cv2.erode(component,np.ones((5,5),np.uint8))
        result=(candidate&component).astype(np.uint8)
    else:raise ValueError('unknown card background policy')
    if result.sum()<50:raise LookupError('insufficient automatic card background')
    return result,dict(policy=policy,initial_reference_lab=centre.tolist(),selected_pixels=int(result.sum()),original_pixels=int(original.sum()))

class CardBackgroundReader(ExtractionReader):
    def __init__(self,initial,*,policy='connected_card'):
        super().__init__(initial,padding=None)
        a,b,c,d=self.crop_box;first=initial[b:d,a:c]
        self.reader.tracker.background,self.background_diagnostics=card_background(first,self.reader.tracker,policy)
        self.reader.initial,self.reader.initial_quality=self.reader.measure(first)
    def read(self,reaction,model):
        answer=super().read(reaction,model)
        answer['extraction_version']='initial-auto-card-background-v3'
        answer['background_diagnostics']=self.background_diagnostics
        return answer
