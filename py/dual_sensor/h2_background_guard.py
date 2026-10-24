"""Background guards for the H2 reader, built from the initial photo's background lightness; fixed balanced method."""
import cv2
import numpy as np
from .h2_extraction_candidate import ExtractionReader
from .segment import resize

class BackgroundGuardReader(ExtractionReader):
    def __init__(self,initial,*,policy='brightness_only'):
        super().__init__(initial,padding=None)
        a,b,c,d=self.crop_box;first=initial[b:d,a:c];tracker=self.reader.tracker
        lab=cv2.cvtColor(resize(first),cv2.COLOR_BGR2LAB).astype(float)
        original=tracker.background.astype(bool);centre=np.median(lab[original],axis=0)
        if policy=='brightness_only':keep=np.abs(lab[:,:,0]-centre[0])<=15
        elif policy=='bright_contaminant_only':keep=lab[:,:,0]<=centre[0]+15
        elif policy=='ink_halo_guard':
            keep=np.abs(lab[:,:,0]-centre[0])<=15
            ink=np.zeros(tracker.shape,np.uint8)
            for mask in tracker.masks.values():ink|=mask
            _,y0,_,y1=tracker.boxes['flame'];radius=max(4,round(.08*(y1-y0)))
            halo=cv2.dilate(ink,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1)))
            keep &= halo==0
        else:raise ValueError('unknown guard policy')
        support=(original&keep).astype(np.uint8)
        if support.sum()<50:raise LookupError('insufficient guarded initial background')
        tracker.background=support
        self.reader.initial,self.reader.initial_quality=self.reader.measure(first)
        self.background_diagnostics=dict(policy=policy,initial_reference_lab=centre.tolist(),selected_pixels=int(support.sum()),original_pixels=int(original.sum()))
    def read(self,reaction,model):
        result=super().read(reaction,model)
        result.update(extraction_version='initial-background-guard-v4',background_diagnostics=self.background_diagnostics)
        return result
