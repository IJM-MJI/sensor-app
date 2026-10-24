"""H2 flame extraction on a sensor crop whose geometry depends on the initial photo alone."""
import cv2
import numpy as np
from .auto_regions import auto_rectangles
from .h2_only_reader import H2OnlyReader
from .reference_regions import printed_ink
from .segment import resize
from .simultaneous_reader import crop_pair


def crop_geometry(initial, rectangles, padding):
    h,w=initial.shape[:2]
    boxes=np.asarray(list(rectangles.values()))*[w,h,w,h]
    x0,y0=boxes[:,:2].min(axis=0);x1,y1=boxes[:,2:].max(axis=0)
    pad=padding*max(x1-x0,y1-y0)
    box=(max(0,int(x0-pad)),max(0,int(y0-pad)),min(w,int(x1+pad)),min(h,int(y1+pad)))
    a,b,c,d=box
    mapped={k:((np.asarray(v)*[w,h,w,h]-[a,b,a,b])/[c-a,d-b,c-a,d-b]).tolist() for k,v in rectangles.items()}
    return box,mapped


def refine_flame(initial, rectangles):
    small=resize(initial);h,w=small.shape[:2]
    lab=cv2.cvtColor(small,cv2.COLOR_BGR2LAB)
    x0,y0,x1,y1=np.rint(np.asarray(rectangles['flame'])*[w,h,w,h]).astype(int)
    ink=printed_ink(lab,(x0,y0,x1,y1))
    count,labels,stats,_=cv2.connectedComponentsWithStats(ink,8)
    if count<2:raise LookupError('no flame ink for initial ROI refinement')
    i=1+np.argmax(stats[1:,cv2.CC_STAT_AREA]);x,y,bw,bh,area=stats[i]
    if area<20:raise LookupError('insufficient initial flame ink')
    px=max(3,round(.2*bw));py=max(3,round(.2*bh))
    result=dict(rectangles)
    result['flame']=[max(0,x0+x-px)/w,max(0,y0+y-py)/h,min(w,x0+x+bw+px)/w,min(h,y0+y+bh+py)/h]
    return result


class ExtractionReader:
    def __init__(self, initial, *, refine=False, padding=.2, background_policy="original", interior_fraction=0.):
        self.background_policy=background_policy
        self.original_shape=initial.shape[:2]
        rect=auto_rectangles(initial)['rectangles']
        if padding is None:
            first,_,mapped=crop_pair(initial,initial,rect)
            h,w=initial.shape[:2]
            original=np.asarray(rect['flame'])*[w,h,w,h]
            transformed=np.asarray(mapped['flame'])*[first.shape[1],first.shape[0],first.shape[1],first.shape[0]]
            a,b=np.rint(original[:2]-transformed[:2]).astype(int)
            self.crop_box=(int(a),int(b),int(a+first.shape[1]),int(b+first.shape[0]))
        else:self.crop_box,mapped=crop_geometry(initial,rect,padding)
        a,b,c,d=self.crop_box;first=initial[b:d,a:c]
        self.rectangles=refine_flame(first,mapped) if refine else mapped
        self.reader=H2OnlyReader(first,self.rectangles)
        if background_policy=='flame_nearby':
            tracker=self.reader.tracker;h,w=tracker.shape
            x0,y0,x1,y1=tracker.boxes['flame']
            support=np.zeros(tracker.shape,np.uint8)
            support[max(0,y0-8):min(h,y1+8),max(0,x0-8):min(w,x1+8)]=1
            tracker.background &= support
            if tracker.background.sum()<50:raise LookupError('insufficient local flame background')
            self.reader.initial,self.reader.initial_quality=self.reader.measure(first)
        elif background_policy!='original':raise ValueError('unknown background policy')
        if interior_fraction:
            tracker=self.reader.tracker
            _,y0,_,y1=tracker.boxes['flame']
            radius=max(1,round(interior_fraction*(y1-y0)))
            kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
            core=cv2.erode(tracker.masks['flame'],kernel)
            if core.sum()<20:raise LookupError('insufficient initial flame interior')
            tracker.masks['flame']=core
            self.reader.initial,self.reader.initial_quality=self.reader.measure(first)
    def read(self,reaction,model):
        if reaction.shape[:2]!=self.original_shape:raise ValueError('initial and reaction dimensions differ')
        a,b,c,d=self.crop_box
        answer=self.reader.read(reaction[b:d,a:c],model)
        answer.update(extraction_version='initial-refined-sensor-crop-v2',crop_xyxy=list(self.crop_box),initial_rectangles=self.rectangles,background_policy=self.background_policy)
        return answer
