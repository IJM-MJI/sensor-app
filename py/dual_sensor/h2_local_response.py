"""Fixed initial-mask local response descriptors for independent photo pairs."""
import cv2
import numpy as np
from .reference_regions import resize


def aligned_views(frame,tracker,quality):
    if quality.get('reason')!='ok':raise ValueError('valid registration required')
    im=resize(frame);h,w=tracker.shape;m=np.float32(quality['warp'])
    bgmask=cv2.warpAffine(tracker.background,m,(w,h),flags=cv2.INTER_NEAREST).astype(bool)
    if bgmask.sum()<50:raise ValueError('insufficient background')
    lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(float);bg=np.median(lab[bgmask],axis=0)
    lab[:,:,0]*=np.clip(210/max(bg[0],1),.5,2);lab[:,:,1:]+=128-bg[1:]
    corrected=cv2.cvtColor(np.clip(lab,0,255).astype(np.uint8),cv2.COLOR_LAB2BGR)
    return {name:cv2.warpAffine(pic,m,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP) for name,pic in [('raw',im),('balanced',corrected)]}


def aligned_float_balanced(frame, tracker, quality, *, estimator='trimmed_mean'):
    """Experimental continuous LAB correction for one independent photograph.

    Return aligned float32 BGR in [0,1] and background diagnostics. Preserve
    the old lightness target/gain limits, but avoid intermediate uint8 LAB/BGR
    rounding. Background statistics use only this photograph and fixed card
    support; no surrounding video frames or reaction labels are consulted.
    """
    if quality.get('reason') != 'ok':
        raise ValueError('valid registration required')
    im = resize(frame).astype(np.float32) / 255
    height, width = tracker.shape
    matrix = np.float32(quality['warp'])
    support = cv2.warpAffine(tracker.background, matrix, (width, height),
                             flags=cv2.INTER_NEAREST).astype(bool)
    if support.sum() < 50:
        raise ValueError('insufficient background')
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    values = lab[support]
    if estimator == 'median':
        background = np.median(values, axis=0)
    elif estimator == 'trimmed_mean':
        # Channel-wise central80% suppresses dark/bright card contaminants
        # while averaging small quantized color fluctuations continuously.
        ordered = np.sort(values, axis=0)
        trim = int(len(ordered) * .1)
        background = ordered[trim:len(ordered)-trim].mean(axis=0)
    else:
        raise ValueError('unknown background estimator')
    gain = float(np.clip((210 / 255 * 100) / max(float(background[0]), 100/255), .5, 2))
    corrected_lab = lab.copy()
    corrected_lab[:, :, 0] = np.clip(corrected_lab[:, :, 0] * gain, 0, 100)
    corrected_lab[:, :, 1:] -= background[1:]
    corrected = cv2.cvtColor(corrected_lab, cv2.COLOR_LAB2BGR)
    aligned = cv2.warpAffine(corrected, matrix, (width, height),
                             flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return aligned, dict(background_lab=background.tolist(), L_gain=gain,
                         estimator=estimator, background_pixels=int(support.sum()))


def local_features(initial_views,reaction_views,tracker, *, include_histogram=False):
    mask=tracker.masks['flame'].astype(bool);x0,y0,x1,y1=tracker.boxes['flame']
    xx=np.indices(mask.shape)[1];third=(x1-x0)/3
    masks=dict(whole=mask,left=mask&(xx<x0+third),centre=mask&(xx>=x0+third)&(xx<x0+2*third),right=mask&(xx>=x0+2*third))
    result={}
    def maps(im):
        b,g,r=im.astype(float).transpose(2,0,1)/255
        hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV).astype(float)
        return (g-r)/(g+r+1e-6),hsv[:,:,0]*2
    for mode in ['raw','balanced']:
        g0,h0=maps(initial_views[mode]);g1,h1=maps(reaction_views[mode]);dg=g1-g0;dh=(h1-h0+180)%360-180
        for region,support in masks.items():
            if support.sum()<10:raise ValueError('insufficient fixed local pixels')
            d=dg[support];threshold=np.percentile(d,80);p=mode+'_'+region+'_'
            result.update({p+'mean':float(d.mean()),p+'p90':float(np.percentile(d,90)),p+'top20_mean':float(d[d>=threshold].mean()),p+'green_area':float(np.mean(d>.01)),p+'hue_area':float(np.mean(dh[support]>5))})
            if include_histogram:
                counts,_=np.histogram(d,bins=[-np.inf,-.005,.005,.015,.03,.05,np.inf])
                result.update({p+'hist_'+str(i):float(n/len(d)) for i,n in enumerate(counts)})
    return result
