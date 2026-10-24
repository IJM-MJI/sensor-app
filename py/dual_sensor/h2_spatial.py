"""Continuous colour distributions in fixed initial-photo flame regions."""
import cv2
import numpy as np


def colour_values(pixels):
    pixels=np.asarray(pixels,dtype=np.uint8).reshape(-1,1,3)
    if len(pixels)<10:raise ValueError('insufficient spatial flame pixels')
    hsv=cv2.cvtColor(pixels,cv2.COLOR_BGR2HSV).reshape(-1,3).astype(float)
    # Unwrap about yellow (60 degrees); no discontinuity inside yellow/green.
    hue=(hsv[:,0]*2-60+180)%360-180
    b,g,r=pixels.reshape(-1,3).astype(float).T/255
    return hue,(g-r)/(g+r+1e-6)


def spatial_profile(balanced,tracker,matrix):
    h,w=tracker.shape;initial=tracker.masks['flame'].astype(bool)
    yy,xx=np.where(initial);grid_y,grid_x=np.indices(initial.shape)
    xmid=(xx.min()+xx.max())/2;ymid=(yy.min()+yy.max())/2
    supports=dict(full=initial,left=initial&(grid_x<=xmid),right=initial&(grid_x>xmid),
                  top=initial&(grid_y<=ymid),bottom=initial&(grid_y>ymid))
    result={}
    for region,support in supports.items():
        mask=cv2.warpAffine(support.astype(np.uint8),matrix,(w,h),flags=cv2.INTER_NEAREST).astype(bool)
        hue,green=colour_values(balanced[mask])
        for name,values in [('hue_offset',hue),('green',green)]:
            for q in ((10,50,90) if region=='full' else (50,)):
                result[f'flame_spatial_{region}_{name}_q{q}']=float(np.percentile(values,q))
    return result
