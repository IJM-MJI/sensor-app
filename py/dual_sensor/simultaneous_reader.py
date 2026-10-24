"""Two-photo inference using the original joint model, without relabel training."""
import json
from pathlib import Path
import cv2
import joblib
import numpy as np
from .auto_regions import auto_rectangles
from .reference_regions import ReferenceRegions
from .h2_local_response import aligned_views
from .color_profile import describe_pixels, describe_h2_pixels
from .h2_balanced_reader import file_hash

MODEL_DIR=Path(__file__).parent/'models/simultaneous_original_v1'


def pair_features(initial,reaction,tracker):
    flame=tracker.masks['flame'].astype(bool);drop=tracker.masks['drop'].astype(bool)
    xx=np.indices(flame.shape)[1];x0,_,x1,_=tracker.boxes['flame'];third=(x1-x0)/3
    masks=dict(flame=flame,drop=drop,flame_left=flame&(xx<x0+third),
               flame_centre=flame&(xx>=x0+third)&(xx<x0+2*third),flame_right=flame&(xx>=x0+2*third))
    output={};lab0=cv2.cvtColor(initial['balanced'],cv2.COLOR_BGR2LAB).astype(float)
    lab=cv2.cvtColor(reaction['balanced'],cv2.COLOR_BGR2LAB).astype(float)
    for region,support in masks.items():
        prefix='balanced_'+region+'_'
        before={**describe_pixels(initial['balanced'][support]),**describe_h2_pixels(initial['balanced'][support])}
        after={**describe_pixels(reaction['balanced'][support]),**describe_h2_pixels(reaction['balanced'][support])}
        for name in ('L_mean','a_mean','b_mean','L_std','a_std','b_std','h2_green_minus_red'):
            output['delta_'+prefix+name]=after[name]-before[name]
        delta=lab[support]-lab0[support]
        for i,name in enumerate(('L','a','b')):
            for q in (10,50,90):output[prefix+f'pixel_delta_{name}_q{q}']=float(np.percentile(delta[:,i],q))
        output[prefix+'darkened_fraction']=float((delta[:,0]<-5).mean())
        output[prefix+'greener_fraction']=float((delta[:,1]<-2).mean())
        output[prefix+'reddened_fraction']=float((delta[:,1]>2).mean())
    a=output['delta_balanced_drop_a_mean'];b=output['delta_balanced_drop_b_mean'];light=output['delta_balanced_drop_L_mean']
    output['balanced_drop_chromatic_distance']=float(np.hypot(a,b))
    output['balanced_drop_lab_distance']=float(np.sqrt(a*a+b*b+light*light))
    return output


def crop_pair(initial,reaction,rectangles):
    h,w=initial.shape[:2]
    if reaction.shape[:2]!=(h,w):raise ValueError('initial and reaction photos must have identical dimensions')
    boxes=np.array(list(rectangles.values()))*[w,h,w,h]
    x0,y0=boxes[:,:2].min(axis=0);x1,y1=boxes[:,2:].max(axis=0)
    pad=max(x1-x0,(y1-y0)/2)
    a,b,c,d=max(0,int(x0-pad)),max(0,int(y0-pad)),min(w,int(x1+pad)),min(h,int(y1+pad))
    mapped={name:((np.array(box)*[w,h,w,h]-[a,b,a,b])/[c-a,d-b,c-a,d-b]).tolist() for name,box in rectangles.items()}
    return initial[b:d,a:c],reaction[b:d,a:c],mapped


def read_simultaneous(initial,reaction,rectangles=None):
    manifest=json.loads((MODEL_DIR/'manifest.json').read_text(encoding='utf-8'))
    path=MODEL_DIR/'model.joblib'
    if file_hash(path)!=manifest['model_sha256']:raise ValueError('joint model checksum mismatch')
    model=joblib.load(path)
    rectangles=rectangles or auto_rectangles(initial)['rectangles']
    first,second,mapped=crop_pair(initial,reaction,rectangles)
    tracker=ReferenceRegions(first,mapped)
    _,q0=tracker.measure(first);_,q1=tracker.measure(second)
    before=aligned_views(first,tracker,q0);after=aligned_views(second,tracker,q1)
    features=pair_features(before,after,tracker)
    x=np.array([[features[k] for k in model['feature_keys']]])
    y=model['estimator'].predict(model['scaler'].transform(x))[0]*model['target_scale']
    h2=float(np.clip(y[0],0,4));rh=float(np.clip(y[1],0,100));stage=int(np.clip(np.floor(h2+.5),0,4))
    band_index=int(np.searchsorted(model['rh_edges'],rh,side='right'))
    band=['<45','~50','~60','~70','~80','~90'][band_index]
    state=('simultaneous' if stage>0 else 'RH') if band_index>0 else ('H2' if stage>0 else 'initial')
    return dict(status='ok',predicted_condition=state,h2_stage=stage,h2_setting_percent=h2,
                chamber_h2_percent=None,rh_percent=rh,rh_band=band,tracking_score=q1.get('score'),
                model_name='original_trees_joint',model_sha256=manifest['model_sha256'],
                model_status='experimental',independent_validation=False,
                warning='H2 flow-setting estimate and RH estimate from the original joint model; intermediate H2 stages remain weak.',
                flame_delta_lab=[features[f'delta_balanced_flame_{k}_mean'] for k in ('L','a','b')],
                drop_delta_lab=[features[f'delta_balanced_drop_{k}_mean'] for k in ('L','a','b')])
