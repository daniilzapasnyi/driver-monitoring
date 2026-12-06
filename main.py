"""Stationary webcam demonstrator. Run --test without camera dependencies."""
import argparse
import csv
import math
import time
from collections import deque
from pathlib import Path
from statistics import median

class Monitor:
    def __init__(self):
        self.history=deque(); self.prev=None; self.start=None
        self.closed_time=0.; self.open_time=0.; self.rapid=False; self.elevated=False
    def update(self,t,state):
        if self.start is None: self.start=t
        if self.prev is not None:
            a,old=self.prev; dt=t-a
            if dt<=0: raise ValueError('Timestamps must increase')
            valid=dt<=.25 and old is not None and state is not None
            self.history.append((a,t,old if valid else None))
            if valid and old==state:
                self.closed_time=self.closed_time+dt if state else 0.
                self.open_time=self.open_time+dt if not state else 0.
            else: self.closed_time=self.open_time=0.
            if self.closed_time>=1.5-1e-8: self.rapid=True
            if self.open_time>=.5-1e-8: self.rapid=False
        self.prev=(t,state); cutoff=t-60
        while self.history and self.history[0][1]<=cutoff: self.history.popleft()
        v=c=0.
        for a,b,s in self.history:
            d=b-max(a,cutoff)
            if s is not None: v+=d; c+=d*int(s)
        p=100*c/v if v and t-self.start>=60-1e-8 and v>=48-1e-8 else None
        if p is not None:
            if p>=20-1e-8: self.elevated=True
            elif p<15: self.elevated=False
        status='TRACKING UNAVAILABLE' if state is None else 'PROLONGED CLOSURE' if self.rapid else 'ELEVATED' if p is not None and self.elevated else 'COLLECTING DATA' if t-self.start<60-1e-8 else 'INSUFFICIENT DATA' if p is None else 'NO CLOSURE ALERT'
        return p,v/60,status

def test():
    scenarios = [
        ('Normal blinks', lambda i: i % 30 in (10, 11), 'NO CLOSURE ALERT'),
        ('Final two-second closure', lambda i: 580 <= i <= 600 or i % 40 in (10, 11), 'PROLONGED CLOSURE'),
        ('Repeated 0.7-second closures', lambda i: i % 30 in range(10, 17), 'ELEVATED'),
        ('Face missing for final three seconds', lambda i: None if i >= 570 else i % 30 in (10, 11), 'TRACKING UNAVAILABLE'),
        ('Face missing for final fifteen seconds', lambda i: None if i >= 450 else i % 30 in (10, 11), 'TRACKING UNAVAILABLE'),
    ]
    for name, sequence, expected in scenarios:
        m=Monitor()
        for i in range(601):
            p,c,status=m.update(i/10,sequence(i))
        assert status==expected, (name,status)
        if name=='Normal blinks': assert abs(p-100*4/60)<1e-6
        if name=='Repeated 0.7-second closures': assert abs(p-100*14/60)<1e-6
        if name=='Face missing for final fifteen seconds': assert p is None
        estimate = 'unavailable' if p is None else f'{p:.2f}%'
        print(f'{name} | Estimate: {estimate} | Coverage: {c:.2%} | {status}')
    m=Monitor()
    for i in range(16): result=m.update(i/10,True)
    assert result[2]=='PROLONGED CLOSURE'
    for i in range(16,23): result=m.update(i/10,False)
    assert result[2]=='COLLECTING DATA'
    assert m.update(3,None)[2]=='TRACKING UNAVAILABLE'
    print('Timing, recovery and missing-face checks passed')

EYES=((33,160,158,133,153,144),(362,385,387,263,373,380))
def ear(lm,ids,w,h):
    p=[(lm[i].x*w,lm[i].y*h) for i in ids]
    width=math.dist(p[0],p[3]); return (math.dist(p[1],p[5])+math.dist(p[2],p[4]))/(2*width) if width>1 else None

def camera(model,index):
    if not Path(model).is_file():
        raise FileNotFoundError(f'Face Landmarker model not found: {model}')
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    opts=vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=model),running_mode=vision.RunningMode.VIDEO,num_faces=2)
    cap=cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f'Cannot open camera {index}. Check the camera index and permissions.')
    start=time.monotonic(); last_ms=-1; refs=[[],[]]; closed_refs=[[],[]]; phase='open'; calibrated=None; monitor=Monitor(); state=False
    try:
        with vision.FaceLandmarker.create_from_options(opts) as detector, open('monitor.csv','w',newline='') as f:
            log=csv.writer(f); log.writerow(['seconds','left_ear','right_ear','closed','closure_pct','coverage','status'])
            while True:
                ok,frame=cap.read()
                if not ok: break
                t=time.monotonic()-start; ms=max(last_ms+1,int(t*1000)); last_ms=ms
                h,w=frame.shape[:2]; rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                result=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),ms)
                lm=result.face_landmarks[0] if len(result.face_landmarks)==1 else None
                vals=[ear(lm,ids,w,h) for ids in EYES] if lm else [None,None]
                valid=all(x is not None and math.isfinite(x) for x in vals)
                if valid:
                    for ids in EYES:
                        for i in ids: cv2.circle(frame,(int(lm[i].x*w),int(lm[i].y*h)),2,(255,255,255),-1)
                if calibrated is None:
                    if valid:
                        for j,x in enumerate(vals): (refs if phase=='open' else closed_refs)[j].append(x)
                    status='Look straight ahead; press C after 20 seconds' if phase=='open' else 'Close your eyes briefly; press S to start'
                else:
                    if valid:
                        q=[max(0,min(1,(x-c)/(o-c))) for x,(o,c) in zip(vals,calibrated)]
                        if abs(q[0]-q[1])>.5: state=None
                        elif all(x<=.2 for x in q): state=True
                        elif any(x>=.3 for x in q): state=False
                        elif state is None: state=None
                    else: state=None
                    p,c,status=monitor.update(t,state); log.writerow([round(t,3),*vals,state,p,c,status])
                    cv2.putText(frame,f'Eye closure: {p:.1f}%' if p is not None else 'Eye closure: estimate unavailable', (12,60),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),2)
                cv2.putText(frame,status,(12,30),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),2)
                cv2.imshow('Driver Monitoring - Stationary Demo',frame); key=cv2.waitKey(1)&255
                if key==ord('q'): break
                if key==ord('c') and calibrated is None and phase=='open' and t>=20 and min(map(len,refs))>=30: phase='closed'
                if key==ord('s') and phase=='closed' and calibrated is None and min(map(len,closed_refs))>=5:
                    pairs=list(zip(map(median,refs),map(median,closed_refs)))
                    if all(o-c>.04 for o,c in pairs): calibrated=pairs; state=False
                    else: closed_refs=[[],[]]; print('Calibration failed: repeat closed-eye reference')
    finally: cap.release(); cv2.destroyAllWindows()

if __name__=='__main__':
    parser = argparse.ArgumentParser(description='Stationary webcam eye-closure demonstration.')
    parser.add_argument('--test', action='store_true', help='Run synthetic checks without a webcam.')
    parser.add_argument('--model', default='face_landmarker.task', help='Path to the Face Landmarker model.')
    parser.add_argument('--camera', type=int, default=0, help='OpenCV camera index.')
    args = parser.parse_args()
    if args.test:
        test()
    else:
        try:
            camera(args.model, args.camera)
        except (FileNotFoundError, ImportError, RuntimeError) as error:
            parser.exit(1, f'Error: {error}\n')
