"""On-screen pan/tilt pointer, relative to current frame; no hardware commands."""
import math
import time


class VirtualHead:
    def __init__(self, speed=45., acceleration=120., fov=(60.,45.), limits=(60.,35.), deadzone=.03):
        self.speed,self.acceleration,self.fov,self.limits,self.deadzone=speed,acceleration,fov,limits,deadzone
        self.angles=[0.,0.];self.velocity=[0.,0.];self.target=[0.,0.]
        self.received=None;self.last=None;self.active=False

    def feed(self, point, age, now):
        valid=(point is not None and age is not None and 0<=age<=3
               and all(math.isfinite(v) and 0<=v<=1 for v in point))
        self.active=valid
        self.received=now
        if not valid:self.velocity=[0.,0.];return
        for axis,value in enumerate(point):
            delta=value-.5
            angle=0. if abs(delta)<=self.deadzone else math.degrees(math.atan(2*delta*math.tan(math.radians(self.fov[axis]/2))))
            if axis==1:angle=-angle
            self.target[axis]=max(-self.limits[axis],min(self.limits[axis],angle))

    def tick(self, now):
        dt=min(.1,max(0.,now-self.last)) if self.last is not None else 0.
        self.last=now
        if not self.active or self.received is None or now-self.received>.5:
            self.velocity=[0.,0.];return False
        for axis in (0,1):
            error=self.target[axis]-self.angles[axis]
            if abs(error)<1e-5:self.velocity[axis]=0.;continue
            desired=math.copysign(min(self.speed,math.sqrt(2*self.acceleration*abs(error))),error)
            change=max(-self.acceleration*dt,min(self.acceleration*dt,desired-self.velocity[axis]))
            self.velocity[axis]+=change
            step=self.velocity[axis]*dt
            if step*error>=0 and abs(step)>=abs(error):self.angles[axis]=self.target[axis];self.velocity[axis]=0.
            else:self.angles[axis]=max(-self.limits[axis],min(self.limits[axis],self.angles[axis]+step))
        return True

    def stop(self):
        self.active=False;self.velocity=[0.,0.]
