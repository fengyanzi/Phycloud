"""Horizontal cloud organization in metres. Independent NumPy/SciPy implementation.

Simulate spatially correlated regions of ascent before filling individual clouds.
All texture, including small rim fragments, contributes to the extinction field.
"""
import math
import numpy as np
from scipy import fft, ndimage as ndi
from scipy.spatial import cKDTree


def norm(f):
    return (f - f.mean()) / max(float(f.std()), 1e-6)


def sat(x):
    return np.clip(x, 0., 1.)


def gate(x):
    t = sat(x)
    return t*t*(3-2*t)


def exceed(x, w):
    return w * np.logaddexp(0., x/w)


def quant(x, fraction):
    return float(np.quantile(x[::2, ::2], 1-fraction))


class Weather:
    """Shared low frequency forcing. FFT padding keeps opposite shores unrelated."""

    def __init__(self, n, width, wind, seed):
        self.n, self.width, self.dx = n, width, width/n
        self.rng = np.random.default_rng(seed)
        self.angle = np.deg2rad(wind)
        self.size = fft.next_fast_len(n + max(32, n//5))
        self.fy = fft.fftfreq(self.size, self.dx).astype('f')[:, None]
        self.fx = fft.rfftfreq(self.size, self.dx).astype('f')[None, :]
        self.y, self.x = np.indices((n, n), dtype='f')
        self.u, self.v = self.rotate((self.x-(n-1)*.5)*self.dx, (self.y-(n-1)*.5)*self.dx)
        self.m = self.noise(6350, 4.15, 1.55)
        self.a = self.noise(2850, 3.75, 1.85, 16)
        self.supply = norm(.84*self.m + .53*self.a + .18*self.noise(1130, 3.4))
        self.w1 = self.noise(2940, 4.15, 1.65, -17)
        self.w2 = self.noise(2450, 4.10, 1.65, 9)
        self.w3 = self.noise(532, 3.32, 1.30)
        self.w4 = self.noise(380, 3.18, 1.35, -21)
        self.humid = gate(.55 + .30*self.supply + .12*self.w2)

    def rotate(self, x, y, offset=0):
        c, s = math.cos(self.angle+offset), math.sin(self.angle+offset)
        return c*x+s*y, c*y-s*x

    def noise(self, scale, slope, aspect=1., turn=0.):
        u, v = self.rotate(self.fx, self.fy, math.radians(turn))
        power = ((u*aspect)**2+v**2)*(scale**2)
        spec = fft.rfft2(self.rng.standard_normal((self.size, self.size), dtype='f'))
        spec *= (1.+power)**(-.25*(slope+1.))
        spec[0, 0] = 0
        return norm(fft.irfft2(spec, s=(self.size,self.size))[:self.n,:self.n])

    def warp(self, f, along, cross, turn=0.):
        c, s = math.cos(self.angle+turn), math.sin(self.angle+turn)
        return ndi.map_coordinates(f, (self.y+(s*along+c*cross)/self.dx,
                                       self.x+(c*along-s*cross)/self.dx),order=1,mode='reflect')

    def cells(self, pitch, stretch=1.15, big=False):
        # Blue-noise-like spacing, soft transitions and phase-distorted neighbours.
        r = math.ceil(self.width/pitch*.84)+4
        yy, xx = np.mgrid[-r:r+1,-r:r+1]
        p = np.column_stack(((xx+.43*(yy%2)).ravel(), yy.ravel()))
        p += self.rng.uniform(-.34,.34,p.shape)
        q = cKDTree(p)
        d = .30 if big else .60
        u = (self.u + pitch*d*(self.w1+.22*self.w3))/(pitch*stretch)
        v = (self.v + pitch*d*(self.w2+.16*self.w4))/pitch
        dist = q.query(np.column_stack((u.ravel(),v.ravel())), k=2)[0].astype('f')
        d0,d1 = dist.T.reshape(2,self.n,self.n)
        return d0, d1-d0

    def thread(self, width, aspect, turn, curve, softness=3.2):
        t = math.radians(turn)
        h = self.noise(width,softness,aspect,turn)
        disp = curve*(self.w2 + .22*self.w4 + .11*self.w3)
        return norm(self.warp(h,curve*.2*self.w1,disp,t))

    def drift(self, q, distance, turn=0, spread=0.):
        c, s = math.cos(self.angle+turn), math.sin(self.angle+turn)
        if spread>0:
            q=ndi.gaussian_filter(q, spread/self.dx)
        return ndi.shift(q, (distance*s/self.dx, distance*c/self.dx), order=1, mode='constant')

    def turbulence(self, turn):
        h=self.noise
        b=h(300,3.0,1.32,turn+22)
        f=h(113,2.60,1.27,turn-17)
        g=h(49,2.18,1.19,turn+7)
        return b,f,g

    def plumes(self, kind, turn, edge):
        h, s = self.noise, self.supply
        body,grain,fine = self.turbulence(turn)
        if kind=='cellular':
            # Shallow connected cotton deck plus a few much deeper turrets.
            d, gap = self.cells(322,1.18)
            lanes = h(820,3.8,3.7,-5)
            rows = norm(.64*lanes+.36*self.w3)
            corridor = gate(.83 + .27*s + .17*rows + .14*self.w2)
            radius = .545+.085*np.tanh(.55*rows+.28*s+body*.28)
            domes = gate((radius-d+.058*body+.029*grain+.016*fine)/.42)
            separation = .48+.52*gate((gap+.06*body)/.31)
            crown = domes*separation
            cotton = np.exp(.23*body+.14*grain+.08*fine-.045)
            base = corridor*(.058 + (.58+.21*np.tanh(s+.55*rows))*crown**1.2)*cotton
            seed = .61*h(1140,3.3,1.55)+.31*s+.37*body+.135*grain+.075*fine+.25*crown
            excess = seed-quant(seed,.037)
            deep = corridor * 6.0*exceed(excess,.081)**1.32
            return base+deep, .14+.28*crown+.51*(1.-np.exp(-deep*.66))
        if kind=='open_cell':
            d,gap=self.cells(1890,1.05,True)
            line = np.exp(-(gap/(.13+.06*self.humid))**1.55)
            lane = h(1000,3.6,2.4)
            field = .99*line+.35*lane+.19*s+.27*body+.13*grain+.048*fine
            target, mass = .215, 6.7
        else:
            scale={'cumulus':1760,'floccus':445,'streets':936,'heads':760}[kind]
            large=norm(.73*h(scale,3.5,1.20,turn+26)+.55*h(.69*scale,3.14,1.38,turn-32))
            large=self.warp(large,56*self.w3+16*grain,39*self.w4+9*fine)
            weather = norm(.67*s+.63*h(5250,4.04,1.37,turn+17))
            env = .54*np.tanh(weather*1.62) - .84*np.maximum(-weather-.19,0.)
            if kind=='streets':
                # Drifting bands with variable span and interrupted rising segments.
                v = self.v+198*self.w2+53*self.w3+238*np.sin(self.u/2300)
                angle = 2*np.pi*(v/2280+.035*self.w1+.057*h(2680,4.65,1.38))
                roll = .57*np.cos(angle)+.37*h(1300,3.3,3.25)+.21*weather
                env = .64*roll - .60*np.maximum(.09-roll,0.)
            if kind=='heads':
                env = .51*np.tanh(s) - 1.08*np.maximum(-s-.10,0.)
            rel = .78*large+.36*body+.14*grain
            field = env+rel
            target,mass={'cumulus':(.215,8.5),'streets':(.185,7.1),
                         'floccus':(.15,2.55),'heads':(.062,5.25)}[kind]
        core = field - quant(field,target)
        # Entrainment acts preferentially on exposed, locally marginal air.
        rim = np.exp(-1.55*core**2)
        fray = .62*grain+.32*fine+.24*self.thread(158,2.5,turn,26)
        core = core+(.085+.25*rim)*fray
        width = (.054+.057*self.humid)*(.60+.5*edge)
        liquid = exceed(core,width)
        condensed = mass * (liquid**1.62)/(1.+.38*liquid)
        lobes = np.exp(.15*body+.105*grain+.039*fine-.02)
        tau = lobes * condensed
        # Evaporating remnants originate on a parent edge; no displaced white outlines.
        released = (1.-np.exp(-.74*tau))*np.exp(-.64*tau)
        halo = self.drift(released,73,math.radians(turn),29)+.46*self.drift(released,176,math.radians(turn),67)
        tau += (.18+.67*edge)*halo*(.42+.69*self.humid)*np.exp(.23*grain+.11*fine)
        top = .14 + .68*(1.-np.exp(-liquid*1.35))+.07*np.tanh(body+.45*grain)
        return tau, np.clip(top,.13,.95)


    def diffuse(self, kind, turn, edge):
        h, s = self.noise, self.supply
        body,grain,fine = self.turbulence(turn)
        broad = h(5100,4.4,1.28,turn+17)
        mix = norm(.68*s+.38*broad+.40*h(2150,3.35,1.43,turn-18))
        wisp = self.thread(790,2.45,turn,105)
        shred = self.thread(260,3.2,turn,61,2.65)
        if kind == 'haze':
            field = .48*h(8200,4.7)+.21*mix+.046*wisp+.014*shred
            tau=.037+.148*exceed(.78+field,.47)
        elif kind in ('mist','advection','fog','valley'):
            texture = .087*wisp+.055*shred+.045*body+.019*grain+.007*fine
            if kind=='mist':
                field = .51*mix+.17*broad+.24*wisp + texture
                tau=.004+.203*exceed(field+.20,.29+.095*edge)**1.22
            if kind=='fog':
                field=.74*mix+.33*broad+.14*wisp+.33+1.14*texture
                tau=.021+.79*exceed(field,.24+.09*edge)**1.09
            if kind=='advection':
                front=.25*self.u-.83*self.v+825*s+363*self.w1
                field=.86*np.tanh(front/1110)+.30*self.thread(1160,4.1,turn,122)
                field+=.13*shred+1.21*texture
                tau=.004+.54*exceed(field+.12,.19+.093*edge)**1.3
            if kind=='valley':
                x=self.u+172*self.w1
                bed=self.v-860*np.sin(x/1400+.65)-572*np.sin(x/679)-199*self.w2
                width=593+242*np.tanh(mix+.6*wisp)
                basin=np.exp(-.5*(bed/width)**2)
                for a,d in [(-2600,1),(-530,-1),(1880,1)]:
                    p=x-a
                    dy=d*(.95*p+314*np.sin(p/512)+148*self.w1)
                    tongue=gate((p+289)/825)*gate((3620-p)/1430)*np.exp(-.5*((bed-dy)/(.68*width))**2)
                    basin=np.maximum(basin,.87*tongue)
                field = basin*(.93+.24*mix+.12*wisp)+.095*mix+texture-.08
                tau=.009+.58*exceed(field,.16+.06*edge)**1.33
            tau*=np.exp(.055*shred+.029*body+.016*grain)
        elif kind in ('thin','veil','ribbon'):
            # Shared humidity gives thin, locally tufted veils a connection to low clouds.
            envelope=.63*mix+.28*wisp+.16*body+.09*grain
            if kind=='ribbon':
                envelope+=.78*np.cos((self.v+305*self.w2)/1300)-.18
            if kind=='veil':
                envelope=.74*s+.34*wisp+.13*shred+.13*body
            sector=gate(.57+envelope/2.57)
            tuft=exceed(.48*body+.32*grain+.26*shred+.13*fine-.21,.19)
            cotton=np.exp(.26*body+.16*grain+.12*shred+.058*fine-.07)
            field=envelope
            scale={'thin':.38,'veil':.30,'ribbon':.48}[kind]
            tau=.008+scale*sector*(.41+.3*sector+.49*tuft)*cotton+.017*self.humid
        elif kind=='stratus':
            field=.72*mix+.37*wisp+.21*body+.12*grain+.05*fine
            mass=exceed(field-quant(field,.64),.16)
            tau=.012+1.9*mass**1.32*np.exp(.12*body+.07*grain)
        elif kind in ('cirrus','wispy'):
            phase=math.radians(turn)
            u,v=self.rotate(self.u,self.v,phase)
            if kind=='cirrus':
                arch=530*np.sin(u/2700+.74)+.000037*u*u+137*self.w2
                def arc(length,angle,ratio):
                    carrier=h(length,2.85,ratio,turn+angle)
                    return self.warp(carrier,132*self.w1,arch+27*self.w4+9*body,phase)
                coarse=arc(970,-6,4.75)
                silk=arc(335,6,6.8)
                filaments=arc(121,9,7.7)
                bank=.51*broad+.38*self.w1+.47*coarse
                field=.63*coarse+.31*silk+.20*filaments+.11*grain
                tau=.56*gate(.46+bank*.64)*exceed(field+.19,.31)**1.18
            else:
                taper=self.thread(428,4.37,turn,203)
                breeze=self.thread(177,4.3,turn+8,145,2.46)
                field=.48*mix+.63*taper+.31*breeze+.14*grain+.085*fine
                tau=.94*exceed(field-quant(field,.195),.115)**1.54
        elif kind=='waves':
            v=self.v+.43*(self.w2*183+self.w4*42)+22*body
            phase=2*math.pi*(v/756+.48*np.sin(self.u/1800)+.39*np.sin(v/1270))
            envelope=gate(.45+.54*mix+.12*self.w2)
            field=.62*np.cos(phase)+.30*wisp+.16*body+.08*grain+.04*fine
            tau=2.05*envelope*exceed(field-.08,.113)**1.23
        else:
            raise ValueError('Unknown layer '+kind)
        fraction=.28+.65*gate(.47+.32*field+.085*body)
        return tau, fraction


def distribute(d, kind, tau, fraction, meta, edge, ground, convective):
    """Distribute condensate over height with shear and a variable mixing depth."""
    nz, dz = meta['nz'], meta['dz']
    theta = math.radians(meta['angle_deg'])
    c,s=math.cos(theta),math.sin(theta)
    height = np.clip(fraction,.13,.98)
    start = .058+.036*np.tanh(d.a+.65*d.w4)
    drift = 27 if ground else 67 if convective else 275 if kind=='cirrus' else 62
    a=d.noise(170,3.3,1.25)
    b=d.noise(86,2.5,1.15)
    if not ground:
        # Evaporation broadens only some margins. Small scale texture is retained.
        plume=ndi.gaussian_filter(tau,max(.42,38/d.dx))
        strength=sat(edge*(.048+.19*d.humid)/(1.+.55*tau))
        tau=tau*(1.-strength)+strength*plume
    beta=np.empty((nz,d.n,d.n),'f')
    for k in range(nz):
        z=(k+.5)/nz
        if ground:
            q=np.exp(-1.34*z)*gate((height-z+.14)/.3)
        else:
            q=gate((z-start+.06)/.17)*gate((height-z+.085)/.185)
            q*=.61+.75*np.minimum(z/height,1.)
            if convective:
                q*=np.exp(.21*(np.sin(z*8)*a+np.cos(z*7)*b)+.11*d.w3*(2*z-1))
        beta[k]=q
    # Per-column normalization occurs before differential horizontal advection.
    beta*=tau[None]/(np.maximum(beta.sum(0),1e-9)*dz)
    extent=height*.46
    for k,q in enumerate(beta):
        z=(k+.5)/nz
        off=drift*(z-extent)
        x=d.x-((c+.14*d.w3)*off+3.7*math.sin(6*z)*a)/d.dx
        y=d.y-((s+.12*d.w4)*off+3.4*math.cos(7*z)*b)/d.dx
        q[:]=ndi.map_coordinates(q,(y,x),order=1,mode='reflect')
    return beta
