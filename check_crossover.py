"""Quadrature tests of the periodic KPZ / Brunet--Derrida connection.
This is a floating point consistency check and is not needed for the proofs.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
from math import pi, sqrt
import numpy as np
from scipy.special import roots_legendre, digamma, expit, spence


def quad(n, a, b):
    u, d = roots_legendre(n)
    return (a+b)/2+(b-a)/2*u, d*(b-a)/2


def profile(lam, mass, order=520, radius=13.):
    u, du = quad(order, -radius, radius)
    w = du/(2*pi)
    diff = (u[:, None]-u[None, :])/lam
    # Sum the exponential series in the kernel before quadrature.
    K = -2*(digamma(1+1j*diff).real+np.euler_gamma)/lam
    A = K*w
    c = np.log(mass*sqrt(2*pi))
    z = c-u**2/2
    def equations(z, c):
        f = np.logaddexp(0, z)
        return np.r_[z-c+u*u/2+A@f, w@f-mass]
    for _ in range(40):
        res = equations(z,c)
        if abs(res).max() < 2e-12:
            break
        grad = expit(z)
        jac = np.empty((order+1,order+1))
        jac[:-1,:-1] = np.eye(order)+A*grad
        jac[-1,:-1] = w*grad
        jac[:-1,-1] = -1
        jac[-1,-1] = 0
        v = np.linalg.solve(jac, res)
        for j in range(18):
            a = .5**j
            y, d = z-a*v[:-1], c-a*v[-1]
            if abs(equations(y,d)).max() < abs(res).max():
                z,c = y,d
                break
        else:
            raise ArithmeticError(("Newton",lam,mass,abs(res).max()))
    else:
        raise ArithmeticError(("iterations", lam, mass, abs(res).max()))
    return u,w,np.logaddexp(0, z),c


def test(lam, M):
    u,w,f,b = profile(lam,M)
    I = (w*f)@(u*u)
    c = lam**2/2
    n = -M/lam
    t,d = quad(500,0,29)
    h = np.cos(t[:,None]*u)@(w*f)
    half_im = np.sin(u[:,None]*t)@(h*d)
    density = 2*np.sinh(f/2)*np.exp(-1j*half_im)*w/M
    def B(z):
        x = lam*(np.asarray(z)-1)/2
        return np.exp(x*x/2)*(np.exp(-1j*x[...,None]*u)@density)
    # Independent use of the Fourier inverse in B.3. B.1 isn't imposed.
    errs = [abs(B(1)-1)]
    for z in (.17,.53,.71j,.34+.23j):
        v,dv = quad(64,0,1)
        val = n*c*z*(dv@(np.exp(-c*z*z*(v*v-v)/2)*B(1-v*z)*B(1+z-v*z)))
        errs.extend((abs(B(z)-B(-z)),abs(B(1+z)-B(1-z)-val)))
    second = lam**2/4*((1-u*u)@density)
    energy = 2*(n**3*c*c/6+n*c*c/12+n*c/2-n*second)
    phi = -n*lam**4/24+lam*I/2
    errs.append(abs(energy+phi))
    # dmu(v) = lam*dmu(u), v=lam*u, r_hat(t)=lam*h(lam*t)
    Bprime = ((1-lam*t)*np.exp(lam*t)-1)/(np.expm1(lam*t)**2)
    # Integral_0^f y/(exp(y)-1)dy = Li_2(1-exp(-f)).
    pressure = f*f/2+spence(np.exp(-f))
    virial = lam*((pressure@w)+(h*h*Bprime)@d)
    errs.append(abs(lam*I-M*M-virial))
    u2,w2,f2,_ = profile(lam,M,624,14.)
    errs.append(abs(I-(w2*f2)@(u2*u2)))
    print(f"lambda={lam:.2f} M={M:.2f} I={I:.9f} phi={phi:.9f}"
          f" BD={max(errs[:-2]):.3g} virial={errs[-2]:.3g} mesh={errs[-1]:.3g}",
          flush=True)
    return max(errs)


def main():
    worst = max(test(a,m) for a in (.55,1.,1.7,2.4) for m in (.15,.8,1.35))
    print("maximum residual", worst)
    assert worst < 5e-8


if __name__ == "__main__":
    main()
