
import numpy as np
from scipy.special import lambertw

from ps_script import V0, gst, Q0, phi0

# ============================================================
# 1. Radiation parameters
# ============================================================

Cr = (np.pi**2 / 30.0) * gst

# ============================================================
# 2. Inflationary potential: quartic model
# ============================================================

def V(phi):
    return (V0 / 4.0) * phi**4

def Vd(phi):
    return V0 * phi**3

def Vdd(phi):
    return 3.0 * V0 * phi**2


# ============================================================
# 3. QCD parameters (Rudnei et al.)
# ============================================================

Nc = 3.0
Nf = 6.0
Nf_tilde = 5.0

alpha_MZ = 0.1172
MZ_GeV = 91.188
Mpl_GeV = 2.44e18


# ============================================================
# 4. Running strong coupling alpha_g(T)
# ============================================================

def alpha_g(T):

    T_GeV = T * Mpl_GeV

    b = (11.0*Nc - 2.0*Nf) / (6.0*np.pi)

    alpha_inv = (
        1.0/alpha_MZ
        + b*np.log(T_GeV/MZ_GeV)
    )

    return 1.0/alpha_inv


# ============================================================
# 5. Temperature-dependent kappa(T)
# ============================================================

def lambert_argument(T):

    alpha = alpha_g(T)

    return (
        (np.exp(3.041)/Nc)
        * np.sqrt(
            (2.0*np.pi*(2.0*Nc+Nf))
            / (3.0*alpha)
        )
    )


def kappa(T):

    x = lambert_argument(T)

    W = lambertw(x, 0).real

    prefactor = (
        1.26*(Nc**2-1.0)
        / ((2.0*Nc+Nf)*Nc)
    )

    return prefactor*W


# ============================================================
# 6. Sphaleron temperature-dependent factor A(T)
# ============================================================

def A_T(T):

    alpha = alpha_g(T)
    kap = kappa(T)

    return (
        0.5*kap
        * (Nc*alpha)**5
        * T**3
    )


# ============================================================
# 7. Slow-roll Hubble parameter
# ============================================================

def H_slow(phi):

    return np.sqrt(V(phi)/3.0)


# ============================================================
# 8. Effective correction B(phi,T)
# ============================================================

def B_eff(phi,T):

    Hsr = H_slow(phi)

    return (
        4.0*Nf_tilde*A_T(T)
        / (Nc*T**2*Hsr)
    )


# ============================================================
# 9. Effective dissipation without C_Upsilon
# ============================================================

def Ups_wo_Cy(phi,T):

    return A_T(T)/(1.0+B_eff(phi,T))


# ============================================================
# 10. Initial conditions and normalization C_Upsilon
# ============================================================

php0 = -Vd(phi0)/(V(phi0)*(1.0+Q0))

T0 = (
    Q0*V(phi0)*php0**2/(4.0*Cr)
)**(1.0/4.0)

Cy = (
    3.0*H_slow(phi0)*Q0
    / Ups_wo_Cy(phi0,T0)
)


# ============================================================
# 11. Full effective dissipation coefficient
# ============================================================

def Ups(phi,T):

    return Cy*Ups_wo_Cy(phi,T)


# ============================================================
# 12. Full Hubble parameter from Friedmann equation
# ============================================================

def H(phi,phip,T):

    return np.sqrt(
        2.0*(V(phi)+Cr*T**4)
        / (6.0-phip**2)
    )


def Hp(phi,phip,T):

    Hi = H(phi,phip,T)

    return (
        -Hi*phip**2/2.0
        -(2.0/3.0)*(Cr*T**4/Hi)
    )


def eH(phi,phip,T):

    return -Hp(phi,phip,T)/H(phi,phip,T)


# ============================================================
# 13. Dissipation parameter Q
# ============================================================

def Q(phi,phip,T):

    return Ups(phi,T)/(3.0*H(phi,phip,T))


# ============================================================
# 14. Effective equation of state
# ============================================================

def weff(phi,phip,T):

    Hi = H(phi,phip,T)
    Vi = V(phi)

    rho_r = Cr*T**4
    kinetic = 0.5*(Hi*phip)**2

    p_tot = rho_r/3.0 + kinetic - Vi
    rho_tot = rho_r + kinetic + Vi

    return p_tot/rho_tot


# ============================================================
# 15. Radiation energy density
# ============================================================

def rho_r(T):

    return Cr*T**4
